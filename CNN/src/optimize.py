"""Resumable, validation-led experiments for CNN K7; all steps are journaled."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import traceback
from copy import deepcopy
from pathlib import Path

import torch

from common import atomic_save, save_json, validate_config
from data import ROOT, HomeFireDataset
from experiment_log import emit, experiments, compact, digest, now, read_json, snapshot, verify_snapshot
from experiment_plan import inference_config, choose_candidate, branch_state
from finalize_tuning import can_reuse_evaluation

REPORTS = ROOT / 'reports'
STATUS = REPORTS / 'optimization_status.json'
LOCK = REPORTS / 'optimization.lock.json'
PYTHON = ROOT / '.venv/Scripts/python.exe'


def process_alive(pid):
    if os.name == 'nt':
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5  # Conservatively treat access denied as alive.
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # POSIX only; never use this on Windows.
        return True
    except ProcessLookupError:
        return False


class Runner:
    def __init__(self, plan, plan_path):
        self.plan, self.plan_path = plan, plan_path
        self.active_child_pid = None
        self.root = ROOT/'outputs/experiments'/plan['round_id']
        self.root.mkdir(parents=True, exist_ok=True)
        self.round_snapshot = 'ROUND_' + plan['round_id']
        snapshot(self.round_snapshot, plan)
        if read_json(REPORTS/'snapshots'/self.round_snapshot/'config.json') != plan:
            raise ValueError('Plan changed since this round was registered; use a new round ID')
        verify_snapshot(self.round_snapshot)
        self.signatures = {split: HomeFireDataset(split).signature for split in ('val', 'test')}

    def status(self, phase, **details):
        save_json(STATUS, {'updated_at': now(), 'phase': phase, 'manager_pid': os.getpid(),
                          'round_id': self.plan['round_id'], 'active_child_pid': self.active_child_pid, **details})

    def command(self, run_id, arguments, phase):
        verify_snapshot(self.round_snapshot)
        command = [str(PYTHON), '-X', 'utf8', '-u', str(ROOT/'src'/arguments[0]), *map(str, arguments[1:])]
        emit(run_id, 'command_started', command=command, note=f'Chạy bước {phase}.')
        print(f'\n[{now()}] {run_id}: {phase}', flush=True)
        log = self.root/f'{run_id}.log'
        with log.open('a', encoding='utf-8') as handle:
            child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding='utf-8', errors='replace',
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            self.active_child_pid = child.pid
            self.status(phase, run_id=run_id, active_child_pid=child.pid, command=command, log=str(log))
            for line in child.stdout:
                print(line.rstrip(), flush=True)
                handle.write(line); handle.flush()
            code = child.wait()
            self.active_child_pid = None
        if code:
            emit(run_id, 'command_failed', exit_code=code, decision='Thất bại; chưa được chọn',
                 note=f'Bước {phase} trả mã {code}; giữ checkpoint trước đó, xem {log.relative_to(ROOT)}.')
            raise subprocess.CalledProcessError(code, command)
        emit(run_id, 'command_completed', note=f'Hoàn tất {phase}.', artifacts=[str(log.relative_to(ROOT))])
        self.status('between_steps', run_id=run_id)

    def evaluate(self, run_id, folder, split):
        checkpoint = folder/'best.pt'
        checksum = digest(checkpoint)
        if can_reuse_evaluation(folder, split, checksum, self.signatures[split]):
            emit(run_id, 'evaluation_reused', note=f'Tái sử dụng {split}: SHA-256 checkpoint, chữ ký dataset và số ảnh đều khớp.')
        else:
            self.command(run_id, ['evaluate.py', '--checkpoint', checkpoint, '--split', split], f'evaluating_{split}')
        metrics = read_json(folder/f'{split}_metrics.json')
        emit(run_id, 'measured', **{'validation' if split=='val' else 'test': compact(metrics)},
             note=f'{split}: mAP50={metrics["map_50"]:.6f}, mAP50-95={metrics["map_50_95"]:.6f}; đủ {metrics["images"]} ảnh.',
             artifacts=[str((folder/f'{split}_metrics.json').relative_to(ROOT))])
        return metrics

    def plan_entry(self, run_id, title, reason, changes, config, source):
        if run_id not in experiments():
            snap = snapshot(run_id, config)
            emit(run_id, 'planned', title=title, reason=reason, changes=changes, config=config,
                 source_checkpoint=str(source.relative_to(ROOT)), source_checkpoint_sha256=digest(source),
                 snapshot=snap, decision='Đã đăng ký trước khi đo kết quả',
                 note='Chỉ dùng validation để chọn; test chưa chạy cho phương án này.')

    def variant(self, trial, source, state):
        run_id = trial['id']
        config = inference_config(state['config'], trial['overrides'])
        validate_config(config)
        folder = self.root/run_id
        self.plan_entry(run_id, trial['title'], trial['reason'],
                        f'Chỉ đổi cấu hình suy luận: {trial["overrides"]}. Trọng số, dữ liệu và cách tính AP giữ nguyên.',
                        config, source)
        folder.mkdir(exist_ok=True)
        path = folder/'best.pt'
        origin = {'checkpoint': str(source), 'sha256': digest(source)}
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved.get('inference_parent') != origin or saved['config'] != config:
                raise ValueError(f'Refusing to overwrite a different experiment: {folder}')
        else:
            payload = {'model_state_dict': state['model_state_dict'], 'config': config, 'epoch': state['epoch'],
                       'dataset_signatures': state['dataset_signatures'], 'inference_parent': origin,
                       'artifact_kind': 'inference_variant_not_a_training_resume_checkpoint'}
            atomic_save(payload, path)
            save_json(folder/'variant.json', {'origin': origin, 'overrides': trial['overrides'], 'training_epochs_performed': 0})
        metrics = self.evaluate(run_id, folder, 'val')
        return {'folder': folder, 'checkpoint': path, 'config': config, 'validation': metrics}

    def continue_training(self, selected, source, state):
        trial = self.plan['continuation']; run_id = trial['id']; folder = self.root/run_id
        config = deepcopy(selected['config'])
        config['epochs'] = state['epoch'] + trial['extra_epochs']
        self.plan_entry(run_id, trial['title'], trial['reason'],
                        'Tạo nhánh checkpoint mới, giữ nguyên model/optimizer/scheduler/RNG từ V2; tiếp tục thêm tối đa 6 epoch. '
                        'Áp dụng cấu hình suy luận đã chọn riêng trên validation; không reset optimizer.', config, source)
        folder.mkdir(exist_ok=True)
        if not (folder/'last.pt').exists():
            origin = {'checkpoint': str(source), 'checkpoint_sha256': digest(source),
                      'selected_inference_checkpoint': str(selected['checkpoint']),
                      'selected_inference_checkpoint_sha256': digest(selected['checkpoint'])}
            branch = branch_state(state, selected['config'], selected['validation'], trial['extra_epochs'], origin)
            atomic_save(branch, folder/'last.pt'); atomic_save(branch, folder/'best.pt')
            save_json(folder/'initial_metrics.json', selected['validation'])
            save_json(folder/'branch.json', {'forked_from': branch['forked_from'], 'config': branch['config'],
                      'actual_optimizer_lr_at_start': branch['optimizer_state_dict']['param_groups'][0]['lr'],
                      'history_note': 'Các epoch cũ trong history được sao chép từ nguồn, các epoch mới được ghi tiếp.'})
            emit(run_id, 'branch_created', note=f'Giữ toàn bộ trạng thái từ epoch {state["epoch"]}; LR thực tế bắt đầu '
                 f'{branch["optimizer_state_dict"]["param_groups"][0]["lr"]}; mục tiêu epoch {config["epochs"]}.')
        last = torch.load(folder/'last.pt', map_location='cpu', weights_only=True)
        if last.get('forked_from', {}).get('checkpoint_sha256') != digest(source):
            raise ValueError('Continuation branch has a different source checkpoint')
        recorded = {event.get('epoch') for event in experiments().get(run_id, {}).get('events', [])
                    if event['event'] in ('epoch_completed', 'epoch_recovered')}
        for row in last.get('history', []):
            if row['epoch'] > state['epoch'] and row['epoch'] not in recorded:
                recovered = {'map_50': row['val_map_50'], 'map_50_95': row['val_map_50_95'],
                             'image_presence_accuracy': row.get('val_image_presence_accuracy'),
                             'macro_precision': row.get('val_precision'), 'macro_recall': row.get('val_recall'),
                             'macro_f1': row.get('val_f1'), 'images': 1300,
                             'dataset_signature': last['dataset_signatures']['val']}
                emit(run_id, 'epoch_recovered', epoch=row['epoch'], validation=recovered,
                     train_loss=row['train_loss'], learning_rate=row['learning_rate'],
                     note=f'Epoch {row["epoch"]}: recovered from checkpoint history after interruption; not a new measurement.')
        done = last['epoch'] >= config['epochs'] or last['bad_epochs'] >= last['config']['patience']
        if not done:
            self.command(run_id, ['train.py', '--resume', folder/'last.pt', '--epochs', config['epochs'],
                                  '--experiment-id', run_id], 'training')
        else:
            emit(run_id, 'training_reused', note='Checkpoint đã đủ số epoch hoặc đạt early stopping; không train lặp.')
        metrics = self.evaluate(run_id, folder, 'val')
        best = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
        return run_id, {'folder': folder, 'checkpoint': folder/'best.pt', 'config': best['config'], 'validation': metrics}

    def final_report(self, winner_id, selected, candidates):
        folder = selected['folder']
        registry = {'selected_at': now(), 'selection_split': 'val', 'selection_metric': 'map_50_95',
                    'round_id': self.plan['round_id'], 'run_id': winner_id,
                    'checkpoint': str(selected['checkpoint']), 'checkpoint_sha256': digest(selected['checkpoint']),
                    'validation': compact(selected['validation']), 'config': selected['config'], 'test_pending': True}
        save_json(REPORTS/'BEST_MODEL.json', registry)  # Decision is locked before test evaluation.
        emit(winner_id, 'selection_locked', decision='Chọn bằng validation; đã khóa trước khi báo cáo test',
             note=f'Đã khóa checkpoint SHA-256 {registry["checkpoint_sha256"]}.')
        self.command(winner_id, ['report_metrics.py','--run-dir',folder,'--split','val','--calibrate'], 'calibrating_validation')
        self.evaluate(winner_id, folder, 'test')
        self.command(winner_id, ['report_metrics.py','--run-dir',folder,'--split','test'], 'reporting_test')
        self.command(winner_id, ['report_metrics.py','--run-dir',folder,'--split','test','--calibration',folder/'calibration.json'], 'reporting_calibrated_test')
        if (folder/'history.csv').exists():
            self.command(winner_id,['plot_training.py','--run-dir',folder], 'plotting_history')
        test = read_json(folder/'test_metrics_full.json')
        registry.update({'test_pending':False, 'test':compact(test), 'calibration':str(folder/'calibration.json')})
        save_json(REPORTS/'BEST_MODEL.json',registry)
        comparison = {'selected_id':winner_id, 'selection_rule':self.plan['selection_metric'],
                      'candidates':{key:{'checkpoint':str(value['checkpoint']),'validation':compact(value['validation']),
                                         'config':value['config']} for key,value in candidates.items()},
                      'selected_test':compact(test)}
        save_json(REPORTS/'round1_results.json',comparison)
        self.command(winner_id, ['plot_experiments.py'], 'plotting_experiment_comparison')
        baseline = read_json(ROOT/'outputs/homefire_k7/test_metrics_full.json')
        previous = read_json(ROOT/'outputs/homefire_k7_tuned_v2/test_metrics_full.json')
        pct = lambda value:f'{100*value:.2f}%'
        lines=['# Kết quả vòng tối ưu có kiểm soát', '',
               'Checkpoint được chọn bằng validation; test chỉ được đo/báo cáo sau khi khóa lựa chọn.', '',
               '| Phương án | Val mAP50 | Val mAP50-95 | Val F1 macro | Val accuracy theo ảnh |',
               '| --- | ---: | ---: | ---: | ---: |']
        for key,value in candidates.items():
            m=value['validation'];lines.append(f'| {key} | {pct(m["map_50"])} | {pct(m["map_50_95"])} | {pct(m["operating_point"]["macro_f1"])} | {pct(m["image_presence_accuracy"])} |')
        lines += ['', f'Đã chọn **{winner_id}**, checkpoint `{selected["checkpoint"]}`.', '',
                  '| Test | Baseline | V2 | Phiên bản được chọn |','| --- | ---: | ---: | ---: |']
        for title,key in (('mAP50','map_50'),('mAP50-95','map_50_95'),('Accuracy theo ảnh','image_presence_accuracy')):
            lines.append(f'| {title} | {pct(baseline[key])} | {pct(previous[key])} | {pct(test[key])} |')
        for title,key in (('Precision macro','macro_precision'),('Recall macro','macro_recall'),('F1 macro','macro_f1')):
            lines.append(f'| {title} | {pct(baseline["operating_point"][key])} | {pct(previous["operating_point"][key])} | {pct(test["operating_point"][key])} |')
        lines += ['', 'P/R/F1 trong bảng dùng confidence 0,5, IoU 0,5. Accuracy theo ảnh không đánh giá vị trí hộp. Kết quả với calibration được báo cáo riêng; không dùng nó để tuyên bố mAP tăng.', '',
                  'Chưa có ablation tách riêng từng thay đổi của V2. Các trial mới cô lập từng yếu tố inference; bước tiếp tục train vẫn có ảnh hưởng của việc học thêm, không chứng minh cấu hình tối ưu tuyệt đối.', '',
                  'Xem nhật ký đầy đủ: [NHAT_KY_THI_NGHIEM.md](NHAT_KY_THI_NGHIEM.md). Nguồn dữ liệu máy đọc: round1_results.json và experiment_events.jsonl.']
        (REPORTS/'KET_QUA_TOI_UU.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        emit(winner_id,'completed',validation=compact(selected['validation']),test=compact(test),
             decision='Phiên bản tốt nhất đã đo theo quy tắc validation của vòng này',
             note='Đã xuất đầy đủ test, calibration riêng, bảng so sánh và registry checkpoint.',
             artifacts=[str((REPORTS/'KET_QUA_TOI_UU.md').relative_to(ROOT)),str(folder.relative_to(ROOT)),
                        str((REPORTS/'BEST_MODEL.json').relative_to(ROOT))])
        self.status('completed',selected_id=winner_id,checkpoint=str(selected['checkpoint']),report=str(REPORTS/'KET_QUA_TOI_UU.md'))

    def run(self):
        source_folder = ROOT/self.plan['source_run'];source = source_folder/'best.pt'
        self.status('starting')
        state=torch.load(source,map_location='cpu',weights_only=True)
        control_id=self.plan['control_id']
        metrics=self.evaluate(control_id,source_folder,'val')
        candidates={control_id:{'folder':source_folder,'checkpoint':source,'config':state['config'],'validation':metrics}}
        for trial in self.plan['inference_trials']:
            candidates[trial['id']]=self.variant(trial,source,state)
        selected_id=choose_candidate(candidates,control_id,self.plan['min_delta'])
        for key,candidate in candidates.items():
            emit(key,'inference_selection',decision='Giữ cho bước tiếp theo' if key==selected_id else 'Không chọn ở bước inference',
                 note=f'Val mAP50-95={candidate["validation"]["map_50_95"]:.6f}; quy tắc min_delta={self.plan["min_delta"]} so với control; chọn {selected_id}.')
        run_id,candidate=self.continue_training(candidates[selected_id],source,state)
        candidates[run_id]=candidate
        winner_id=choose_candidate(candidates,control_id,self.plan['min_delta'])
        self.final_report(winner_id,candidates[winner_id],candidates)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=ROOT/'configs/optimization_round1.json')
    args=parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    if LOCK.exists():
        previous=read_json(LOCK)
        if process_alive(previous['pid']):
            raise RuntimeError(f'An experiment manager is already running: PID {previous["pid"]}')
        prior=read_json(STATUS) if STATUS.exists() else {}
        if prior.get('active_child_pid') and process_alive(prior['active_child_pid']):
            raise RuntimeError(f'Previous child is still running: PID {prior["active_child_pid"]}; inspect before resuming')
        if LOCK.resolve().parent!=REPORTS.resolve():raise ValueError('Unsafe lock path')
        LOCK.unlink()
    prior = read_json(STATUS) if STATUS.exists() else {}
    if prior.get('active_child_pid') and process_alive(prior['active_child_pid']):
        raise RuntimeError(f'An earlier worker is still alive: {prior["active_child_pid"]}; inspect it before resuming')
    with LOCK.open('x',encoding='utf-8') as handle:json.dump({'pid':os.getpid(),'started_at':now(),'plan':str(args.plan)},handle)
    runner=None
    try:
        plan=read_json(args.plan)
        runner=Runner(plan,args.plan)
        runner.run()
    except BaseException as error:
        if runner:runner.status('failed_or_interrupted',error=str(error),traceback=traceback.format_exc())
        emit('HF-ROUND1','failed_or_interrupted',title='Điều phối vòng tối ưu',note=str(error),decision='Có thể chạy lại cùng plan để tiếp tục từ cache/checkpoint đã xác thực')
        raise
    finally:
        if LOCK.exists() and read_json(LOCK).get('pid')==os.getpid():LOCK.unlink()


if __name__=='__main__':main()
