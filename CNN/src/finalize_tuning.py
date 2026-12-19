"""Wait for the authorized tuning job, evaluate its chosen checkpoint and compare with baseline."""
import argparse
import ctypes
import json
import os
import subprocess
from pathlib import Path
from ctypes import wintypes

ROOT = Path(__file__).resolve().parent.parent


def wait_for_launcher(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000 | 0x1000, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:  # Process already exited.
            return
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        outcome = kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
        if outcome != 0:
            raise RuntimeError(f'Waiting for trainer failed: {outcome}')
    finally:
        kernel.CloseHandle(handle)


def compare(folder):
    baseline = ROOT / 'outputs/homefire_k7'
    read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
    old_val, new_val = read(baseline / 'val_metrics_full.json'), read(folder / 'val_metrics_full.json')
    old_test, new_test = read(baseline / 'test_metrics_full.json'), read(folder / 'test_metrics_full.json')
    if old_val['dataset_signature'] != new_val['dataset_signature'] or old_test['dataset_signature'] != new_test['dataset_signature']:
        raise ValueError('Comparison datasets do not match')
    improved = new_val['map_50_95'] > old_val['map_50_95']
    summary = {'selection_rule': 'Validation mAP50-95 only; test is reported after checkpoint selection',
               'candidate_improved_validation': improved,
               'recommended_checkpoint': new_val['checkpoint'] if improved else old_val['checkpoint'],
               'baseline': {'val': old_val, 'test': old_test}, 'tuned': {'val': new_val, 'test': new_test}}
    (folder / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    pct = lambda value: f'{100*value:.2f}%'
    lines = ['# So sánh baseline và hiệu chỉnh CNN K7', '',
             'Chọn checkpoint bằng validation mAP50-95; bảng test chỉ báo cáo sau khi đã chọn checkpoint.', '',
             '| Chỉ số | Baseline | Hiệu chỉnh |', '| --- | ---: | ---: |',
             f'| Validation mAP50-95 | {pct(old_val["map_50_95"])} | {pct(new_val["map_50_95"])} |']
    for title, key in (('Test mAP50','map_50'), ('Test mAP50-95','map_50_95'),
                       ('Test accuracy theo ảnh','image_presence_accuracy')):
        lines.append(f'| {title} | {pct(old_test[key])} | {pct(new_test[key])} |')
    for title, key in (('Precision macro','macro_precision'),('Recall macro','macro_recall'),('F1 macro','macro_f1')):
        lines.append(f'| Test {title}, confidence 0,5 / IoU 0,5 | {pct(old_test["operating_point"][key])} | {pct(new_test["operating_point"][key])} |')
    for name in ('fire','smoke'):
        for title, key in (('AP50','map_50'),('AP50-95','map_50_95')):
            lines.append(f'| Test {name} {title} | {pct(old_test["per_class"][name][key])} | {pct(new_test["per_class"][name][key])} |')
        lines.append(f'| Test {name} recall, confidence 0,5 / IoU 0,5 | {pct(old_test["operating_point"]["per_class"][name]["recall"])} | {pct(new_test["operating_point"]["per_class"][name]["recall"])} |')
    verdict = 'Validation mAP50-95 tăng; có thể chọn checkpoint hiệu chỉnh theo tiêu chí đã đặt.' if improved else 'Validation mAP50-95 chưa vượt baseline; giữ checkpoint baseline, không coi đây là cải thiện chất lượng.'
    lines += ['', verdict, '', f'Checkpoint được đề xuất: `{summary["recommended_checkpoint"]}`.', '',
              'Accuracy theo ảnh yêu cầu dự đoán đúng cả trạng thái có/không có lửa và khói; không đánh giá vị trí hộp. Precision/Recall/F1 đánh giá bounding box cùng lớp tại IoU 0,5. mAP phản ánh đường cong precision-recall qua nhiều confidence và IoU.', '',
              'Các số trong bảng dùng confidence 0,5; kết quả với ngưỡng được chọn riêng trên validation nằm ở test_metrics_calibrated.json. Giảm ngưỡng có thể tăng recall đồng thời tăng báo nhầm, không làm mAP tăng.', '',
              'Biểu đồ: [training_metrics.png](training_metrics.png), [test_metrics_full.png](test_metrics_full.png), [test_metrics_calibrated.png](test_metrics_calibrated.png).']
    (folder / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def can_reuse_evaluation(folder, split, checkpoint_hash, signature):
    try:
        metrics = json.loads((folder / f'{split}_metrics.json').read_text(encoding='utf-8-sig'))
        payload = json.loads((folder / f'{split}_predictions.json').read_text(encoding='utf-8-sig'))
        predictions = payload['predictions']
        return (payload.get('checkpoint_sha256', checkpoint_hash) == checkpoint_hash
                and payload.get('dataset_signature', signature) == signature
                and metrics.get('checkpoint_sha256') == checkpoint_hash
                and metrics.get('dataset_signature') == signature
                and metrics.get('split') == split
                and not metrics.get('partial_evaluation', True)
                and not metrics.get('checkpoint_smoke_test', True)
                and len(predictions) == metrics['source_images'] == metrics['images']
                and {p['image_id'] for p in predictions} == set(range(metrics['images'])))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def can_reuse_report(folder, split, suffix, checkpoint_hash):
    try:
        metrics = json.loads((folder / f'{split}_metrics_{suffix}.json').read_text(encoding='utf-8-sig'))
        valid = (metrics.get('checkpoint_sha256') == checkpoint_hash
                 and (folder / f'{split}_metrics_{suffix}.png').is_file()
                 and (folder / f'{split}_curves.json').is_file())
        if suffix == 'calibrated':
            calibration = json.loads((folder/'calibration.json').read_text(encoding='utf-8-sig'))
            valid = valid and metrics.get('calibration') == calibration and calibration.get('checkpoint_sha256') == checkpoint_hash
        return valid
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launcher-pid', type=int)
    parser.add_argument('--resume-reports', action='store_true', help='Recover interrupted postprocessing; reuse only matching complete cached evaluations')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--train-log', type=Path)
    args = parser.parse_args()
    folder = args.run_dir.resolve()
    if not args.resume_reports and args.launcher_pid is None:
        parser.error('--launcher-pid is required unless --resume-reports is set')
    args.train_log = args.train_log or ROOT/'outputs'/f'{folder.name}_train.log'
    status_path = ROOT / 'outputs/homefire_k7_tuned_status.json'
    def status(phase, **details):
        value = {'phase': phase, 'run_dir': str(folder), **details}
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(status_path)
    try:
        if args.resume_reports:
            status('resuming_reports')
            print('Recovering postprocessing from matching cached artifacts', flush=True)
        else:
            status('training', launcher_pid=args.launcher_pid)
            print(f'Waiting for training launcher {args.launcher_pid}', flush=True)
            wait_for_launcher(args.launcher_pid)
        if 'Completed. Best checkpoint:' not in args.train_log.read_text(encoding='utf-8-sig', errors='replace'):
            status('stopped_or_failed', message='Training did not report completion. Resume last.pt if training was paused.')
            return
        commands = [
            ('evaluating_validation', ['evaluate.py', '--checkpoint', str(folder/'best.pt'), '--split', 'val']),
            ('calibrating_validation', ['report_metrics.py', '--run-dir', str(folder), '--split', 'val', '--calibrate']),
            ('evaluating_test', ['evaluate.py', '--checkpoint', str(folder/'best.pt'), '--split', 'test']),
            ('reporting_test', ['report_metrics.py', '--run-dir', str(folder), '--split', 'test']),
            ('reporting_calibrated_test', ['report_metrics.py', '--run-dir', str(folder), '--split', 'test', '--calibration', str(folder/'calibration.json')]),
            ('plotting_training', ['plot_training.py', '--run-dir', str(folder)]),
        ]
        from calibration import checkpoint_sha256
        from data import HomeFireDataset
        checkpoint_hash = checkpoint_sha256(folder/'best.pt')
        signatures = {split: HomeFireDataset(split).signature for split in ('val','test')}
        for phase, command in commands:
            reusable = False
            if phase in ('evaluating_validation','evaluating_test'):
                split = 'val' if phase == 'evaluating_validation' else 'test'
                reusable = can_reuse_evaluation(folder, split, checkpoint_hash, signatures[split])
            elif phase == 'calibrating_validation':
                reusable = (can_reuse_report(folder,'val','full',checkpoint_hash)
                            and can_reuse_report(folder,'val','calibrated',checkpoint_hash))
            elif phase == 'reporting_test':
                reusable = can_reuse_report(folder,'test','full',checkpoint_hash)
            elif phase == 'reporting_calibrated_test':
                reusable = can_reuse_report(folder,'test','calibrated',checkpoint_hash)
            elif phase == 'plotting_training':
                plot = folder/'training_metrics.png'
                reusable = plot.exists() and plot.stat().st_mtime >= (folder/'history.csv').stat().st_mtime
            if reusable:
                print('Reuse completed step:', phase, flush=True)
                continue
            status(phase)
            print('Running:', ' '.join(command), flush=True)
            subprocess.run([str(ROOT/'.venv/Scripts/python.exe'), '-X', 'utf8', '-u', str(ROOT/'src'/command[0]), *command[1:]],
                           cwd=ROOT, check=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        summary = compare(folder)
        status('completed', candidate_improved_validation=summary['candidate_improved_validation'],
               recommended_checkpoint=summary['recommended_checkpoint'], report=str(folder/'comparison.md'))
        print('Completed final evaluation and comparison:', folder/'comparison.md', flush=True)
    except Exception as error:
        status('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
