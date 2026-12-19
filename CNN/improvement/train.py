"""Bounded CustomCNN K7 improvement. Validation selects; test is used only after selection."""
import argparse,csv,ctypes,gc,hashlib,json,math,msvcrt,os,random,shutil,subprocess,sys,time,traceback
from datetime import datetime
from pathlib import Path
import numpy as np
import torch,torchvision
from torch.utils.data import DataLoader,WeightedRandomSampler

HERE=Path(__file__).resolve().parent;CNN=HERE.parent;PROJECT=CNN.parent
sys.path.insert(0,str(CNN/'src'))
from data import HomeFireDataset,collate_fn
from common import atomic_save
from metrics import DetectionMAP
from reporting import confidence_curves,operating_point
from training_losses import detection_loss
from k7_fpn import ARCHITECTURE,build_model,initialize_from_k7
from augment import AppearanceDataset
STATUS=HERE/'STATUS.json'
BASELINE_SHA='20c539d0fc75e5d2182b3c5b59af4c9c019a678a085fdd16a663565429bbcdb4'


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):result.update(block)
    return result.hexdigest()


def save(path,data):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for attempt in range(10):
        try:temporary.replace(path);return
        except PermissionError:time.sleep(.1)
    temporary.replace(path)


class Job:
    def __init__(self,run,config):
        self.run=run;self.config=config;self.started=time.monotonic();self.state={}
        self.events=run/'events.jsonl'
    def update(self,phase,**data):
        self.state.update(data)
        self.state.update(phase=phase,at=datetime.now().astimezone().isoformat(),pid=os.getpid(),
                          run_dir=str(self.run),elapsed_seconds=round(time.monotonic()-self.started),
                          budget_seconds=self.config['max_wall_seconds'])
        save(STATUS,self.state);save(self.run/'status.json',self.state)
    def event(self,name,**data):
        item={'at':datetime.now().astimezone().isoformat(),'event':name,**data}
        with self.events.open('a',encoding='utf-8') as handle:handle.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
        print(json.dumps(item,ensure_ascii=False),flush=True)


def criterion_from_baseline():
    metrics=json.loads((CNN/'outputs/experiments/after12_manual_03/HF-014/val_metrics_calibrated.json').read_text(encoding='utf-8'))
    original=json.loads((CNN/'reports/BEST_MODEL.json').read_text(encoding='utf-8'))
    per=metrics['operating_point']['per_class']
    return {'map_min':original['validation']['map_50_95']+.002,
            'precision_min':{'fire':per['fire']['precision']-.01,'smoke':per['smoke']['precision']},
            'recall_min':{k:per[k]['recall']-.02 for k in ('fire','smoke')},
            'f1_min':{'fire':per['fire']['f1']-.01,'smoke':per['smoke']['f1']+.01},
            'dataset_signature':original['validation']['dataset_signature'],
            'baseline_map_50_95':original['validation']['map_50_95'],
            'baseline_calibrated_classes':per}


def select_point(metric,criteria):
    curves=confidence_curves(metric.records,metric.ground_truths);thresholds={};feasible={}
    for label,name in ((1,'fire'),(2,'smoke')):
        candidates=[p for p in curves[name]['confidence_points'] if p['precision']>=criteria['precision_min'][name] and p['recall']>=criteria['recall_min'][name]]
        feasible[name]=bool(candidates)
        best=max(candidates,key=lambda p:(p['f1'],p['threshold'])) if candidates else curves[name]['best_f1_point_on_this_split']
        thresholds[label]=best['threshold']
    point=operating_point(metric.records,metric.ground_truths,thresholds)
    return thresholds,point,feasible


def evaluate(model,dataset,job,split,epoch,criteria,keep_predictions,thresholds_override=None):
    model.eval();model.transform.min_size=(job.config['min_size'],)
    loader=DataLoader(dataset,batch_size=1,num_workers=0,collate_fn=collate_fn)
    metric=DetectionMAP(thresholds_override);path=job.run/f'{split}_epoch{epoch:02d}_predictions.jsonl'
    handle=path.open('w',encoding='utf-8') if keep_predictions else None
    try:
        with torch.inference_mode():
            for step,(images,targets) in enumerate(loader,1):
                predictions=model([image.cuda(non_blocking=True) for image in images])
                predictions=[{k:v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu() for k,v in item.items()} for item in predictions]
                metric.update(predictions,targets)
                if handle:
                    for prediction,target in zip(predictions,targets):
                        index=int(target['image_id'])
                        item={'image_id':index,'filepath':dataset.samples[index]['filepath'],'boxes_xyxy':prediction['boxes'].tolist(),
                              'scores':prediction['scores'].tolist(),'class_ids_yolo':(prediction['labels']-1).tolist()}
                        handle.write(json.dumps(item,separators=(',',':'))+'\n')
                if step%100==0 or step==len(loader):
                    job.update('VALIDATING' if split=='val' else 'TESTING',epoch=epoch,step=step,total_steps=len(loader),split=split)
                    print(f'{split}: {step}/{len(loader)}',flush=True)
    finally:
        if handle:handle.close()
    result=metric.compute();assert result['images']==len(dataset)
    if split=='val':
        thresholds,point,feasible=select_point(metric,criteria)
        checks={'full_validation':result['images']==1300,'map':bool(result['map_50_95']>=criteria['map_min'])}
        for name in ('fire','smoke'):
            checks[name+'_operating_point_feasible']=feasible[name]
            checks[name+'_f1']=bool(point['per_class'][name]['f1']>=criteria['f1_min'][name])
        result.update(operating_point_calibrated=point,selected_thresholds={name:thresholds[label] for label,name in ((1,'fire'),(2,'smoke'))},
                      qualification_checks=checks,eligible=all(checks.values()),score=point['macro_f1'])
    result.update(split=split,epoch=epoch,dataset_signature=dataset.signature,partial_evaluation=False)
    save(job.run/f'{split}_epoch{epoch:02d}_metrics.json',result)
    return result


def checkpoint(model,optimizer,epoch,config,signatures,history,init,best_score,include_optimizer):
    result={'schema_version':2,'architecture':ARCHITECTURE,'epoch':epoch,'config':config,
            'model_state_dict':model.state_dict(),'dataset_signatures':signatures,'history':history,
            'initialized_from':init,'best_qualified_score':best_score,'torch':str(torch.__version__),'torchvision':str(torchvision.__version__)}
    if include_optimizer:
        result.update(optimizer_state_dict=optimizer.state_dict(),torch_rng_state=torch.get_rng_state(),
                      cuda_rng_states=torch.cuda.get_rng_state_all(),random_state=random.getstate())
    return result


def train_epoch(model,loader,optimizer,config,epoch,job):
    model.train();model.transform.min_size=tuple(config['train_sizes'])
    frozen=epoch<=config['freeze_original_backbone_epochs']
    for name,param in model.named_parameters():
        if name.startswith(('backbone.block1.','backbone.block2.','backbone.block3.','backbone.block4.')):param.requires_grad_(not frozen)
    for module in model.modules():
        if isinstance(module,torch.nn.BatchNorm2d):module.eval()
    optimizer.zero_grad(set_to_none=True);totals={};count=0;acc=config['gradient_accumulation_steps'];began=time.monotonic()
    for step,(images,targets) in enumerate(loader,1):
        images=[image.cuda(non_blocking=True) for image in images]
        targets=[{key:value.cuda(non_blocking=True) for key,value in target.items()} for target in targets]
        losses=model(images,targets);loss,raw=detection_loss(losses,config['box_reg_loss_weight'])
        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss; checkpoint remains protected')
        start=((step-1)//acc)*acc;divisor=min(acc,len(loader)-start)
        (loss/divisor).backward()
        if step%acc==0 or step==len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
        count+=len(images)
        for name,value in {'loss':loss,'raw_loss':raw,**losses}.items():totals[name]=totals.get(name,0.)+float(value.detach())*len(images)
        if step%25==0 or step==len(loader):
            mean=totals['loss']/count;eta=(time.monotonic()-began)/step*(len(loader)-step)
            job.update('TRAINING',epoch=epoch,max_epochs=config['epochs'],step=step,total_steps=len(loader),split='train',loss=mean,epoch_eta_seconds=round(eta),backbone_frozen=frozen)
            print(f'Epoch {epoch}/{config["epochs"]} | {step}/{len(loader)} | loss={mean:.4f} | ETA {eta/60:.1f}m',flush=True)
    return {k:v/count for k,v in totals.items()}


def activate(job,best_path,calibration,decision):
    digest_value=digest(best_path)
    assert digest(HERE/'k7_fpn.py')==digest(job.run/'source_snapshot/k7_fpn.py')
    assert calibration['checkpoint_sha256']==digest_value and decision['eligible_for_deployment']
    registry={'schema_version':1,'kind':'custom_k7_context_fpn','run_id':job.run.name,
              'checkpoint':best_path.relative_to(PROJECT).as_posix(),'checkpoint_sha256':digest_value,
              'calibration':(job.run/'calibration.json').relative_to(PROJECT).as_posix(),
              'decision':(job.run/'decision.json').relative_to(PROJECT).as_posix(),
              'selection_split':'val','test_evaluation_complete':True,'pretrained':False,
              'baseline_checkpoint_sha256':BASELINE_SHA,'model_code_sha256':digest(HERE/'k7_fpn.py')}
    active=PROJECT/'integration/active_model.json'
    if active.exists():shutil.copyfile(active,job.run/'previous_active_model.json')
    save(active,registry)


def main():
    parser=argparse.ArgumentParser(description=__doc__);choice=parser.add_mutually_exclusive_group();choice.add_argument('--resume',type=Path);choice.add_argument('--config',type=Path);args=parser.parse_args()
    lock=(HERE/'training.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit('A K7 improvement run is already active. Read improvement/STATUS.json.')
    config=json.loads(((args.resume/'config.json') if args.resume else (args.config or HERE/'config.json')).read_text(encoding='utf-8'))
    assert config['architecture']==ARCHITECTURE and config['pretrained'] is False
    run=args.resume.resolve() if args.resume else CNN/'outputs/improvement'/datetime.now().strftime('K7_FPN_%Y%m%d_%H%M%S')
    assert run.is_relative_to((CNN/'outputs/improvement').resolve());run.mkdir(parents=True,exist_ok=bool(args.resume))
    class Tee:
        def __init__(self,terminal,log):self.terminal=terminal;self.log=log
        def write(self,text):self.terminal.write(text);self.log.write(text);return len(text)
        def flush(self):self.terminal.flush();self.log.flush()
    log=(run/'console.log').open('a',encoding='utf-8',buffering=1)
    sys.stdout=Tee(sys.__stdout__,log);sys.stderr=Tee(sys.__stderr__,log)
    job=Job(run,config);best_score=-1.;best_exists=(run/'best_qualified.pt').is_file();model=None
    started=time.monotonic();history=[];stop_reason='maximum epochs'
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        save(run/'config.json',config)
        reference=None;reference_validation=None
        if config.get('reference_run'):
            reference=(CNN/config['reference_run']).resolve()
            assert reference.is_relative_to((CNN/'outputs/improvement').resolve())
            reference_validation=json.loads((reference/'selected_validation.json').read_text(encoding='utf-8'))
            reference_decision=json.loads((reference/'decision.json').read_text(encoding='utf-8'))
            assert reference_decision['eligible_for_deployment'] and reference_decision['test_used_for_selection'] is False
            assert reference_decision['checkpoint_sha256']==config['reference_checkpoint_sha256']
            assert digest(reference/'best_qualified.pt')==config['reference_checkpoint_sha256']
            assert digest(HERE/'k7_fpn.py')==digest(reference/'source_snapshot/k7_fpn.py')
            from continuation import continuation_criteria
            criteria=continuation_criteria(reference_validation,config['reference_checkpoint_sha256'])
        else:criteria=criterion_from_baseline()
        save(run/'acceptance_criteria.json',criteria)
        snapshot=run/'source_snapshot';snapshot.mkdir(exist_ok=True)
        for file in ('k7_fpn.py','augment.py','train.py','continuation.py'):shutil.copyfile(HERE/file,snapshot/file)
        for file in ('model.py','detector.py','data.py','metrics.py','reporting.py','training_losses.py','calibration.py'):shutil.copyfile(CNN/'src'/file,snapshot/file)
        job.event('started',run=str(run),config=config,criteria=criteria)
        job.update('PREPARING',epoch=0,max_epochs=config['epochs'],step=0,total_steps=3900)
        torch.set_num_threads(4);random.seed(config['seed']);torch.manual_seed(config['seed']);torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        base=HomeFireDataset('train',augment=True);train_data=AppearanceDataset(base,config['appearance_probability']);val_data=HomeFireDataset('val')
        signatures={'train':base.signature,'val':val_data.signature};assert val_data.signature==criteria['dataset_signature']
        source=(reference/'best_qualified.pt') if reference else CNN/'outputs/experiments/after12_manual_03/HF-014/best.pt'
        source_sha=config['reference_checkpoint_sha256'] if reference else BASELINE_SHA
        assert digest(source)==source_sha
        model=build_model(config)
        initial=torch.load(source,map_location='cpu',weights_only=True);assert initial['dataset_signatures']==signatures
        if reference:
            assert initial['architecture']==ARCHITECTURE and initial['config']['pretrained'] is False
            assert initial['epoch']==reference_decision['selected_epoch']
            model.load_state_dict(initial['model_state_dict'],strict=True)
            init={'checkpoint':str(source),'checkpoint_sha256':source_sha,'parent_epoch':initial['epoch'],'all_tensors_loaded_strictly':True}
        else:
            migration=initialize_from_k7(model,initial);init={'checkpoint':str(source),'checkpoint_sha256':source_sha,'migration':migration}
        del initial;gc.collect();model.cuda()
        old_params=[];new_params=[]
        for name,param in model.named_parameters():(new_params if name.startswith(('backbone.context.','backbone.fpn.')) else old_params).append(param)
        optimizer=torch.optim.AdamW([{'params':old_params,'lr':config['base_lr'],'base_lr':config['base_lr']},
                                    {'params':new_params,'lr':config['new_lr'],'base_lr':config['new_lr']}],weight_decay=config['weight_decay'])
        start_epoch=1
        if args.resume:
            last=torch.load(run/'last.pt',map_location='cpu',weights_only=True);assert last['dataset_signatures']==signatures
            model.load_state_dict(last['model_state_dict']);optimizer.load_state_dict(last['optimizer_state_dict'])
            start_epoch=last['epoch']+1;history=last['history'];best_score=last['best_qualified_score']
            random.setstate(last['random_state']);torch.set_rng_state(last['torch_rng_state']);torch.cuda.set_rng_state_all(last['cuda_rng_states']);del last;gc.collect()
        else:
            save(run/'environment.json',{'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'GPU':torch.cuda.get_device_name(0),'pretrained':False,'dataset_signatures':signatures})
            # Reuse the already completed validation only if its evaluation settings match.
            if reference and all(config.get(k)==json.loads((reference/'config.json').read_text(encoding='utf-8')).get(k) for k in ('min_size','max_size','rpn_pre_nms_top_n_test','rpn_post_nms_top_n_test')):
                initial_metrics=reference_validation
                job.event('initial_validation_reused',reference=str(reference),reason='Identical checkpoint, dataset signature and evaluation settings')
            else:initial_metrics=evaluate(model,val_data,job,'val',0,criteria,False)
            job.event('initial_validation',metrics=initial_metrics)
            atomic_save(checkpoint(model,optimizer,0,config,signatures,history,init,best_score,True),run/'last.pt')
        best_map=max((row['val_map_50_95'] for row in history),default=initial_metrics['map_50_95'] if not args.resume else criteria.get('reference_map_50_95',-1.));bad_epochs=0
        weights=[config['background_sampling_multiplier'] if not rows else config['smoke_sampling_multiplier'] if any(x[0]==1 for x in rows) else 1. for rows in base.annotations]
        for epoch in range(start_epoch,config['epochs']+1):
            elapsed=time.monotonic()-started
            estimate=max((row['elapsed_seconds'] for row in history[-2:]),default=0.)
            if history and elapsed+estimate+600>config['max_wall_seconds']:
                stop_reason='wall-time budget; reserve final reporting/test';break
            factor=.5**((epoch-1)//3)
            for group in optimizer.param_groups:group['lr']=group['base_lr']*factor
            generator=torch.Generator().manual_seed(config['seed']+epoch)
            sampler=WeightedRandomSampler(weights,len(weights),replacement=True,generator=generator)
            loader=DataLoader(train_data,batch_size=config['batch_size'],sampler=sampler,num_workers=0,collate_fn=collate_fn,pin_memory=True,generator=generator)
            began=time.monotonic();losses=train_epoch(model,loader,optimizer,config,epoch,job)
            metrics=evaluate(model,val_data,job,'val',epoch,criteria,True)
            row={'epoch':epoch,'loss':losses['loss'],'val_map_50':metrics['map_50'],'val_map_50_95':metrics['map_50_95'],
                 'val_macro_f1_calibrated':metrics['operating_point_calibrated']['macro_f1'],
                 'fire_f1_calibrated':metrics['operating_point_calibrated']['per_class']['fire']['f1'],
                 'smoke_f1_calibrated':metrics['operating_point_calibrated']['per_class']['smoke']['f1'],
                 'eligible':metrics['eligible'],'elapsed_seconds':time.monotonic()-began}
            history.append(row)
            with (run/'history.csv').open('w',encoding='utf-8',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader();writer.writerows(history)
            if metrics['map_50_95']>best_map+.001:best_map=metrics['map_50_95'];bad_epochs=0
            else:bad_epochs+=1
            if metrics['eligible'] and metrics['score']>best_score:
                best_score=metrics['score'];best_exists=True
                atomic_save(checkpoint(model,optimizer,epoch,config,signatures,history,init,best_score,False),run/'best_qualified.pt')
                save(run/'selected_validation.json',metrics)
                calibration={'source_split':'val','partial_evaluation':False,'objective':'Constrained per-class F1 on full validation; precision/recall floors fixed before training',
                    'checkpoint':str(run/'best_qualified.pt'),'checkpoint_sha256':digest(run/'best_qualified.pt'),
                    'dataset_signature':val_data.signature,'yolo_classes':{'0':'fire','1':'smoke'},'thresholds':metrics['selected_thresholds']}
                save(run/'calibration.json',calibration)
            atomic_save(checkpoint(model,optimizer,epoch,config,signatures,history,init,best_score,True),run/'last.pt')
            job.event('epoch_completed',history=row,metrics=metrics,qualified_checkpoint_available=best_exists)
            gc.collect()
            if bad_epochs>=config['patience']:stop_reason='validation plateau';break
        decision={'selection_split':'val','test_used_for_selection':False,'eligible_for_deployment':best_exists,
                  'architecture':ARCHITECTURE,'pretrained':False,'baseline_checkpoint_sha256':BASELINE_SHA,
                  'criteria':criteria,'reference_run':str(reference) if reference else None,'stop_reason':stop_reason,'epochs_completed':len(history),'real_room_data_added':False}
        if best_exists:
            selected=torch.load(run/'best_qualified.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(selected['model_state_dict']);epoch=selected['epoch'];del selected
            test_data=HomeFireDataset('test');assert len(test_data)==1300
            # Thresholds are already fixed by validation. Never re-select using test.
            calibration=json.loads((run/'calibration.json').read_text(encoding='utf-8'))
            fixed={1:calibration['thresholds']['fire'],2:calibration['thresholds']['smoke']}
            test_metrics=evaluate(model,test_data,job,'test',epoch,criteria,True,fixed)
            decision.update(selected_epoch=epoch,checkpoint_sha256=calibration['checkpoint_sha256'],
                            validation=json.loads((run/'selected_validation.json').read_text(encoding='utf-8')),test=test_metrics)
            save(run/'decision.json',decision)
            activate(job,run/'best_qualified.pt',calibration,decision)
            job.event('activated_qualified_model',selected_epoch=epoch)
        else:
            decision['deployed_model']=reference.name if reference else 'HF-014';save(run/'decision.json',decision)
            job.event('baseline_retained',reason='No candidate satisfied all predeclared validation criteria')
        assert digest(source)==source_sha
        report=['# Kết quả cải thiện CustomCNN K7','',f'Nhánh: {ARCHITECTURE}; không dùng pretrained.',f'Run: {run.name}',
                f'Epoch hoàn tất: {len(history)}; dừng: {stop_reason}.',f'Đủ điều kiện triển khai: {best_exists}.','',
                'Chọn model/ngưỡng chỉ bằng validation. Test được đánh giá sau lựa chọn, không dùng để chọn.',
                'Chưa thêm ảnh phòng thực tế, chưa đo chất lượng webcam tại phòng người dùng.','',
                '| Epoch | mAP50 | mAP50-95 | Fire F1 | Smoke F1 | Đạt guard |','|---:|---:|---:|---:|---:|---|']
        for row in history:report.append(f"| {row['epoch']} | {row['val_map_50']:.4f} | {row['val_map_50_95']:.4f} | {row['fire_f1_calibrated']:.4f} | {row['smoke_f1_calibrated']:.4f} | {row['eligible']} |")
        (run/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
        job.update('COMPLETED',epoch=len(history),best_qualified=best_exists,stop_reason=stop_reason,decision_path=str(run/'decision.json'))
        job.event('completed',decision_path=str(run/'decision.json'),qualified=best_exists)
    except KeyboardInterrupt:
        job.update('INTERRUPTED',message='Use --resume RUN_DIR to resume from the last completed epoch.');job.event('interrupted');raise
    except Exception:
        (run/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');job.update('FAILED',error_file=str(run/'error.txt'))
        traceback.print_exc();raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
        # The service helper checks process identity and never sends actuator commands.
        helper=PROJECT/'tools/web_service.py'
        if helper.is_file():subprocess.run([sys.executable,'-B','-X','utf8',str(helper),'--mode','full'],cwd=PROJECT,check=False)

if __name__=='__main__':main()
