"""Recompute operating points from saved predictions; never runs training."""
from pathlib import Path
import json,hashlib,sys
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'CNN/src'));sys.path.insert(0,str(ROOT/'integration'))
from data import HomeFireDataset,yolo_to_target
from metrics import DetectionMAP
from model_selection import resolve_active_model

def main():
    torch.set_num_threads(1);active=resolve_active_model(ROOT);run=active['checkpoint'].parent
    old=json.loads(active['decision'].read_text(encoding='utf-8'));cal=json.loads((ROOT/'integration/checks/k7_recall_calibration.json').read_text(encoding='utf-8'))
    threshold=cal['selected']['threshold'];out=ROOT/'integration/checks/k7_runtime_validation';out.mkdir(exist_ok=True)
    for split in ('val','test'):
        data=HomeFireDataset(split);metric=DetectionMAP({1:.9,2:threshold})
        with (run/(split+'_epoch07_predictions.jsonl')).open(encoding='utf-8') as f:
            for line in f:
                row=json.loads(line);i=row['image_id']
                with Image.open(ROOT/'CNN'/row['filepath']) as image:w,h=image.size
                target=yolo_to_target(data.annotations[i],w,h,i)
                prediction={'boxes':torch.tensor(row['boxes_xyxy'],dtype=torch.float32).reshape(-1,4),'scores':torch.tensor(row['scores']),'labels':torch.tensor(row['class_ids_yolo'])+1}
                metric.update([prediction],[target])
        result=metric.compute();result.update(split=split,dataset_signature=data.signature,checkpoint_sha256=active['checkpoint_sha256'],partial_evaluation=False,source='Cached original-checkpoint predictions; only operating thresholds changed')
        if split=='val':
            point=result['operating_point']['per_class']['smoke'];reference=old['validation']['operating_point_calibrated']['per_class']['smoke']
            result['qualification_checks']={'full_validation':result['images']==1300,'precision_min_85pct':point['precision']>=.85,'recall_improved':point['recall']>reference['recall'],'f1_nonregression':point['f1']>=reference['f1']}
            assert all(result['qualification_checks'].values())
        (out/(split+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'split':split,'map50':result['map_50'],'smoke':result['operating_point']['per_class']['smoke']},ensure_ascii=False),flush=True)
    profile={'schema_version':1,'name':'K7_FUSED_SENSITIVITY_V1','checkpoint_sha256':active['checkpoint_sha256'],'inference_code_sha256':hashlib.sha256((ROOT/'integration/k7_inference.py').read_bytes()).hexdigest(),'context_enabled':False,'thresholds':{'fire':.9,'smoke':.88},'sensitive_thresholds':{'fire':.9,'smoke':threshold},'selection_split':'val','training_performed':False,'validation':'integration/checks/k7_runtime_validation/val.json','test':'integration/checks/k7_runtime_validation/test.json'}
    (ROOT/'integration/inference_profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Qualified K7-only runtime profile saved. No model training.')
if __name__=='__main__':main()
