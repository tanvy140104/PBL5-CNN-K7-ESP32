"""Validate an optional, qualified K7-v2 deployment registry. No arbitrary module loading."""
import hashlib,json
from pathlib import Path
BASELINE_SHA='20c539d0fc75e5d2182b3c5b59af4c9c019a678a085fdd16a663565429bbcdb4'
ARCHITECTURE='CustomCNN_K7_ContextFPN_v2'


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):value.update(block)
    return value.hexdigest()


def resolve_active_model(project):
    project=Path(project).resolve();registry=project/'integration/active_model.json'
    if not registry.exists():return None
    info=json.loads(registry.read_text(encoding='utf-8'))
    if info.get('schema_version')!=1 or info.get('kind')!='custom_k7_context_fpn' or info.get('selection_split')!='val' or info.get('pretrained') is not False or info.get('test_evaluation_complete') is not True:
        raise ValueError('Invalid active K7 model registry')
    paths={}
    for name in ('checkpoint','calibration','decision'):
        candidate=(project/info[name]).resolve()
        if not candidate.is_relative_to((project/'CNN/outputs/improvement').resolve()) or not candidate.is_file():
            raise ValueError('Active K7 artifacts must stay inside the improvement output directory')
        paths[name]=candidate
    if len({p.parent for p in paths.values()})!=1:raise ValueError('Mixed model/calibration experiment paths')
    expected=info['checkpoint_sha256']
    if sha(paths['checkpoint'])!=expected:raise ValueError('Active K7 checkpoint changed')
    calibration=json.loads(paths['calibration'].read_text(encoding='utf-8'))
    decision=json.loads(paths['decision'].read_text(encoding='utf-8'))
    validation=decision.get('validation',{});checks=validation.get('qualification_checks',{});test=decision.get('test',{})
    if (decision.get('eligible_for_deployment') is not True or decision.get('architecture')!=ARCHITECTURE or decision.get('pretrained') is not False or
        decision.get('test_used_for_selection') is not False or decision.get('selection_split')!='val' or decision.get('selected_epoch',0)<1 or
        decision.get('checkpoint_sha256')!=expected or decision.get('baseline_checkpoint_sha256')!=BASELINE_SHA or
        validation.get('images')!=1300 or validation.get('partial_evaluation') is not False or test.get('images')!=1300 or test.get('partial_evaluation') is not False or test.get('split')!='test' or not checks or not all(v is True for v in checks.values())):
        raise ValueError('Active K7 candidate did not pass full-validation qualification')
    if (calibration.get('checkpoint_sha256')!=expected or calibration.get('source_split')!='val' or calibration.get('partial_evaluation') is not False or
        calibration.get('yolo_classes')!={'0':'fire','1':'smoke'} or calibration.get('dataset_signature')!=validation.get('dataset_signature')):
        raise ValueError('Active K7 calibration does not match the chosen checkpoint')
    code=project/'CNN/improvement/k7_fpn.py'
    if not code.is_file() or sha(code)!=info.get('model_code_sha256'):raise ValueError('Active K7 architecture code changed')
    return {**info,**paths,'calibration_data':calibration}
