"""Validated inference-only acceleration for Tan Vy's own K7. No training."""
from pathlib import Path
import hashlib,json,math
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

def fuse_backbone_batchnorm(model):
    if model.training:raise ValueError('Fusion requires eval mode')
    count=0
    for name in ('block1','block2','block3','block4'):
        block=getattr(model.backbone,name)
        if isinstance(block[0],nn.Conv2d) and isinstance(block[1],nn.BatchNorm2d):
            block[0]=fuse_conv_bn_eval(block[0],block[1]);block[1]=nn.Identity();count+=1
    return count

def load_runtime_profile(root,checkpoint_sha256):
    root=Path(root).resolve();path=root/'integration/inference_profile.json'
    if not path.is_file():return None
    info=json.loads(path.read_text(encoding='utf-8'))
    if (info.get('schema_version')!=1 or info.get('name')!='K7_FUSED_SENSITIVITY_V1' or
        info.get('checkpoint_sha256')!=checkpoint_sha256 or info.get('training_performed') is not False or
        info.get('selection_split')!='val' or info.get('context_enabled') is not False):raise ValueError('Invalid K7 inference profile')
    if hashlib.sha256((root/'integration/k7_inference.py').read_bytes()).hexdigest()!=info.get('inference_code_sha256'):raise ValueError('K7 inference code changed')
    for mode in ('thresholds','sensitive_thresholds'):
        for name in ('fire','smoke'):
            v=info[mode][name]
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<v<=1:raise ValueError('Invalid profile threshold')
    for split,name in (('val','validation'),('test','test')):
        target=(root/info[name]).resolve()
        if not target.is_relative_to((root/'integration/checks').resolve()):raise ValueError('Profile evidence outside checks')
        evidence=json.loads(target.read_text(encoding='utf-8'))
        if evidence.get('split')!=split or evidence.get('images')!=1300 or evidence.get('partial_evaluation') is not False:raise ValueError('Profile lacks full evaluation')
        if evidence.get('checkpoint_sha256')!=checkpoint_sha256:raise ValueError('Profile evidence is for another checkpoint')
        point=evidence['operating_point']['per_class']
        if any(point[k]['confidence_threshold']!=info['sensitive_thresholds'][k] for k in ('fire','smoke')):raise ValueError('Thresholds differ from evaluated operating point')
        if split=='val':
            checks=evidence.get('qualification_checks',{})
            if not checks or not all(v is True for v in checks.values()):raise ValueError('K7 profile did not qualify')
    return info
