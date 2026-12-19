"""Validation-only acceptance policy for continuing a qualified K7 model."""
import math

def continuation_criteria(validation,checkpoint_sha256):
    if validation.get('split')!='val' or validation.get('images')!=1300 or validation.get('partial_evaluation') is not False:
        raise ValueError('Continuation requires full validation, never test or partial metrics')
    if validation.get('eligible') is not True or not validation.get('qualification_checks') or not all(v is True for v in validation['qualification_checks'].values()):
        raise ValueError('Reference model must already have qualified')
    per=validation['operating_point_calibrated']['per_class']
    values=[validation['map_50_95']]+[per[k][m] for k in ('fire','smoke') for m in ('precision','recall','f1')]
    if not all(isinstance(x,(int,float)) and math.isfinite(x) and 0<=x<=1 for x in values):
        raise ValueError('Invalid reference validation metrics')
    return {'map_min':validation['map_50_95']+.002,
        'precision_min':{k:max(0.,per[k]['precision']-.01) for k in ('fire','smoke')},
        'recall_min':{k:max(0.,per[k]['recall']-.01) for k in ('fire','smoke')},
        'f1_min':{'fire':per['fire']['f1']-.005,'smoke':per['smoke']['f1']+.005},
        'dataset_signature':validation['dataset_signature'],
        'reference_checkpoint_sha256':checkpoint_sha256,'reference_map_50_95':validation['map_50_95'],
        'reference_calibrated_classes':per}
