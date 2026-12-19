"""Guarded, validation-only selection and immutable optimizer-preserving experiment branches."""
from copy import deepcopy

INFERENCE_KEYS = {'min_size', 'max_size', 'box_nms_thresh', 'rpn_pre_nms_top_n_test', 'rpn_post_nms_top_n_test'}


def inference_config(source, overrides):
    unsupported = set(overrides) - INFERENCE_KEYS
    if unsupported:
        raise ValueError(f'Inference ablation changed training settings: {sorted(unsupported)}')
    return {**deepcopy(source), **overrides}


def choose_candidate(candidates, control_id, min_delta=0.002):
    if control_id not in candidates:
        raise ValueError('Control experiment is missing')
    reference = candidates[control_id]['validation']
    for candidate in candidates.values():
        metric = candidate['validation']
        if metric['dataset_signature'] != reference['dataset_signature'] or metric['images'] != reference['images']:
            raise ValueError('Cannot compare different validation datasets')
        if metric.get('split', 'val') != 'val' or metric.get('partial_evaluation', False):
            raise ValueError('Selection requires complete validation metrics')
        if not 0 <= metric['map_50_95'] <= 1:
            raise ValueError('Invalid validation mAP')
    best_id = max(candidates, key=lambda key: candidates[key]['validation']['map_50_95'])
    if best_id != control_id and candidates[best_id]['validation']['map_50_95'] < reference['map_50_95'] + min_delta:
        return control_id
    return best_id


def branch_state(source, selected_config, reference_metrics, extra_epochs, origin):
    for key in ('optimizer_state_dict', 'scheduler_state_dict', 'torch_rng_state', 'random_state'):
        if key not in source:
            raise ValueError(f'Cannot preserve continuation state: missing {key}')
    if extra_epochs < 1:
        raise ValueError('Need at least one additional epoch')
    if reference_metrics.get('split', 'val') != 'val' or reference_metrics.get('partial_evaluation', False):
        raise ValueError('Branch selection must use full validation, not test')
    if reference_metrics['dataset_signature'] != source['dataset_signatures']['val']:
        raise ValueError('Branch validation data differs from training checkpoint')
    changed = {key for key in set(source['config']) | set(selected_config)
               if source['config'].get(key) != selected_config.get(key)}
    if changed - INFERENCE_KEYS:
        raise ValueError(f'Optimizer-preserving branch cannot change training hyperparameters: {sorted(changed - INFERENCE_KEYS)}')
    # Only metadata/configuration are copied. Tensor values and optimizer/RNG states remain intact.
    result = dict(source)
    result['config'] = deepcopy(selected_config)
    result['config']['epochs'] = source['epoch'] + extra_epochs
    result['best_val_map_50_95'] = reference_metrics['map_50_95']
    result['bad_epochs'] = 0
    result['forked_from'] = {**origin, 'source_epoch': source['epoch'], 'optimizer_and_rng_preserved': True,
                             'inference_overrides': {key: selected_config.get(key) for key in changed}}
    return result
