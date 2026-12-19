"""Shared configuration, checkpoint and device helpers."""
import json
import math
from pathlib import Path

import torch

from data import ROOT
from detector import ARCHITECTURE, build_detector


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def select_device(requested='auto'):
    name = ('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return torch.device(name)


def validate_config(config):
    if config['architecture'] != ARCHITECTURE or config.get('pretrained', False):
        raise ValueError('Expected CNN K7 Faster R-CNN trained from scratch')
    if config['yolo_classes'] != {'0': 'fire', '1': 'smoke'}:
        raise ValueError('Unexpected class mapping')
    for name in ('epochs', 'batch_size', 'min_size', 'max_size', 'patience', 'scheduler_step'):
        if config[name] <= 0:
            raise ValueError(f'{name} must be positive')
    if config['min_size'] > config['max_size'] or config['workers'] < 0:
        raise ValueError('Invalid image size or worker count')
    if config.get('gradient_accumulation_steps', 1) < 1 or not isinstance(config.get('gradient_accumulation_steps', 1), int):
        raise ValueError('gradient_accumulation_steps must be a positive integer')
    if not 1 <= config.get('smoke_sampling_multiplier', 1.0) <= 4:
        raise ValueError('smoke_sampling_multiplier must be between 1 and 4')
    background_multiplier = config.get('background_sampling_multiplier', 1.0)
    if isinstance(background_multiplier, bool) or not isinstance(background_multiplier, (int, float)) or not math.isfinite(background_multiplier) or not 1 <= background_multiplier <= 16:
        raise ValueError('background_sampling_multiplier must be finite in [1, 16]')
    box_weight = config.get('box_reg_loss_weight', 1.0)
    if isinstance(box_weight, bool) or not isinstance(box_weight, (int, float)) or not math.isfinite(box_weight) or not 0.25 <= box_weight <= 4:
        raise ValueError('box_reg_loss_weight must be finite in [0.25, 4]')
    if not 0 < config.get('box_nms_thresh', 0.5) <= 1:
        raise ValueError('box_nms_thresh must be in (0, 1]')
    if not isinstance(config.get('freeze_bn_stats', False), bool):
        raise ValueError('freeze_bn_stats must be a boolean')
    for key in ('rpn_pre_nms_top_n_train', 'rpn_post_nms_top_n_train', 'rpn_pre_nms_top_n_test', 'rpn_post_nms_top_n_test'):
        if key in config and (not isinstance(config[key], int) or config[key] < 1):
            raise ValueError(f'{key} must be a positive integer')
    if not 0 <= config['horizontal_flip_probability'] <= 1:
        raise ValueError('Invalid horizontal flip probability')


def load_detector(path, device):
    checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
    validate_config(checkpoint['config'])
    model = build_detector(checkpoint['config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device), checkpoint


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)
