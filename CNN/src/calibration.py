"""Validation-only operating threshold files bound to exact checkpoint weights."""
import hashlib
import json
from pathlib import Path


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_thresholds(path, checkpoint):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data['source_split'] != 'val' or data['partial_evaluation']:
        raise ValueError('Confidence calibration must use the full validation split')
    if data['checkpoint_sha256'] != checkpoint_sha256(checkpoint):
        raise ValueError('Calibration belongs to different weights; regenerate it on validation')
    if data['yolo_classes'] != {'0': 'fire', '1': 'smoke'}:
        raise ValueError('Calibration class mapping does not match')
    result = {1: float(data['thresholds']['fire']), 2: float(data['thresholds']['smoke'])}
    if not all(0 <= threshold <= 1 for threshold in result.values()):
        raise ValueError('Invalid calibration thresholds')
    return result
