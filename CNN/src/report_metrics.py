"""Generate accuracy/P/R/F1, confusion matrices and curves from saved low-threshold predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from calibration import checkpoint_sha256, load_thresholds
from common import save_json
from data import ROOT, HomeFireDataset, yolo_to_target
from metrics import DetectionMAP
from reporting import confidence_curves


def make_plot(metrics, curves, output, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    for label, color in (('fire', '#d35f2b'), ('smoke', '#397da8')):
        curve = curves[label]
        axes[0, 0].plot(curve['pr_curve']['recall'], curve['pr_curve']['precision'], color=color, label=label)
        points = curve['confidence_points']
        axes[0, 1].plot([p['threshold'] for p in points], [p['f1'] for p in points], color=color, label=label)
        threshold = metrics['operating_point']['per_class'][label]['confidence_threshold']
        axes[0, 1].axvline(threshold, color=color, linestyle=':', alpha=.7)
    axes[0, 0].set(title='Precision-Recall at IoU 0.50', xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1))
    axes[0, 1].set(title='F1 vs confidence at IoU 0.50', xlabel='Confidence threshold', ylabel='F1', xlim=(0, 1), ylim=(0, 1))
    for ax in axes[0]:
        ax.grid(alpha=.2); ax.legend()
    for ax, key, heading in ((axes[1, 0], 'image_presence_confusion', 'Image presence (localization ignored)'),
                              (axes[1, 1], 'detection_confusion', 'Detection confusion at IoU 0.50')):
        value = metrics[key]; matrix = np.array(value['matrix'])
        ax.imshow(matrix, cmap='Blues')
        labels = value['labels']
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
               yticklabels=labels, xlabel='Prediction', ylabel='Ground truth', title=heading)
        ax.tick_params(axis='x', rotation=25)
        maximum = matrix.max()
        for (row, col), count in np.ndenumerate(matrix):
            text = '-' if key == 'detection_confusion' and row == col == 2 else str(count)
            ax.text(col, row, text, ha='center', va='center', color='white' if count > maximum / 2 else 'black')
    fig.suptitle(title, fontsize=14, fontweight='bold')
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'outputs/homefire_k7')
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    parser.add_argument('--calibrate', action='store_true', help='Choose per-class F1 thresholds using full validation only')
    parser.add_argument('--calibration', type=Path, help='Apply a previously fixed validation calibration')
    args = parser.parse_args()
    if args.calibrate and (args.split != 'val' or args.calibration):
        parser.error('--calibrate requires --split val and cannot use --calibration')
    source = json.loads((args.run_dir / f'{args.split}_metrics.json').read_text(encoding='utf-8-sig'))
    checkpoint = Path(source['checkpoint'])
    current_digest = checkpoint_sha256(checkpoint)
    if source.get('checkpoint_sha256', current_digest) != current_digest:
        raise ValueError('Checkpoint weights changed after predictions were saved; rerun evaluate.py')
    if source['partial_evaluation'] or source['checkpoint_smoke_test']:
        raise ValueError('Full reports require a fully evaluated, non-smoke-test checkpoint')
    records = json.loads((args.run_dir / f'{args.split}_predictions.json').read_text(encoding='utf-8-sig'))['predictions']
    dataset = HomeFireDataset(args.split)
    if len(records) != len(dataset) or source['dataset_signature'] != dataset.signature:
        raise ValueError('Saved predictions do not cover the current split')
    if {record['image_id'] for record in records} != set(range(len(dataset))):
        raise ValueError('Saved predictions contain missing or repeated image IDs')
    thresholds = load_thresholds(args.calibration, checkpoint) if args.calibration else {1: .5, 2: .5}
    metric = DetectionMAP(thresholds)
    examples = []
    for record in records:
        index = record['image_id']
        if record['filepath'] != dataset.samples[index]['filepath']:
            raise ValueError('Prediction/image index mismatch')
        with Image.open(ROOT / record['filepath']) as image:
            width, height = image.size
        target = yolo_to_target(dataset.annotations[index], width, height, index)
        prediction = {'boxes': torch.tensor(record['boxes_xyxy'], dtype=torch.float32).reshape(-1, 4),
                      'labels': torch.tensor(record['class_ids_yolo'], dtype=torch.int64) + 1,
                      'scores': torch.tensor(record['scores'], dtype=torch.float32)}
        metric.update([prediction], [target])
        examples.append((prediction, target))
    metrics = {**source, **metric.compute()}
    if not np.isclose(metrics['map_50_95'], source['map_50_95'], atol=1e-10):
        raise ValueError('Recomputed AP differs from the saved evaluation')
    curves = confidence_curves(metric.records, metric.ground_truths)
    if args.calibrate:
        thresholds = {label: curves[name]['best_f1_point_on_this_split']['threshold']
                      for label, name in ((1, 'fire'), (2, 'smoke'))}
        calibration = {'source_split': 'val', 'partial_evaluation': False,
                       'objective': 'Per-class bounding-box F1 at IoU 0.50 on validation; grid 0.01..0.95',
                       'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': checkpoint_sha256(checkpoint),
                       'dataset_signature': dataset.signature, 'yolo_classes': {'0': 'fire', '1': 'smoke'},
                       'thresholds': {'fire': thresholds[1], 'smoke': thresholds[2]}}
        save_json(args.run_dir / 'calibration.json', calibration)
        calibrated = DetectionMAP(thresholds)
        for prediction, target in examples:
            calibrated.update([prediction], [target])
        calibrated_metrics = {**source, **calibrated.compute(), 'calibration': calibration}
        save_json(args.run_dir / 'val_metrics_calibrated.json', calibrated_metrics)
        make_plot(calibrated_metrics, curves, args.run_dir / 'val_metrics_calibrated.png', 'Validation | calibrated confidence')
    if args.calibration:
        metrics['calibration'] = json.loads(args.calibration.read_text(encoding='utf-8-sig'))
    suffix = 'calibrated' if args.calibration else 'full'
    save_json(args.run_dir / f'{args.split}_metrics_{suffix}.json', metrics)
    save_json(args.run_dir / f'{args.split}_curves.json', curves)
    make_plot(metrics, curves, args.run_dir / f'{args.split}_metrics_{suffix}.png', f'HomeFire | {args.split} | {suffix}')
    print(json.dumps({'split': args.split, 'image_presence_accuracy': metrics['image_presence_accuracy'],
                      'map_50': metrics['map_50'], 'map_50_95': metrics['map_50_95'],
                      'operating_point': metrics['operating_point']}, indent=2), flush=True)
    if args.calibrate:
        print('Validation-selected thresholds:', thresholds, flush=True)
        print('Calibrated validation macro F1:', calibrated_metrics['operating_point']['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
