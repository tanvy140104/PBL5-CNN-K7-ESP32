"""Evaluate a trained detector on the untouched test split (or validation)."""
import argparse
import time
from pathlib import Path

from torch.utils.data import DataLoader, Subset

from common import load_detector, save_json, select_device
from calibration import checkpoint_sha256
from data import ROOT, HomeFireDataset, collate_fn
from metrics import evaluate_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/homefire_k7/best.pt')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--max-images', type=int, help='Diagnostic subset only; omitted for full evaluation')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.max_images is not None and args.max_images < 1:
        raise ValueError('--max-images must be positive')
    device = select_device(args.device)
    checkpoint_digest = checkpoint_sha256(args.checkpoint)
    model, checkpoint = load_detector(args.checkpoint, device)
    if checkpoint_sha256(args.checkpoint) != checkpoint_digest:
        raise ValueError('Checkpoint changed while loading; evaluate a stable checkpoint')
    dataset = HomeFireDataset(args.split)
    signature, source_size = dataset.signature, len(dataset)
    original = dataset
    if args.max_images is not None:
        dataset = Subset(dataset, list(range(min(args.max_images, source_size))))
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers, collate_fn=collate_fn)
    began = time.perf_counter()
    metrics, predictions = evaluate_model(model, loader, device, collect_predictions=True)
    metrics.update({'split': args.split, 'checkpoint': str(args.checkpoint.resolve()),
                    'checkpoint_epoch': checkpoint['epoch'], 'checkpoint_sha256': checkpoint_digest, 'dataset_signature': signature,
                    'checkpoint_smoke_test': checkpoint['config']['smoke_test'],
                    'partial_evaluation': len(dataset) != source_size,
                    'source_images': source_size, 'elapsed_seconds': time.perf_counter() - began})
    if args.split in checkpoint['dataset_signatures']:
        if signature != checkpoint['dataset_signatures'][args.split]:
            raise ValueError('Evaluation dataset differs from the checkpoint split')
    for prediction in predictions:
        prediction['filepath'] = original.samples[prediction['image_id']]['filepath']
    output = args.output or args.checkpoint.resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    prefix = args.split + ('_partial' if metrics['partial_evaluation'] else '')
    save_json(output / f'{prefix}_metrics.json', metrics)
    save_json(output / f'{prefix}_predictions.json', {'yolo_classes': {'0': 'fire', '1': 'smoke'},
              'box_format': 'xyxy pixels in original image', 'checkpoint_sha256': checkpoint_digest,
              'dataset_signature': signature, 'predictions': predictions})
    print(f'Images: {metrics["images"]}/{source_size} | mAP50={metrics["map_50"]} | '
          f'mAP50-95={metrics["map_50_95"]}', flush=True)
    point = metrics['operating_point']
    print(f'Image presence accuracy={metrics["image_presence_accuracy"]:.4f} | '
          f'Precision={point["macro_precision"]:.4f} | Recall={point["macro_recall"]:.4f} | F1={point["macro_f1"]:.4f}', flush=True)
    if metrics['checkpoint_smoke_test'] or metrics['partial_evaluation']:
        print('Diagnostic evaluation only; do not use for the final comparison.', flush=True)
    print(f'Saved {output / (prefix + "_metrics.json")}', flush=True)


if __name__ == '__main__':
    main()
