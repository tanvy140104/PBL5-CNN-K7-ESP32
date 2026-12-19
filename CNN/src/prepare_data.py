"""Validate HomeFire and index its original object detection splits."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def read_label(path):
    ids, count, boxes_by_id = set(), 0, Counter()
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            parts = line.split()
            if len(parts) != 5:
                raise ValueError('Expected class_id x y width height')
            class_id = int(parts[0])
            x, y, width, height = map(float, parts[1:])
            if class_id not in (0, 1):
                raise ValueError('Unknown class ID')
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, width, height)):
                raise ValueError('Coordinates must be finite and normalized')
            if width <= 0 or height <= 0:
                raise ValueError('Box dimensions must be positive')
        except ValueError as error:
            raise ValueError(f'{path}:{number}: {error}') from error
        ids.add(class_id)
        boxes_by_id[str(class_id)] += 1
        count += 1
    return sorted(ids), count, dict(boxes_by_id)


def prepare():
    from PIL import Image
    all_rows, summary = {}, {}
    for split in ('train', 'val', 'test'):
        folder = ROOT / 'HomeFire' / split
        images = sorted(p for p in (folder / 'images').iterdir() if p.suffix.lower() in EXTENSIONS)
        if not images:
            raise ValueError(f'No images in {folder}')
        stems = {p.stem for p in images}
        if len(stems) != len(images):
            raise ValueError(f'Ambiguous image stems in {folder}')
        if {p.stem for p in (folder / 'labels').glob('*.txt')} != stems:
            raise ValueError(f'Image/label pairing mismatch in {folder}')
        rows, counts, box_counts = [], Counter(), Counter()
        for image_path in images:
            ids, count, raw_counts = read_label(folder / 'labels' / f'{image_path.stem}.txt')
            box_counts.update(raw_counts)
            with Image.open(image_path) as image:
                image.verify()
            raw_ids = ','.join(map(str, ids))
            counts[raw_ids or 'empty'] += 1
            rows.append({'filepath': image_path.relative_to(ROOT).as_posix(),
                         'yolo_ids': raw_ids, 'box_count': count, 'split': split})
        all_rows[split] = rows
        summary[split] = {'images': len(rows), 'label_id_sets': dict(sorted(counts.items())),
                          'fire_boxes': box_counts['0'], 'smoke_boxes': box_counts['1']}
    output = ROOT / 'manifests'
    output.mkdir(exist_ok=True)
    for split, rows in all_rows.items():
        with (output / f'{split}.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['filepath', 'yolo_ids', 'box_count', 'split'])
            writer.writeheader()
            writer.writerows(rows)
    report = {'dataset': 'HomeFire', 'splits': summary, 'image_headers_verified': True,
              'task': 'object_detection', 'yolo_classes': {'0': 'fire', '1': 'smoke'}}
    (output / 'dataset_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    prepare()
