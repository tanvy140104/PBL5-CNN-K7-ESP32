"""Load the existing HomeFire splits and convert YOLO boxes to pixel xyxy."""
import csv
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parent.parent


def yolo_to_target(rows, width, height, image_id):
    boxes, labels = [], []
    for class_id, x, y, w, h in rows:
        x1 = max(0.0, (x - w / 2) * width)
        y1 = max(0.0, (y - h / 2) * height)
        x2 = min(float(width), (x + w / 2) * width)
        y2 = min(float(height), (y + h / 2) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f'Degenerate box in image {image_id}: {(x1, y1, x2, y2)}')
        boxes.append([x1, y1, x2, y2])
        labels.append(class_id + 1)
    boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    return {'boxes': boxes, 'labels': torch.tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor(image_id, dtype=torch.int64),
            'area': (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            'iscrowd': torch.zeros(len(boxes), dtype=torch.int64)}


class HomeFireDataset(Dataset):
    def __init__(self, split, augment=False, flip_probability=0.5):
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Invalid split: {split}')
        self.split, self.augment = split, augment
        self.flip_probability = flip_probability
        manifest = ROOT / 'manifests' / f'{split}.csv'
        if not manifest.is_file():
            raise FileNotFoundError('Run src/prepare_data.py first')
        with manifest.open(encoding='utf-8-sig', newline='') as handle:
            self.samples = list(csv.DictReader(handle))
        if not self.samples:
            raise ValueError(f'Empty split: {split}')
        self.annotations = []
        signature = hashlib.sha256()
        for sample in self.samples:
            relative = Path(sample['filepath'])
            image_path = (ROOT / relative).resolve()
            if not image_path.is_relative_to(ROOT / 'HomeFire' / split / 'images'):
                raise ValueError(f'Image outside split: {relative}')
            if not image_path.is_file() or sample['split'] != split:
                raise ValueError(f'Invalid manifest row: {sample}')
            label_path = ROOT / 'HomeFire' / split / 'labels' / f'{relative.stem}.txt'
            text = label_path.read_text(encoding='utf-8-sig')
            signature.update(relative.as_posix().encode() + b'\0' + text.encode() + b'\0')
            annotations = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5 or parts[0] not in ('0', '1'):
                    raise ValueError(f'Invalid YOLO label: {label_path}: {line}')
                values = tuple(map(float, parts[1:]))
                if not all(0 <= value <= 1 for value in values) or min(values[2:]) <= 0:
                    raise ValueError(f'Invalid YOLO coordinates: {label_path}: {line}')
                annotations.append((int(parts[0]), *values))
            self.annotations.append(annotations)
        self.signature = signature.hexdigest()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = ROOT / self.samples[index]['filepath']
        with Image.open(path) as source:
            image = source.convert('RGB')
        width, height = image.size
        target = yolo_to_target(self.annotations[index], width, height, index)
        image = pil_to_tensor(image).float().div_(255)
        if self.augment and torch.rand(()) < self.flip_probability:
            image = image.flip(-1)
            boxes = target['boxes'].clone()
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            target['boxes'] = boxes
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))
