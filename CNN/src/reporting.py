"""Detailed detection operating points, image-presence accuracy and threshold calibration."""
import numpy as np
import torch
from torchvision.ops import box_iou

CLASS_NAMES = {1: 'fire', 2: 'smoke'}


def operating_point(records, ground_truths, thresholds):
    result = {}
    totals = {'tp': 0, 'fp': 0, 'fn': 0}
    for label, name in CLASS_NAMES.items():
        selected = [hit for score, hit in records[label] if score >= thresholds[label]]
        tp = int(sum(hit[0] for hit in selected))
        fp, fn = len(selected) - tp, ground_truths[label] - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        result[name] = {'confidence_threshold': thresholds[label], 'tp': tp, 'fp': fp, 'fn': fn,
                        'precision': precision, 'recall': recall, 'f1': f1}
        for key, value in (('tp', tp), ('fp', fp), ('fn', fn)):
            totals[key] += value
    tp, fp, fn = (totals[key] for key in ('tp', 'fp', 'fn'))
    return {'iou_threshold': 0.5, 'per_class': result,
            'macro_precision': float(np.mean([v['precision'] for v in result.values()])),
            'macro_recall': float(np.mean([v['recall'] for v in result.values()])),
            'macro_f1': float(np.mean([v['f1'] for v in result.values()])),
            'micro_precision': tp / (tp + fp) if tp + fp else 0.0,
            'micro_recall': tp / (tp + fn) if tp + fn else 0.0,
            'micro_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


class PresenceAndConfusion:
    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.presence = np.zeros((4, 4), dtype=np.int64)
        self.detection = np.zeros((3, 3), dtype=np.int64)

    def update(self, prediction, target):
        boxes = prediction['boxes'].detach().cpu()
        labels = prediction['labels'].detach().cpu()
        scores = prediction['scores'].detach().cpu()
        order = torch.argsort(scores, descending=True, stable=True)[:100]
        order = [int(i) for i in order if float(scores[i]) >= self.thresholds[int(labels[i])]]
        gt_boxes, gt_labels = target['boxes'].cpu(), target['labels'].cpu()
        truth = sum(bit for label, bit in ((1, 1), (2, 2)) if bool((gt_labels == label).any()))
        predicted = sum(bit for label, bit in ((1, 1), (2, 2)) if any(int(labels[i]) == label for i in order))
        self.presence[truth, predicted] += 1
        ious = box_iou(boxes[order], gt_boxes).numpy()
        matched = np.zeros(len(gt_boxes), dtype=bool)
        for row, index in enumerate(order):
            available = np.where(matched, -1.0, ious[row])
            if len(available) and available.max() >= 0.5:
                best = int(available.argmax())
                matched[best] = True
                self.detection[int(gt_labels[best]) - 1, int(labels[index]) - 1] += 1
            else:
                self.detection[2, int(labels[index]) - 1] += 1
        for label in gt_labels[~torch.from_numpy(matched)]:
            self.detection[int(label) - 1, 2] += 1

    def compute(self):
        total = int(self.presence.sum())
        support = self.presence.sum(axis=1)
        supported = support > 0
        return {'image_presence_accuracy': float(self.presence.trace() / total) if total else None,
                'image_presence_balanced_accuracy': float(np.mean(self.presence.diagonal()[supported] / support[supported])) if supported.any() else None,
                'image_presence_accuracy_definition': 'Exact match of fire/smoke presence per image; localization is ignored. Not bounding-box accuracy.',
                'image_presence_confusion': {'labels': ['none', 'fire', 'smoke', 'fire_and_smoke'],
                                             'rows': 'ground truth', 'columns': 'prediction', 'matrix': self.presence.tolist()},
                'detection_confusion': {'labels': ['fire', 'smoke', 'background'],
                                       'rows': 'ground truth', 'columns': 'prediction', 'iou_threshold': 0.5,
                                       'matching': 'class-agnostic greedy IoU in descending score order; background/background undefined and stored as zero',
                                       'matrix': self.detection.tolist()}}


def confidence_curves(records, ground_truths):
    grid = np.round(np.arange(0.01, 0.96, 0.01), 2)
    result = {}
    for label, name in CLASS_NAMES.items():
        points = []
        for threshold in grid:
            hits = [hit[0] for score, hit in records[label] if score >= threshold]
            tp = int(sum(hits)); fp = len(hits) - tp; fn = ground_truths[label] - tp
            points.append({'threshold': float(threshold), 'precision': tp / (tp + fp) if tp + fp else 0.,
                           'recall': tp / (tp + fn) if tp + fn else 0.,
                           'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.})
        ordered = sorted(records[label], key=lambda row: -row[0])
        if ordered:
            hits = np.array([row[1][0] for row in ordered])
            tp = np.cumsum(hits)
            precision = tp / np.arange(1, len(tp) + 1)
            recall = tp / ground_truths[label] if ground_truths[label] else np.zeros(len(tp))
            # Keep the exact PR points for reproducible reports.
            pr = {'precision': precision.tolist(), 'recall': recall.tolist()}
        else:
            pr = {'precision': [], 'recall': []}
        best = max(points, key=lambda row: (row['f1'], row['threshold']))
        result[name] = {'confidence_points': points, 'best_f1_point_on_this_split': best, 'pr_curve': pr}
    return result
