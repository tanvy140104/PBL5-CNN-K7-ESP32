"""Box AP with IoU 0.50:0.05:0.95, 101 recall points and max 100 detections/image.

All HomeFire boxes are regular, non-crowd ground truth. Classes without ground
truth are excluded from the macro mean. No confidence cutoff is applied here;
the detector supplies predictions at its low evaluation score threshold.
"""
import numpy as np
import torch
from torchvision.ops import box_iou

from detector import CLASS_NAMES
from reporting import PresenceAndConfusion, operating_point, confidence_curves


class DetectionMAP:
    def __init__(self, score_thresholds=None):
        self.score_thresholds = score_thresholds or {1: 0.5, 2: 0.5}
        self.detailed = PresenceAndConfusion(self.score_thresholds)
        self.thresholds = np.linspace(0.5, 0.95, 10)
        self.records = {label: [] for label in CLASS_NAMES}
        self.ground_truths = {label: 0 for label in CLASS_NAMES}
        self.image_count = 0

    def update(self, predictions, targets):
        if len(predictions) != len(targets):
            raise ValueError('Prediction/target counts differ')
        for prediction, target in zip(predictions, targets):
            self.detailed.update(prediction, target)
            order = torch.argsort(prediction['scores'].cpu(), descending=True, stable=True)[:100]
            boxes = prediction['boxes'].detach().cpu()[order]
            scores = prediction['scores'].detach().cpu()[order]
            labels = prediction['labels'].detach().cpu()[order]
            gt_boxes, gt_labels = target['boxes'].cpu(), target['labels'].cpu()
            self.image_count += 1
            for label in CLASS_NAMES:
                selected = labels == label
                class_boxes, class_scores = boxes[selected], scores[selected]
                actual = gt_boxes[gt_labels == label]
                self.ground_truths[label] += len(actual)
                ious = box_iou(class_boxes, actual).numpy()
                hits = np.zeros((len(class_boxes), len(self.thresholds)), dtype=np.float64)
                for column, threshold in enumerate(self.thresholds):
                    matched = np.zeros(len(actual), dtype=bool)
                    for row in range(len(class_boxes)):
                        candidates = np.where(matched, -1.0, ious[row])
                        if len(candidates):
                            best = int(candidates.argmax())
                            if candidates[best] >= threshold:
                                matched[best] = True
                                hits[row, column] = 1
                self.records[label].extend(zip(class_scores.tolist(), hits))

    def compute(self):
        ap_by_class, all_aps = {}, []
        for label, name in CLASS_NAMES.items():
            count = self.ground_truths[label]
            if count == 0:
                ap_by_class[name] = {'ground_truth_boxes': 0, 'map_50': None, 'map_50_95': None}
                continue
            records = sorted(self.records[label], key=lambda row: -row[0])
            aps = np.zeros(len(self.thresholds))
            if records:
                hits = np.stack([row[1] for row in records])
                true_positives = np.cumsum(hits, axis=0)
                false_positives = np.cumsum(1 - hits, axis=0)
                recalls = true_positives / count
                precisions = true_positives / (true_positives + false_positives)
                for column in range(len(self.thresholds)):
                    envelope = np.maximum.accumulate(precisions[::-1, column])[::-1]
                    indices = np.searchsorted(recalls[:, column], np.linspace(0, 1, 101), side='left')
                    values = np.zeros(101)
                    valid = indices < len(envelope)
                    values[valid] = envelope[indices[valid]]
                    aps[column] = values.mean()
            all_aps.append(aps)
            ap_by_class[name] = {'ground_truth_boxes': count, 'map_50': float(aps[0]),
                                 'map_50_95': float(aps.mean())}
        return {**self.detailed.compute(),
                'operating_point': operating_point(self.records, self.ground_truths, self.score_thresholds),
                'map_50': float(np.mean([ap[0] for ap in all_aps])) if all_aps else None,
                'map_50_95': float(np.mean(all_aps)) if all_aps else None,
                'images': self.image_count, 'per_class': ap_by_class,
                'metric': 'bbox AP; 101 recall points; IoU 0.50:0.05:0.95; maxDets=100; area=all; no crowd'}


@torch.inference_mode()
def evaluate_model(model, loader, device, max_batches=None, collect_predictions=False, score_thresholds=None):
    model.eval()
    metric, records = DetectionMAP(score_thresholds), []
    for step, (images, targets) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        predictions = model([image.to(device) for image in images])
        predictions = [{key: value.cpu() for key, value in prediction.items()} for prediction in predictions]
        metric.update(predictions, targets)
        if collect_predictions:
            for prediction, target in zip(predictions, targets):
                records.append({'image_id': int(target['image_id']),
                                'boxes_xyxy': prediction['boxes'].tolist(),
                                'scores': prediction['scores'].tolist(),
                                'class_ids_yolo': (prediction['labels'] - 1).tolist()})
        if (step + 1) % 100 == 0:
            print(f'Evaluation: {metric.image_count} images', flush=True)
    metrics = metric.compute()
    metrics['partial_evaluation'] = metric.image_count != len(loader.dataset)
    return metrics, records
