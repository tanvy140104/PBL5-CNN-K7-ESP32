"""Check YOLO conversion, background images, AP matching and the K7 backbone."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data import yolo_to_target
from detector import K7Backbone
from metrics import DetectionMAP
from model import CustomCNN


def prediction(boxes, labels, scores):
    return {'boxes': torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            'labels': torch.tensor(labels, dtype=torch.int64),
            'scores': torch.tensor(scores, dtype=torch.float32)}


class DetectionTests(unittest.TestCase):
    def test_yolo_conversion_and_label_offset(self):
        target = yolo_to_target([(0, .5, .5, .4, .2), (1, .1, .1, .4, .4)], 100, 200, 7)
        torch.testing.assert_close(target['boxes'], torch.tensor([[30., 80., 70., 120.], [0., 0., 30., 60.]]))
        self.assertEqual(target['labels'].tolist(), [1, 2])
        self.assertEqual(int(target['image_id']), 7)

    def test_background_shapes(self):
        target = yolo_to_target([], 100, 100, 0)
        self.assertEqual(tuple(target['boxes'].shape), (0, 4))
        self.assertEqual(tuple(target['labels'].shape), (0,))
        self.assertEqual(tuple(target['area'].shape), (0,))

    def test_k7_backbone_preserves_all_convolutions(self):
        original = CustomCNN()
        backbone = K7Backbone()
        for name in ('block1', 'block2', 'block3', 'block4'):
            block = getattr(backbone, name)
            block.load_state_dict(getattr(original, name).state_dict())
        original.eval()
        backbone.eval()
        image = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected = original.block4(original.block3(original.block2(original.block1(image))))
            torch.testing.assert_close(backbone(image), expected)
        self.assertEqual(backbone.block1[0].kernel_size, (7, 7))
        self.assertEqual(tuple(expected.shape), (1, 256, 8, 8))

    def test_perfect_predictions(self):
        metric = DetectionMAP()
        target = yolo_to_target([(0, .5, .5, .4, .4), (1, .2, .2, .2, .2)], 100, 100, 0)
        metric.update([{'boxes': target['boxes'], 'labels': target['labels'], 'scores': torch.tensor([.9, .8])}], [target])
        result = metric.compute()
        self.assertAlmostEqual(result['map_50'], 1.)
        self.assertAlmostEqual(result['map_50_95'], 1.)

    def test_background_false_positive_reduces_ap(self):
        metric = DetectionMAP()
        target = yolo_to_target([(0, .5, .5, .4, .4)], 100, 100, 0)
        empty = yolo_to_target([], 100, 100, 1)
        metric.update([prediction([[30, 30, 70, 70]], [1], [.8]),
                       prediction([[30, 30, 70, 70]], [1], [.9])], [target, empty])
        result = metric.compute()
        self.assertAlmostEqual(result['map_50'], .5)
        self.assertIsNone(result['per_class']['smoke']['map_50'])

    def test_wrong_class_and_no_predictions(self):
        target = yolo_to_target([(0, .5, .5, .4, .4)], 100, 100, 0)
        for pred in (prediction([[30, 30, 70, 70]], [2], [.9]), prediction([], [], [])):
            metric = DetectionMAP()
            metric.update([pred], [target])
            self.assertEqual(metric.compute()['map_50_95'], 0.)

    def test_duplicate_does_not_match_second_ground_truth(self):
        target = yolo_to_target([(0, .2, .2, .2, .2), (0, .8, .8, .2, .2)], 100, 100, 0)
        metric = DetectionMAP()
        metric.update([prediction([[10, 10, 30, 30], [10, 10, 30, 30]], [1, 1], [.9, .8])], [target])
        self.assertAlmostEqual(metric.compute()['map_50'], 51 / 101)

    def test_iou_thresholds(self):
        target = yolo_to_target([(0, .5, .5, 1., 1.)], 100, 100, 0)
        metric = DetectionMAP()
        metric.update([prediction([[0, 0, 60, 100]], [1], [.9])], [target])
        result = metric.compute()
        self.assertEqual(result['map_50'], 1.)
        self.assertAlmostEqual(result['map_50_95'], .3)


if __name__ == '__main__':
    unittest.main()
