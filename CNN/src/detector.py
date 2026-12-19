"""CNN K7 convolutional backbone with a Faster R-CNN detection head."""
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.ops import MultiScaleRoIAlign

from model import CustomCNN

CLASS_NAMES = {1: 'fire', 2: 'smoke'}  # Faster R-CNN reserves class 0 for background.
ARCHITECTURE = 'CNN_K7_FasterRCNN_v1'


class K7Backbone(nn.Module):
    out_channels = 256

    def __init__(self):
        super().__init__()
        original = CustomCNN()
        # Keep every original convolution, BatchNorm, ReLU and pooling layer.
        self.block1 = original.block1
        self.block2 = original.block2
        self.block3 = original.block3
        self.block4 = original.block4

    def forward(self, images):
        return self.block4(self.block3(self.block2(self.block1(images))))


def build_detector(config):
    anchors = AnchorGenerator(sizes=((16, 32, 64, 128, 256),),
                              aspect_ratios=((0.5, 1.0, 2.0),))
    pool = MultiScaleRoIAlign(featmap_names=['0'], output_size=7, sampling_ratio=2)
    return FasterRCNN(
        K7Backbone(), num_classes=None,
        min_size=config['min_size'], max_size=config['max_size'],
        rpn_anchor_generator=anchors, box_roi_pool=pool,
        box_head=TwoMLPHead(256 * 7 * 7, 256),
        box_predictor=FastRCNNPredictor(256, 3),
        rpn_pre_nms_top_n_train=config.get('rpn_pre_nms_top_n_train', 1000),
        rpn_post_nms_top_n_train=config.get('rpn_post_nms_top_n_train', 300),
        rpn_pre_nms_top_n_test=config.get('rpn_pre_nms_top_n_test', 500),
        rpn_post_nms_top_n_test=config.get('rpn_post_nms_top_n_test', 150),
        box_batch_size_per_image=128,
        box_score_thresh=0.001, box_detections_per_img=100,
        box_nms_thresh=config.get('box_nms_thresh', 0.5),
    )
