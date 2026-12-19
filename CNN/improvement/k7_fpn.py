"""Custom K7 backbone with identity-initialized context/FPN. No external weights."""
from collections import OrderedDict
import torch
from torch import nn
from torchvision.ops import FeaturePyramidNetwork,MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import TwoMLPHead,FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator
from detector import K7Backbone

ARCHITECTURE='CustomCNN_K7_ContextFPN_v2'

class ContextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(256,256,3,padding=2,dilation=2,bias=False)
        self.norm1=nn.GroupNorm(32,256)
        self.conv2=nn.Conv2d(256,256,3,padding=2,dilation=2,bias=False)
        self.norm2=nn.GroupNorm(32,256)
        self.activation=nn.ReLU(inplace=False)
        nn.init.zeros_(self.conv2.weight)
    def forward(self,x):
        residual=self.norm2(self.conv2(self.activation(self.norm1(self.conv1(x)))))
        return self.activation(x+residual)

class K7ContextFPN(nn.Module):
    out_channels=256
    def __init__(self):
        super().__init__()
        original=K7Backbone()
        self.block1=original.block1;self.block2=original.block2
        self.block3=original.block3;self.block4=original.block4
        self.context=ContextBlock()
        self.fpn=FeaturePyramidNetwork([64,256],256,extra_blocks=LastLevelMaxPool())
        # Initially preserve the trained K7 stride-8 feature exactly.
        with torch.no_grad():
            for block in self.fpn.inner_blocks:
                block[0].weight.zero_();block[0].bias.zero_()
            for channel in range(256):self.fpn.inner_blocks[1][0].weight[channel,channel,0,0]=1
            for block in self.fpn.layer_blocks:
                block[0].weight.zero_();block[0].bias.zero_()
                for channel in range(256):block[0].weight[channel,channel,1,1]=1
    def forward(self,x):
        fine=self.block2(self.block1(x))
        coarse=self.context(self.block4(self.block3(fine)))
        return self.fpn(OrderedDict([('0',fine),('1',coarse)]))

def build_model(config):
    # Keep 15 anchors/location so the existing trained RPN can migrate unchanged.
    sizes=((16,32,64,128,256),)*3
    ratios=((.5,1.,2.),)*3
    return FasterRCNN(K7ContextFPN(),num_classes=None,
        box_head=TwoMLPHead(256*7*7,256),box_predictor=FastRCNNPredictor(256,3),
        min_size=tuple(config.get('train_sizes',[config['min_size']])),max_size=config['max_size'],
        rpn_anchor_generator=AnchorGenerator(sizes,ratios),
        box_roi_pool=MultiScaleRoIAlign(['0','1','pool'],7,2),
        rpn_pre_nms_top_n_train=config.get('rpn_pre_nms_top_n_train',1000),
        rpn_post_nms_top_n_train=config.get('rpn_post_nms_top_n_train',300),
        rpn_pre_nms_top_n_test=config.get('rpn_pre_nms_top_n_test',1500),
        rpn_post_nms_top_n_test=config.get('rpn_post_nms_top_n_test',750),
        box_batch_size_per_image=128,box_score_thresh=.001,box_detections_per_img=100,box_nms_thresh=.5)

def initialize_from_k7(model,checkpoint):
    assert checkpoint['config']['architecture']=='CNN_K7_FasterRCNN_v1'
    result=model.load_state_dict(checkpoint['model_state_dict'],strict=False)
    assert not result.unexpected_keys,result.unexpected_keys
    assert all(key.startswith(('backbone.context.','backbone.fpn.')) for key in result.missing_keys),result.missing_keys
    return {'loaded_tensors':len(checkpoint['model_state_dict']),'new_tensors':len(result.missing_keys),'missing_keys':result.missing_keys}
