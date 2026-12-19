"""Per-class confidence policy. Filtering changes operating point, not model weights."""
import math


def select_detections(boxes,scores,labels,thresholds):
    records=[]
    for box,score,label in zip(boxes,scores,labels):
        if label not in (1,2) or not math.isfinite(score) or score<thresholds[label]:
            continue
        if len(box)!=4 or not all(math.isfinite(v) for v in box) or box[2]<=box[0] or box[3]<=box[1]:
            continue
        records.append({'name':'fire' if label==1 else 'smoke','score':score,'box_xyxy':box})
    return records
