"""Explicitly weighted ROI box regression; raw losses stay separately reportable."""
import math


def detection_loss(losses, box_reg_loss_weight=1.0):
    if not losses:
        raise ValueError('Detector returned no loss components')
    if (isinstance(box_reg_loss_weight, bool) or not isinstance(box_reg_loss_weight, (int, float))
            or not math.isfinite(box_reg_loss_weight) or not 0.25 <= box_reg_loss_weight <= 4.0):
        raise ValueError('box_reg_loss_weight must be finite in [0.25, 4]')
    if box_reg_loss_weight != 1 and 'loss_box_reg' not in losses:
        raise ValueError('ROI box-regression weighting requested but loss_box_reg is absent')
    raw_total = sum(losses.values())
    weighted_total = raw_total + (box_reg_loss_weight - 1) * losses.get('loss_box_reg', 0)
    return weighted_total, raw_total
