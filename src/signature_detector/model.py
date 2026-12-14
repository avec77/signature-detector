""" Construction of the Faster R-CNN signature detector. """

import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from signature_detector.dataset_handling import AntialiasedTransform


def initialize_model(device: torch.device, pretrained: bool = True) -> torch.nn.Module:
    """ Creates a Faster R-CNN signature detector.

    The model uses a MobileNetV3-Large FPN backbone and resizes images to a shorter
    side of 640 px and a longer side of at most 1280 px. The box predictor is
    replaced with one for 2 classes (background and signature), the NMS IoU
    threshold is set to 0.3, and the default resizing is replaced with
    AntialiasedTransform.

    Parameters:
        device: torch.device
            The device to move the model to.
        pretrained: bool
            If True, the model starts from COCO-pretrained weights (downloaded on
            first use), with frozen batch norm and the last 3 backbone layers
            trainable. Use this for training. If False, the weights are random,
            which is enough when trained weights are loaded right after, e.g. for
            prediction.

    Returns:
        torch.nn.Module
            The model, moved to device.
    """
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights="DEFAULT" if pretrained else None,
        weights_backbone=None,
        min_size=640,
        max_size=1280,
        trainable_backbone_layers=3 if pretrained else None
    )

    in_features = (
        model.roi_heads.box_predictor.cls_score.in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, num_classes=2
    )

    model.roi_heads.nms_thresh = 0.3

    old_transform = model.transform

    model.transform = AntialiasedTransform(
        min_size=old_transform.min_size,
        max_size=old_transform.max_size,
        image_mean=old_transform.image_mean,
        image_std=old_transform.image_std,
        size_divisible=old_transform.size_divisible
    )

    model.transform.train(model.training)

    return model.to(device)
