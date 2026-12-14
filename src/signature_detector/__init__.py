""" Signature detection in scanned documents.

Provides datasets, data augmentations, training and validation loops,
and prediction helpers for torchvision detection models.
"""

from .augmentation import add_background_pattern, random_colorization, random_document_crop
from .dataset_handling import AugmentedDataset, SignatureDataset, collate_fn
from .model import initialize_model
from .prediction import predict, predict_on_directory, visualize_bbox
from .training import train_one_epoch, validate

__all__ = [
    "SignatureDataset",
    "AugmentedDataset",
    "collate_fn",
    "initialize_model",
    "random_colorization",
    "add_background_pattern",
    "random_document_crop",
    "train_one_epoch",
    "validate",
    "predict",
    "predict_on_directory",
    "visualize_bbox",
]
