""" Inference helpers: image preprocessing, prediction on images or directories,
and visualization of predicted bounding boxes.
"""

from pathlib import Path
from _collections_abc import Callable

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import draw_bounding_boxes

from signature_detector.preprocessing import (
    extract_intense_colors, suppress_background,
    sharpen, guided_filter
)

def preprocess(image: torch.Tensor, 
    color_w: float = 1.5, darkness_w: float = 1.3, 
    bckg_treshold: float = 0.4,
    sigma: float = 1.5, strength: float = 2.0,
    kernel_size: int = 5) -> torch.Tensor:
    """ Preprocesses input image for inference.
        intense color extraction ->
        -> background suppression ->
        -> sharpening ->
        -> denoising

    Parameters:
        image: torch.Tensor
            The image to be preprocessed.
        color_w: float
            Weight of color in intense color extraction.
        darkness_w: float
            Weight of darkness in intense color extraction.
        bckg_treshold: float
            Strength with which to suppress lighter background color.
        sigma: float
            Std of Gaussian blur for unsharp masking.
        strength: float
            Strength of unsharp masking.
        kernel_size: int
            Size of filter for guided_filter denoising.

    Returns:
        image: torch.Tensor
            preprocessed image.
    """
    
    image = extract_intense_colors(image, color_weight = color_w, darkness_weight = darkness_w)
    image = suppress_background(image, threshold=bckg_treshold)
    image = sharpen(image, sigma = sigma, strength = strength)
    image = guided_filter(image, kernel_size=kernel_size)

    return image

@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    image_path: str | Path,
    device: torch.device,
    threshold: float = 0.5,
    preprocess_f: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Predicts bounding boxes and scores for a single image using the provided model.

    Parameters:
        model: torch.nn.Module
            The trained model for prediction.
        image_path: str | Path
            Path to the image file.
        device: torch.device
            The device to run the model on (CPU or GPU).
        threshold: float
            Minimum score threshold for keeping predicted boxes.
        preprocess_f: Callable[[torch.Tensor], torch.Tensor]
            Preprocessing function.

    Returns:
        image: torch.Tensor
            Image on which prediction was performed.
        boxes: torch.Tensor
            Predicted bounding boxes.
        scores: torch.Tensor
            Confidence scores of the prediction.
    """
    model.eval()

    with Image.open(image_path) as img:
        image = to_tensor(img.convert("RGB"))

    image = image.to(device)

    if preprocess_f is not None:
        image = preprocess_f(image)

    prediction = model([image])[0]

    keep = prediction["scores"] >= threshold

    boxes = prediction["boxes"][keep].cpu()
    scores = prediction["scores"][keep].cpu()

    return image.cpu(), boxes, scores


def predict_on_directory(
    model: torch.nn.Module,
    images_dir: str | Path,
    device: torch.device,
    threshold: float = 0.5,
    preprocess_f: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, dict[str, torch.Tensor]]:
    """ 
    Predicts bounding boxes and scores for all images in a directory using the provided model.

    Parameters:
        model: torch.nn.Module
            The trained model for prediction.
        images_dir: str | Path
            Path to the directory containing image files.
        device: torch.device
            The device to run the model on (CPU or GPU).
        threshold: float
            Minimum score threshold for keeping predicted boxes.
        preprocess_f: Callable[[torch.Tensor], torch.Tensor]
            Preprocessing function.

    Returns:
        dict[str, dict[str, torch.Tensor]]
            A dictionary where keys are image file names and values are dictionaries containing
            predicted bounding boxes and scores.
    """
    predictions = {}

    for path in Path(images_dir).iterdir():

        if path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".tif", ".tiff"
        ]:
            continue

        _, boxes, scores = predict(
            model, path, device, threshold=threshold, preprocess_f=preprocess_f
        )

        predictions[path.name] = {
            "boxes": boxes,
            "scores": scores
        }

    return predictions


def visualize_bbox(
    model: torch.nn.Module,
    image_path: str | Path,
    device: torch.device,
    threshold: float = 0.5,
    preprocess_f: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """ 
    Predicts and visualizes bounding boxes on a single image using the provided model.

    Parameters:
        model: torch.nn.Module
            The trained model for prediction.
        image_path: str | Path
            Path to the image file.
        device: torch.device
            The device to run the model on (CPU or GPU).
        threshold: float
            Minimum score threshold for keeping predicted boxes.
        preprocess_f: Callable[[torch.Tensor], torch.Tensor]
            Preprocessing function.
    """
    image, boxes, scores = predict(
        model, image_path, device, threshold=threshold, preprocess_f=preprocess_f)

    annotated = draw_bounding_boxes(
        (image * 255).to(torch.uint8),
        boxes,
        labels=[f"{s:.2f}" for s in scores],
        colors="red",
        width=3
    )

    plt.figure(figsize=(12, 12))
    plt.imshow(annotated.permute(1, 2, 0))
    plt.axis("off")
    plt.show()
