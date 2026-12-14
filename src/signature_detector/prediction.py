from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import draw_bounding_boxes


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    image_path: str | Path,
    device: torch.device,
    threshold: float = 0.5,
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

    Returns:
        image: torch.Tensor
            Image on which prediction was performed.
        boxes: torch.Tensor
            Predicted bounding boxes.
        scores: torch.Tensor
            Confidence scores of the prediction.
    """
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image = to_tensor(image)

    prediction = model([image.to(device)])[0]

    keep = prediction["scores"] >= threshold

    boxes = prediction["boxes"][keep].cpu()
    scores = prediction["scores"][keep].cpu()

    return image, boxes, scores


def predict_on_directory(
    model: torch.nn.Module,
    images_dir: str | Path,
    device: torch.device,
    threshold: float = 0.5,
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
            model, path, device, threshold=threshold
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
    """
    image, boxes, scores = predict(
        model, image_path, device, threshold=threshold)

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
