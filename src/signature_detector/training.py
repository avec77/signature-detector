""" Training and validation loops for torchvision detection models. """

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """ Trains the model for one epoch.

    Parameters:
        model: torch.nn.Module
            The model to train.
        loader: torch.utils.data.DataLoader
            The data loader for the training data.
        optimizer: torch.optim.Optimizer
            The optimizer for updating the model parameters.
        device: torch.device
            The device to use for training.

    Returns:
        tuple[float, dict[str, float]]
            The average loss and component losses for the epoch.
    """
    model.train()

    running_loss = 0.0
    running_components = {}

    for images, targets in loader:

        images = [
            image.to(device) for image in images
        ]

        targets = [
            {k: v.to(device) for k, v in t.items()}
            for t in targets
        ]

        optimizer.zero_grad()

        loss_dict = model(images, targets)

        loss = sum(loss_dict.values())

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        for name, value in loss_dict.items():
            running_components[name] = (
                running_components.get(name, 0.0)
                + value.item()
            )

    mean_loss = running_loss / len(loader)

    mean_components = {
        name: value / len(loader)
        for name, value in running_components.items()
    }

    return mean_loss, mean_components


@torch.inference_mode()
def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """ Validates the model on the validation dataset.

    Parameters:
        model: torch.nn.Module
            The model to validate.
        loader: torch.utils.data.DataLoader
            The data loader for the validation data.
        device: torch.device
            The device to use for validation.

    Returns:
        dict[str, torch.Tensor]
            The validation metrics.
    """
    model.eval()

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox"
    )

    for images, targets in loader:

        images = [
            image.to(device) for image in images
        ]

        predictions = model(images)

        predictions = [
            {k: v.cpu() for k, v in p.items()}
            for p in predictions
        ]

        targets = [
            {k: v.cpu() for k, v in t.items()}
            for t in targets
        ]

        metric.update(predictions, targets)

    results = metric.compute()

    return results
