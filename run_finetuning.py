"""Fine-tunes a Faster R-CNN signature detector with different training settings.

One experiment is run for every combination of the given batch sizes, learning
rates and weight decays, and every experiment is repeated for each seed.
Results are saved in <results-dir>/<timestamp>/<experiment name>/seed_<seed>,
and an overview of all runs in <results-dir>/<timestamp>/summary.csv.

The Kaggle training images are used for training and its test images for
    validation.

Example:
    python run_finetuning.py --batch-size 8 16 --lr 1e-4 3e-4 --weight-decay 0 1e-4
"""

import argparse
import torch
import numpy as np
import pandas as pd
import random
import json

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.transforms import v2
from torchvision import tv_tensors
from functools import partial
from itertools import product
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


from signature_detector.dataset_handling import (
    SignatureDataset, AugmentedDataset, collate_fn, AntialiasedTransform,)
from signature_detector.training import train_one_epoch, validate
from signature_detector.prediction import predict_on_directory
from signature_detector.augmentation import (
    add_background_pattern, colorize_signatures_blue,)
from signature_detector.preprocessing import (contrast_stretch,
    minimum_channel, 
    sharpen, guided_filter)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def augmentation(*transforms):
    """ Builds an augmentation pipeline for an image and its target dictionary.

    The given transforms are applied in order. Afterwards, bounding boxes are
    clamped to the image, degenerate boxes are removed together with their labels,
    and the outputs are converted to plain tensors.

    Parameters:
        *transforms: Callable
            Transforms that take an image and a target dictionary.

    Returns:
        v2.Compose
            The augmentation pipeline.
    """
    return v2.Compose([
        *transforms,
        v2.ClampBoundingBoxes(),
        v2.SanitizeBoundingBoxes(),
        v2.ToPureTensor()
    ])


# Every step has its own probability, so a sample can get any combination of them
combo_aug_jpg = augmentation(
    # Rotate the document by 90, 180 or 270 degrees
    v2.RandomApply([
        v2.RandomChoice([
            v2.RandomRotation((angle, angle), expand=True)
            for angle in (90, 180, 270)
        ])
    ], p=0.5),

    # Change the look of the page: either add a patterned background,
    # or recolor the ink so that signatures are lighter than the text
    v2.RandomApply([
        v2.RandomChoice([
            v2.Lambda(partial(add_background_pattern, grays=True), tv_tensors.Image),
            partial(colorize_signatures_blue, grays=True),
        ])
    ], p=0.5),

    # Place the page on a white canvas up to 2x larger, which makes it smaller
    v2.RandomZoomOut(fill=1.0, side_range=(1.0, 2.0), p=0.5),

    # Blur, as from a scanner or a camera
    v2.RandomApply([
        v2.GaussianBlur(kernel_size=15, sigma=(0.1, 4))
    ], p=0.5),

    # JPEG compression artifacts
    v2.RandomApply([
        v2.ToDtype(torch.uint8, scale=True),
        v2.JPEG(quality=(40, 100)),
        v2.ToDtype(torch.float32, scale=True),
    ], p=0.5),
)


def experiment_name(batch_size: int, lr: float, weight_decay: float) -> str:
    """ Creates an experiment name from its settings, e.g. bs16_lr0.0001_wd0.0001.

    Parameters:
        batch_size: int
            Batch size used for training and validation.
        lr: float
            Learning rate of the optimizer.
        weight_decay: float
            Weight decay of the optimizer.

    Returns:
        str
            Name of the experiment, also used as its results directory.
    """
    return f"bs{batch_size}_lr{lr:g}_wd{weight_decay:g}"


def set_seed(seed: int) -> None:
    """ Seeds the Python, NumPy and PyTorch (CPU and CUDA) random generators.

    Parameters:
        seed: int
            The random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def initialize_model():
    """ Creates a Faster R-CNN signature detector from COCO-pretrained weights.

    The model uses a MobileNetV3-Large FPN backbone with the last 3 layers trainable,
    and resizes images to a shorter side of 640 px and a longer side of at most 1280 px.
    The box predictor is replaced with one for 2 classes (background and signature),
    the NMS IoU threshold is set to 0.3, and the default resizing is replaced with
    AntialiasedTransform.

    Returns:
        torch.nn.Module
            The model, moved to DEVICE.
    """
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights="DEFAULT",
        min_size=640,
        max_size=1280,
        trainable_backbone_layers=3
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

    return model.to(DEVICE)

def save_predictions(model, images_dir, output_path, threshold=0.5):
    """ Predicts signatures on all images in a directory and saves them to a JSON file.

    Parameters:
        model: torch.nn.Module
            The trained model, in evaluation mode.
        images_dir: str | Path
            Path to the directory containing images.
        output_path: str | Path
            Path to the JSON file. For each image name, it stores the
            predicted boxes and scores.
        threshold: float
            Minimum score for keeping a predicted box.

    Returns:
        tuple[int, int]
            Number of images with at least one detected signature,
            and the total number of images.
    """

    predictions = predict_on_directory(
        model, images_dir, DEVICE, threshold=threshold
    )

    results = {
        name: {k: v.tolist() for k, v in pred.items()}
        for name, pred in predictions.items()
    }

    with open(output_path, "w") as file:
        json.dump(results, file, indent=2)

    n_detected = sum(
        len(pred["boxes"]) > 0
        for pred in predictions.values()
    )

    return n_detected, len(predictions)

def run_experiment(name, transforms, seed, train_dataset, val_dataset, results_dir,
    num_epochs=25, batch_size=16, lr=1e-4, weight_decay=1e-4, threshold=0.5):
    """ Trains and evaluates one model with the given settings.

    The training set is the original dataset plus two augmented copies of it,
    or three copies of the original if transforms is None. The model is trained
    with AdamW for num_epochs epochs and validated after each epoch. The model
    with the best validation mAP is then used to predict on the test images
    (data/dataset/signatures) and on the background images (data/dataset/background).

    The metrics.csv, best_model.pt and prediction JSON files are saved in
    results_dir / name / seed_<seed>.

    Parameters:
        name: str
            Name of the experiment.
        transforms: Callable | None
            Augmentation applied to the image and target dictionary.
            If None, no augmentation is used.
        seed: int
            Random seed.
        train_dataset: Dataset
            Training dataset.
        val_dataset: Dataset
            Validation dataset, used for choosing the best epoch.
        results_dir: Path
            Directory where the results of all experiments are saved.
        num_epochs: int
            Number of training epochs.
        batch_size: int
            Batch size for training and validation.
        lr: float
            Learning rate of the optimizer.
        weight_decay: float
            Weight decay of the optimizer.
        threshold: float
            Minimum score for keeping a predicted box on the test and background images.

    Returns:
        dict
            Experiment settings, best validation mAP, and the number of test and
            background images with at least one detected signature.
    """

    set_seed(seed)

    output_dir = results_dir / name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nRunning experiment: {name}, seed: {seed}")

    # Construct training dataset
    if transforms is None:
        final_dataset = ConcatDataset([
            train_dataset, train_dataset, train_dataset
        ])
    else:
        augmented_dataset = AugmentedDataset(
            train_dataset, transforms
        )

        final_dataset = ConcatDataset([
            train_dataset,
            augmented_dataset,
            augmented_dataset
        ])

    train_loader = DataLoader(
        final_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )

    model = initialize_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    history = []
    best_map = -1.0

    for epoch in range(num_epochs):

        loss, components = train_one_epoch(
            model, train_loader, optimizer, DEVICE
        )

        metrics = validate(model, val_loader, DEVICE)

        row = {
            "epoch": epoch + 1,
            "loss": loss,
            **components,
            "map": float(metrics["map"]),
            "map_50": float(metrics["map_50"]),
            "map_75": float(metrics["map_75"]),
            "mar_100": float(metrics["mar_100"])
        }

        history.append(row)

        # Save metrics after every epoch
        pd.DataFrame(history).to_csv(
            output_dir / "metrics.csv", index=False
        )

        # Save the best model
        if row["map"] > best_map:
            best_map = row["map"]

            torch.save(
                model.state_dict(),
                output_dir / "best_model.pt"
            )

        print(
            f"Epoch {epoch + 1}/{num_epochs}: "
            f"loss={loss:.4f}, "
            f"mAP={row['map']:.4f}, "
            f"AP50={row['map_50']:.4f}"
        )

    # Load the best model for testing
    model.load_state_dict(
        torch.load(
            output_dir / "best_model.pt",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    n_test, total_test = save_predictions(
        model,
        "data/dataset/signatures",
        output_dir / "test_predictions.json",
        threshold=threshold
    )

    n_background, total_background = save_predictions(
        model,
        "data/dataset/background",
        output_dir / "background_predictions.json",
        threshold=threshold
    )

    return {
        "experiment": name,
        "seed": seed,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "best_map": best_map,
        "test_detected": n_test,
        "test_total": total_test,
        "background_detected": n_background,
        "background_total": total_background
    }

def parse_args() -> argparse.Namespace:
    """ Parses the command line arguments.

    Returns:
        argparse.Namespace
            The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--epochs", type=int, default=25,
        help="number of training epochs (default: %(default)s)"
    )
    parser.add_argument(
        "--batch-size", type=int, nargs="+", default=[16],
        help="batch sizes to try (default: %(default)s)"
    )
    parser.add_argument(
        "--lr", type=float, nargs="+", default=[1e-4],
        help="learning rates to try (default: %(default)s)"
    )
    parser.add_argument(
        "--weight-decay", type=float, nargs="+", default=[1e-4],
        help="weight decays to try (default: %(default)s)"
    )
    parser.add_argument(
        "--seed", type=int, nargs="+", default=[42],
        help="random seeds, every experiment is run once per seed (default: %(default)s)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="minimum score of a kept prediction on the test and background "
             "images (default: %(default)s)"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results"),
        help="directory in which a timestamped folder with the results is "
             "created (default: %(default)s)"
    )

    return parser.parse_args()


def main():
    """ Runs every combination of the settings from the command line with every seed.

    The Kaggle training images are used for training and its test images for
    validation. After each run, the results of all runs so far are saved to
    summary.csv in the timestamped results folder.
    """
    args = parse_args()

    results_dir = args.results_dir / datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    experiments = {
        experiment_name(batch_size, lr, weight_decay): {
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
        }
        for batch_size, lr, weight_decay in product(
            args.batch_size, args.lr, args.weight_decay
        )
    }

    train_dataset = SignatureDataset(
        "data/kaggle_dataset/images/TrainImages",
        "data/kaggle_dataset/images/TrainGroundTruth"
    )

    val_dataset = SignatureDataset(
        "data/kaggle_dataset/images/TestImages",
        "data/kaggle_dataset/images/TestGroundTruth"
    )

    summary = []

    for name, settings in experiments.items():
        for seed in args.seed:

            result = run_experiment(
                name=name,
                transforms=combo_aug_jpg,
                seed=seed,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                results_dir=results_dir,
                num_epochs=args.epochs,
                threshold=args.threshold,
                **settings
            )


            summary.append(result)

            pd.DataFrame(summary).to_csv(
                results_dir / "summary.csv",
                index=False
            )


if __name__ == "__main__":
    main()