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

NUM_EPOCHS = 25
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
SEEDS = [42]
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

RESULTS_DIR = Path("results") / datetime.now().strftime(
    "%Y-%m-%d_%H-%M-%S"
)

def augmentation(*transforms, p: float = 0.75):
    return v2.Compose([
        v2.RandomApply(list(transforms), p=p),
        v2.ClampBoundingBoxes(),
        v2.SanitizeBoundingBoxes(),
        v2.ToPureTensor()
    ])


combo_aug_jpg = augmentation(v2.RandomApply([v2.RandomChoice([v2.RandomRotation((90, 90), expand=True),
        v2.RandomRotation((180, 180), expand=True), v2.RandomRotation((270, 270), expand=True)])], p=0.3),
        v2.RandomZoomOut(fill=1.0, side_range=(1.5, 3.0), p=1.0),
        v2.RandomApply([v2.GaussianBlur(kernel_size=15, sigma=(0.1, 4))], p=0.3),
        v2.RandomApply([v2.Lambda(partial(add_background_pattern, grays = True), tv_tensors.Image)], p=0.3),
        v2.RandomApply([partial(colorize_signatures_blue, grays = True)], p =0.3),
        v2.RandomApply([v2.ToDtype(torch.uint8, scale=True), v2.JPEG(quality=(40, 100)), v2.ToDtype(torch.float32, scale=True)], p=0.3), 
        p=0.75)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def initialize_model():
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

def save_predictions(model, images_dir, output_path):

    predictions = predict_on_directory(
        model, images_dir, DEVICE, threshold=THRESHOLD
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

def run_experiment(name, transforms, seed, train_dataset, val_dataset,
    lr=1e-4, weight_decay=1e-4):

    set_seed(seed)

    output_dir = RESULTS_DIR / name / f"seed_{seed}"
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
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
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

    for epoch in range(NUM_EPOCHS):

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
            f"Epoch {epoch + 1}/{NUM_EPOCHS}: "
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
        output_dir / "test_predictions.json"
    )

    n_background, total_background = save_predictions(
        model,
        "data/dataset/background",
        output_dir / "background_predictions.json"
    )

    return {
        "experiment": name,
        "seed": seed,
        "lr": lr,
        "weight_decay": weight_decay,
        "best_map": best_map,
        "test_detected": n_test,
        "test_total": total_test,
        "background_detected": n_background,
        "background_total": total_background
    }

def main():

    train_dataset = SignatureDataset(
        "data/kaggle_dataset/images/TrainImages",
        "data/kaggle_dataset/images/TrainGroundTruth"
    )

    val_dataset = SignatureDataset(
        "data/kaggle_dataset/images/TestImages",
        "data/kaggle_dataset/images/TestGroundTruth"
    )

    summary = []

    for name, settings in EXPERIMENTS.items():
        for seed in SEEDS:

            result = run_experiment(
                name=name,
                seed=seed,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                **settings
            )


            summary.append(result)

            pd.DataFrame(summary).to_csv(
                RESULTS_DIR / "summary.csv",
                index=False
            )


if __name__ == "__main__":
    main()