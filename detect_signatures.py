"""Detects signatures in images and outputs their bounding boxes and scores as JSON.

Every input can be an image file or a directory. For a directory, all .jpg, .jpeg,
.png, .tif and .tiff images in it are used. Before detection, images are
preprocessed with signature_detector.prediction.preprocess.

The output maps every image path to its detected boxes, given as [x1, y1, x2, y2]
in pixels of the original image, and to their scores:

    {"scan.jpg": {"boxes": [[120.5, 830.25, 410.0, 905.75]], "scores": [0.9731]}}

Example:
    python detect_signatures.py data/dataset/signatures photo.jpg --output predictions.json
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import UnidentifiedImageError

from signature_detector.model import initialize_model
from signature_detector.prediction import predict, predict_on_directory, preprocess

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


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
        "images", type=Path, nargs="+",
        help="image files or directories with images"
    )
    parser.add_argument(
        "--model", type=Path, default=Path(__file__).parent / "final_model.pt",
        help="file with the trained model weights (default: final_model.pt next to this script)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="minimum score of a returned box (default: %(default)s)"
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        help="JSON file to write the results to (default: print them)"
    )

    args = parser.parse_args()

    for path in [args.model, *args.images]:
        if not path.exists():
            parser.error(f"no such file or directory: {path}")

    return args


def load_model(weights_path: Path) -> torch.nn.Module:
    """ Creates the signature detector and loads the trained weights into it.

    The model is created without pretrained weights, since all of them are
    replaced by the trained ones, so nothing is downloaded.

    Parameters:
        weights_path: Path
            File with the model state dict, as saved during training.

    Returns:
        torch.nn.Module
            The model on DEVICE, in evaluation mode.
    """
    model = initialize_model(DEVICE, pretrained=False)

    model.load_state_dict(
        torch.load(weights_path, map_location=DEVICE, weights_only=True)
    )

    return model.eval()


def detect(
    model: torch.nn.Module,
    paths: list[Path],
    threshold: float = 0.5,
) -> dict[str, dict[str, list]]:
    """ Detects signatures in image files and in all images in directories.

    Parameters:
        model: torch.nn.Module
            The trained model.
        paths: list[Path]
            Image files and directories with images.
        threshold: float
            Minimum score for keeping a predicted box.

    Returns:
        dict[str, dict[str, list]]
            For every image path, its boxes as [x1, y1, x2, y2] in pixels
            and their scores.
    """
    results = {}

    for path in paths:

        if path.is_dir():
            predictions = predict_on_directory(
                model, path, DEVICE, threshold=threshold, preprocess_f=preprocess
            )
            predictions = {
                path / name: prediction
                for name, prediction in sorted(predictions.items())
            }
        else:
            _, boxes, scores = predict(
                model, path, DEVICE, threshold=threshold, preprocess_f=preprocess
            )
            predictions = {path: {"boxes": boxes, "scores": scores}}

        for image_path, prediction in predictions.items():
            results[image_path.as_posix()] = {
                "boxes": [
                    [round(coordinate, 2) for coordinate in box]
                    for box in prediction["boxes"].tolist()
                ],
                "scores": [
                    round(score, 4) for score in prediction["scores"].tolist()
                ],
            }

    return results


def main():
    """ Detects signatures in the given images and writes or prints the results as JSON. """
    args = parse_args()

    model = load_model(args.model)

    try:
        results = detect(model, args.images, threshold=args.threshold)
    except UnidentifiedImageError as error:
        raise SystemExit(f"error: {error}")

    text = json.dumps(results, indent=2)

    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
