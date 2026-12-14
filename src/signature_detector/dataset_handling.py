""" Datasets, the batch collate function and model input transforms for signature detection. """

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.models.detection.transform import GeneralizedRCNNTransform, resize_boxes
from torchvision.transforms.functional import to_tensor


class SignatureDataset(Dataset):
    """ Class for storing dataset for detection."""

    def __init__(self, images_dir: str | Path, labels_dir: str | Path) -> None:
        """ Initialization of the dataset.

        Parameters:
            images_dir: str | Path
                Path to the directory containing images (.tif, .tiff, .jpg, .jpeg, .png).
            labels_dir: str | Path
                Path to the directory containing label files.
        """

        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)

        self.image_paths = sorted([
            p for p in self.images_dir.iterdir()
            if p.suffix.lower() in [".tif", ".tiff", ".jpg", ".jpeg", ".png"]
        ])

        self._validate_files()

    def __len__(self) -> int:
        """ Returns the number of images in the dataset.

        Returns:
            int
                Number of images in the dataset.
        """
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """ Returns the image and its corresponding bounding boxes and labels.

        Parameters:
            idx: int
                Index of the image to retrieve.

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]
                Image tensor and target dictionary containing bounding boxes and labels.
        """

        image_path = self.image_paths[idx]

        # Load image and convert to tensor
        image = Image.open(image_path).convert("RGB")
        image = to_tensor(image)

        # Find corresponding annotation file
        label_path = self.labels_dir / (
            image_path.stem + ".txt"
        )

        # Load bounding boxes
        boxes = torch.tensor(
            np.loadtxt(label_path, delimiter=","),
            dtype=torch.float32
        ).reshape(-1, 4)

        # Assign class 1 (signature) to every box
        labels = torch.ones(
            len(boxes),
            dtype=torch.int64
        )

        target = {
            "boxes": boxes,
            "labels": labels
        }

        return image, target

    def _validate_files(self) -> None:
        """ Validates the existence and correctness of annotation files.

        Raises:
            FileNotFoundError: If an annotation file is missing.
            ValueError: If an annotation file is invalid or contains incorrect bounding boxes.
        """
        for image_path in self.image_paths:

            label_path = self.labels_dir / (image_path.stem + ".txt")

            if not label_path.is_file():
                raise FileNotFoundError(
                    f"Missing annotation: {label_path}"
                )

            try:
                boxes = np.loadtxt(
                    label_path, delimiter=",", ndmin=2
                )
            except ValueError as e:
                raise ValueError(
                    f"Invalid annotation file: {label_path}"
                ) from e

            if boxes.size == 0:
                continue

            if boxes.shape[1] != 4:
                raise ValueError(
                    f"Expected 4 coordinates per box in {label_path}"
                )

            if not (
                (boxes[:, 2] > boxes[:, 0]) &
                (boxes[:, 3] > boxes[:, 1])
            ).all():
                raise ValueError(
                    f"Invalid XYXY bounding box in {label_path}"
                )


class AugmentedDataset(Dataset):
    """ Class for augmentation of a dataset. """

    def __init__(self, dataset: Dataset, transforms: Callable) -> None:
        """ Initializes augmented dataset.

        Parameters:
            dataset: SignatureDataset
                The original dataset to augment.
            transforms: Callable
                A function that takes an image and target dictionary and returns
                the augmented image and adjusted target.
        """
        self.dataset = dataset
        self.transforms = transforms

    def __len__(self) -> int:
        """ Returns the number of images in the augmented dataset.

        Returns:
            int
                Number of images in the augmented dataset.
        """
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """ Returns the augmented image and its corresponding bounding boxes and labels.

        Parameters:
            idx: int
                Index of the image to retrieve.

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]
                Image tensor and target dictionary containing bounding boxes and labels.
        """

        image, target = self.dataset[idx]

        image = tv_tensors.Image(image)

        target = {
            "boxes": tv_tensors.BoundingBoxes(
                target["boxes"],
                format="XYXY",
                canvas_size=image.shape[-2:]
            ),
            "labels": target["labels"]
        }

        image, target = self.transforms(image, target)

        return image, target


def collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[tuple[torch.Tensor, ...], tuple[dict[str, torch.Tensor], ...]]:
    """ Collate function for DataLoader to handle batches of images and targets.

    Parameters:
        batch: list
            A list of tuples where each tuple contains an image tensor and a target dictionary.

    Returns:
        tuple
            A tuple containing a list of image tensors and a list of target dictionaries.
    """
    return tuple(zip(*batch))


class AntialiasedTransform(GeneralizedRCNNTransform):
    """ Resizes image using antialiasing.
        To be used instead of default transform of the network.
    """

    def resize(
        self,
        image: torch.Tensor,
        target: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Resize an image and its bounding boxes using antialiasing.

        Parameters:
            image: torch.Tensor
                Image that should be resized
            target: dict[str, torch.Tensor] | None
                Ground-truth bounding box if available

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor] | None]
                Resized image and possibly bounding box.
        """

        h, w = image.shape[-2:]

        if self.training:
            size = self.torch_choice(self.min_size)
        else:
            size = self.min_size[-1]

        scale = min(
            size / min(h, w),
            self.max_size / max(h, w)
        )

        image = F.interpolate(
            image[None],
            scale_factor=scale,
            mode="bilinear",
            recompute_scale_factor=True,
            align_corners=False,
            antialias=True
        )[0]

        if target is not None:
            target["boxes"] = resize_boxes(
                target["boxes"],
                (h, w),
                image.shape[-2:]
            )

        return image, target

class PreprocessedTransform(AntialiasedTransform):
    """ Antialiased model transform that preprocesses images before normalization.

    To be used instead of the default transform of the network, so the same
    preprocessing runs during both training and inference. Preprocessing is
    applied at the original image resolution, before resizing.
    """

    def __init__(
        self,
        *args,
        preprocessing: Callable[[torch.Tensor], torch.Tensor] | None = None,
        **kwargs
    ) -> None:
        """ Initializes the transform.

        Parameters:
            *args
                Positional arguments passed to GeneralizedRCNNTransform
                (min_size, max_size, image_mean, image_std).
            preprocessing: Callable[[torch.Tensor], torch.Tensor] | None
                Function applied to each image before normalization.
                If None, images are only normalized.
            **kwargs
                Keyword arguments passed to GeneralizedRCNNTransform.
        """

        super().__init__(*args, **kwargs)
        self.preprocessing = preprocessing

    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        """ Applies the preprocessing function, then normalizes the image.

        Parameters:
            image: torch.Tensor
                RGB image with shape (3,H,W) and values in [0,1]

        Returns:
            torch.Tensor
                Preprocessed image normalized with the transform's mean and std.
        """

        if self.preprocessing is not None:
            image = self.preprocessing(image)

        return super().normalize(image)


class PreprocessedDataset(Dataset):
    """ Dataset wrapper that applies a preprocessing function to every image.

    Targets are returned unchanged, so the preprocessing must keep the image size.
    """

    def __init__(
        self,
        dataset: Dataset,
        preprocessing: Callable[[torch.Tensor], torch.Tensor]
    ) -> None:
        """ Initializes the preprocessed dataset.

        Parameters:
            dataset: Dataset
                The dataset to wrap. Its items must be (image, target) pairs.
            preprocessing: Callable[[torch.Tensor], torch.Tensor]
                Function applied to each image.
        """

        self.dataset = dataset
        self.preprocessing = preprocessing

    def __len__(self) -> int:
        """ Returns the number of images in the dataset.

        Returns:
            int
                Number of images in the wrapped dataset.
        """
        return len(self.dataset)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """ Returns the preprocessed image and its target.

        Parameters:
            idx: int
                Index of the image to retrieve.

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]
                Preprocessed image tensor and the unchanged target dictionary.
        """

        image, target = self.dataset[idx]

        image = self.preprocessing(image)

        return image, target
