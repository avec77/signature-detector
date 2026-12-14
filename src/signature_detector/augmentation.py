""" Data augmentations that make training images look like real scanned documents.

Includes random ink colors, patterned backgrounds and crops that keep
bounding boxes consistent with the image.
"""

import torch
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F


def random_colorization(image: torch.Tensor, blue_probability: float = 0.5) -> torch.Tensor:
    """ Randomly colorizes gray-scale image

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
        blue_probability: float
            probability of ink blue color

    Returns:
        torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
    """
    # Convert RGB image to grayscale
    gray = image.mean(dim=0, keepdim=True)
    # Random light background
    bg = torch.empty(3).uniform_(0.65, 1.0)

    if torch.rand(1).item() < blue_probability:

        # Blue ballpoint ink
        fg = torch.tensor([
            torch.empty(1).uniform_(0.0, 0.15).item(),
            torch.empty(1).uniform_(0.0, 0.25).item(),
            torch.empty(1).uniform_(0.4, 0.85).item()
        ])

    else:
        # General dark ink
        fg = torch.empty(3).uniform_(0.0, 0.3)

    bg = bg.reshape(3, 1, 1)
    fg = fg.reshape(3, 1, 1)

    return gray * bg + (1 - gray) * fg


def make_background_pattern(height: int, width: int, grays: bool = False) -> torch.Tensor:
    """ Creates patterned background for given width and height.

    Parameters:
        height: int
            Height of the background
        width: int
            Width of the background
        grays: bool
            If true, the pattern is created in shades of gray.

    Returns:
        torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
    """

    yy, xx = torch.meshgrid(
        torch.arange(height), torch.arange(width), indexing="ij"
    )
    xx = xx.float()
    yy = yy.float()

    pattern_type = torch.randint(0, 3, (1,)).item()

    if pattern_type == 0:
        # vertical stripes
        freq = torch.empty(1).uniform_(0.03, 0.08).item()
        phase = torch.empty(1).uniform_(0, 6.28).item()
        p = 0.5 + 0.5 * torch.sin(freq * xx + phase)

    elif pattern_type == 1:
        # checkerboard-like pattern
        block = torch.randint(20, 60, (1,)).item()
        p = ((xx // block + yy // block) % 2).float()

    else:
        # smooth diagonal waves
        freq = torch.empty(1).uniform_(0.02, 0.06).item()
        phase = torch.empty(1).uniform_(0, 6.28).item()
        p = 0.5 + 0.5 * torch.sin(freq * (xx + yy) + phase)

    # choose two light RGB colors for the background
    if grays:
        # Choose two light shades of gray
        c1 = torch.empty(1).uniform_(0.7, 1.0).expand(3).view(3, 1, 1)
        c2 = torch.empty(1).uniform_(0.7, 1.0).expand(3).view(3, 1, 1)
    else:
        c1 = torch.empty(3).uniform_(0.7, 1.0).view(3, 1, 1)
        c2 = torch.empty(3).uniform_(0.7, 1.0).view(3, 1, 1)

    p = p.unsqueeze(0)  # (1,H,W)

    bg = p * c1 + (1 - p) * c2
    return bg


def add_background_pattern(image: torch.Tensor, grays: bool = False) -> torch.Tensor:
    """ Adds a patterned background to the image.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
        grays: bool
            If true, the pattern is created in shades of gray.

    Returns:
        torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
    """
    # image: (3,H,W), values in [0,1]
    gray = image.mean(dim=0, keepdim=True)   # (1,H,W)

    height, width = gray.shape[-2:]
    bg = make_background_pattern(height, width, grays = grays)

    # soft ink mask
    mask = 1 - gray   # 1 = ink, 0 = background

    # dark foreground color
    if grays:
        # Dark grayscale foreground
        fg = torch.empty(1).uniform_(0.0, 0.2).expand(3).view(3, 1, 1)
    else:
        fg = torch.empty(3).uniform_(0.0, 0.2).view(3, 1, 1)

    out = (1 - mask) * bg + mask * fg

    return tv_tensors.Image(out)


def random_document_crop(
    image: torch.Tensor,
    target: dict[str, torch.Tensor],
    min_scale: float = 0.3,
    max_scale: float = 0.8,
    max_attempts: int = 50,
    positive_only: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """ Randomly crops the image and adjusts bounding box accordingly.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
        target: dict[str, torch.Tensor]
            Dictionary containing bounding boxes and labels.
        min_scale: float
            Minimum scale for the crop relative to the original image size.
        max_scale: float
            Maximum scale for the crop relative to the original image size.
        max_attempts: int
            Maximum number of attempts to find a valid crop.
        positive_only: bool
            If True, only return crops that contain at least one bounding box.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]
            Cropped image and adjusted target dictionary.
    """
    height, width = image.shape[-2:]
    boxes = target["boxes"]

    for _ in range(max_attempts):

        # Random crop dimensions
        h = max(1, int(height * torch.empty(1).uniform_(
            min_scale, max_scale).item()))
        w = max(1, int(width * torch.empty(1).uniform_(
            min_scale, max_scale).item()))

        # Random crop position
        top = torch.randint(0, height - h + 1, (1,)).item()
        left = torch.randint(0, width - w + 1, (1,)).item()

        bottom = top + h
        right = left + w

        # Boxes completely inside the crop
        inside = (
            (boxes[:, 0] >= left) &
            (boxes[:, 1] >= top) &
            (boxes[:, 2] <= right) &
            (boxes[:, 3] <= bottom)
        )

        # Boxes completely outside the crop
        outside = (
            (boxes[:, 2] <= left) |
            (boxes[:, 3] <= top) |
            (boxes[:, 0] >= right) |
            (boxes[:, 1] >= bottom)
        )

        # Reject partially intersected boxes
        if not (inside | outside).all():
            continue

        if positive_only and not inside.any():
            continue

        # Crop image
        image_new = F.crop(image, top, left, h, w)

        # Keep and shift bounding boxes
        boxes_new = boxes[inside].clone()
        boxes_new[:, [0, 2]] -= left
        boxes_new[:, [1, 3]] -= top

        target_new = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes_new,
                format="XYXY",
                canvas_size=(h, w)
            ),
            "labels": target["labels"][inside]
        }

        return image_new, target_new

    # If no valid crop was found, return original
    return image, target


def colorize_signatures_blue(
    image: torch.Tensor,
    target: dict[str, torch.Tensor],
    grays: bool = False
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Colorize the whole document with dark ink on a light background,
    then recolor the contents inside signature bounding boxes to blue ink.

    Parameters:
        image: torch.Tensor
            Input image which should be colorized.
        target: dict[str, torch.Tensor]
            Dictionary of ground-truth bounding boxes for given image.
        grays: bool
            If true, the resulting image is transformed into shades of gray.

    Returns:
        out: torch.Tensor
            Image with colored signatures.
        target: dict[str, torch.Tensor]
            Dictionary of bounding boxes.
    """

    # grayscale mixing map: 0 = black, 1 = white
    gray = image.mean(dim=0, keepdim=True)

    # light document background
    bg = torch.empty(3).uniform_(0.65, 1.0).view(3, 1, 1)

    # dark black-ish ink for the general document
    fg_black = torch.empty(3).uniform_(0.0, 0.2).view(3, 1, 1)

    # blue ink for signatures
    fg_blue = torch.tensor([
        torch.empty(1).uniform_(0.0, 0.15).item(),  # R
        torch.empty(1).uniform_(0.0, 0.25).item(),  # G
        torch.empty(1).uniform_(0.4, 0.85).item()   # B
    ]).view(3, 1, 1)

    # whole image: black ink on light background
    out = gray * bg + (1 - gray) * fg_black

    # recolor pixels inside signature boxes to blue ink
    for box in target["boxes"]:
        x1, y1, x2, y2 = box.round().int().tolist()

        # clip to image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(out.shape[-1], x2)
        y2 = min(out.shape[-2], y2)

        if x2 <= x1 or y2 <= y1:
            continue

        patch = gray[:, y1:y2, x1:x2]
        out[:, y1:y2, x1:x2] = patch * bg + (1 - patch) * fg_blue

    if grays:
        out = out.mean(dim=0, keepdim=True).repeat(3, 1, 1)

    return out, target
