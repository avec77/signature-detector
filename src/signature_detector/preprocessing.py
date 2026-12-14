""" Image preprocessing filters for document images.

The filters take an RGB image tensor with shape (3,H,W) and values in [0,1].
Most of them return a grayscale image repeated across 3 channels, so the result
can still be passed to a model that expects RGB input.
"""

import torch
from torchvision.transforms.functional import rgb_to_grayscale
from torchvision.transforms import functional as F
import cv2
import torch.nn.functional as Fn

def grayscale(image: torch.Tensor) -> torch.Tensor:
    """ Converts an RGB image to grayscale.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]

    Returns:
        torch.Tensor
            Grayscale image repeated across 3 channels, shape (3,H,W).
    """
    return F.rgb_to_grayscale(image, num_output_channels=3)

def contrast_stretch(image: torch.Tensor) -> torch.Tensor:
    """ Converts the image to grayscale and stretches its contrast.

    The darkest pixel is mapped to 0 and the lightest pixel to 1.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]

    Returns:
        torch.Tensor
            Grayscale image repeated across 3 channels, shape (3,H,W).
    """
    gray = grayscale(image)
    return F.autocontrast(gray)

def histogram_equalization(image: torch.Tensor) -> torch.Tensor:
    """ Converts the image to grayscale and equalizes its histogram.

    The image is quantized to 256 intensity levels before equalization.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]

    Returns:
        torch.Tensor
            Grayscale image repeated across 3 channels, shape (3,H,W),
            values in [0,1].
    """

    gray = F.rgb_to_grayscale(image, num_output_channels=1)

    gray = (gray * 255).round().to(torch.uint8)
    gray = F.equalize(gray)

    return gray.float().repeat(3, 1, 1) / 255

def clahe(
    image: torch.Tensor,
    clip_limit: float = 2.0,
    grid_size: int = 8
) -> torch.Tensor:
    """ Converts the image to grayscale and applies CLAHE using OpenCV.

    CLAHE (Contrast Limited Adaptive Histogram Equalization) equalizes the
    histogram of each tile separately, which evens out uneven lighting.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
        clip_limit: float
            Contrast limit for each tile. Higher values give stronger contrast.
        grid_size: int
            Number of tiles along each side of the image.

    Returns:
        torch.Tensor
            Grayscale image repeated across 3 channels, shape (3,H,W),
            values in [0,1]. The result is on the CPU.
    """

    gray = F.rgb_to_grayscale(image, num_output_channels=1)
    gray = (gray * 255).round().to(torch.uint8)
    gray = gray.squeeze(0).cpu().numpy()

    transform = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(grid_size, grid_size)
    )

    result = transform.apply(gray)

    return torch.from_numpy(result).float().repeat(3, 1, 1) / 255

def red_channel(image: torch.Tensor) -> torch.Tensor:
    """ Keeps only the red channel of the image.

    Blue ink has a low red component, so blue signatures appear dark
    in this channel.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]

    Returns:
        torch.Tensor
            Red channel repeated across 3 channels, shape (3,H,W).
    """
    return image[0:1].repeat(3, 1, 1)

def minimum_channel(image: torch.Tensor) -> torch.Tensor:
    """ Takes the per-pixel minimum over the RGB channels.

    Ink of any color appears dark, because at least one of its
    channels is low.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]

    Returns:
        torch.Tensor
            Minimum channel repeated across 3 channels, shape (3,H,W).
    """
    return image.min(dim=0, keepdim=True).values.repeat(3, 1, 1)

def bilateral_filter(
    image: torch.Tensor,
    diameter: int = 9,
    sigma_color: float = 30,
    sigma_space: float = 10
) -> torch.Tensor:
    """ Smooths the image while keeping edges, using OpenCV's bilateral filter.

    The image is quantized to 256 intensity levels before filtering.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
        diameter: int
            Diameter of the pixel neighborhood used for filtering.
        sigma_color: float
            Filter sigma in color space, in units of the 0-255 intensity scale.
            Larger values mix more different colors together.
        sigma_space: float
            Filter sigma in coordinate space, in pixels.

    Returns:
        torch.Tensor
            Filtered RGB image with shape (3,H,W) and values in [0,1].
            The result is on the CPU.
    """

    img = (image * 255).round().to(torch.uint8)
    img = img.permute(1, 2, 0).cpu().numpy()

    result = cv2.bilateralFilter(
        img, diameter, sigma_color, sigma_space
    )

    return torch.from_numpy(result).permute(2, 0, 1).float() / 255

def sharpen(
    image: torch.Tensor,
    sigma: float = 1.5,
    strength: float = 1.0
) -> torch.Tensor:
    """ Sharpens the image with unsharp masking.

    The difference between the image and its Gaussian-blurred copy
    (kernel size 11) is scaled by strength and added back to the image.

    Parameters:
        image: torch.Tensor
            Image with shape (C,H,W) and values in [0,1]
        sigma: float
            Std of the Gaussian blur.
        strength: float
            How much of the detail is added back. 0 leaves the image unchanged.

    Returns:
        torch.Tensor
            Sharpened image with the same shape, clipped to [0,1].
    """

    blurred = F.gaussian_blur(
        image, kernel_size=11, sigma=sigma
    )

    return (image + strength * (image - blurred)).clamp(0, 1)


def guided_filter(
    image: torch.Tensor,
    kernel_size: int = 5,
    eps: float = 0.02**2
) -> torch.Tensor:
    """ Denoises a grayscale image with a self-guided filter.

    The filter smooths flat regions and keeps strong edges, such as pen strokes.
    Only the first channel is used, so the image should already be grayscale.

    Parameters:
        image: torch.Tensor
            Grayscale image with shape (C,H,W) and values in [0,1]
        kernel_size: int
            Size of the square window for local statistics. Must be odd.
        eps: float
            Regularization. Regions whose local variance is well below eps
            are smoothed, so larger values smooth more.

    Returns:
        torch.Tensor
            Filtered grayscale image repeated across 3 channels, shape (3,H,W),
            values in [0,1].
    """

    # Assumes the image is already grayscale
    gray = image[None, :1]

    def local_mean(x):
        """ Mean over a kernel_size x kernel_size window around each pixel. """
        return Fn.avg_pool2d(
            x,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            count_include_pad=False
        )

    mean = local_mean(gray)
    variance = (local_mean(gray**2) - mean**2).clamp_min(0)

    a = variance / (variance + eps)
    b = (1 - a) * mean

    result = local_mean(a) * gray + local_mean(b)

    return result[0].clamp(0, 1).repeat(3, 1, 1)

def extract_intense_colors(
    image: torch.Tensor,
    color_weight: float = 1.5,
    darkness_weight: float = 1.35
) -> torch.Tensor:
    """ Highlights pixels that are strongly colored or dark.

    The intensity of each pixel is color_weight * chroma + darkness_weight * darkness,
    clipped to [0,1]. Chroma is the difference between the largest and smallest
    RGB channel, and darkness is 1 minus the largest channel. The result is
    inverted, so intense pixels become dark on a white background.

    Parameters:
        image: torch.Tensor
            RGB image with shape (3,H,W) and values in [0,1]
        color_weight: float
            Weight of chroma in the intensity.
        darkness_weight: float
            Weight of darkness in the intensity.

    Returns:
        torch.Tensor
            Grayscale image repeated across 3 channels, shape (3,H,W),
            values in [0,1].
    """

    maximum = image.amax(dim=0, keepdim=True)
    minimum = image.amin(dim=0, keepdim=True)

    chroma = maximum - minimum
    darkness = 1 - maximum

    intensity = (
        color_weight * chroma +
        darkness_weight * darkness
    ).clamp(0, 1)

    return (1 - intensity).repeat(3, 1, 1)

def suppress_background(
    image: torch.Tensor,
    threshold: float = 0.3
) -> torch.Tensor:
    """ Turns faint pixels white to remove a light background.

    The image is read as an amount of ink (1 - image). Ink below threshold
    is set to 0, and the remaining range is stretched back to [0,1].

    Parameters:
        image: torch.Tensor
            Image with shape (C,H,W) and values in [0,1], dark ink on a light
            background.
        threshold: float
            Ink level below which pixels become white. Must be below 1.

    Returns:
        torch.Tensor
            Image with the same shape and values in [0,1].
    """

    ink = 1 - image

    ink = ((ink - threshold) / (1 - threshold)).clamp(0, 1)

    return 1 - ink
