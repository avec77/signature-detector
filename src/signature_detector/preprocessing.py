import torch
from torchvision.transforms.functional import rgb_to_grayscale
from torchvision.transforms import functional as F
import cv2
import torch.nn.functional as Fn

def grayscale(image: torch.Tensor) -> torch.Tensor:
    return F.rgb_to_grayscale(image, num_output_channels=3)

def contrast_stretch(image: torch.Tensor) -> torch.Tensor:
    gray = grayscale(image)
    return F.autocontrast(gray)

def histogram_equalization(image: torch.Tensor) -> torch.Tensor:

    gray = F.rgb_to_grayscale(image, num_output_channels=1)

    gray = (gray * 255).round().to(torch.uint8)
    gray = F.equalize(gray)

    return gray.float().repeat(3, 1, 1) / 255

def clahe(
    image: torch.Tensor,
    clip_limit: float = 2.0,
    grid_size: int = 8
) -> torch.Tensor:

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
    return image[0:1].repeat(3, 1, 1)

def minimum_channel(image: torch.Tensor) -> torch.Tensor:
    return image.min(dim=0, keepdim=True).values.repeat(3, 1, 1)

def bilateral_filter(
    image: torch.Tensor,
    diameter: int = 9,
    sigma_color: float = 30,
    sigma_space: float = 10
) -> torch.Tensor:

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

    blurred = F.gaussian_blur(
        image, kernel_size=11, sigma=sigma
    )

    return (image + strength * (image - blurred)).clamp(0, 1)


def guided_filter(
    image: torch.Tensor,
    kernel_size: int = 5,
    eps: float = 0.02**2
) -> torch.Tensor:

    # Assumes the image is already grayscale
    gray = image[None, :1]

    def local_mean(x):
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

    ink = 1 - image

    ink = ((ink - threshold) / (1 - threshold)).clamp(0, 1)

    return 1 - ink
