"""
Degradations: methods we use to reduce the quality of our input data.

Authors: Youmna Chalak, Miryam Harajly

Following the requirements, we implement all degradations
using tensor operations:
- Gaussian noise using torch.randn_like.
- Gaussian blur using convolution.
- Contrast reduction using broadcasting.

We define all degradation levels before training, as mentioned in
Section 8 of our project proposal.

For ultrasound images, x has shape (N, C, H, W), with values in [0, 1].
For NIPT data, x has shape (N, F), with standardised values
(mean 0 and standard deviation 1).
"""
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class Degradation(ABC):
    """
    We define an abstract base class that provides a common interface
    for all our degradation methods.

    This allows us to use apply() and describe() in our experiments
    without having to specify which degradation method is being used.
    """

    @abstractmethod
    def apply(self, x):
        """We return a degraded copy of x without modifying the original input."""

    @abstractmethod
    def describe(self):
        """
        We return a dictionary describing the degradation and its level,
        such as {"type": "noise", "level": 0.1}, for our results table.
        """

    def __call__(self, x):
        # This allows us to write degradation(x) instead of degradation.apply(x).
        return self.apply(x)


class NoDegradation(Degradation):
    """
    We use this class to keep the original data unchanged.
    It serves as our reference when comparing clean and degraded data.
    """

    def apply(self, x):
        return x.clone()

    def describe(self):
        return {"type": "clean", "level": 0}


class GaussianNoise(Degradation):
    """
    We introduce Gaussian noise using the formula x + sigma * N(0, 1).

    For ultrasound images, we use clamp=True to keep pixel values in [0, 1].
    For standardised NIPT data, we use clamp=False, since sigma is expressed
    in standard deviation units.
    """

    def __init__(self, sigma, clamp=True):
        if sigma < 0:
            raise ValueError("sigma must be >= 0")
        self.__sigma = sigma
        self.__clamp = clamp

    def apply(self, x):
        # We generate random noise with the same shape as our input.
        noisy = x + self.__sigma * torch.randn_like(x)        # same shape as x
        return noisy.clamp(0.0, 1.0) if self.__clamp else noisy

    def describe(self):
        return {"type": "noise", "level": self.__sigma}

    def get_sigma(self):
        return self.__sigma


class GaussianBlur(Degradation):
    """
    We apply Gaussian blur to our ultrasound images using a Gaussian
    kernel of size k x k, where k is an odd integer.

    We use conv2d with grouped convolution to apply the kernel
    independently to each image channel.
    """

    def __init__(self, kernel_size):
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and >= 3")
        self.__kernel_size = kernel_size
        self.__kernel = self.__make_kernel(kernel_size)       # (k, k), sums to 1

    @staticmethod
    def __make_kernel(k):
        # We use the same rule as OpenCV to relate the kernel size to sigma.
        sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8

        # We generate coordinates centred around zero.
        coords = torch.arange(k, dtype=torch.float32) - (k - 1) / 2   # (k,)  e.g. [-1, 0, 1]

        # We compute and normalise the one-dimensional Gaussian kernel.
        g = torch.exp(-coords ** 2 / (2 * sigma ** 2))                # (k,)
        g = g / g.sum()

        # We obtain the two-dimensional kernel through broadcasting.
        return g[:, None] * g[None, :]                                # (k, k) outer product by broadcasting

    def apply(self, x):
        assert x.ndim == 4, f"expected (N, C, H, W), got {tuple(x.shape)}"
        n_channels = x.shape[1]
        pad = self.__kernel_size // 2

        # We make sure that the kernel has the same data type and device as x.
        weight = self.__kernel.to(x.dtype).to(x.device)

        # We prepare one Gaussian kernel for each channel.
        weight = weight.expand(n_channels, 1, -1, -1)                  # (C, 1, k, k): one kernel per channel

        # We use reflection padding to preserve the original image dimensions.
        padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")        # (N, C, H+2p, W+2p)

        # Finally, we apply the convolution independently to each channel.
        return F.conv2d(padded, weight, groups=n_channels)             # (N, C, H, W)

    def describe(self):
        return {"type": "blur", "level": self.__kernel_size}


class ContrastReduction(Degradation):
    """
    We reduce image contrast by bringing pixel values closer to
    their corresponding image mean.

    We use the formula: mean + factor * (x - mean).

    A factor of 1 keeps the original contrast, while a factor
    of 0.5 reduces the contrast by half.
    """

    def __init__(self, factor):
        if not 0 <= factor <= 1:
            raise ValueError("factor must be between 0 and 1")
        self.__factor = factor

    def apply(self, x):
        assert x.ndim == 4, f"expected (N, C, H, W), got {tuple(x.shape)}"

        # First, we calculate the mean pixel value of each image.
        mean = x.mean(dim=(1, 2, 3), keepdim=True)                    # (N, 1, 1, 1)

        # We then reduce the contrast using broadcasting.
        return mean + self.__factor * (x - mean)                       # broadcasting -> (N, C, H, W)

    def describe(self):
        return {"type": "contrast", "level": self.__factor}


def build_degradation(config):
    """
    We use this function to create the appropriate degradation object
    based on the parameters provided in our JSON configuration file.

    For example, {"type": "blur", "level": 5} creates a Gaussian blur
    with a kernel size of 5.

    This allows us to configure new experiments without modifying
    our implementation, as required by rule C9.
    """
    kind = config["type"]
    level = config.get("level", 0)
    if kind == "clean":
        return NoDegradation()
    if kind == "noise":
        return GaussianNoise(level, clamp=config.get("clamp", True))
    if kind == "blur":
        return GaussianBlur(int(level))
    if kind == "contrast":
        return ContrastReduction(level)
    raise ValueError(f"Unknown degradation type: {kind}")