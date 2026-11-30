"""
Degradations: ways to lower the quality of the input data.

Authors: Youmna Chalak, Miryam Harajly
Written with the help of a generative AI assistant (declared in the README).

All degradations are tensor operations, as asked by the instructor:
- noise with torch.randn_like
- blur with a convolution
- contrast with broadcasting
Levels are fixed BEFORE training (see the proposal, Section 8).

Images:      x has shape (N, C, H, W), values in [0, 1]
NIPT values: x has shape (N, F), already standardised (mean 0, std 1)
"""
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class Degradation(ABC):
    """Abstract base class: every degradation can be applied and described.
    The experiment code only uses apply() and describe(), so it never needs to
    know which degradation it holds."""

    @abstractmethod
    def apply(self, x):
        """Return a degraded COPY of x (x itself is never changed)."""

    @abstractmethod
    def describe(self):
        """Return a dict such as {"type": "noise", "level": 0.1} for the results table."""

    def __call__(self, x):
        # Lets us write degradation(x) instead of degradation.apply(x)
        return self.apply(x)


class NoDegradation(Degradation):
    """Clean data: returns the input unchanged. Useful as level 0 in the tables."""

    def apply(self, x):
        return x.clone()

    def describe(self):
        return {"type": "clean", "level": 0}


class GaussianNoise(Degradation):
    """Adds Gaussian noise: x + sigma * N(0, 1).
    For images, clamp=True keeps the values inside [0, 1].
    For standardised NIPT values, use clamp=False (sigma is then in std units)."""

    def __init__(self, sigma, clamp=True):
        if sigma < 0:
            raise ValueError("sigma must be >= 0")
        self.__sigma = sigma
        self.__clamp = clamp

    def apply(self, x):
        noisy = x + self.__sigma * torch.randn_like(x)        # same shape as x
        return noisy.clamp(0.0, 1.0) if self.__clamp else noisy

    def describe(self):
        return {"type": "noise", "level": self.__sigma}

    def get_sigma(self):
        return self.__sigma


class GaussianBlur(Degradation):
    """Blurs images with a Gaussian kernel of size k x k (k odd).
    The kernel is applied with conv2d, one channel at a time (groups=C)."""

    def __init__(self, kernel_size):
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and >= 3")
        self.__kernel_size = kernel_size
        self.__kernel = self.__make_kernel(kernel_size)       # (k, k), sums to 1

    @staticmethod
    def __make_kernel(k):
        # Usual rule linking kernel size and sigma (the same one OpenCV uses)
        sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
        coords = torch.arange(k, dtype=torch.float32) - (k - 1) / 2   # (k,)  e.g. [-1, 0, 1]
        g = torch.exp(-coords ** 2 / (2 * sigma ** 2))                # (k,)
        g = g / g.sum()
        return g[:, None] * g[None, :]                                # (k, k) outer product by broadcasting

    def apply(self, x):
        assert x.ndim == 4, f"expected (N, C, H, W), got {tuple(x.shape)}"
        n_channels = x.shape[1]
        pad = self.__kernel_size // 2
        weight = self.__kernel.to(x.dtype).to(x.device)
        weight = weight.expand(n_channels, 1, -1, -1)                  # (C, 1, k, k): one kernel per channel
        padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")        # (N, C, H+2p, W+2p)
        return F.conv2d(padded, weight, groups=n_channels)             # (N, C, H, W)

    def describe(self):
        return {"type": "blur", "level": self.__kernel_size}


class ContrastReduction(Degradation):
    """Lowers the contrast: mean + factor * (x - mean), one mean per image.
    factor = 1 changes nothing; factor = 0.5 halves the contrast."""

    def __init__(self, factor):
        if not 0 <= factor <= 1:
            raise ValueError("factor must be between 0 and 1")
        self.__factor = factor

    def apply(self, x):
        assert x.ndim == 4, f"expected (N, C, H, W), got {tuple(x.shape)}"
        mean = x.mean(dim=(1, 2, 3), keepdim=True)                    # (N, 1, 1, 1)
        return mean + self.__factor * (x - mean)                       # broadcasting -> (N, C, H, W)

    def describe(self):
        return {"type": "contrast", "level": self.__factor}


def build_degradation(config):
    """Builds a degradation from a JSON entry such as {"type": "blur", "level": 5}.
    This way a new experiment is a new JSON file, not a code change (rule C9)."""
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
