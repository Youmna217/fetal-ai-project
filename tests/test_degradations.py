"""
Authors: Youmna Chalak, Miryam Harajly

Unit tests for our image degradation methods.

Following the testing practices introduced in our course,
we first verify our implementations using randomly generated
tensors before applying them to our real ultrasound images.

We check that our degradation methods preserve the expected
tensor dimensions, data types and mathematical properties.
"""

import pytest
import torch

from prenatal_ai.degradations import (ContrastReduction, GaussianBlur, GaussianNoise,
                                      NoDegradation, build_degradation)


# We generate reproducible random images for our unit tests.

@pytest.fixture
def images():
    torch.manual_seed(0)
    return torch.rand(4, 3, 32, 32)          # (N, C, H, W) with pixel values in [0, 1]


# We verify that all our degradation methods preserve the original
# tensor shape and data type without modifying the input tensor.

@pytest.mark.parametrize("deg", [NoDegradation(), GaussianNoise(0.1), GaussianBlur(5),
                                 ContrastReduction(0.5)])
def test_shape_kept_and_input_not_changed(deg, images):
    before = images.clone()
    out = deg(images)
    assert out.shape == images.shape and out.dtype == images.dtype
    assert torch.equal(images, before)       # We ensure that our original tensor remains unchanged


# We verify that adding Gaussian noise does not produce
# pixel values outside the expected interval [0, 1].

def test_noise_stays_in_range(images):
    out = GaussianNoise(0.2)(images)
    assert out.min() >= 0 and out.max() <= 1


# We verify that applying Gaussian blur to an image with
# constant pixel values preserves the original image.

def test_blur_keeps_a_constant_image():
    flat = torch.full((2, 1, 16, 16), 0.3)
    assert torch.allclose(GaussianBlur(7)(flat), flat, atol=1e-6)


# We verify that our contrast reduction method preserves
# the mean intensity of each image while reducing its
# standard deviation by the specified factor of 0.5.

def test_contrast_keeps_mean_and_halves_spread(images):
    out = ContrastReduction(0.5)(images)
    assert torch.allclose(out.mean(dim=(1, 2, 3)), images.mean(dim=(1, 2, 3)), atol=1e-6)
    assert torch.allclose(out.std(dim=(1, 2, 3)), 0.5 * images.std(dim=(1, 2, 3)), atol=1e-5)


# We verify that our degradation builder correctly interprets
# the configuration parameters and raises a ValueError
# when an unsupported degradation type is provided.

def test_build_from_config():
    assert build_degradation({"type": "blur", "level": 3}).describe() == {"type": "blur", "level": 3}
    with pytest.raises(ValueError):
        build_degradation({"type": "rain"})
        
def test_noise_zero_changes_nothing(images):
    #with sigma equal  0  the noise adds nothing so the image must stay the same       
        
    out=GaussianNoise(0.0)(images)
    assert torch.equal(out,images)