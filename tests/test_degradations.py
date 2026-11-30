"""Tests for the degradations, on random tensors (course habit: test before the real data).
Authors: Youmna Chalak, Miryam Harajly"""
import pytest
import torch

from prenatal_ai.degradations import (ContrastReduction, GaussianBlur, GaussianNoise,
                                      NoDegradation, build_degradation)


@pytest.fixture
def images():
    torch.manual_seed(0)
    return torch.rand(4, 3, 32, 32)          # (N, C, H, W) in [0, 1]


@pytest.mark.parametrize("deg", [NoDegradation(), GaussianNoise(0.1), GaussianBlur(5),
                                 ContrastReduction(0.5)])
def test_shape_kept_and_input_not_changed(deg, images):
    before = images.clone()
    out = deg(images)
    assert out.shape == images.shape and out.dtype == images.dtype
    assert torch.equal(images, before)       # the original tensor is untouched


def test_noise_stays_in_range(images):
    out = GaussianNoise(0.2)(images)
    assert out.min() >= 0 and out.max() <= 1


def test_blur_keeps_a_constant_image():
    flat = torch.full((2, 1, 16, 16), 0.3)
    assert torch.allclose(GaussianBlur(7)(flat), flat, atol=1e-6)


def test_contrast_keeps_mean_and_halves_spread(images):
    out = ContrastReduction(0.5)(images)
    assert torch.allclose(out.mean(dim=(1, 2, 3)), images.mean(dim=(1, 2, 3)), atol=1e-6)
    assert torch.allclose(out.std(dim=(1, 2, 3)), 0.5 * images.std(dim=(1, 2, 3)), atol=1e-5)


def test_build_from_config():
    assert build_degradation({"type": "blur", "level": 3}).describe() == {"type": "blur", "level": 3}
    with pytest.raises(ValueError):
        build_degradation({"type": "rain"})
