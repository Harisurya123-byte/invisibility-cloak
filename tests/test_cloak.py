"""Camera-free tests for cloak.py, using synthetic NumPy arrays.

HSV values are in OpenCV scale: hue 0-179, saturation/value 0-255.
Pure red ~ hue 0, green ~ 60, blue ~ 120 (all fully saturated/bright).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cloak

RED = (0, 255, 255)
RED_WRAP = (178, 255, 255)   # red also lives at the top of the hue wheel
GREEN = (60, 255, 255)
BLUE = (120, 255, 255)
GREY = (0, 0, 128)            # unsaturated: never a cloak colour


def hsv_image(patch, shape=(20, 20), fill=GREY):
    img = np.tile(np.array(fill, dtype=np.uint8), (*shape, 1))
    img[5:15, 5:15] = patch
    return img


def test_red_patch_is_masked_under_red_preset():
    mask = cloak.mask_for_hsv(hsv_image(RED), "red")
    assert mask[10, 10]
    assert mask.sum() == 100


def test_wraparound_red_is_masked():
    mask = cloak.mask_for_hsv(hsv_image(RED_WRAP), "red")
    assert mask[10, 10]


@pytest.mark.parametrize("patch", [BLUE, GREEN])
def test_other_colours_are_not_masked_under_red_preset(patch):
    mask = cloak.mask_for_hsv(hsv_image(patch), "red")
    assert not mask.any()


def test_each_preset_matches_its_own_colour():
    assert cloak.mask_for_hsv(hsv_image(GREEN), "green")[10, 10]
    assert cloak.mask_for_hsv(hsv_image(BLUE), "blue")[10, 10]
    assert not cloak.mask_for_hsv(hsv_image(GREEN), "blue").any()


def test_unknown_colour_raises():
    with pytest.raises(ValueError):
        cloak.mask_for_hsv(hsv_image(RED), "purple")


def test_clean_mask_removes_single_pixel_noise():
    mask = np.zeros((30, 30), dtype=bool)
    mask[3, 3] = True                      # speck of noise
    mask[10:20, 10:20] = True              # real cloak region
    cleaned = cloak.clean_mask(mask)
    assert not cleaned[3, 3]
    assert cleaned[15, 15]
    assert cleaned.sum() >= 100            # dilation grows it a little


def test_morph_open_keeps_solid_block():
    mask = np.zeros((15, 15), dtype=bool)
    mask[4:11, 4:11] = True
    opened = cloak.morph_open(mask, iterations=1)
    assert opened[7, 7]
    assert opened.sum() >= 25


def test_composite_replaces_only_masked_pixels():
    frame = np.full((4, 4, 3), 10, dtype=np.uint8)
    background = np.full((4, 4, 3), 200, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True
    out = cloak.composite(frame, background, mask)
    assert (out[1:3, 1:3] == 200).all()    # cloaked area shows background
    assert (out[0, 0] == 10).all() and (out[3, 3] == 10).all()  # rest untouched
    assert out.dtype == np.uint8


def test_composite_rejects_mismatched_shapes():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    background = np.zeros((5, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        cloak.composite(frame, background, np.zeros((4, 4), dtype=bool))


def test_end_to_end_synthetic_scene():
    """A 'person' (grey) holding a red sheet in front of a striped room."""
    hsv = hsv_image(RED, shape=(30, 30))
    mask = cloak.clean_mask(cloak.mask_for_hsv(hsv, "red"))
    frame = np.full((30, 30, 3), 90, dtype=np.uint8)
    background = np.full((30, 30, 3), 220, dtype=np.uint8)
    out = cloak.composite(frame, background, mask)
    assert out[15, 15, 0] == 220           # sheet gone, room visible
    assert out[0, 0, 0] == 90              # surroundings untouched
    assert cloak.mask_coverage(mask) > 0.1
