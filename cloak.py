"""Pure masking / compositing logic for the invisibility cloak.

No camera, no OpenCV, no ML model - just NumPy. Everything here works on
plain arrays so it can be unit-tested with synthetic data.

Conventions
-----------
* HSV images are ``uint8`` arrays of shape ``(H, W, 3)`` in OpenCV scale:
  hue 0-179, saturation 0-255, value 0-255.
* Masks are boolean arrays of shape ``(H, W)``; ``True`` means "this pixel
  is cloak, replace it with the background".
* Frames are ``uint8`` arrays of shape ``(H, W, 3)`` (BGR or RGB - the
  compositing logic does not care).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HSVRange:
    """One inclusive HSV box. A colour may need two boxes (red wraps hue)."""

    h_min: int
    h_max: int
    s_min: int = 70
    v_min: int = 50
    s_max: int = 255
    v_max: int = 255

    def contains(self, hsv: np.ndarray) -> np.ndarray:
        hsv = np.asarray(hsv)
        h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
        return (
            (h >= self.h_min) & (h <= self.h_max)
            & (s >= self.s_min) & (s <= self.s_max)
            & (v >= self.v_min) & (v <= self.v_max)
        )


# OpenCV hue scale: red ~0/179, green ~60, blue ~120.
COLOUR_PRESETS: dict[str, tuple[HSVRange, ...]] = {
    "red": (
        HSVRange(0, 10),
        HSVRange(170, 179),
    ),
    "green": (
        HSVRange(35, 85),
    ),
    "blue": (
        HSVRange(90, 130),
    ),
}

DEFAULT_COLOUR = "red"


def preset_names() -> list[str]:
    return list(COLOUR_PRESETS)


def mask_for_hsv(hsv: np.ndarray, colour: str = DEFAULT_COLOUR) -> np.ndarray:
    """Boolean mask of pixels whose HSV falls inside the colour preset."""
    if colour not in COLOUR_PRESETS:
        raise ValueError(f"unknown colour {colour!r}; choose from {preset_names()}")
    hsv = np.asarray(hsv)
    if hsv.ndim != 3 or hsv.shape[-1] != 3:
        raise ValueError(f"expected an (H, W, 3) HSV image, got shape {hsv.shape}")
    mask = np.zeros(hsv.shape[:2], dtype=bool)
    for box in COLOUR_PRESETS[colour]:
        mask |= box.contains(hsv)
    return mask


# --------------------------------------------------------------------------
# Mask clean-up: binary morphology in pure NumPy.
# --------------------------------------------------------------------------

def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a boolean mask, filling vacated pixels with False."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys = slice(max(0, dy), min(h, h + dy))
    yt = slice(max(0, -dy), min(h, h - dy))
    xs = slice(max(0, dx), min(w, w + dx))
    xt = slice(max(0, -dx), min(w, w - dx))
    out[ys, xs] = mask[yt, xt]
    return out


def _neighbourhood(mask: np.ndarray, kernel_size: int):
    r = kernel_size // 2
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yield _shift(mask, dy, dx)


def binary_erode(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """A pixel survives only if its whole neighbourhood is set."""
    out = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        acc = np.ones_like(out)
        for shifted in _neighbourhood(out, kernel_size):
            acc &= shifted
        out = acc
    return out


def binary_dilate(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """A pixel is set if any pixel in its neighbourhood is set."""
    out = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        acc = np.zeros_like(out)
        for shifted in _neighbourhood(out, kernel_size):
            acc |= shifted
        out = acc
    return out


def morph_open(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """Erode then dilate: removes specks without shrinking real regions much."""
    return binary_dilate(binary_erode(mask, kernel_size, iterations), kernel_size, iterations)


def clean_mask(mask: np.ndarray, open_kernel: int = 3, open_iterations: int = 2,
               dilate_iterations: int = 2) -> np.ndarray:
    """Standard cloak clean-up: open to kill noise, then dilate to close holes
    and slightly grow the cloak region so its edges do not fringe."""
    cleaned = morph_open(np.asarray(mask, dtype=bool), open_kernel, open_iterations)
    return binary_dilate(cleaned, open_kernel, dilate_iterations)


# --------------------------------------------------------------------------
# Compositing.
# --------------------------------------------------------------------------

def composite(frame: np.ndarray, background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return background where mask is True, frame everywhere else."""
    frame = np.asarray(frame)
    background = np.asarray(background)
    mask = np.asarray(mask, dtype=bool)
    if frame.shape != background.shape:
        raise ValueError(f"frame {frame.shape} and background {background.shape} differ")
    if mask.shape != frame.shape[:2]:
        raise ValueError(f"mask {mask.shape} does not match frame {frame.shape[:2]}")
    keep_bg = mask[..., None]
    return np.where(keep_bg, background, frame).astype(frame.dtype, copy=False)


def mask_coverage(mask: np.ndarray) -> float:
    """Fraction of pixels currently cloaked, 0.0 to 1.0."""
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else 0.0
