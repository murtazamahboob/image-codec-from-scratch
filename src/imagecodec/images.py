"""Bundled synthetic test images — generated, never photographed.

Every image is a deterministic function of its size: no randomness, no
external files, no real-world data. They exist so the demo and the
tests can measure rate-distortion behaviour on known inputs.
"""

from __future__ import annotations

import numpy as np


def gradient(width: int = 128, height: int = 128) -> np.ndarray:
    """Smooth diagonal gradient from black to white."""
    x = np.linspace(0, 255, width)[None, :]
    y = np.linspace(0, 255, height)[:, None]
    return np.rint((x + y) / 2).astype(np.uint8)


def waves(width: int = 128, height: int = 128) -> np.ndarray:
    """Sum of two sinusoids — smooth but with real frequency content."""
    x = np.arange(width)[None, :]
    y = np.arange(height)[:, None]
    img = 127 + 70 * np.sin(x / 9.0) * np.cos(y / 13.0) + 40 * np.sin((x + y) / 21.0)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def shapes(width: int = 128, height: int = 128) -> np.ndarray:
    """Flat rectangles and a disc on a mid-grey background (hard edges)."""
    img = np.full((height, width), 96, dtype=np.uint8)
    img[height // 8 : height // 2, width // 8 : width // 2] = 200
    img[height // 2 : 7 * height // 8, width // 2 : 7 * width // 8] = 40
    cy, cx, r = height // 2, width // 2, min(height, width) // 5
    yy, xx = np.mgrid[0:height, 0:width]
    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 160
    return img


def checker(width: int = 128, height: int = 128, cell: int = 8) -> np.ndarray:
    """Checkerboard — the worst case for block DCT at cell boundaries."""
    yy, xx = np.mgrid[0:height, 0:width]
    return np.where((yy // cell + xx // cell) % 2 == 0, 230, 25).astype(np.uint8)


def all_images(width: int = 128, height: int = 128) -> dict[str, np.ndarray]:
    return {
        "gradient": gradient(width, height),
        "waves": waves(width, height),
        "shapes": shapes(width, height),
        "checker": checker(width, height),
    }
