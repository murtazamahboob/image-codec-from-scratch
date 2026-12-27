"""Rate-distortion measurement: PSNR, ratios, and quality sweeps."""

from __future__ import annotations

import math

import numpy as np

from .codec import decode, encode


def psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB; ``inf`` for identical images."""
    a = np.asarray(original, dtype=float)
    b = np.asarray(reconstructed, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(255.0**2 / mse)


def rate_distortion(image: np.ndarray, qualities: list[int]) -> list[dict]:
    """Encode at each quality and report size, ratio and PSNR."""
    raw = int(image.size)  # one byte per pixel
    rows = []
    for q in qualities:
        blob = encode(image, quality=q)
        back = decode(blob)
        rows.append(
            {
                "quality": q,
                "bytes": len(blob),
                "ratio": raw / len(blob),
                "psnr": psnr(image, back),
            }
        )
    return rows
