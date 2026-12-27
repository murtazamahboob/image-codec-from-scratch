"""Quantisation with a quality-scaled JPEG-style luminance table.

Quantisation is the only lossy step in the codec: each DCT coefficient
is divided by a step size from the table and rounded. Larger steps at
high frequencies discard detail the eye is least sensitive to, at the
cost of reconstruction error that the PSNR metric then measures.
"""

from __future__ import annotations

import numpy as np

# The classic JPEG luminance quantisation table (quality 50).
BASE_TABLE = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=int,
)


def quant_table(quality: int) -> np.ndarray:
    """Return the quantisation table for ``quality`` in 1..100.

    Uses the standard JPEG quality scaling: below 50 the steps grow
    quickly, above 50 they shrink towards 1 (near-lossless).
    """
    q = int(min(100, max(1, quality)))
    scale = 5000 // q if q < 50 else 200 - 2 * q
    table = (BASE_TABLE * scale + 50) // 100
    return np.maximum(table, 1)


def quantize(coeffs: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Divide coefficients by the table and round to integers."""
    return np.rint(np.asarray(coeffs, dtype=float) / table).astype(int)


def dequantize(values: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Multiply quantised integers back by the table."""
    return np.asarray(values, dtype=float) * table
