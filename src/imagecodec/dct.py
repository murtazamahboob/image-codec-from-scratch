"""8x8 two-dimensional DCT-II and its inverse, from scratch.

The transform is built from the explicit cosine matrix

    C[k, i] = sqrt(1/8)            for k = 0
    C[k, i] = sqrt(2/8) * cos((2i + 1) * k * pi / 16)   for k > 0

which is orthonormal, so the inverse transform is the transpose and
``idct2(dct2(block))`` reproduces the block to floating-point accuracy.
No library DCT is used anywhere.
"""

from __future__ import annotations

import numpy as np

BLOCK = 8


def dct_matrix(n: int = BLOCK) -> np.ndarray:
    """Return the orthonormal DCT-II matrix of size ``n``."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    matrix = np.cos((2 * i + 1) * k * np.pi / (2 * n))
    matrix[0, :] *= np.sqrt(1.0 / n)
    matrix[1:, :] *= np.sqrt(2.0 / n)
    return matrix


_C = dct_matrix(BLOCK)


def dct2(block: np.ndarray) -> np.ndarray:
    """Forward 2-D DCT of one 8x8 block."""
    block = np.asarray(block, dtype=float)
    if block.shape != (BLOCK, BLOCK):
        raise ValueError(f"expected an 8x8 block, got shape {block.shape}")
    return _C @ block @ _C.T


def idct2(coeffs: np.ndarray) -> np.ndarray:
    """Inverse 2-D DCT of one 8x8 coefficient block."""
    coeffs = np.asarray(coeffs, dtype=float)
    if coeffs.shape != (BLOCK, BLOCK):
        raise ValueError(f"expected an 8x8 block, got shape {coeffs.shape}")
    return _C.T @ coeffs @ _C


# Zig-zag scan order over an 8x8 block, as (row, col) pairs. Low
# frequencies come first, which is what makes run-length coding of the
# quantised coefficients effective.
def _zigzag_order() -> list[tuple[int, int]]:
    order: list[tuple[int, int]] = []
    for s in range(2 * BLOCK - 1):
        cells = [
            (r, s - r)
            for r in range(BLOCK)
            if 0 <= s - r < BLOCK
        ]
        if s % 2 == 0:
            cells.reverse()
        order.extend(cells)
    return order


ZIGZAG = _zigzag_order()


def zigzag(block: np.ndarray) -> np.ndarray:
    """Flatten an 8x8 block in zig-zag order."""
    block = np.asarray(block)
    return np.array([block[r, c] for r, c in ZIGZAG])


def unzigzag(values: np.ndarray) -> np.ndarray:
    """Inverse of :func:`zigzag`."""
    values = np.asarray(values)
    if values.shape != (BLOCK * BLOCK,):
        raise ValueError(f"expected 64 values, got shape {values.shape}")
    block = np.empty((BLOCK, BLOCK), dtype=values.dtype)
    for value, (r, c) in zip(values, ZIGZAG):
        block[r, c] = value
    return block
