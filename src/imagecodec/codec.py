"""The codec itself: image <-> bytes in this project's own container.

This is a *teaching* codec with its own container format. It borrows
the JPEG pipeline shape (level shift, 8x8 DCT, quantisation, zig-zag,
run-length + Huffman) but it is **not** JPEG-compatible and makes no
attempt to be: no JFIF markers, no chroma subsampling, grayscale only.

Container layout (all integers big-endian)::

    4s  magic b"IMC1"
    B   format version (1)
    B   mode: 0 = lossless, 1 = lossy
    H   width, H height
    B   quality (lossy only; 0 in lossless mode)
    I   number of symbols in the Huffman payload
    H   number of distinct symbols in the code table
    then per symbol: H symbol id, B code length
    then the Huffman-coded payload bits

Lossy symbol alphabet: 0 = end-of-block, 1..64 = zero-run of length
(symbol - 1), 65..2112 = a quantised coefficient value
(symbol - 65 - 1024), clipped to [-1024, 1023]. With an orthonormal
DCT of level-shifted pixels the largest possible coefficient magnitude
is 1016, so the clip never fires on real input; it exists so a corrupt
stream cannot produce out-of-range symbols.

Lossless mode skips the DCT entirely: the Huffman stage runs over the
raw pixel bytes, so the round-trip is byte-exact by construction.
"""

from __future__ import annotations

import struct

import numpy as np

from .dct import BLOCK, dct2, idct2, unzigzag, zigzag
from .huffman import code_lengths, huffman_decode, huffman_encode
from .quantize import dequantize, quant_table, quantize

MAGIC = b"IMC1"
VERSION = 1
MODE_LOSSLESS = 0
MODE_LOSSY = 1

EOB = 0
RUN_BASE = 1
VAL_BASE = 65
VAL_OFFSET = 1024
VAL_MIN, VAL_MAX = -1024, 1023

_HEADER = struct.Struct(">4sBBHHB")
_COUNTS = struct.Struct(">IH")
_SYMBOL = struct.Struct(">HB")


def _pad_to_blocks(image: np.ndarray) -> np.ndarray:
    h, w = image.shape
    ph = (BLOCK - h % BLOCK) % BLOCK
    pw = (BLOCK - w % BLOCK) % BLOCK
    if ph or pw:
        image = np.pad(image, ((0, ph), (0, pw)), mode="edge")
    return image


def _lossy_symbols(image: np.ndarray, quality: int) -> list[int]:
    table = quant_table(quality)
    padded = _pad_to_blocks(image).astype(float) - 128.0
    symbols: list[int] = []
    for by in range(0, padded.shape[0], BLOCK):
        for bx in range(0, padded.shape[1], BLOCK):
            coeffs = quantize(dct2(padded[by : by + BLOCK, bx : bx + BLOCK]), table)
            flat = zigzag(coeffs)
            run = 0
            for value in flat:
                value = int(value)
                if value == 0:
                    run += 1
                    continue
                symbols.append(RUN_BASE + run)
                symbols.append(VAL_BASE + int(np.clip(value, VAL_MIN, VAL_MAX)) + VAL_OFFSET)
                run = 0
            symbols.append(EOB)
    return symbols


def _symbols_to_image(symbols: list[int], width: int, height: int, quality: int) -> np.ndarray:
    table = quant_table(quality)
    pw = int(np.ceil(width / BLOCK) * BLOCK)
    ph = int(np.ceil(height / BLOCK) * BLOCK)
    out = np.zeros((ph, pw), dtype=float)
    pos = 0
    for by in range(0, ph, BLOCK):
        for bx in range(0, pw, BLOCK):
            flat = np.zeros(BLOCK * BLOCK, dtype=int)
            idx = 0
            while True:
                if pos >= len(symbols):
                    raise ValueError("corrupt stream: ran out of symbols mid-block")
                sym = symbols[pos]
                pos += 1
                if sym == EOB:
                    break
                if RUN_BASE <= sym < VAL_BASE:
                    idx += sym - RUN_BASE
                    if pos >= len(symbols):
                        raise ValueError("corrupt stream: run without a value")
                    value = symbols[pos] - VAL_BASE - VAL_OFFSET
                    pos += 1
                    if idx >= BLOCK * BLOCK:
                        raise ValueError("corrupt stream: coefficient index out of range")
                    flat[idx] = value
                    idx += 1
                else:
                    raise ValueError(f"corrupt stream: unexpected symbol {sym}")
            block = idct2(dequantize(unzigzag(flat), table)) + 128.0
            out[by : by + BLOCK, bx : bx + BLOCK] = block
    return np.clip(np.rint(out[:height, :width]), 0, 255).astype(np.uint8)


def encode(image: np.ndarray, quality: int = 80, lossless: bool = False) -> bytes:
    """Encode a 2-D uint8 grayscale image to container bytes."""
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale image")
    height, width = image.shape
    if height == 0 or width == 0:
        raise ValueError("image must be at least 1x1")
    if lossless:
        mode, q = MODE_LOSSLESS, 0
        symbols = [int(v) for v in image.ravel()]
    else:
        mode, q = MODE_LOSSY, int(min(100, max(1, quality)))
        symbols = _lossy_symbols(image, q)
    lengths = code_lengths(symbols)
    payload = huffman_encode(symbols, lengths)
    parts = [_HEADER.pack(MAGIC, VERSION, mode, width, height, q)]
    parts.append(_COUNTS.pack(len(symbols), len(lengths)))
    for sym in sorted(lengths):
        parts.append(_SYMBOL.pack(sym, lengths[sym]))
    parts.append(payload)
    return b"".join(parts)


def decode(data: bytes) -> np.ndarray:
    """Decode container bytes back to a 2-D uint8 grayscale image."""
    if len(data) < _HEADER.size + _COUNTS.size:
        raise ValueError("container too short")
    magic, version, mode, width, height, quality = _HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}: not an IMC1 container")
    if version != VERSION:
        raise ValueError(f"unsupported container version {version}")
    offset = _HEADER.size
    count, distinct = _COUNTS.unpack_from(data, offset)
    offset += _COUNTS.size
    lengths: dict[int, int] = {}
    for _ in range(distinct):
        sym, length = _SYMBOL.unpack_from(data, offset)
        offset += _SYMBOL.size
        lengths[sym] = length
    symbols = huffman_decode(data[offset:], lengths, count)
    if mode == MODE_LOSSLESS:
        if count != width * height:
            raise ValueError("corrupt lossless stream: symbol count != pixel count")
        return np.array(symbols, dtype=np.uint8).reshape(height, width)
    if mode == MODE_LOSSY:
        return _symbols_to_image(symbols, width, height, quality)
    raise ValueError(f"unknown mode {mode}")
