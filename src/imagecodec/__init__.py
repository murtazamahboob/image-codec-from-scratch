"""Image Codec from Scratch — a JPEG-style teaching codec in pure NumPy.

Pipeline: level shift -> 8x8 DCT (explicit cosine matrix) ->
quality-scaled quantisation -> zig-zag scan -> run-length + canonical
Huffman coding, in this project's own container format. A lossless
mode (Huffman over raw pixels) round-trips byte-exactly. Not
JPEG-compatible; synthetic images only; fully offline.
"""

from .codec import decode, encode
from .metrics import psnr, rate_distortion

__all__ = ["decode", "encode", "psnr", "rate_distortion"]
__version__ = "1.0.0"
