"""Demo: rate-distortion behaviour on the bundled synthetic images.

Run:  python examples/demo.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imagecodec.codec import decode, encode
from imagecodec.images import all_images
from imagecodec.metrics import rate_distortion

QUALITIES = [10, 30, 50, 70, 90, 98]


def main() -> None:
    for name, image in all_images().items():
        print(f"{name} ({image.shape[1]}x{image.shape[0]}, {image.size} raw bytes)")
        print(f"  {'quality':>7} {'bytes':>8} {'ratio':>7} {'PSNR dB':>8}")
        for row in rate_distortion(image, QUALITIES):
            print(
                f"  {row['quality']:>7} {row['bytes']:>8} "
                f"{row['ratio']:>6.2f}x {row['psnr']:>8.2f}"
            )
        blob = encode(image, lossless=True)
        exact = bool(np.array_equal(decode(blob), image))
        print(f"  lossless: {len(blob)} bytes, round-trip exact: {exact}")
        print()


if __name__ == "__main__":
    main()
