"""Benchmark: does PSNR rise monotonically with quality, per image?

Run:  python examples/benchmark.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imagecodec.codec import decode, encode
from imagecodec.images import all_images
from imagecodec.metrics import psnr

QUALITIES = [5, 15, 25, 40, 55, 70, 85, 95, 100]


def main() -> None:
    for name, image in all_images().items():
        scores = [psnr(image, decode(encode(image, quality=q))) for q in QUALITIES]
        monotonic = all(b >= a for a, b in zip(scores, scores[1:]))
        print(
            f"{name:>9}: PSNR {scores[0]:.2f} dB @q{QUALITIES[0]} -> "
            f"{scores[-1]:.2f} dB @q{QUALITIES[-1]}, monotonic: {monotonic}"
        )


if __name__ == "__main__":
    main()
