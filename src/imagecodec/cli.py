"""Command-line interface: ``imgcodec encode|decode|benchmark``.

Images on disk are ``.npy`` files holding a 2-D uint8 array (NumPy's
own format, so the CLI needs nothing beyond the project's one
dependency). ``benchmark`` runs the rate-distortion sweep over the
bundled synthetic images.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .codec import decode, encode
from .images import all_images
from .metrics import psnr, rate_distortion


def _cmd_encode(args: argparse.Namespace) -> int:
    image = np.load(args.input)
    blob = encode(image, quality=args.quality, lossless=args.lossless)
    with open(args.output, "wb") as fh:
        fh.write(blob)
    mode = "lossless" if args.lossless else f"quality {args.quality}"
    print(f"encoded {args.input} ({image.size} px) -> {args.output} ({len(blob)} bytes, {mode})")
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    with open(args.input, "rb") as fh:
        blob = fh.read()
    image = decode(blob)
    np.save(args.output, image)
    print(f"decoded {args.input} -> {args.output} ({image.shape[1]}x{image.shape[0]})")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    qualities = [int(q) for q in args.qualities.split(",")]
    for name, image in all_images().items():
        print(f"{name} ({image.shape[1]}x{image.shape[0]}, {image.size} raw bytes)")
        print(f"  {'quality':>7} {'bytes':>8} {'ratio':>7} {'PSNR dB':>8}")
        for row in rate_distortion(image, qualities):
            print(
                f"  {row['quality']:>7} {row['bytes']:>8} "
                f"{row['ratio']:>6.2f}x {row['psnr']:>8.2f}"
            )
        blob = encode(image, lossless=True)
        exact = bool(np.array_equal(decode(blob), image))
        print(f"  lossless: {len(blob)} bytes, round-trip exact: {exact}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="imgcodec", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("encode", help="encode a .npy grayscale image")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--quality", type=int, default=80)
    p.add_argument("--lossless", action="store_true")
    p.set_defaults(func=_cmd_encode)

    p = sub.add_parser("decode", help="decode a container back to .npy")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(func=_cmd_decode)

    p = sub.add_parser("benchmark", help="rate-distortion sweep on synthetic images")
    p.add_argument("--qualities", default="10,30,50,70,90,98")
    p.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
