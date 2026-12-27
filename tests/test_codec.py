import numpy as np
import pytest

from imagecodec.codec import decode, encode
from imagecodec.images import all_images, checker, gradient, shapes, waves
from imagecodec.metrics import psnr


@pytest.mark.parametrize("name", ["gradient", "waves", "shapes", "checker"])
def test_lossless_round_trip_is_byte_exact(name):
    image = all_images()[name]
    assert np.array_equal(decode(encode(image, lossless=True)), image)


def test_lossless_round_trip_odd_sizes():
    for h, w in [(1, 1), (13, 11), (7, 130), (129, 3)]:
        image = gradient(w, h)
        assert np.array_equal(decode(encode(image, lossless=True)), image)


def test_lossy_round_trip_preserves_shape_on_odd_sizes():
    image = waves(37, 21)
    back = decode(encode(image, quality=80))
    assert back.shape == image.shape
    assert back.dtype == np.uint8


def test_psnr_increases_with_quality():
    for image in (gradient(), shapes(), waves()):
        scores = [psnr(image, decode(encode(image, quality=q))) for q in (15, 40, 70, 95)]
        assert scores == sorted(scores), scores
        assert scores[-1] > scores[0] + 5  # a real, visible improvement


def test_lossy_actually_compresses_smooth_images():
    image = gradient()
    blob = encode(image, quality=50)
    assert len(blob) < image.size // 4


def test_encode_is_deterministic():
    image = shapes()
    assert encode(image, quality=70) == encode(image, quality=70)
    assert encode(image, lossless=True) == encode(image, lossless=True)


def test_high_quality_is_near_lossless_on_smooth_image():
    image = gradient()
    assert psnr(image, decode(encode(image, quality=98))) > 40


def test_decode_rejects_bad_magic():
    with pytest.raises(ValueError):
        decode(b"NOPE" + b"\x00" * 40)


def test_encode_rejects_bad_input():
    with pytest.raises(ValueError):
        encode(np.zeros((8, 8), dtype=float))
    with pytest.raises(ValueError):
        encode(np.zeros((0, 8), dtype=np.uint8))


def test_checkerboard_survives_lossless_and_degrades_gracefully():
    image = checker()
    assert np.array_equal(decode(encode(image, lossless=True)), image)
    # Hard edges are the DCT's worst case; quality 90 should still be close.
    assert psnr(image, decode(encode(image, quality=90))) > 25
