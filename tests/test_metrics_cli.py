import math

import numpy as np
import pytest

from imagecodec.cli import main
from imagecodec.images import gradient
from imagecodec.metrics import psnr, rate_distortion
from imagecodec.quantize import dequantize, quant_table, quantize


def test_psnr_of_identical_images_is_inf():
    image = gradient(32, 32)
    assert psnr(image, image) == math.inf


def test_psnr_known_value():
    a = np.zeros((4, 4), dtype=np.uint8)
    b = np.full((4, 4), 255, dtype=np.uint8)
    assert psnr(a, b) == pytest.approx(0.0)  # MSE = 255^2 -> 0 dB


def test_psnr_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        psnr(np.zeros((2, 2)), np.zeros((3, 3)))


def test_quant_table_shrinks_as_quality_rises():
    low = quant_table(10)
    high = quant_table(90)
    assert np.all(high <= low)
    assert np.all(quant_table(100) == 1)


def test_quantize_round_trip_error_bounded_by_half_step():
    rng = np.random.default_rng(11)
    coeffs = rng.normal(0, 80, (8, 8))
    table = quant_table(50)
    back = dequantize(quantize(coeffs, table), table)
    assert np.all(np.abs(back - coeffs) <= table / 2 + 1e-9)


def test_rate_distortion_rows_are_consistent():
    image = gradient(64, 64)
    rows = rate_distortion(image, [30, 90])
    assert [r["quality"] for r in rows] == [30, 90]
    assert rows[1]["psnr"] > rows[0]["psnr"]
    assert all(r["ratio"] > 1 for r in rows)


def test_cli_encode_decode_round_trip(tmp_path):
    image = gradient(40, 24)
    src = tmp_path / "in.npy"
    mid = tmp_path / "img.imc"
    dst = tmp_path / "out.npy"
    np.save(src, image)
    assert main(["encode", str(src), str(mid), "--lossless"]) == 0
    assert main(["decode", str(mid), str(dst)]) == 0
    assert np.array_equal(np.load(dst), image)


def test_cli_benchmark_runs(capsys):
    assert main(["benchmark", "--qualities", "50,90"]) == 0
    out = capsys.readouterr().out
    assert "gradient" in out and "lossless" in out
