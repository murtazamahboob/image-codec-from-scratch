import numpy as np
import pytest

from imagecodec.dct import ZIGZAG, dct2, dct_matrix, idct2, unzigzag, zigzag


def test_dct_matrix_is_orthonormal():
    c = dct_matrix(8)
    assert np.allclose(c @ c.T, np.eye(8), atol=1e-12)


def test_dct_round_trip_is_exact():
    rng = np.random.default_rng(42)
    block = rng.normal(0, 50, (8, 8))
    assert np.allclose(idct2(dct2(block)), block, atol=1e-9)


def test_dc_of_constant_block():
    block = np.full((8, 8), 16.0)
    coeffs = dct2(block)
    # Orthonormal DCT: DC = sum / 8, everything else 0.
    assert coeffs[0, 0] == pytest.approx(16.0 * 64 / 8)
    assert np.allclose(coeffs[0, 1:], 0, atol=1e-9)
    assert np.allclose(coeffs[1:, :], 0, atol=1e-9)


def test_dct_rejects_wrong_shape():
    with pytest.raises(ValueError):
        dct2(np.zeros((4, 4)))


def test_zigzag_is_a_bijection_and_round_trips():
    assert len(ZIGZAG) == 64
    assert len(set(ZIGZAG)) == 64
    block = np.arange(64).reshape(8, 8)
    flat = zigzag(block)
    assert flat[0] == block[0, 0]
    assert np.array_equal(unzigzag(flat), block)


def test_unzigzag_rejects_wrong_length():
    with pytest.raises(ValueError):
        unzigzag(np.zeros(63))
