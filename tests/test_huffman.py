import numpy as np
import pytest

from imagecodec.huffman import (
    canonical_codes,
    code_lengths,
    huffman_decode,
    huffman_encode,
)


def test_huffman_round_trip_random_symbols():
    rng = np.random.default_rng(7)
    symbols = [int(v) for v in rng.integers(0, 40, size=500)]
    lengths = code_lengths(symbols)
    blob = huffman_encode(symbols, lengths)
    assert huffman_decode(blob, lengths, len(symbols)) == symbols


def test_single_symbol_stream():
    symbols = [5] * 37
    lengths = code_lengths(symbols)
    assert lengths == {5: 1}
    blob = huffman_encode(symbols, lengths)
    assert huffman_decode(blob, lengths, len(symbols)) == symbols


def test_empty_stream():
    assert code_lengths([]) == {}
    assert huffman_decode(b"", {}, 0) == []


def test_frequent_symbols_get_shorter_codes():
    symbols = [1] * 100 + [2] * 10 + [3] * 10 + [4] * 1
    lengths = code_lengths(symbols)
    assert lengths[1] < lengths[4]


def test_canonical_codes_are_prefix_free_and_kraft_exact():
    symbols = [int(v) for v in np.random.default_rng(3).integers(0, 25, size=300)]
    lengths = code_lengths(symbols)
    kraft = sum(2.0**-length for length in lengths.values())
    assert kraft == pytest.approx(1.0)
    codes = canonical_codes(lengths)
    bitstrings = {sym: format(code, f"0{length}b") for sym, (code, length) in codes.items()}
    for a, sa in bitstrings.items():
        for b, sb in bitstrings.items():
            if a != b:
                assert not sb.startswith(sa)


def test_code_lengths_are_deterministic():
    symbols = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
    assert code_lengths(symbols) == code_lengths(list(symbols))
