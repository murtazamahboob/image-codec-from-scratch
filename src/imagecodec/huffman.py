"""Canonical Huffman coding built from the actual symbol frequencies.

Code *lengths* come from a Huffman tree built over the frequencies of
the symbols in this particular image; the codes themselves are then
assigned canonically (sorted by length, then symbol), so the container
only needs to store one length byte per used symbol. Tree building is
fully deterministic: symbols are seeded in sorted order and ties are
broken by insertion order, never by hash or wall clock.
"""

from __future__ import annotations

import heapq
from collections import Counter


def code_lengths(symbols: list[int]) -> dict[int, int]:
    """Huffman code length per symbol, from the symbols' frequencies."""
    freqs = Counter(symbols)
    if not freqs:
        return {}
    if len(freqs) == 1:
        return {next(iter(freqs)): 1}
    heap: list[tuple[int, int, list[int]]] = [
        (freq, i, [sym]) for i, (sym, freq) in enumerate(sorted(freqs.items()))
    ]
    heapq.heapify(heap)
    lengths = {sym: 0 for sym in freqs}
    counter = len(heap)
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for sym in s1 + s2:
            lengths[sym] += 1
        heapq.heappush(heap, (f1 + f2, counter, s1 + s2))
        counter += 1
    return lengths


def canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    """Assign canonical codes: symbol -> (code value, bit length)."""
    codes: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym in sorted(lengths, key=lambda s: (lengths[s], s)):
        length = lengths[sym]
        code <<= length - prev_len
        codes[sym] = (code, length)
        code += 1
        prev_len = length
    return codes


class BitWriter:
    """Accumulates bits MSB-first into a byte string."""

    def __init__(self) -> None:
        self._bytes = bytearray()
        self._acc = 0
        self._nbits = 0

    def write(self, code: int, length: int) -> None:
        self._acc = (self._acc << length) | code
        self._nbits += length
        while self._nbits >= 8:
            self._nbits -= 8
            self._bytes.append((self._acc >> self._nbits) & 0xFF)
        self._acc &= (1 << self._nbits) - 1

    def finish(self) -> bytes:
        if self._nbits:
            self._bytes.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._acc = 0
            self._nbits = 0
        return bytes(self._bytes)


class BitReader:
    """Reads bits MSB-first; reading past the end yields zero bits."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0  # bit position

    def read_bit(self) -> int:
        byte = self._pos // 8
        if byte >= len(self._data):
            return 0
        bit = (self._data[byte] >> (7 - self._pos % 8)) & 1
        self._pos += 1
        return bit


def huffman_encode(symbols: list[int], lengths: dict[int, int]) -> bytes:
    codes = canonical_codes(lengths)
    writer = BitWriter()
    for sym in symbols:
        code, length = codes[sym]
        writer.write(code, length)
    return writer.finish()


def huffman_decode(data: bytes, lengths: dict[int, int], count: int) -> list[int]:
    """Decode exactly ``count`` symbols from ``data``."""
    codes = canonical_codes(lengths)
    lookup = {(length, code): sym for sym, (code, length) in codes.items()}
    max_len = max(lengths.values()) if lengths else 0
    reader = BitReader(data)
    out: list[int] = []
    code = 0
    length = 0
    while len(out) < count:
        code = (code << 1) | reader.read_bit()
        length += 1
        sym = lookup.get((length, code))
        if sym is not None:
            out.append(sym)
            code = 0
            length = 0
        elif length > max_len:
            raise ValueError("corrupt Huffman stream: no matching code")
    return out
