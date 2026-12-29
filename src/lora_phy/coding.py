"""LoRa coding chain: Hamming parity on 4-bit nibbles, diagonal interleaving, Gray mapping.

Bit order follows the open-source reference implementation gr-lora_sdr: every
bit list is MSB first, so `bits[0]` is the most significant bit of the integer
it represents. A codeword is `[n0, n1, n2, n3, p0, p1, (p2), (p3)]` where `n0` is
the least significant nibble bit and the parity bits are dropped from the end
for lower coding rates (CR 4/6 keeps p0, p1; 4/7 keeps p0..p2). CR 4/5 is a plain
parity bit instead of Hamming.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_CR = 1
MAX_CR = 4
UNCODED = 0  # baseline: bare nibbles, no parity bit (not a LoRa coding rate)


def int_to_bits(value: int, width: int) -> list[int]:
    """MSB-first bit list of `width` bits."""
    if not 0 <= value < 2**width:
        raise ValueError(f"value {value} does not fit in {width} bits")
    return [(value >> shift) & 1 for shift in range(width - 1, -1, -1)]


def bits_to_int(bits: list[int]) -> int:
    """Integer value of an MSB-first bit list."""
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    return value


def _nibble_bits(nibble: int) -> list[int]:
    if not 0 <= nibble <= 0xF:
        raise ValueError("nibble must be 0..15")
    return int_to_bits(nibble, 4)[::-1]  # [n0, n1, n2, n3]


def hamming_encode(nibble: int, cr: int) -> list[int]:
    """Codeword bits (MSB first) for a nibble at coding rate index `cr` (0..4)."""
    if not UNCODED <= cr <= MAX_CR:
        raise ValueError("cr must be 0..4")
    n0, n1, n2, n3 = _nibble_bits(nibble)
    if cr == UNCODED:
        return [n0, n1, n2, n3]
    if cr == MIN_CR:
        return [n0, n1, n2, n3, n0 ^ n1 ^ n2 ^ n3]
    p0 = n0 ^ n1 ^ n2
    p1 = n1 ^ n2 ^ n3
    p2 = n0 ^ n1 ^ n3
    p3 = n0 ^ n2 ^ n3
    full = [n0, n1, n2, n3, p0, p1, p2, p3]
    return full[: 4 + cr]


@dataclass(frozen=True, slots=True)
class DecodeResult:
    nibble: int
    corrected: int
    failed: bool


def _syndrome(bits: list[int], cr: int) -> tuple[int, ...]:
    n0, n1, n2, n3, p0, p1 = bits[:6]
    checks = [n0 ^ n1 ^ n2 ^ p0, n1 ^ n2 ^ n3 ^ p1]
    if cr >= 3:
        checks.append(n0 ^ n1 ^ n3 ^ bits[6])
    if cr >= 4:
        checks.append(n0 ^ n2 ^ n3 ^ bits[7])
    return tuple(checks)


def _single_error_table(cr: int) -> dict[tuple[int, ...], int]:
    """Syndrome produced by flipping each single bit of the all-zero codeword."""
    width = 4 + cr
    table: dict[tuple[int, ...], int] = {}
    for position in range(width):
        bits = [0] * width
        bits[position] = 1
        table[_syndrome(bits, cr)] = position
    return table


_SINGLE_ERROR_TABLES = {cr: _single_error_table(cr) for cr in range(2, MAX_CR + 1)}


def hamming_decode(bits: list[int], cr: int) -> DecodeResult:
    """Hard-decision decode of one codeword; CR 4/5 only detects errors."""
    if not UNCODED <= cr <= MAX_CR:
        raise ValueError("cr must be 0..4")
    if len(bits) != 4 + cr:
        raise ValueError(f"codeword must be {4 + cr} bits")
    nibble = bits_to_int(bits[:4][::-1])
    if cr == UNCODED:
        return DecodeResult(nibble=nibble, corrected=0, failed=False)
    if cr == MIN_CR:
        parity = sum(bits) % 2
        return DecodeResult(nibble=nibble, corrected=0, failed=bool(parity))
    syndrome = _syndrome(bits, cr)
    if all(check == 0 for check in syndrome):
        return DecodeResult(nibble=nibble, corrected=0, failed=False)
    position = _SINGLE_ERROR_TABLES[cr].get(syndrome)
    if position is None:
        return DecodeResult(nibble=nibble, corrected=0, failed=True)
    bits = list(bits)
    bits[position] ^= 1
    return DecodeResult(nibble=bits_to_int(bits[:4][::-1]), corrected=1, failed=False)


def gray_encode(index: int) -> int:
    """Symbol value for an interleaved bit index (inverse of `index ^ (index >> 1)`)."""
    symbol = index
    while index:
        index >>= 1
        symbol ^= index
    return symbol


def gray_demap(symbol: int) -> int:
    return symbol ^ (symbol >> 1)


def interleave(codewords: list[list[int]], sf: int, *, reduced_rate: bool = False) -> list[int]:
    """Interleave `sf` (or `sf - 2`) codewords into one symbol index per codeword bit.

    Symbol `i` takes bit `i` of codeword `(i - j - 1) mod sf_app` for its bit `j`.
    In reduced-rate mode the block holds `sf - 2` codewords and an overall parity
    bit is appended as the last bit of every symbol (used for the header block).
    """
    sf_app = sf - 2 if reduced_rate else sf
    if len(codewords) != sf_app:
        raise ValueError(f"expected {sf_app} codewords, got {len(codewords)}")
    cw_len = len(codewords[0])
    indices: list[int] = []
    for i in range(cw_len):
        bits = [codewords[(i - j - 1) % sf_app][i] for j in range(sf_app)]
        if reduced_rate:
            # parity bit right after the data bits, then zeros up to sf bits
            bits.append(sum(bits) % 2)
            bits.extend([0] * (sf - sf_app - 1))
        indices.append(bits_to_int(bits))
    return indices


def deinterleave(
    indices: list[int], sf: int, cw_len: int, *, reduced_rate: bool = False
) -> list[list[int]]:
    """Inverse of `interleave`; returns `sf_app` codewords of `cw_len` bits."""
    sf_app = sf - 2 if reduced_rate else sf
    if len(indices) != cw_len:
        raise ValueError(f"expected {cw_len} symbols, got {len(indices)}")
    codewords = [[0] * cw_len for _ in range(sf_app)]
    for i, index in enumerate(indices):
        bits = int_to_bits(index, sf)
        for j in range(sf_app):
            codewords[(i - j - 1) % sf_app][i] = bits[j]
    return codewords


def encode_block(nibbles: np.ndarray, sf: int, cr: int) -> np.ndarray:
    """Nibbles (exactly `sf` of them) to Gray-mapped symbol values."""
    if len(nibbles) != sf:
        raise ValueError(f"a block holds exactly {sf} nibbles")
    codewords = [hamming_encode(int(nibble), cr) for nibble in nibbles]
    return np.array([gray_encode(index) for index in interleave(codewords, sf)])


def decode_block(symbols: np.ndarray, sf: int, cr: int) -> tuple[np.ndarray, int, int]:
    """Gray-demapped symbols back to nibbles; also returns corrected and failed counts."""
    indices = [gray_demap(int(symbol)) for symbol in symbols]
    codewords = deinterleave(indices, sf, len(symbols))
    results = [hamming_decode(bits, cr) for bits in codewords]
    nibbles = np.array([result.nibble for result in results])
    corrected = sum(result.corrected for result in results)
    failed = sum(result.failed for result in results)
    return nibbles, corrected, failed


def data_bits_per_symbol(sf: int, cr: int) -> float:
    """Payload data bits carried per symbol time at coding rate index `cr`."""
    return 4.0 * sf / (4 + cr)
