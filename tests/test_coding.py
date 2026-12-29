from __future__ import annotations

import numpy as np
import pytest

from lora_phy.coding import (
    bits_to_int,
    decode_block,
    deinterleave,
    encode_block,
    gray_demap,
    gray_encode,
    hamming_decode,
    hamming_encode,
    int_to_bits,
    interleave,
)
from lora_phy.measure import measure_coding


def test_int_bits_roundtrip() -> None:
    assert int_to_bits(0b1011, 4) == [1, 0, 1, 1]
    assert bits_to_int([1, 0, 1, 1]) == 0b1011
    with pytest.raises(ValueError):
        int_to_bits(16, 4)


@pytest.mark.parametrize("cr", [1, 2, 3, 4])
def test_hamming_roundtrip(cr: int) -> None:
    for nibble in range(16):
        result = hamming_decode(hamming_encode(nibble, cr), cr)
        assert result.nibble == nibble
        assert result.corrected == 0
        assert result.failed is False


def test_hamming_parity_layout_matches_reference() -> None:
    # nibble 0b1011: n0=1, n1=1, n2=0, n3=1 -> p0=n0^n1^n2=0, p1=n1^n2^n3=0,
    # p2=n0^n1^n3=1, p3=n0^n2^n3=0 (gr-lora_sdr hamming_enc).
    assert hamming_encode(0b1011, 4) == [1, 1, 0, 1, 0, 0, 1, 0]
    assert hamming_encode(0b1011, 3) == [1, 1, 0, 1, 0, 0, 1]
    assert hamming_encode(0b1011, 2) == [1, 1, 0, 1, 0, 0]
    assert hamming_encode(0b1011, 1) == [1, 1, 0, 1, 1]


@pytest.mark.parametrize(("cr", "fixable"), [(4, 8), (3, 7), (2, 3)])
def test_single_error_correction_coverage(cr: int, fixable: int) -> None:
    corrected = 0
    for position in range(4 + cr):
        bits = hamming_encode(0b0110, cr)
        bits[position] ^= 1
        result = hamming_decode(bits, cr)
        corrected += result.nibble == 0b0110 and not result.failed
    assert corrected == fixable


def test_cr4_detects_double_errors() -> None:
    bits = hamming_encode(0b1001, 4)
    bits[2] ^= 1
    bits[5] ^= 1
    result = hamming_decode(bits, 4)
    assert result.failed is True


def test_cr1_only_detects() -> None:
    bits = hamming_encode(0b0101, 1)
    bits[1] ^= 1
    assert hamming_decode(bits, 1).failed is True


def test_gray_mapping_inverse() -> None:
    for index in range(128):
        assert gray_demap(gray_encode(index)) == index
    # inverse Gray: 4 ^ 2 = 6, so index 6 maps to symbol 4
    assert gray_encode(0b0110) == 0b0100
    assert gray_demap(0b0100) == 0b0110


def test_interleave_follows_reference_formula() -> None:
    sf = 7
    codewords = [hamming_encode(nibble, 4) for nibble in range(7)]
    indices = interleave(codewords, sf)
    assert len(indices) == 8
    # symbol i bit j comes from codeword (i - j - 1) mod sf, bit i
    expected = [codewords[(3 - j - 1) % sf][3] for j in range(sf)]
    assert indices[3] == bits_to_int(expected)
    assert deinterleave(indices, sf, 8) == codewords


def test_interleave_reduced_rate_appends_parity() -> None:
    sf = 7
    codewords = [hamming_encode(nibble, 4) for nibble in range(sf - 2)]
    indices = interleave(codewords, sf, reduced_rate=True)
    # the appended bit makes every symbol's total parity even
    assert all(bin(index).count("1") % 2 == 0 for index in indices)
    assert deinterleave(indices, sf, 8, reduced_rate=True) == codewords


@pytest.mark.parametrize("cr", [0, 1, 2, 3, 4])
def test_block_roundtrip_noiseless(cr: int) -> None:
    rng = np.random.default_rng(3)
    nibbles = rng.integers(0, 16, size=7)
    symbols = encode_block(nibbles, 7, cr)
    assert len(symbols) == 4 + cr
    decoded, corrected, failed = decode_block(symbols, 7, cr)
    assert np.array_equal(decoded, nibbles)
    assert corrected == 0
    assert failed == 0


def test_one_wrong_symbol_touches_every_codeword_once() -> None:
    sf = 7
    nibbles = np.arange(sf)
    symbols = encode_block(nibbles, sf, 4)
    # Flip every bit of the interleaved index of one symbol: each of the sf
    # codewords then sees exactly one bad bit and Hamming corrects all of them.
    symbols[0] = gray_encode(gray_demap(int(symbols[0])) ^ ((1 << sf) - 1))
    _decoded, corrected, failed = decode_block(symbols, sf, 4)
    assert corrected == sf
    assert failed == 0


def test_measure_coding_counts() -> None:
    clean = measure_coding(7, 3, 40.0, blocks=10, seed=1)
    assert clean.block_errors == 0
    assert clean.ber == 0.0
    noisy = measure_coding(7, 0, -20.0, blocks=10, seed=1)
    assert noisy.block_errors > 0
    assert noisy.corrected == 0
