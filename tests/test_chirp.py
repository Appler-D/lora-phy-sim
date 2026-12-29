from __future__ import annotations

import numpy as np
import pytest

from lora_phy.chirp import (
    PhyParams,
    dechirp_fft,
    demodulate,
    demodulate_batch,
    symbol,
    symbols_waveform,
    upchirp,
)


def test_noiseless_symbols_decode_exactly() -> None:
    rng = np.random.default_rng(3)
    for sf in range(7, 13):
        for k in rng.integers(0, 2**sf, size=20):
            assert demodulate(symbol(int(k), sf), sf) == int(k)


def test_batch_matches_single() -> None:
    sf = 8
    values = np.array([0, 1, 7, 100, 255])
    frames = np.stack([symbol(int(k), sf) for k in values])
    assert np.array_equal(demodulate_batch(frames, sf), values)


def test_upchirp_has_unit_magnitude_and_length() -> None:
    chirp = upchirp(7)
    assert len(chirp) == 128
    assert np.allclose(np.abs(chirp), 1.0)


def test_symbol_is_cyclic_shift_of_base_chirp() -> None:
    base = upchirp(7)
    assert np.allclose(symbol(5, 7), np.roll(base, -5))


def test_dechirp_concentrates_energy_in_symbol_bin() -> None:
    spectrum = dechirp_fft(symbol(42, 7), 7)
    power = np.abs(spectrum) ** 2
    assert np.argmax(power) == 42
    assert power.sum() > 0
    assert power[42] / power.sum() > 0.99


def test_waveform_concatenates_symbols() -> None:
    waveform = symbols_waveform(np.array([1, 2]), sf=7)
    assert len(waveform) == 256
    assert np.allclose(waveform[:128], symbol(1, 7))


def test_phy_params_derived_values() -> None:
    params = PhyParams(sf=7, bw_hz=125_000.0)
    assert params.chips == 128
    assert params.symbol_s == pytest.approx(128 / 125_000.0)
    assert params.processing_gain_db == pytest.approx(10 * np.log10(128))


def test_bad_params() -> None:
    with pytest.raises(ValueError):
        PhyParams(sf=6)
    with pytest.raises(ValueError):
        PhyParams(bw_hz=0)
    with pytest.raises(ValueError):
        symbol(128, 7)
