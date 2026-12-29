from __future__ import annotations

import numpy as np
import pytest

from lora_phy.channel import awgn, noise_variance
from lora_phy.chirp import symbol


def test_noise_variance_follows_snr() -> None:
    assert noise_variance(0.0) == pytest.approx(1.0)
    assert noise_variance(-10.0) == pytest.approx(10.0)
    assert noise_variance(10.0) == pytest.approx(0.1)
    assert noise_variance(20.0) == pytest.approx(0.01)


def test_awgn_noise_power_matches_snr() -> None:
    rng = np.random.default_rng(1)
    samples = np.zeros(200_000, dtype=complex)
    noisy = awgn(samples, 10.0, rng)
    assert np.mean(np.abs(noisy) ** 2) == pytest.approx(0.1, rel=0.02)


def test_awgn_keeps_signal_at_high_snr() -> None:
    rng = np.random.default_rng(2)
    clean = symbol(3, 7)
    noisy = awgn(clean, 40.0, rng)
    assert np.max(np.abs(noisy - clean)) < 0.1


def test_awgn_is_reproducible_with_seed() -> None:
    clean = symbol(5, 8)
    first = awgn(clean, -5.0, np.random.default_rng(7))
    second = awgn(clean, -5.0, np.random.default_rng(7))
    assert np.array_equal(first, second)
