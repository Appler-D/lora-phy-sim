"""Additive white Gaussian noise channel for complex baseband samples."""

from __future__ import annotations

import numpy as np


def noise_variance(snr_db: float) -> float:
    """Total complex noise variance for unit-power signal samples."""
    return 10.0 ** (-snr_db / 10.0)


def awgn(samples: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex Gaussian noise so that signal power / noise power = ``snr_db``.

    Samples have unit magnitude, so the signal power is 1 and the total noise
    variance per sample is ``10**(-snr_db/10)`` (half in I, half in Q).
    """
    sigma = np.sqrt(noise_variance(snr_db) / 2.0)
    noise = rng.normal(0.0, sigma, size=samples.shape) + 1j * rng.normal(
        0.0, sigma, size=samples.shape
    )
    return samples + noise
