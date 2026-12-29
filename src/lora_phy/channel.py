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


def apply_cfo(stream: np.ndarray, sf: int, offset_bins: float) -> np.ndarray:
    """Multiply by a complex exponential shifting the spectrum by `offset_bins` FFT bins."""
    n = 2**sf
    phase = 2.0 * np.pi * offset_bins * np.arange(len(stream)) / n
    return stream * np.exp(1j * phase)


def apply_sfo(stream: np.ndarray, ppm: float) -> np.ndarray:
    """Resample the stream as if the receiver clock runs at (1 + ppm * 1e-6) of the nominal rate."""
    if ppm == 0.0:
        return stream
    source = np.arange(len(stream)) * (1.0 + ppm * 1e-6)
    grid = np.arange(len(stream))
    real = np.interp(source, grid, stream.real)
    imag = np.interp(source, grid, stream.imag)
    return real + 1j * imag


def apply_two_path(
    stream: np.ndarray, delay_samples: int, gain: float, phase_rad: float = 0.0
) -> np.ndarray:
    """Add one echo with `gain` (relative) and `phase_rad` after `delay_samples` samples."""
    if delay_samples < 0:
        raise ValueError("delay_samples must be >= 0")
    echo = gain * np.exp(1j * phase_rad)
    if delay_samples == 0:
        return stream * (1.0 + echo)
    padded = np.concatenate([stream, np.zeros(delay_samples, dtype=stream.dtype)])
    delayed = np.concatenate([np.zeros(delay_samples, dtype=stream.dtype), stream])
    return (padded + echo * delayed)[: len(stream)]
