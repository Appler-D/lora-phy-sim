"""LoRa chirp synthesis and dechirp-FFT demodulation.

Complex baseband with one sample per chip: a symbol carries ``2**sf`` chips,
the base up-chirp sweeps -BW/2 .. +BW/2 over the symbol, and symbol ``k`` is the
base chirp cyclically advanced by ``k`` chips. Dechirping with the conjugate
base chirp turns a symbol into a complex tone at bin ``k`` of an ``2**sf``-point FFT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class PhyParams:
    sf: int = 7
    bw_hz: float = 125_000.0

    def __post_init__(self) -> None:
        if not 7 <= self.sf <= 12:
            raise ValueError("sf must be 7..12")
        if self.bw_hz <= 0:
            raise ValueError("bw_hz must be positive")

    @property
    def chips(self) -> int:
        """Chips per symbol (also the FFT size)."""
        return 2**self.sf

    @property
    def symbol_s(self) -> float:
        return self.chips / self.bw_hz

    @property
    def chip_rate_hz(self) -> float:
        return self.bw_hz

    @property
    def processing_gain_db(self) -> float:
        """Energy gain of the dechirp-FFT over the raw sample."""
        return 10.0 * np.log10(self.chips)


def upchirp(sf: int) -> np.ndarray:
    """Base up-chirp with unit magnitude and one sample per chip."""
    n = 2**sf
    idx = np.arange(n)
    return np.exp(1j * np.pi * idx * (idx - n) / n)


def symbol(k: int, sf: int) -> np.ndarray:
    """Waveform of symbol ``k`` in ``[0, 2**sf)``."""
    n = 2**sf
    if not 0 <= k < n:
        raise ValueError(f"symbol must be in 0..{n - 1}")
    return np.roll(upchirp(sf), -k)


def symbols_waveform(values: np.ndarray, sf: int) -> np.ndarray:
    """Concatenate the waveforms of consecutive symbols."""
    return np.concatenate([symbol(int(k), sf) for k in values])


def dechirp_fft(samples: np.ndarray, sf: int) -> np.ndarray:
    """Dechirp one symbol-length window and return its unnormalised FFT."""
    return np.fft.fft(samples * np.conj(upchirp(sf)))


def demodulate(samples: np.ndarray, sf: int) -> int:
    """Decide the symbol index from one symbol-length window."""
    spectrum = dechirp_fft(samples, sf)
    return int(np.argmax(np.abs(spectrum) ** 2))


def demodulate_batch(frames: np.ndarray, sf: int) -> np.ndarray:
    """Demodulate many symbol windows at once; `frames` has shape (symbols, chips)."""
    base = np.conj(upchirp(sf))
    spectra = np.fft.fft(frames * base, axis=1)
    return np.argmax(np.abs(spectra) ** 2, axis=1)
