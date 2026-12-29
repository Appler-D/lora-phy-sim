"""Assemble a LoRa frame and demodulate it from a sample stream."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lora_phy.chirp import demodulate, demodulate_batch, symbols_waveform, upchirp
from lora_phy.sync import (
    DEFAULT_PREAMBLE,
    SFD_SYMBOLS,
    SYNC_SYMBOLS,
    SyncError,
    SyncResult,
    dechirp_stream,
    find_preamble,
)

# Private network sync word (LoRaWAN uses 0x34). Only the nibble-to-symbol mapping
# below is implemented; the receiver does not decode the sync word.
DEFAULT_SYNC_WORD = 0x12


def sync_symbols(sync_word: int, sf: int) -> tuple[int, int]:
    """Map the two nibbles of the sync word linearly onto symbol values."""
    if not 0 <= sync_word <= 0xFF:
        raise ValueError("sync_word must be a byte")
    n = 2**sf
    return ((sync_word >> 4) * n) // 16, ((sync_word & 0x0F) * n) // 16


def build_frame(
    symbols: np.ndarray,
    sf: int,
    *,
    n_preamble: int = DEFAULT_PREAMBLE,
    sync_word: int = DEFAULT_SYNC_WORD,
) -> np.ndarray:
    """Preamble up-chirps, sync-word symbols, SFD down-chirps, then data symbols."""
    n = 2**sf
    up = upchirp(sf)
    down = np.conj(up)
    sync = symbols_waveform(np.array(sync_symbols(sync_word, sf)), sf)
    sfd = np.concatenate([down, down, down[: n // 4]])
    return np.concatenate([np.tile(up, n_preamble), sync, sfd, symbols_waveform(symbols, sf)])


def frame_length_samples(n_symbols: int, sf: int, *, n_preamble: int = DEFAULT_PREAMBLE) -> int:
    n = 2**sf
    overhead = n_preamble + SYNC_SYMBOLS + SFD_SYMBOLS
    return round(overhead * n) + n_symbols * n


@dataclass(frozen=True, slots=True)
class CfoEstimate:
    integer_bins: int
    fractional_bins: float

    @property
    def offset_bins(self) -> float:
        return self.integer_bins + self.fractional_bins

    def as_dict(self) -> dict[str, float | int]:
        return {
            "integer_bins": self.integer_bins,
            "fractional_bins": round(self.fractional_bins, 4),
            "offset_bins": round(self.offset_bins, 4),
        }


def _wrap_half(value: float) -> float:
    return (value + 0.5) % 1.0 - 0.5


def estimate_cfo(
    stream: np.ndarray,
    sf: int,
    sync: SyncResult,
    *,
    sync_word: int = DEFAULT_SYNC_WORD,
    n_preamble: int = DEFAULT_PREAMBLE,
) -> CfoEstimate:
    """Estimate the carrier frequency offset in FFT bins after synchronisation.

    The integer part comes from the two known sync-word symbols: their decoded
    values are shifted by the same number of bins as everything else. The
    fractional part comes from the phase advance of the dechirped preamble tone
    between consecutive samples, which measures its frequency to a fraction of a bin.
    """
    n = 2**sf
    known = sync_symbols(sync_word, sf)
    grid_start = sync.frame_start + n_preamble * n
    shifts = []
    for index in range(SYNC_SYMBOLS):
        window = stream[grid_start + index * n : grid_start + (index + 1) * n]
        shifts.append((demodulate(window, sf) - known[index]) % n)
    if shifts[0] == shifts[1]:
        integer = shifts[0]
    else:  # one sync symbol decoded wrongly: keep the smaller shift
        integer = min(shifts, key=lambda value: min(value, n - value))
    # A tone at bin b + f advances its phase by 2*pi*(b + f) per window, which
    # modulo 2*pi leaves only the fractional part: the phase difference of the
    # preamble bin between consecutive windows measures f with the FFT's gain.
    y = dechirp_stream(stream, sf)
    windows = y[sync.frame_start : sync.frame_start + n_preamble * n].reshape(n_preamble, n)
    spectra = np.fft.fft(windows, axis=1)[:, sync.preamble_bin]
    advance = spectra[1:] * np.conj(spectra[:-1])
    fractional = float(np.angle(np.mean(advance)) / (2.0 * np.pi))
    return CfoEstimate(integer_bins=integer, fractional_bins=fractional)


def demodulate_stream(
    stream: np.ndarray,
    sf: int,
    n_symbols: int,
    *,
    n_preamble: int = DEFAULT_PREAMBLE,
    sync_word: int = DEFAULT_SYNC_WORD,
    compensate_cfo: bool = False,
) -> tuple[SyncResult, np.ndarray, CfoEstimate | None]:
    """Synchronise, optionally compensate a carrier frequency offset, then demodulate.

    With `compensate_cfo` the stream is de-rotated by the fractional offset, the data
    windows are re-timed by the integer offset, and the integer offset is removed
    from every decoded symbol value.
    """
    sync = find_preamble(stream, sf, n_preamble=n_preamble)
    n = 2**sf
    start = sync.data_start
    if start + n_symbols * n > len(stream):
        raise SyncError("stream ends before the last data symbol")
    if not compensate_cfo:
        frames = stream[start : start + n_symbols * n].reshape(n_symbols, n)
        return sync, demodulate_batch(frames, sf), None
    estimate = estimate_cfo(stream, sf, sync, sync_word=sync_word, n_preamble=n_preamble)
    # The window-to-window phase difference is only known modulo one bin, so the
    # offset is either f or f - sign(f); the sync word tells the two apart.
    known = sync_symbols(sync_word, sf)
    grid = np.arange(len(stream))
    candidates = [estimate.fractional_bins]
    if abs(estimate.fractional_bins) > 0.25:
        candidates.append(estimate.fractional_bins - np.sign(estimate.fractional_bins))

    def sync_matches(fractional: float) -> tuple[np.ndarray, int]:
        corrected = stream * np.exp(-2j * np.pi * fractional * grid / n)
        sync_start = sync.frame_start + n_preamble * n
        matches = 0
        for index in range(SYNC_SYMBOLS):
            window = corrected[sync_start + index * n : sync_start + (index + 1) * n]
            matches += demodulate(window, sf) == known[index]
        return corrected, matches

    best_fractional, best_corrected, best_matches = None, None, -1
    for fractional in candidates:
        corrected, matches = sync_matches(fractional)
        if matches > best_matches:
            best_fractional, best_corrected, best_matches = fractional, corrected, matches
    estimate = CfoEstimate(estimate.integer_bins, best_fractional)
    start += estimate.integer_bins
    if start + n_symbols * n > len(best_corrected):
        raise SyncError("stream ends before the last data symbol after re-timing")
    frames = best_corrected[start : start + n_symbols * n].reshape(n_symbols, n)
    decoded = (demodulate_batch(frames, sf) - estimate.integer_bins) % n
    return sync, decoded, estimate
