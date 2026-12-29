"""Frame synchronisation: find the preamble and the first data symbol in a sample stream.

A LoRa frame is `n_preamble` identical up-chirps followed by 2 sync-word symbols,
2.25 down-chirps of SFD and the data symbols. The stream is dechirped with the
base up-chirp repeated on a fixed grid. A preamble window of N samples is then a
pure tone whose bin depends only on the frame start modulo N, not on where the
window sits, so the detector works in two steps:

1. On the offset-0 grid, every full window is transformed; the bins of the windows
   with a clear peak vote, and the preamble wins because its bin repeats while
   data symbols scatter their votes over random bins.
2. The preamble tone sits in bin ``(-frame_start) mod N``, so the vote already
   fixes which window grid is aligned to the frame. The energy in that bin is
   accumulated along the grid with a running sum and the preamble is the run of
   ``n_preamble`` consecutive windows with the highest mean share of energy.

The share of window energy in one bin is scale free: noise alone leaves about
``1/N`` of a window's energy in each bin, so a run counts as a preamble only when
its mean share in the voted bin beats ``1/N`` by a configurable factor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lora_phy.chirp import upchirp

SYNC_SYMBOLS = 2
SFD_SYMBOLS = 2.25
DEFAULT_PREAMBLE = 8


class SyncError(ValueError):
    """Raised when no preamble run stands out enough."""


@dataclass(frozen=True, slots=True)
class SyncResult:
    frame_start: int
    data_start: int
    preamble_bin: int
    ratio: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "frame_start": self.frame_start,
            "data_start": self.data_start,
            "preamble_bin": self.preamble_bin,
            "ratio": round(self.ratio, 3),
        }


def dechirp_stream(stream: np.ndarray, sf: int) -> np.ndarray:
    """Multiply the stream by the conjugate base up-chirp repeated on a fixed grid."""
    n = 2**sf
    base = np.conj(upchirp(sf))
    return stream * np.tile(base, len(stream) // n + 1)[: len(stream)]


def _window_sums(values: np.ndarray, n: int) -> np.ndarray:
    """Sums of every length-n window at start offsets 0..n-1; shape (n, windows)."""
    cumulative = np.concatenate([np.zeros(1, dtype=values.dtype), np.cumsum(values)])
    windows = (len(values) - n + 1) // n
    if windows <= 0:
        return np.zeros((n, 0), dtype=values.dtype)
    starts = np.arange(n)[:, None] + n * np.arange(windows)[None, :]
    return cumulative[starts + n] - cumulative[starts]


def _shares(powers: np.ndarray, energies: np.ndarray, n: int) -> np.ndarray:
    total = n * energies
    return np.where(total > 0.0, powers / np.where(total > 0.0, total, 1.0), 0.0)


def preamble_bin(stream: np.ndarray, sf: int) -> int:
    """Bin of the preamble tones, voted by the offset-0 windows with a clear peak.

    Every symbol window is a clean tone at high SNR, so the preamble is not the
    windows with the largest share but the bin that repeats: data symbols spread
    their votes over random bins while the preamble votes for one bin eight times.
    Noise alone puts about 1/N of its energy in a bin, so a peak needs 3/N to vote.
    """
    n = 2**sf
    y = dechirp_stream(stream, sf)
    count = len(y) // n
    if count == 0:
        raise SyncError("stream shorter than one symbol")
    windows = y[: count * n].reshape(count, n)
    spectra = np.abs(np.fft.fft(windows, axis=1)) ** 2
    energies = np.sum(np.abs(windows) ** 2, axis=1)
    shares = _shares(spectra.max(axis=1), energies, n)
    bins = spectra.argmax(axis=1)
    clear = shares >= 3.0 / n
    if not clear.any():
        raise SyncError("no window has a clear spectral peak")
    votes = np.bincount(bins[clear], minlength=n)
    return int(np.argmax(votes))


def bin_share(stream: np.ndarray, sf: int, preamble_bin: int) -> np.ndarray:
    """Share of each window's energy in `preamble_bin`; shape (N, windows)."""
    n = 2**sf
    y = dechirp_stream(stream, sf)
    z = y * np.exp(-2j * np.pi * preamble_bin * np.arange(len(y)) / n)
    powers = np.abs(_window_sums(z, n)) ** 2
    energies = _window_sums(np.abs(y) ** 2, n)
    return _shares(powers, energies, n)


def find_preamble(
    stream: np.ndarray,
    sf: int,
    *,
    n_preamble: int = DEFAULT_PREAMBLE,
    min_ratio: float = 4.0,
) -> SyncResult:
    """Locate the frame start; raises SyncError if the best run is not distinctive."""
    if n_preamble <= 0:
        raise ValueError("n_preamble must be positive")
    n = 2**sf
    star = preamble_bin(stream, sf)
    share = bin_share(stream, sf, star)
    if share.shape[1] < n_preamble:
        raise SyncError("stream shorter than one preamble")
    # The preamble tone sits in bin (-frame_start) mod N, so the bin fixes which
    # window grid is aligned to the frame; only the position along it is unknown.
    delta = (-star) % n
    row = share[delta]
    run = np.concatenate([[0.0], np.cumsum(row)])
    run_mean = (run[n_preamble:] - run[:-n_preamble]) / n_preamble
    index = int(np.argmax(run_mean))
    # Noise alone leaves about 1/N of a window's energy in any one bin; a real
    # preamble run must beat that by `min_ratio`. For eight noise-only windows the
    # probability of exceeding 4/N is about 1e-7.
    ratio = n * float(run_mean[index])
    if ratio < min_ratio:
        raise SyncError(f"best preamble run only {ratio:.2f}x the noise level")
    frame_start = delta + index * n
    overhead = n_preamble * n + round((SYNC_SYMBOLS + SFD_SYMBOLS) * n)
    return SyncResult(
        frame_start=frame_start,
        data_start=frame_start + overhead,
        preamble_bin=star,
        ratio=ratio,
    )
