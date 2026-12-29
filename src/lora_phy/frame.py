"""Assemble a LoRa frame and demodulate it from a sample stream."""

from __future__ import annotations

import numpy as np

from lora_phy.chirp import demodulate_batch, symbols_waveform, upchirp
from lora_phy.sync import (
    DEFAULT_PREAMBLE,
    SFD_SYMBOLS,
    SYNC_SYMBOLS,
    SyncError,
    SyncResult,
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


def demodulate_stream(
    stream: np.ndarray,
    sf: int,
    n_symbols: int,
    *,
    n_preamble: int = DEFAULT_PREAMBLE,
) -> tuple[SyncResult, np.ndarray]:
    """Synchronise to the preamble, then demodulate `n_symbols` data symbols."""
    sync = find_preamble(stream, sf, n_preamble=n_preamble)
    n = 2**sf
    start = sync.data_start
    if start + n_symbols * n > len(stream):
        raise SyncError("stream ends before the last data symbol")
    frames = stream[start : start + n_symbols * n].reshape(n_symbols, n)
    return sync, demodulate_batch(frames, sf)
