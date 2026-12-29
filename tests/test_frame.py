from __future__ import annotations

import numpy as np
import pytest

from lora_phy.channel import awgn
from lora_phy.frame import (
    build_frame,
    demodulate_stream,
    frame_length_samples,
    sync_symbols,
)


def test_sync_symbols_map_nibbles_linearly() -> None:
    assert sync_symbols(0x12, 7) == (8, 16)
    assert sync_symbols(0x34, 8) == (48, 64)
    assert sync_symbols(0xFF, 12) == (3840, 3840)
    with pytest.raises(ValueError):
        sync_symbols(0x100, 7)


def test_frame_length() -> None:
    # 8 preamble + 2 sync + 2.25 SFD + 8 data symbols = 20.25 symbols
    assert frame_length_samples(8, 7) == int(20.25 * 128)
    frame = build_frame(np.arange(8), 7)
    assert len(frame) == frame_length_samples(8, 7)


@pytest.mark.parametrize("sf", [7, 10])
def test_demodulate_stream_noiseless(sf: int) -> None:
    n = 2**sf
    symbols = np.random.default_rng(4).integers(0, n, size=10)
    frame = build_frame(symbols, sf)
    for pad in (0, 1, n // 3, 3 * n + 11):
        stream = np.concatenate([np.zeros(pad), frame, np.zeros(2 * n)])
        sync, decoded, cfo = demodulate_stream(stream, sf, 10)
        assert sync.frame_start == pad
        assert cfo is None
        assert np.array_equal(decoded, symbols)


@pytest.mark.parametrize(("sf", "snr_db"), [(7, -10.0), (9, -14.0), (12, -18.0)])
def test_demodulate_stream_in_awgn(sf: int, snr_db: float) -> None:
    n = 2**sf
    symbols = np.random.default_rng(5).integers(0, n, size=8)
    stream = np.concatenate([np.zeros(2 * n), build_frame(symbols, sf), np.zeros(2 * n)])
    noisy = awgn(stream, snr_db, np.random.default_rng(6))
    sync, decoded, _ = demodulate_stream(noisy, sf, 8)
    assert sync.frame_start == 2 * n
    assert np.array_equal(decoded, symbols)


def test_stream_too_short_for_data_raises() -> None:
    from lora_phy.sync import SyncError

    symbols = np.arange(8)
    frame = build_frame(symbols, 7)
    with pytest.raises(SyncError):
        demodulate_stream(frame[: frame_length_samples(8, 7) - 1], 7, 8)
