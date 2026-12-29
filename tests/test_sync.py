from __future__ import annotations

import numpy as np
import pytest

from lora_phy.channel import awgn
from lora_phy.chirp import upchirp
from lora_phy.sync import DEFAULT_PREAMBLE, SyncError, find_preamble, preamble_bin


def preamble_stream(sf: int, pad: int, n_preamble: int = DEFAULT_PREAMBLE) -> np.ndarray:
    n = 2**sf
    return np.concatenate([np.zeros(pad), np.tile(upchirp(sf), n_preamble), np.zeros(3 * n)])


@pytest.mark.parametrize("pad", [0, 1, 37, 127, 5 * 128 + 7])
def test_find_preamble_exact_start_at_any_offset(pad: int) -> None:
    result = find_preamble(preamble_stream(7, pad), 7)
    assert result.frame_start == pad
    assert result.preamble_bin == (-pad) % 128


def test_find_preamble_sf12() -> None:
    result = find_preamble(preamble_stream(12, 1365), 12)
    assert result.frame_start == 1365


def test_data_start_is_after_preamble_sync_and_sfd() -> None:
    result = find_preamble(preamble_stream(7, 0), 7)
    # 8 preamble + 2 sync + 2.25 SFD symbols = 12.25 * 128 samples
    assert result.data_start == int(12.25 * 128)


def test_preamble_bin_vote() -> None:
    assert preamble_bin(preamble_stream(9, 170), 9) == (-170) % 512


def test_noise_only_raises() -> None:
    noise = awgn(np.zeros(40 * 128), -10.0, np.random.default_rng(3))
    with pytest.raises(SyncError):
        find_preamble(noise, 7)


def test_sync_in_noise_sf12() -> None:
    noisy = awgn(preamble_stream(12, 8192), -15.0, np.random.default_rng(2))
    assert find_preamble(noisy, 12).frame_start == 8192


def test_short_stream_raises() -> None:
    with pytest.raises(SyncError):
        find_preamble(np.zeros(128), 7)


def test_bad_preamble_length() -> None:
    with pytest.raises(ValueError):
        find_preamble(preamble_stream(7, 0), 7, n_preamble=0)
