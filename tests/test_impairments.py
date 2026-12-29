from __future__ import annotations

import numpy as np
import pytest

from lora_phy.channel import apply_cfo, apply_sfo, apply_two_path, awgn
from lora_phy.chirp import demodulate, symbol
from lora_phy.cli import main
from lora_phy.frame import build_frame, demodulate_stream, estimate_cfo
from lora_phy.measure import cfo_sweep, multipath_sweep, sfo_sweep
from lora_phy.sync import find_preamble


def framed(payload: np.ndarray, sf: int, pad: int = 2) -> np.ndarray:
    n = 2**sf
    return np.concatenate([np.zeros(pad * n), build_frame(payload, sf), np.zeros(2 * n)])


def test_integer_cfo_shifts_symbol_by_that_many_bins() -> None:
    assert demodulate(apply_cfo(symbol(10, 7), 7, 1.0), 7) == 11
    assert demodulate(apply_cfo(symbol(10, 7), 7, -3.0), 7) == 7
    assert demodulate(apply_cfo(symbol(10, 7), 7, 0.5), 7) in (10, 11)


def test_integer_cfo_is_absorbed_by_frame_synchronisation() -> None:
    # A whole-bin offset is indistinguishable from a timing shift on a cyclic
    # chirp, so the synchroniser re-times the windows and the symbols decode.
    payload = np.arange(8)
    for offset in (1.0, 2.0, 8.0):
        stream = apply_cfo(framed(payload, 7), 7, offset)
        sync, decoded, _ = demodulate_stream(stream, 7, 8)
        assert np.array_equal(decoded, payload)
        # the detected frame start moved by the offset (mod N), not the payload
        assert (sync.frame_start - 2 * 128) % 128 == (-int(offset)) % 128


def test_fractional_cfo_estimate_and_compensation() -> None:
    payload = np.arange(8)
    for offset in (0.25, -0.4, 0.5):
        noisy = awgn(apply_cfo(framed(payload, 7), 7, offset), -8.0, np.random.default_rng(4))
        sync = find_preamble(noisy, 7)
        estimate = estimate_cfo(noisy, 7, sync)
        assert abs(estimate.fractional_bins - offset) < 0.06
        _, decoded, _ = demodulate_stream(noisy, 7, 8, compensate_cfo=True)
        assert np.array_equal(decoded, payload)


def test_half_bin_cfo_without_compensation_causes_errors() -> None:
    payload = np.arange(8)
    noisy = awgn(apply_cfo(framed(payload, 7), 7, 0.5), -8.0, np.random.default_rng(4))
    _, raw, estimate = demodulate_stream(noisy, 7, 8)
    assert estimate is None
    assert np.count_nonzero(raw != payload) > 0


def test_sfo_resampling_keeps_length_and_small_drift_decodes() -> None:
    wave = symbol(5, 7)
    assert len(apply_sfo(wave, 50.0)) == len(wave)
    assert np.array_equal(apply_sfo(wave, 0.0), wave)
    payload = np.arange(8)
    drifted = apply_sfo(framed(payload, 7), 20.0)
    _, decoded, _ = demodulate_stream(drifted, 7, 8)
    assert np.array_equal(decoded, payload)


def test_two_path_delay_zero_scales_and_delayed_echo_is_a_ghost_symbol() -> None:
    wave = symbol(10, 7)
    scaled = apply_two_path(wave, 0, 0.5)
    assert np.allclose(scaled, wave * 1.5)
    # an echo delayed by 4 chips only reaches the window from sample 4 on
    echo = apply_two_path(wave, 4, 1.0)
    assert np.allclose(echo[:4], wave[:4])
    assert np.allclose(echo[4:], wave[4:] + wave[:-4])
    with pytest.raises(ValueError):
        apply_two_path(wave, -1, 0.5)


def test_multipath_weaker_echo_is_harmless_and_sfo_drift_grows_errors() -> None:
    assert multipath_sweep(delays_chips=(0, 4), frames=5)[0]["ser_uncompensated"] < 0.1
    strong = sfo_sweep(ppms=(0.0, 400.0), frames=5)
    assert strong[1]["ser_uncompensated"] > strong[0]["ser_uncompensated"]


def test_cfo_sweep_compensation_improves_half_bin() -> None:
    rows = cfo_sweep(offsets_bins=(0.5,), frames=10)
    assert rows[0]["ser_compensated"] < rows[0]["ser_uncompensated"]


def test_cli_impair_writes_csv(tmp_path, capsys) -> None:
    out = tmp_path / "impair.csv"
    code = main(
        [
            "impair",
            "--kind",
            "cfo",
            "--values",
            "0",
            "0.5",
            "--frames",
            "3",
            "--out",
            str(out),
            "--summary",
            str(tmp_path / "impair.json"),
        ]
    )
    assert code == 0
    assert out.read_text(encoding="utf-8").startswith("kind,sf,snr_db,value")
    assert "SER raw" in capsys.readouterr().out


def test_cli_sync_reports_cfo(tmp_path, capsys) -> None:
    assert (
        main(
            [
                "sync",
                "--sf",
                "7",
                "--snr",
                "-8",
                "--cfo",
                "0.5",
                "--compensate",
                "--pad",
                "300",
                "--json",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert '"symbol_errors": 0' in out
    assert "cfo_estimate" in out
