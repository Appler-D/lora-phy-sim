from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lora_phy.cli import main
from lora_phy.frame import build_frame
from lora_phy.plot import (
    ZERO_FLOOR,
    _floor_positive,
    plot_bler,
    plot_chirp,
    plot_preamble,
    plot_ser,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _assert_png(path: Path) -> None:
    assert path.read_bytes()[:8] == PNG_SIGNATURE
    assert path.stat().st_size > 5_000


def test_zero_errors_are_drawn_at_the_axis_floor() -> None:
    assert _floor_positive([0.0, 0.5, 0.0]) == [ZERO_FLOOR, 0.5, ZERO_FLOOR]


def test_ser_plot_from_sweep_csv(tmp_path: Path) -> None:
    csv = tmp_path / "ser.csv"
    csv.write_text(
        "sf,snr_db,symbols,errors,ser\n7,-16,300,206,0.687\n7,-10,300,8,0.027\n7,-8,300,0,0.0\n12,-28,300,192,0.64\n12,-22,300,0,0.0\n",
        encoding="utf-8",
    )
    _assert_png(plot_ser(csv, tmp_path / "ser.png"))


def test_bler_plot_from_coding_csv(tmp_path: Path) -> None:
    csv = tmp_path / "coding.csv"
    csv.write_text(
        "sf,cr,snr_db,blocks,symbols_per_block,data_bits,block_errors,bit_errors,corrected,failed,block_error_rate,ber\n"
        "7,0,-10,100,4,2800,19,69,0,0,0.19,0.02464\n7,3,-10,100,7,2800,1,2,106,0,0.01,0.00071\n7,3,-8,100,7,2800,0,0,3,0,0.0,0.0\n",
        encoding="utf-8",
    )
    _assert_png(plot_bler(csv, tmp_path / "bler.png"))


def test_chirp_plot(tmp_path: Path) -> None:
    _assert_png(plot_chirp(7, tmp_path / "chirp.png", symbol_value=42))


def test_preamble_plot(tmp_path: Path) -> None:
    frame = build_frame(np.arange(8), 7)
    stream = np.concatenate([np.zeros(300), frame, np.zeros(256)])
    _assert_png(plot_preamble(stream, 7, frame_start=300, out_png=tmp_path / "preamble.png"))


def test_cli_plot(tmp_path: Path, capsys) -> None:
    csv = tmp_path / "ser.csv"
    csv.write_text("sf,snr_db,symbols,errors,ser\n7,-10,300,8,0.027\n", encoding="utf-8")
    out_dir = tmp_path / "assets"
    assert main(["plot", "--ser", str(csv), "--chirp-sf", "7", "--out-dir", str(out_dir)]) == 0
    assert (out_dir / "ser_vs_snr.png").exists()
    assert (out_dir / "chirp_sf7.png").exists()
    assert main(["plot", "--out-dir", str(out_dir)]) == 1
