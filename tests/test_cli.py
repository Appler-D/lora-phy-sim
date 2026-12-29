from __future__ import annotations

import json
from pathlib import Path

from lora_phy.cli import main


def test_demod_json_reports_symbol(capsys) -> None:
    assert main(["demod", "--sf", "7", "--snr", "10", "--seed", "0", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sf"] == 7
    assert payload["correct"] is True
    assert 0 <= payload["sent"] < 128
    assert payload["processing_gain_db"] == 21.07


def test_sweep_writes_csv_and_summary(tmp_path: Path, capsys) -> None:
    out = tmp_path / "ser.csv"
    summary = tmp_path / "ser.json"
    code = main(
        [
            "sweep",
            "--sf",
            "7",
            "--snrs",
            "-20",
            "0",
            "--symbols",
            "20",
            "--out",
            str(out),
            "--summary",
            str(summary),
        ]
    )
    assert code == 0
    assert out.read_text(encoding="utf-8").startswith("sf,snr_db,symbols,errors,ser")
    rows = json.loads(summary.read_text(encoding="utf-8"))
    assert [row["snr_db"] for row in rows] == [-20.0, 0.0]
    assert rows[1]["errors"] == 0
    assert rows[0]["errors"] > rows[1]["errors"]
    assert "saved" in capsys.readouterr().out


def test_sync_json_roundtrip(capsys) -> None:
    assert (
        main(["sync", "--sf", "7", "--snr", "-10", "--symbols", "8", "--pad", "300", "--json"]) == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["frame_start"] == payload["true_frame_start"] == 300
    assert payload["symbol_errors"] == 0


def test_sync_reports_failure_at_very_low_snr(capsys) -> None:
    assert main(["sync", "--sf", "7", "--snr", "-30", "--pad", "0"]) == 1
    assert "sync failed" in capsys.readouterr().out


def test_coding_sweep_writes_csv(tmp_path: Path, capsys) -> None:
    out = tmp_path / "coding.csv"
    summary = tmp_path / "coding.json"
    code = main(
        [
            "coding",
            "--sf",
            "7",
            "--cr",
            "0",
            "3",
            "--snrs",
            "-10",
            "--blocks",
            "10",
            "--out",
            str(out),
            "--summary",
            str(summary),
        ]
    )
    assert code == 0
    assert out.read_text(encoding="utf-8").startswith("sf,cr,snr_db,blocks")
    rows = json.loads(summary.read_text(encoding="utf-8"))
    assert [row["cr"] for row in rows] == [0, 3]
    assert rows[1]["corrected"] >= rows[0]["corrected"]
    assert "CR4/7" in capsys.readouterr().out
