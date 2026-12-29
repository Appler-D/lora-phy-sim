from __future__ import annotations

from lora_phy.measure import sweep_ser, symbol_errors


def test_no_errors_well_above_threshold() -> None:
    assert symbol_errors(7, -4.0, symbols=200, seed=1).errors == 0
    assert symbol_errors(12, -20.0, symbols=200, seed=1).errors == 0


def test_most_symbols_fail_far_below_threshold() -> None:
    assert symbol_errors(7, -20.0, symbols=200, seed=1).ser > 0.5
    assert symbol_errors(9, -26.0, symbols=200, seed=1).ser > 0.5


def test_higher_sf_demodulates_at_lower_snr() -> None:
    sf7 = symbol_errors(7, -24.0, symbols=200, seed=1).ser
    sf12 = symbol_errors(12, -24.0, symbols=200, seed=1).ser
    assert sf7 > 0.9
    assert sf12 < 0.2


def test_same_seed_gives_same_errors() -> None:
    first = symbol_errors(9, -18.0, symbols=100, seed=5)
    second = symbol_errors(9, -18.0, symbols=100, seed=5)
    assert first == second


def test_result_fields() -> None:
    result = symbol_errors(7, 0.0, symbols=50, seed=1)
    assert result.sf == 7
    assert result.symbols == 50
    assert result.errors == 0
    assert result.ser == 0.0
    assert result.as_dict()["ser"] == 0.0


def test_sweep_ser_rows() -> None:
    rows = sweep_ser(sf_values=(7,), snrs_db=(-20.0, 0.0), symbols=50, seed=1)
    assert [row["snr_db"] for row in rows] == [-20.0, 0.0]
    assert rows[0]["errors"] > rows[1]["errors"]
