"""Symbol error rate measurements over AWGN."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from lora_phy.channel import awgn
from lora_phy.chirp import demodulate_batch, upchirp


@dataclass(frozen=True, slots=True)
class SerResult:
    sf: int
    snr_db: float
    symbols: int
    errors: int

    @property
    def ser(self) -> float:
        return self.errors / self.symbols if self.symbols else 0.0

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ser"] = round(self.ser, 6)
        return data


def symbol_errors(sf: int, snr_db: float, *, symbols: int, seed: int = 1) -> SerResult:
    """Transmit random symbols over AWGN at one SNR and count demodulation errors."""
    if symbols <= 0:
        raise ValueError("symbols must be positive")
    rng = np.random.default_rng(seed)
    chips = 2**sf
    values = rng.integers(0, chips, size=symbols)
    base = upchirp(sf)
    frames = base[(np.arange(chips)[None, :] + values[:, None]) % chips]
    received = awgn(frames, snr_db, rng)
    decided = demodulate_batch(received, sf)
    errors = int(np.count_nonzero(decided != values))
    return SerResult(sf=sf, snr_db=float(snr_db), symbols=symbols, errors=errors)


def sweep_ser(
    sf_values: Iterable[int] = (7, 9, 12),
    snrs_db: Iterable[float] = tuple(float(v) for v in range(-24, 1, 2)),
    *,
    symbols: int = 200,
    seed: int = 1,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sf in sf_values:
        for snr_db in snrs_db:
            rows.append(symbol_errors(sf, snr_db, symbols=symbols, seed=seed).as_dict())
    return rows
