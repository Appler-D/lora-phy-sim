"""Symbol and block error rate measurements over AWGN."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from lora_phy.channel import apply_cfo, apply_sfo, apply_two_path, awgn
from lora_phy.chirp import demodulate_batch, upchirp
from lora_phy.coding import decode_block, encode_block
from lora_phy.frame import build_frame, demodulate_stream
from lora_phy.sync import SyncError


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


@dataclass(frozen=True, slots=True)
class CodingResult:
    sf: int
    cr: int
    snr_db: float
    blocks: int
    symbols_per_block: int
    data_bits: int
    block_errors: int
    bit_errors: int
    corrected: int
    failed: int

    @property
    def block_error_rate(self) -> float:
        return self.block_errors / self.blocks if self.blocks else 0.0

    @property
    def ber(self) -> float:
        return self.bit_errors / self.data_bits if self.data_bits else 0.0

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["block_error_rate"] = round(self.block_error_rate, 6)
        data["ber"] = round(self.ber, 8)
        return data


def measure_coding(sf: int, cr: int, snr_db: float, *, blocks: int, seed: int = 1) -> CodingResult:
    """Send random nibble blocks through the coding chain and AWGN, count data errors.

    One block is `sf` nibbles; it becomes `4 + cr` symbols (4 for the uncoded
    baseline), so a block error means at least one data bit survived wrong after
    Gray demapping, deinterleaving and Hamming decoding.
    """
    if blocks <= 0:
        raise ValueError("blocks must be positive")
    rng = np.random.default_rng(seed)
    n = 2**sf
    base = upchirp(sf)
    block_errors = bit_errors = corrected = failed = 0
    data_bits = 4 * sf * blocks
    for _ in range(blocks):
        nibbles = rng.integers(0, 16, size=sf)
        symbols = encode_block(nibbles, sf, cr)
        frames = base[(np.arange(n)[None, :] + symbols[:, None]) % n]
        received = awgn(frames, snr_db, rng)
        decided = demodulate_batch(received, sf)
        decoded, corr, fail = decode_block(decided, sf, cr)
        corrected += corr
        failed += fail
        wrong = decoded != nibbles
        block_errors += int(np.any(wrong))
        bit_errors += sum(
            bin(int(a) ^ int(b)).count("1") for a, b in zip(decoded, nibbles, strict=True)
        )
    return CodingResult(
        sf=sf,
        cr=cr,
        snr_db=float(snr_db),
        blocks=blocks,
        symbols_per_block=4 + cr,
        data_bits=data_bits,
        block_errors=block_errors,
        bit_errors=bit_errors,
        corrected=corrected,
        failed=failed,
    )


def coding_sweep(
    sf: int = 7,
    cr_values: Iterable[int] = (0, 1, 2, 3, 4),
    snrs_db: Iterable[float] = tuple(float(v) for v in range(-14, -5, 2)),
    *,
    blocks: int = 100,
    seed: int = 1,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cr in cr_values:
        for snr_db in snrs_db:
            rows.append(measure_coding(sf, cr, snr_db, blocks=blocks, seed=seed).as_dict())
    return rows


@dataclass(frozen=True, slots=True)
class ImpairmentResult:
    kind: str
    sf: int
    snr_db: float
    value: float
    frames: int
    symbols: int
    errors_uncompensated: int
    errors_compensated: int

    @property
    def ser_uncompensated(self) -> float:
        return self.errors_uncompensated / self.symbols if self.symbols else 0.0

    @property
    def ser_compensated(self) -> float:
        return self.errors_compensated / self.symbols if self.symbols else 0.0

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ser_uncompensated"] = round(self.ser_uncompensated, 6)
        data["ser_compensated"] = round(self.ser_compensated, 6)
        return data


def _impair_frames(
    sf: int,
    snr_db: float,
    *,
    frames: int,
    symbols_per_frame: int,
    seed: int,
    impair: Callable[[np.ndarray], np.ndarray],
) -> tuple[int, int, int]:
    """Send whole frames through an impairment; return (symbols, raw errors, compensated errors)."""
    rng = np.random.default_rng(seed)
    n = 2**sf
    symbols = raw_errors = compensated_errors = 0
    for _ in range(frames):
        payload = rng.integers(0, n, size=symbols_per_frame)
        stream = np.concatenate([np.zeros(2 * n), build_frame(payload, sf), np.zeros(2 * n)])
        noisy = awgn(impair(stream), snr_db, rng)
        symbols += symbols_per_frame
        try:
            _, decoded, _ = demodulate_stream(noisy, sf, symbols_per_frame)
        except SyncError:
            raw_errors += symbols_per_frame
            compensated_errors += symbols_per_frame
            continue
        raw_errors += int(np.count_nonzero(decoded != payload))
        _, decoded, _ = demodulate_stream(noisy, sf, symbols_per_frame, compensate_cfo=True)
        compensated_errors += int(np.count_nonzero(decoded != payload))
    return symbols, raw_errors, compensated_errors


def cfo_sweep(
    sf: int = 7,
    snr_db: float = -8.0,
    offsets_bins: Iterable[float] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 8.0, 32.0),
    *,
    frames: int = 20,
    symbols_per_frame: int = 8,
    seed: int = 1,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for offset in offsets_bins:
        symbols, raw, comp = _impair_frames(
            sf,
            snr_db,
            frames=frames,
            symbols_per_frame=symbols_per_frame,
            seed=seed,
            impair=lambda stream, offset=offset: apply_cfo(stream, sf, offset),
        )
        rows.append(
            ImpairmentResult("cfo", sf, snr_db, float(offset), frames, symbols, raw, comp).as_dict()
        )
    return rows


def sfo_sweep(
    sf: int = 7,
    snr_db: float = -8.0,
    ppms: Iterable[float] = (0.0, 20.0, 50.0, 100.0, 200.0),
    *,
    frames: int = 20,
    symbols_per_frame: int = 8,
    seed: int = 1,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ppm in ppms:
        symbols, raw, _ = _impair_frames(
            sf,
            snr_db,
            frames=frames,
            symbols_per_frame=symbols_per_frame,
            seed=seed,
            impair=lambda stream, ppm=ppm: apply_sfo(stream, ppm),
        )
        rows.append(
            ImpairmentResult("sfo", sf, snr_db, float(ppm), frames, symbols, raw, raw).as_dict()
        )
    return rows


def multipath_sweep(
    sf: int = 7,
    snr_db: float = -8.0,
    delays_chips: Iterable[int] = (0, 1, 2, 4, 8, 16, 32, 64),
    *,
    gain: float = 0.5,
    frames: int = 20,
    symbols_per_frame: int = 8,
    seed: int = 1,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for delay in delays_chips:
        symbols, raw, _ = _impair_frames(
            sf,
            snr_db,
            frames=frames,
            symbols_per_frame=symbols_per_frame,
            seed=seed,
            impair=lambda stream, delay=delay: apply_two_path(stream, delay, gain),
        )
        rows.append(
            ImpairmentResult(
                "multipath", sf, snr_db, float(delay), frames, symbols, raw, raw
            ).as_dict()
        )
    return rows
