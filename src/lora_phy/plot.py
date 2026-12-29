"""Figures for the docs: SER versus SNR, block error rate versus SNR, chirp time-frequency view.

All figures use the Agg backend and English labels so they render identically on
Windows and on CI. Colors follow the Okabe-Ito palette so the curves stay
distinguishable in greyscale prints.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from lora_phy.chirp import PhyParams, dechirp_fft, symbol

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]


def _read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _style_axes(axes: plt.Axes, *, xlabel: str, ylabel: str, title: str) -> None:
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.set_title(title, fontsize=11)
    axes.grid(True, which="both", linewidth=0.4, alpha=0.5)
    axes.spines[["top", "right"]].set_visible(False)


ZERO_FLOOR = 1e-3  # where "no errors observed" is drawn on the log axis


def _floor_positive(values: list[float]) -> list[float]:
    """Draw zero-error points at `ZERO_FLOOR`, the bottom of the log axis."""
    return [value if value > 0.0 else ZERO_FLOOR for value in values]


def plot_ser(
    csv_path: str | Path, out_png: str | Path, *, title: str = "Symbol error rate"
) -> Path:
    """SER versus SNR, one curve per SF, drawn from a `lora-phy sweep` CSV."""
    rows = _read_rows(csv_path)
    series: dict[int, tuple[list[float], list[float]]] = {}
    for row in rows:
        snrs, sers = series.setdefault(int(row["sf"]), ([], []))
        snrs.append(float(row["snr_db"]))
        sers.append(float(row["ser"]))
    figure, axes = plt.subplots(figsize=(5.2, 3.6), dpi=160)
    for index, (sf, (snrs, sers)) in enumerate(sorted(series.items())):
        axes.semilogy(
            snrs,
            _floor_positive(sers),
            marker="o",
            markersize=3,
            linewidth=1.4,
            color=OKABE_ITO[index % len(OKABE_ITO)],
            label=f"SF{sf}",
        )
    _style_axes(axes, xlabel="SNR (dB)", ylabel="symbol error rate", title=title)
    axes.set_ylim(ZERO_FLOOR, 1.5)
    axes.set_xticks(sorted({float(v) for s, _ in series.values() for v in s}))
    axes.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)
    return out


def plot_bler(
    csv_path: str | Path, out_png: str | Path, *, title: str = "Block error rate"
) -> Path:
    """Block error rate versus SNR for each coding rate, from a `lora-phy coding` CSV."""
    rows = _read_rows(csv_path)
    labels = {0: "uncoded", 1: "CR 4/5", 2: "CR 4/6", 3: "CR 4/7", 4: "CR 4/8"}
    series: dict[int, tuple[list[float], list[float]]] = {}
    for row in rows:
        snrs, rates = series.setdefault(int(row["cr"]), ([], []))
        snrs.append(float(row["snr_db"]))
        rates.append(float(row["block_error_rate"]))
    figure, axes = plt.subplots(figsize=(5.2, 3.6), dpi=160)
    for index, (cr, (snrs, rates)) in enumerate(sorted(series.items())):
        axes.semilogy(
            snrs,
            _floor_positive(rates),
            marker="o",
            markersize=3,
            linewidth=1.4,
            color=OKABE_ITO[index % len(OKABE_ITO)],
            label=labels.get(cr, f"CR {cr}"),
        )
    _style_axes(axes, xlabel="SNR (dB)", ylabel="block error rate", title=title)
    axes.set_ylim(ZERO_FLOOR, 1.5)
    axes.set_xticks(sorted({float(v) for s, _ in series.values() for v in s}))
    axes.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)
    return out


def plot_chirp(sf: int, out_png: str | Path, *, symbol_value: int | None = None) -> Path:
    """Time-frequency view of one symbol (STFT) and its dechirped spectrum."""
    params = PhyParams(sf=sf)
    n = params.chips
    value = symbol_value if symbol_value is not None else n // 3
    wave = symbol(value, sf)
    window = max(4, n // 16)
    steps = np.arange(0, n - window + 1, max(1, window // 4))
    spectrogram = np.array(
        [
            np.abs(np.fft.fftshift(np.fft.fft(wave[s : s + window] * np.hanning(window))))
            for s in steps
        ]
    )
    spectrogram = spectrogram[:, window // 4 : -(window // 4)]
    spectrum = np.abs(dechirp_fft(wave, sf)) ** 2

    figure, (time_axes, freq_axes) = plt.subplots(1, 2, figsize=(8.0, 3.3), dpi=160)
    time_axes.imshow(
        20.0 * np.log10(spectrogram.T + 1e-12),
        aspect="auto",
        origin="lower",
        extent=[0, params.symbol_s * 1e3, -0.5, 0.5],
        cmap="magma",
    )
    _style_axes(
        time_axes,
        xlabel="time (ms)",
        ylabel="frequency (normalised)",
        title=f"SF{sf} symbol {value}: STFT",
    )
    freq_axes.plot(np.arange(n), spectrum / spectrum.max(), linewidth=1.0, color=OKABE_ITO[0])
    _style_axes(
        freq_axes,
        xlabel="FFT bin index",
        ylabel="normalised power",
        title=f"dechirped spectrum (peak at bin {value})",
    )
    freq_axes.set_xlim(0, n - 1)
    freq_axes.set_xticks([0, n // 4, n // 2, 3 * n // 4, n - 1])
    figure.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)
    return out


def plot_preamble(stream: np.ndarray, sf: int, frame_start: int, out_png: str | Path) -> Path:
    """Bin-0 share along the aligned grid, showing the preamble run before the frame data."""
    from lora_phy.sync import bin_share, preamble_bin

    star = preamble_bin(stream, sf)
    share = bin_share(stream, sf, star)[(-star) % 2**sf]
    figure, axes = plt.subplots(figsize=(5.2, 3.6), dpi=160)
    axes.plot(
        np.arange(len(share)), share, marker="o", markersize=3, linewidth=1.2, color=OKABE_ITO[0]
    )
    axes.axvline(
        frame_start / 2**sf, color=OKABE_ITO[3], linestyle="--", linewidth=1.0, label="frame start"
    )
    _style_axes(
        axes,
        xlabel="window index on aligned grid",
        ylabel="energy share in preamble bin",
        title="Preamble detection",
    )
    axes.set_ylim(0, 1.05)
    axes.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)
    return out
