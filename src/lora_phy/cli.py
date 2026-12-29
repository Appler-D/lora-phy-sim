"""Command line for LoRa PHY checks: demodulate a symbol, synchronise a frame, sweep SER."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lora_phy.channel import apply_cfo, awgn
from lora_phy.chirp import PhyParams, demodulate, symbol
from lora_phy.frame import build_frame, demodulate_stream
from lora_phy.measure import cfo_sweep, coding_sweep, multipath_sweep, sfo_sweep, sweep_ser
from lora_phy.sync import SyncError

SER_FIELDS = ["sf", "snr_db", "symbols", "errors", "ser"]
CODING_FIELDS = [
    "sf",
    "cr",
    "snr_db",
    "blocks",
    "symbols_per_block",
    "data_bits",
    "block_errors",
    "bit_errors",
    "corrected",
    "failed",
    "block_error_rate",
    "ber",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lora-phy", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demod = sub.add_parser("demod", help="send one random symbol through AWGN and decode it")
    demod.add_argument("--sf", type=int, default=7)
    demod.add_argument("--snr", type=float, default=0.0)
    demod.add_argument("--seed", type=int, default=0)
    demod.add_argument("--json", action="store_true")

    sync = sub.add_parser("sync", help="hide a random frame in noise, synchronise and decode it")
    sync.add_argument("--sf", type=int, default=7)
    sync.add_argument("--snr", type=float, default=-10.0)
    sync.add_argument("--symbols", type=int, default=8)
    sync.add_argument("--pad", type=int, default=-1, help="leading silence in samples; -1 = random")
    sync.add_argument("--cfo", type=float, default=0.0, help="carrier frequency offset in FFT bins")
    sync.add_argument(
        "--compensate", action="store_true", help="estimate and remove the frequency offset"
    )
    sync.add_argument("--seed", type=int, default=1)
    sync.add_argument("--json", action="store_true")

    coding = sub.add_parser(
        "coding", help="block and bit error rate of the coding chain versus SNR"
    )
    coding.add_argument("--sf", type=int, default=7)
    coding.add_argument("--cr", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="0 = uncoded")
    coding.add_argument("--snrs", nargs="+", type=float, default=[-14.0, -12.0, -10.0, -8.0])
    coding.add_argument("--blocks", type=int, default=100)
    coding.add_argument("--seed", type=int, default=1)
    coding.add_argument("--out", type=Path, default=Path("output/coding.csv"))
    coding.add_argument("--summary", type=Path, default=Path("output/coding.json"))

    plot = sub.add_parser(
        "plot", help="render figures from sweep / coding CSV files into docs/assets"
    )
    plot.add_argument("--ser", type=Path, help="CSV from `lora-phy sweep`")
    plot.add_argument("--coding", type=Path, help="CSV from `lora-phy coding`")
    plot.add_argument(
        "--chirp-sf", type=int, default=None, help="also draw a chirp time-frequency figure"
    )
    plot.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    impair = sub.add_parser(
        "impair", help="frame error rate under carrier offset, clock drift or multipath"
    )
    impair.add_argument("--kind", choices=["cfo", "sfo", "multipath"], default="cfo")
    impair.add_argument("--sf", type=int, default=7)
    impair.add_argument("--snr", type=float, default=-8.0)
    impair.add_argument(
        "--values",
        nargs="+",
        type=float,
        default=None,
        help="bins (cfo), ppm (sfo) or delay in chips (multipath)",
    )
    impair.add_argument("--gain", type=float, default=0.5, help="echo gain for multipath")
    impair.add_argument("--frames", type=int, default=20)
    impair.add_argument("--symbols", type=int, default=8)
    impair.add_argument("--seed", type=int, default=1)
    impair.add_argument("--out", type=Path, default=Path("output/impair.csv"))
    impair.add_argument("--summary", type=Path, default=Path("output/impair.json"))

    sweep = sub.add_parser("sweep", help="symbol error rate versus SNR")
    sweep.add_argument("--sf", nargs="+", type=int, default=[7, 9, 12])
    sweep.add_argument(
        "--snrs", nargs="+", type=float, default=[float(v) for v in range(-24, 1, 2)]
    )
    sweep.add_argument("--symbols", type=int, default=200)
    sweep.add_argument("--seed", type=int, default=1)
    sweep.add_argument("--out", type=Path, default=Path("output/ser.csv"))
    sweep.add_argument("--summary", type=Path, default=Path("output/ser.json"))
    return parser


def write_csv(rows: list[dict], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _cmd_demod(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    k = int(rng.integers(0, 2**args.sf))
    received = awgn(symbol(k, args.sf), args.snr, rng)
    decided = demodulate(received, args.sf)
    params = PhyParams(sf=args.sf)
    payload = {
        "sf": args.sf,
        "snr_db": args.snr,
        "sent": k,
        "decided": decided,
        "correct": decided == k,
        "symbol_ms": round(params.symbol_s * 1000.0, 3),
        "processing_gain_db": round(float(params.processing_gain_db), 2),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"SF{args.sf}  SNR {args.snr:+.1f} dB  sent {k:4d}  decided {decided:4d}  "
            f"{'ok' if decided == k else 'error'}  "
            f"(symbol {params.symbol_s * 1000.0:.2f} ms, "
            f"dechirp gain {params.processing_gain_db:.1f} dB)"
        )
    return 0


def _cmd_coding(args: argparse.Namespace) -> int:
    rows = coding_sweep(args.sf, args.cr, args.snrs, blocks=args.blocks, seed=args.seed)
    output_csv = Path(args.out)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CODING_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    output = Path(args.summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        label = "uncoded" if row["cr"] == 0 else f"CR4/{4 + row['cr']}"
        print(
            f"SF{row['sf']} {label:>7}  SNR {row['snr_db']:+6.1f} dB  "
            f"BLER {row['block_error_rate']:.3f}  BER {row['ber']:.5f}  "
            f"(corrected {row['corrected']}, failed {row['failed']})"
        )
    print(f"saved {args.out} and {args.summary}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    try:
        from lora_phy import plot
    except ImportError as error:  # pragma: no cover - depends on optional extra
        print(f'plotting needs the optional extra: pip install -e ".[plots]" ({error})')
        return 1
    written: list[Path] = []
    if args.ser is not None:
        written.append(plot.plot_ser(args.ser, args.out_dir / "ser_vs_snr.png"))
    if args.coding is not None:
        written.append(plot.plot_bler(args.coding, args.out_dir / "bler_vs_snr.png"))
    if args.chirp_sf is not None:
        written.append(
            plot.plot_chirp(args.chirp_sf, args.out_dir / f"chirp_sf{args.chirp_sf}.png")
        )
    if not written:
        print("nothing to plot: pass --ser, --coding or --chirp-sf")
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


IMPAIRMENT_FIELDS = [
    "kind",
    "sf",
    "snr_db",
    "value",
    "frames",
    "symbols",
    "errors_uncompensated",
    "errors_compensated",
    "ser_uncompensated",
    "ser_compensated",
]


def _cmd_impair(args: argparse.Namespace) -> int:
    if args.kind == "cfo":
        rows = cfo_sweep(
            args.sf,
            args.snr,
            args.values or (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 8.0, 32.0),
            frames=args.frames,
            symbols_per_frame=args.symbols,
            seed=args.seed,
        )
        unit = "bins"
    elif args.kind == "sfo":
        rows = sfo_sweep(
            args.sf,
            args.snr,
            args.values or (0.0, 20.0, 50.0, 100.0, 200.0),
            frames=args.frames,
            symbols_per_frame=args.symbols,
            seed=args.seed,
        )
        unit = "ppm"
    else:
        rows = multipath_sweep(
            args.sf,
            args.snr,
            args.values or (0, 1, 2, 4, 8, 16, 32, 64),
            gain=args.gain,
            frames=args.frames,
            symbols_per_frame=args.symbols,
            seed=args.seed,
        )
        unit = "chips"
    output_csv = Path(args.out)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=IMPAIRMENT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    output = Path(args.summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print(
            f"SF{row['sf']} {row['kind']:>9} {row['value']:+8.3f} {unit:<5} "
            f"SNR {row['snr_db']:+5.1f} dB  SER raw {row['ser_uncompensated']:.3f}  "
            f"compensated {row['ser_compensated']:.3f}"
        )
    print(f"saved {args.out} and {args.summary}")
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    rows = sweep_ser(args.sf, args.snrs, symbols=args.symbols, seed=args.seed)
    write_csv(rows, args.out)
    output = Path(args.summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print(
            f"SF{row['sf']:<3} SNR {row['snr_db']:+6.1f} dB  SER {row['ser']:.3f}  "
            f"({row['errors']}/{row['symbols']})"
        )
    print(f"saved {args.out} and {args.summary}")
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    n = 2**args.sf
    pad = args.pad if args.pad >= 0 else int(rng.integers(0, 4 * n))
    symbols = rng.integers(0, n, size=args.symbols)
    stream = np.concatenate([np.zeros(pad), build_frame(symbols, args.sf), np.zeros(2 * n)])
    noisy = awgn(apply_cfo(stream, args.sf, args.cfo), args.snr, rng)
    try:
        sync, decoded, estimate = demodulate_stream(
            noisy, args.sf, args.symbols, compensate_cfo=args.compensate
        )
    except SyncError as error:
        print(f"sync failed: {error}")
        return 1
    errors = int(np.count_nonzero(decoded != symbols))
    payload = {
        "sf": args.sf,
        "snr_db": args.snr,
        "cfo_bins": args.cfo,
        "compensated": args.compensate,
        "symbols": args.symbols,
        "true_frame_start": pad,
        "frame_start": sync.frame_start,
        "ratio": round(sync.ratio, 2),
        "symbol_errors": errors,
    }
    if estimate is not None:
        payload["cfo_estimate"] = estimate.as_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        status = "ok" if sync.frame_start == pad and errors == 0 else "mismatch"
        cfo_note = ""
        if estimate is not None:
            cfo_note = f"  cfo est {estimate.offset_bins:+.3f} bins"
        print(
            f"SF{args.sf}  SNR {args.snr:+.1f} dB  CFO {args.cfo:+.2f} bins  "
            f"frame {sync.frame_start} (true {pad})  run/noise {sync.ratio:.1f}x  "
            f"symbol errors {errors}/{args.symbols}{cfo_note}  {status}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demod":
        return _cmd_demod(args)
    if args.command == "sync":
        return _cmd_sync(args)
    if args.command == "coding":
        return _cmd_coding(args)
    if args.command == "plot":
        return _cmd_plot(args)
    if args.command == "impair":
        return _cmd_impair(args)
    if args.command == "sweep":
        return _cmd_sweep(args)
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
