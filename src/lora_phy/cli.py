"""Command line for LoRa PHY checks: demodulate one symbol, sweep symbol error rate."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lora_phy.channel import awgn
from lora_phy.chirp import PhyParams, demodulate, symbol
from lora_phy.measure import sweep_ser

SER_FIELDS = ["sf", "snr_db", "symbols", "errors", "ser"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lora-phy", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demod = sub.add_parser("demod", help="send one random symbol through AWGN and decode it")
    demod.add_argument("--sf", type=int, default=7)
    demod.add_argument("--snr", type=float, default=0.0)
    demod.add_argument("--seed", type=int, default=0)
    demod.add_argument("--json", action="store_true")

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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demod":
        return _cmd_demod(args)
    if args.command == "sweep":
        return _cmd_sweep(args)
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
