import csv
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).with_name("game_of_life.py")
OUT_CSV = Path(__file__).with_name("results.csv")


def run_cmd(args: list[str]) -> str:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def parse_line(line: str) -> dict[str, str]:
    # Expected format:
    # mode=numpy  | N=512 | steps=100 | workers=4 | time=0.0412s | cells/s=6.362e+08 | approx_traffic=0.049 GiB/s | checksum=12345
    parts = [p.strip() for p in line.splitlines()[-1].split("|")]
    row: dict[str, str] = {}
    for p in parts:
        k, v = p.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k == "time" and v.endswith("s"):
            v = v[:-1]
        elif k == "approx_traffic" and v.endswith(" GiB/s"):
            v = v[: -len(" GiB/s")]
        row[k] = v
    return row


def main() -> None:
    phys_cores = os.cpu_count() or 4
    mp_workers = sorted({1, 2, 4, phys_cores})
    mp_workers = [w for w in mp_workers if w <= phys_cores]

    runs: list[list[str]] = []

    # 1. Baseline comparison on N=128, steps=20 (includes pure Python)
    for mode in ["python", "numpy"]:
        runs.append(["--mode", mode, "-N", "128", "-k", "20", "-w", "1", "--seed", "42"])
    for w in mp_workers:
        runs.append(["--mode", "mp", "-N", "128", "-k", "20", "-w", str(w), "--seed", "42"])

    # 2. Larger grid scaling on N=512 and N=1024, steps=100
    for n in [512, 1024]:
        runs.append(["--mode", "numpy", "-N", str(n), "-k", "100", "-w", "1", "--seed", "42"])
        for w in mp_workers:
            runs.append(["--mode", "mp", "-N", str(n), "-k", "100", "-w", str(w), "--seed", "42"])

    rows: list[dict[str, str]] = []
    t_start = time.perf_counter()
    for idx, cmd_args in enumerate(runs, start=1):
        print(f"[{idx}/{len(runs)}] Running: {' '.join(cmd_args)}", flush=True)
        out = run_cmd(cmd_args)
        print("   ", out.splitlines()[-1], flush=True)
        rows.append(parse_line(out))

    fieldnames = ["mode", "N", "steps", "workers", "time", "cells/s", "approx_traffic", "checksum"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone in {time.perf_counter() - t_start:.2f}s. Saved {OUT_CSV}")


if __name__ == "__main__":
    main()