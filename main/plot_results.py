import csv
from pathlib import Path
import matplotlib.pyplot as plt

CSV_PATH = Path(__file__).with_name("results.csv")
OUT_PNG = Path(__file__).with_name("optimization_path.png")


def main() -> None:
    data = []
    with CSV_PATH.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            data.append({
                "mode": r["mode"],
                "N": int(r["N"]),
                "steps": int(r["steps"]),
                "workers": int(r["workers"]),
                "time": float(r["time"]),
                "cells_per_s": float(r["cells/s"]),
                "gib_per_s": float(r["approx_traffic"]),
                "checksum": int(r["checksum"]),
            })

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left panel: N=128 optimization ladder (log scale for cells/s)
    sub_128 = [d for d in data if d["N"] == 128]
    labels_128 = [
        f"{d['mode']}" if d["mode"] != "mp" else f"mp (w={d['workers']})"
        for d in sub_128
    ]
    vals_128 = [d["cells_per_s"] for d in sub_128]
    axes[0].barh(labels_128, vals_128)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Cells / sec (log scale)")
    axes[0].set_title("Optimization Path (N=128, 20 steps)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.5)

    # Right panel: N=1024 worker scaling vs NumPy
    sub_1024 = [d for d in data if d["N"] == 1024]
    numpy_1024 = next((d["cells_per_s"] for d in sub_1024 if d["mode"] == "numpy"), None)
    mp_1024 = sorted([d for d in sub_1024 if d["mode"] == "mp"], key=lambda x: x["workers"])

    if mp_1024:
        ws = [d["workers"] for d in mp_1024]
        cps = [d["cells_per_s"] for d in mp_1024]
        axes[1].plot(ws, cps, marker="o", label="mp (row strips)")
    if numpy_1024 is not None and mp_1024:
        axes[1].axhline(numpy_1024, linestyle="--", label="numpy (single-process)")
    axes[1].set_xlabel("Workers")
    axes[1].set_ylabel("Cells / sec")
    axes[1].set_title("Scaling on N=1024 (100 steps)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=200)
    print(f"Saved plot to {OUT_PNG}")


if __name__ == "__main__":
    main()