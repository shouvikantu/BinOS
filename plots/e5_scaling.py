"""E5 figure (exact-methods part): time and memory vs shelf life m, log scale. Drawn only from results/E5_dp_scaling.json.

Run from the repo root:  .venv/bin/python -m plots.e5_scaling
Rey's Q-learning column can be added as extra lines on the same axes (same m, same units).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent.parent / "results"


def main():
    meta = json.loads((RES / "E5_dp_scaling.json").read_text())
    rows = meta["rows"]
    m = [r["m"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)

    ax1.plot(m, [r["build_seconds"] for r in rows], "o-", label="build the rulebook (model)")
    ax1.plot(m, [r["vi_seconds"] for r in rows], "s-", label="value iteration (solve it)")
    ax1.set_yscale("log"); ax1.set_xticks(m)
    ax1.set_xlabel("shelf life m (days)"); ax1.set_ylabel("seconds (log scale)")
    ax1.set_title("Time")
    ax1.legend(); ax1.grid(alpha=0.25, which="both")

    mb = 1e6
    ax2.plot(m, [r["dense_model_bytes"] / mb for r in rows], "^--", color="tab:red", label="rulebook as a full table (not built)")
    ax2.plot(m, [r["peak_rss_bytes"] / mb for r in rows], "o-", color="tab:purple", label="whole process, peak")
    ax2.plot(m, [r["model_bytes"] / mb for r in rows], "s-", color="tab:green", label="rulebook as sparse matrices")
    ax2.set_yscale("log"); ax2.set_xticks(m)
    ax2.set_xlabel("shelf life m (days)"); ax2.set_ylabel("megabytes (log scale)")
    ax2.set_title("Memory")
    ax2.legend(); ax2.grid(alpha=0.25, which="both")

    states = ", ".join(f"m={r['m']}: {r['states']:,}" for r in rows)
    fig.suptitle(f"E5: exact methods vs shelf life (shelf situations: {states})", fontsize=10)
    fig.savefig(RES / "E5_scaling.png", dpi=150)
    print("saved", RES / "E5_scaling.png")


if __name__ == "__main__":
    main()
