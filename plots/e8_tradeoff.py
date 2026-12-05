"""E8 figure: waste vs profit as the waste penalty w grows. Drawn only from results/E8_waste.npz.

Run from the repo root:  .venv/bin/python -m plots.e8_tradeoff
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"
STYLE = {"FIFO": dict(color="#1b6ca8", marker="o"), "LIFO": dict(color="#c8541a", marker="s")}


def main():
    d = np.load(RES / "E8_waste.npz")
    meta = json.loads((RES / "E8_waste.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ax = axes[0]
    st = STYLE["LIFO"]
    w, waste, profit = d["LIFO_w"], 100 * d["LIFO_waste_rate"], d["LIFO_profit"]
    ax.plot(waste, profit, "-", label="best plan for each w", **st)
    for wi, x, y in zip(w, waste, profit):
        ax.annotate(f"w={int(wi)}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ref = meta["reference"]["LIFO"]
    ax.scatter(100 * ref["waste_rate"], ref["profit"], marker="*", s=160, color=st["color"], edgecolor="black", zorder=5,
               label="profit-only plan (no penalties)")
    f = meta["table"]["FIFO"][0]
    ax.text(0.04, 0.05, f"FIFO (not drawn): every w gives the same plan,\nwaste {100 * f['waste_rate']:.2f}%, profit {f['profit']:.2f}",
            transform=ax.transAxes, fontsize=8, va="bottom")
    ax.set_xlabel("waste rate (% of ordered loaves that expire)")
    ax.set_ylabel("accounting profit per day")
    ax.set_title("Waste vs profit (LIFO customers)")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.3)
    ax.set_ylim(profit.min() - 0.1, profit.max() + 0.25)
    for ax, key, label in ((axes[1], "fill_rate", "fill rate (% of customers served)"), (axes[2], "mean_order", "mean loaves ordered per day")):
        for issuing, st in STYLE.items():
            y = d[f"{issuing}_{key}"] * (100 if key == "fill_rate" else 1)
            ax.plot(range(len(y)), y, "-", label=issuing, **st)
        ax.set_xticks(range(len(d["LIFO_w"]))); ax.set_xticklabels([str(int(x)) for x in d["LIFO_w"]])
        ax.set_xlabel("waste penalty w (per binned loaf)"); ax.set_ylabel(label); ax.set_title(label.split(" (")[0].capitalize() + " vs w")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    p = meta["params"]
    fig.suptitle(f"E8: cutting waste (exact solutions; m={p['m']}, lam={p['lam']}, b={p['b']}, gamma={meta['gamma']}). "
                 "Profit always uses p*sales - c*q - h*carried, never the penalties.", fontsize=10)
    fig.savefig(RES / "E8_tradeoff.png", dpi=150)
    print("saved", RES / "E8_tradeoff.png")


if __name__ == "__main__":
    main()
