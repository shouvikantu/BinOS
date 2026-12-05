"""E1 figure: optimal policy vs best order-up-to rule, for FIFO and LIFO. Drawn only from results/E1_dp.npz.

Run from the repo root:  .venv/bin/python -m plots.e1_heatmaps
(Rey's shared plotting style, H3, is not on main yet; this uses plain matplotlib and can adopt it later.)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"


def main():
    data = np.load(RES / "E1_dp.npz")
    meta = json.loads((RES / "E1_dp.json").read_text())
    Q = meta["params"]["Q"]
    side = Q + 1
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.4), constrained_layout=True)
    for row, issuing in enumerate(("FIFO", "LIFO")):
        t = meta["table"][issuing]
        who = "oldest loaf sold first" if issuing == "FIFO" else "freshest loaf sold first"
        panels = (("Optimal plan", data[f"{issuing}_policy_opt"], t["optimal_avg_reward"]),
                  (f"Best simple rule (top up to S={t['best_S']})", data[f"{issuing}_policy_rule"], t["best_rule_avg_reward"]))
        for col, (name, pol, avg) in enumerate(panels):
            ax = axes[row, col]
            grid = pol.reshape(side, side)             # rows: x1 (last day), columns: x2 (one more day)
            im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=Q, origin="upper")
            for i in range(side):
                for j in range(side):
                    ax.text(j, i, int(grid[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if grid[i, j] > Q * 0.6 else "black")
            ax.set_title(f"{issuing} ({who})\n{name}: {avg:.2f} per day", fontsize=10)
            ax.set_xlabel("x2: loaves with 2 days left")
            ax.set_ylabel("x1: loaves with 1 day left")
            ax.set_xticks(range(side)); ax.set_yticks(range(side))
    fig.colorbar(im, ax=axes, shrink=0.6, label="loaves ordered")
    fig.suptitle(f"E1: what to order for every shelf (m={meta['params']['m']}, lam={meta['params']['lam']}, "
                 f"gamma={meta['gamma']})", fontsize=12)
    fig.savefig(RES / "E1_policy_heatmaps.png", dpi=150)
    print("saved", RES / "E1_policy_heatmaps.png")


if __name__ == "__main__":
    main()
