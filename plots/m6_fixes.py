"""M6 figure: DQN at m = 3, baseline (E6a) vs the two fixes, graded exactly against V*.

Drawn only from results/M6_dqn_fixes.npz. One panel per issuing rule; each line is the mean
value gap over 5 seeds (band = 95% CI), the dashed line is the best order-up-to rule.

Run from the repo root:  .venv/bin/python -m plots.m6_fixes
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plots.e6a_convergence import mean_ci

RES = Path(__file__).resolve().parent.parent / "results"
VARIANTS = [("baseline", "baseline (E6a)", "#7f7f7f"),
            ("offset", "reward offset", "#1b9e77"),
            ("lr_decay", "learning rate decay", "#7570b3"),
            ("both", "offset + lr decay", "#d95f02")]
GAP_TOP = 12


def main():
    d = np.load(RES / "M6_dqn_fixes.npz")
    summary = json.loads((RES / "M6_dqn_fixes.json").read_text())["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, constrained_layout=True)
    for ax, issuing in zip(axes, ["FIFO", "LIFO"]):
        x = d[f"{issuing}_steps"] / 1000
        for key, label, color in VARIANTS:
            m, h = mean_ci(d[f"{issuing}_{key}_gap_pct"])
            s = summary[issuing][key]
            ax.fill_between(x, np.maximum(m - h, 0), m + h, color=color, alpha=0.12)
            ax.plot(x, m, color=color, lw=2,
                    label=f"{label}: final {s['final_gap_pct']:.2f}%, churn {100 * s['churn']:.0f}%")
        rule_gap = float(d[f"{issuing}_rule_gap_pct"])
        if rule_gap > 1e-9:
            ax.axhline(rule_gap, color="black", ls="--", lw=1.2, label=f"best order-up-to rule ({rule_gap:.2f}%)")
        else:
            ax.text(0.98, 0.97, "best order-up-to rule = optimum (gap 0)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8)
        ax.set_ylim(0, GAP_TOP)
        ax.set_title("FIFO (oldest sold first)" if issuing == "FIFO" else "LIFO (freshest sold first)")
        ax.set_xlabel("training steps (thousands)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right" if issuing == "LIFO" else "center right")
    axes[0].set_ylabel("value gap to optimum (% of V*), mean of 5 seeds")
    fig.suptitle("M6: what stops DQN oscillating at m = 3? (churn = share of states whose order "
                 "changes between checkpoints)", fontsize=11)
    out = RES / "M6_dqn_fixes.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
