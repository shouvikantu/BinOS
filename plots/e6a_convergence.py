"""E6a figure: how DQN converges toward the exact optimum at m = 3.

Drawn only from results/E6a_dqn_m3.npz (+ the E1 numbers for the simple rule).
Top row: value gap to V* (% of V*) vs training steps, per seed and mean with 95% CI.
(Linear axis: with 5 seeds the CI's lower edge often goes below 0, which a log axis turns into fake dips.)
Bottom row: long-run average daily reward vs training steps, against the optimum and the rule.

Run from the repo root:  .venv/bin/python -m plots.e6a_convergence
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parent.parent / "results"
COLOR = {"FIFO": "#1b6ca8", "LIFO": "#c8541a"}
LABEL = {"FIFO": "FIFO (oldest sold first)", "LIFO": "LIFO (freshest sold first)"}
GAP_TOP = 15              # top panel y-limit (%); the untrained start (~100%+) is off scale and labelled


def mean_ci(y):
    """Mean over seeds (axis 0) and the half-width of a 95% t-interval."""
    n = y.shape[0]
    half = stats.t.ppf(0.975, n - 1) * y.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else 0 * y[0]
    return y.mean(axis=0), half


def main():
    d = np.load(RES / "E6a_dqn_m3.npz")
    meta = json.loads((RES / "E6a_dqn_m3.json").read_text())
    e1 = np.load(RES / "E1_dp.npz")
    kw = meta["dqn_kwargs"]
    explore_end = kw["exploration_fraction"] * meta["total_steps"] / 1000

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, constrained_layout=True)
    for col, issuing in enumerate(["FIFO", "LIFO"]):
        c = COLOR[issuing]
        x = d[f"{issuing}_steps"] / 1000

        # ---- top: value gap (% of V*) ----
        ax = axes[0, col]
        gap = d[f"{issuing}_gap_pct"]
        for g in gap:
            ax.plot(x, g, color=c, alpha=0.25, lw=1)
        m, h = mean_ci(gap)
        ax.fill_between(x, np.maximum(m - h, 0), m + h, color=c, alpha=0.18, label="95% CI (5 seeds)")
        ax.plot(x, m, color=c, lw=2.2, label="DQN, mean of 5 seeds")
        ax.annotate(f"untrained: {m[0]:.0f}% (off scale)", (x[0], GAP_TOP), xytext=(8, -14),
                    textcoords="offset points", fontsize=8, color=c)
        rule_gap = float(d[f"{issuing}_rule_gap_pct"])
        if rule_gap > 1e-9:
            ax.axhline(rule_gap, color="black", ls="--", lw=1.2, label=f"best order-up-to rule ({rule_gap:.2f}%)")
        else:
            ax.text(0.98, 0.04, "best order-up-to rule = optimum here (gap 0)", transform=ax.transAxes,
                    ha="right", fontsize=8)
        ax.axvspan(0, explore_end, color="grey", alpha=0.08, label="exploration (ε 1 → 0.05)")
        ax.set_ylim(0, GAP_TOP)
        ax.set_title(LABEL[issuing])
        ax.set_ylabel("value gap to optimum (% of V*)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

        # ---- bottom: long-run average daily reward ----
        ax = axes[1, col]
        r = d[f"{issuing}_avg_reward"]
        for ri in r:
            ax.plot(x, ri, color=c, alpha=0.25, lw=1)
        m, h = mean_ci(r)
        ax.fill_between(x, m - h, m + h, color=c, alpha=0.18)
        ax.plot(x, m, color=c, lw=2.2, label="DQN, mean of 5 seeds")
        opt = float(d[f"{issuing}_opt_avg_reward"])
        best = int(np.argmax(e1[f"{issuing}_rule_mean_value"]))
        rule = float(e1[f"{issuing}_rule_avg_reward"][best])
        ax.axhline(opt, color="green", lw=3, alpha=0.6, label=f"optimum (VI) {opt:.2f}")
        ax.axhline(rule, color="black", ls="--", lw=1.2, label=f"best order-up-to rule {rule:.2f}")
        ax.axvspan(0, explore_end, color="grey", alpha=0.08)
        ax.set_ylim(opt - 4, opt + 0.8)        # the untrained start is far below; keep the end readable
        ax.set_xlabel("training steps (thousands of simulated days)")
        ax.set_ylabel("long-run average daily reward")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("E6a: DQN at m = 3, graded exactly against the optimum every "
                 f"{meta['eval_every'] // 1000}k steps", fontsize=12)
    out = RES / "E6a_convergence.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
