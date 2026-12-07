"""E6b figure: DQN vs the best order-up-to rule at m = 8 (no exact optimum exists here).

Drawn only from results/E6b_dqn_m8.npz.
Left: average daily reward of DQN minus the rule, paired on the same 20 demand sequences
      (eval seeds 1000..1019), mean over 5 learning seeds with 95% CI.
Right: learning curves, simulated reward on the validation seeds every 25k steps.

Run from the repo root:  .venv/bin/python -m plots.e6b_dqn_m8
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plots.e6a_convergence import mean_ci

RES = Path(__file__).resolve().parent.parent / "results"
COLOR = {"FIFO": "#1b6ca8", "LIFO": "#c8541a"}


def main():
    d = np.load(RES / "E6b_dqn_m8.npz")
    meta = json.loads((RES / "E6b_dqn_m8.json").read_text())
    fig = plt.figure(figsize=(14, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1.2])

    # ---- left: paired difference DQN - rule ----
    ax = fig.add_subplot(gs[0])
    labels, xs = [], []
    for i, issuing in enumerate(["FIFO", "LIFO"]):
        rule = d[f"{issuing}_rule_reward"]                       # (eval seeds,)
        for j, (key, name) in enumerate([("final", "final"), ("best", "best ckpt")]):
            per_seed = (d[f"{issuing}_dqn_{key}_reward"] - rule).mean(axis=1)   # one number per learning seed
            m, h = mean_ci(per_seed[:, None])
            x = i * 2.6 + j
            ax.bar(x, m[0], yerr=h[0], capsize=4, color=COLOR[issuing], alpha=1.0 if key == "final" else 0.55)
            ax.scatter(np.full(len(per_seed), x), per_seed, s=10, color="black", zorder=3)
            labels.append(f"{issuing}\n{name}")
            xs.append(x)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("DQN minus best rule (reward per day)")
    ax.set_title("Paired on the same demand (20 × 1000 days)", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    # ---- right: learning curves on validation seeds ----
    for k, issuing in enumerate(["FIFO", "LIFO"]):
        ax = fig.add_subplot(gs[k + 1])
        x = d[f"{issuing}_val_steps"] / 1000
        y = d[f"{issuing}_val_reward"]
        for yi in y:
            ax.plot(x, yi, color=COLOR[issuing], alpha=0.25, lw=1)
        m, h = mean_ci(y)
        ax.fill_between(x, m - h, m + h, color=COLOR[issuing], alpha=0.18)
        ax.plot(x, m, color=COLOR[issuing], lw=2.2, label="DQN, mean of 5 seeds")
        S = meta["summary"][issuing]["best_S"]
        rule_tune = float(d[f"{issuing}_S_scores"].max())
        ax.axhline(rule_tune, color="black", ls="--", lw=1.2,
                   label=f"best rule S={S}: {rule_tune:.2f} (tuning seeds)")
        ax.set_ylim(rule_tune - 1.5, rule_tune + 0.6)
        ax.set_title(f"{issuing}: learning curve (validation seeds 2000–2004)", fontsize=10)
        ax.set_xlabel("training steps (thousands)")
        ax.set_ylabel("simulated reward per day")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("E6b: DQN at m = 8 (19 million shelf states) vs the retailer's order-up-to rule", fontsize=12)
    out = RES / "E6b_dqn_m8.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
