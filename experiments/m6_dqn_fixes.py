"""M6: diagnose why DQN oscillates at m = 3 (E6a) and test two fixes, graded exactly against V*.

Diagnosis (step 1, printed): the true gap between the best and second-best order in Q* is tiny
(median 0.48 FIFO, 4.2 LIFO, on values of about 1700), and DQN's Q-values are still drifting
toward a level of ~1700 learned from 0. So the greedy order is decided by noise.

Fixes tested (step 2), one per cause, each with the same 5 seeds x FIFO/LIFO x 300k steps as E6a:
  offset    subtract c = the best order-up-to rule's average daily reward from every reward
            (all Q shift by c/(1-gamma): same best policy, but values start near 0)
  lr_decay  learning rate falls linearly 5e-4 -> 0 (shrinks Q noise as training ends)
  both      offset + lr_decay
The baseline is the saved E6a run (same settings, not re-run).

Saves results/M6_dqn_fixes.npz + .json; figure by plots/m6_fixes.py.
Run from the repo root (about 25 min):
    .venv/bin/python -m experiments.m6_dqn_fixes
"""
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np

from env.perishable import PerishableInventory
from experiments.e6a_dqn_m3 import DQN_KWARGS, GAMMA, SEEDS, TOTAL_STEPS, run_one

LR0 = DQN_KWARGS["learning_rate"]


def linear_lr(progress_remaining):
    """SB3 calls this with progress_remaining going 1 -> 0 over training."""
    return LR0 * progress_remaining


VARIANTS = {
    "offset": dict(offset=True, lr="constant 5e-4"),
    "lr_decay": dict(offset=False, lr="linear 5e-4 -> 0"),
    "both": dict(offset=True, lr="linear 5e-4 -> 0"),
}


def action_gap_report(e1):
    """Step 1: how close are the best and second-best orders in the exact Q*?"""
    report = {}
    for issuing in ("FIFO", "LIFO"):
        Q, mu = e1[f"{issuing}_Q"], e1[f"{issuing}_mu_opt"]
        top2 = np.sort(Q, axis=1)[:, -2:]
        gap = top2[:, 1] - top2[:, 0]
        report[issuing] = dict(median_action_gap=round(float(np.median(gap)), 3),
                               mean_abs_Q=round(float(np.abs(Q).mean()), 1),
                               mu_weighted_share_gap_below_1=round(float(mu[gap < 1].sum()), 3))
        print(f"{issuing}: median gap best-vs-2nd order {np.median(gap):.2f} "
              f"on |Q*| ~ {np.abs(Q).mean():.0f}; share of visits with gap < 1: {mu[gap < 1].sum():.2f}")
    return report


def churn(policies):
    """Share of states whose greedy order changed between consecutive checkpoints, after 60k steps."""
    p = np.asarray(policies)                       # (seeds, evals, states)
    return float((p[:, 7:] != p[:, 6:-1]).mean())


def main():
    e1 = np.load("results/E1_dp.npz")
    e6a = np.load("results/E6a_dqn_m3.npz")
    gaps_report = action_gap_report(e1)

    out, summary = {}, {}
    for issuing in ("FIFO", "LIFO"):
        P, R = PerishableInventory(issuing=issuing).model()
        V_star = e1[f"{issuing}_V"]
        best = int(np.argmax(e1[f"{issuing}_rule_mean_value"]))
        offset = float(e1[f"{issuing}_rule_avg_reward"][best])   # best order-up-to rule, avg daily reward
        out[f"{issuing}_steps"] = e6a[f"{issuing}_steps"]
        out[f"{issuing}_baseline_gap_pct"] = e6a[f"{issuing}_gap_pct"]
        out[f"{issuing}_rule_gap_pct"] = e6a[f"{issuing}_rule_gap_pct"]
        summary[issuing] = {"offset_used": round(offset, 4),
                            "baseline": dict(final_gap_pct=round(float(e6a[f"{issuing}_gap_pct"][:, -1].mean()), 3),
                                             churn=round(churn(e6a[f"{issuing}_policies"]), 3))}

        for name, v in VARIANTS.items():
            kwargs = dict(DQN_KWARGS, learning_rate=linear_lr if "linear" in v["lr"] else LR0)
            gap_pct, policies = [], []
            for seed in SEEDS:
                cb, sec = run_one(issuing, seed, TOTAL_STEPS, P, R, dqn_kwargs=kwargs,
                                  reward_offset=offset if v["offset"] else 0.0)
                values = np.array(cb.values)
                gap_pct.append(100 * (V_star.mean() - values.mean(axis=1)) / V_star.mean())
                policies.append(cb.policies)
                print(f"{issuing} {name:8s} seed {seed}: final gap {gap_pct[-1][-1]:5.2f}%  ({sec:.0f} s)", flush=True)
            gap_pct = np.array(gap_pct)
            out[f"{issuing}_{name}_gap_pct"] = gap_pct
            out[f"{issuing}_{name}_policies"] = np.array(policies)
            summary[issuing][name] = dict(
                final_gap_pct=round(float(gap_pct[:, -1].mean()), 3),
                final_gap_pct_per_seed=[round(float(g), 3) for g in gap_pct[:, -1]],
                last100k_mean_gap_pct=round(float(gap_pct[:, -10:].mean()), 3),
                churn=round(churn(policies), 3))

    res = Path("results")
    np.savez(res / "M6_dqn_fixes.npz", seeds=np.array(SEEDS), **out)
    commit = subprocess.run(["git", "describe", "--always", "--dirty=+uncommitted changes"],
                            capture_output=True, text=True).stdout.strip()
    (res / "M6_dqn_fixes.json").write_text(json.dumps(dict(
        experiment="M6", what="DQN at m=3: baseline (E6a) vs reward offset vs lr decay vs both, graded exactly",
        params=json.load(open("results/E1_dp.json"))["params"], gamma=GAMMA, total_steps=TOTAL_STEPS,
        base_dqn_kwargs=DQN_KWARGS, variants=VARIANTS, seeds=SEEDS,
        offset_rule="c = long-run average daily reward of the best order-up-to rule (E1)",
        churn_definition="share of states whose greedy order changes between checkpoints 10k steps apart, after 60k",
        action_gaps=gaps_report, summary=summary, date=str(date.today()), git=commit,
    ), indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
