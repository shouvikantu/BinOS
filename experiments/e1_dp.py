"""E1: what does the optimal policy look like, and when does the simple rule match it?

Solves the exact model for FIFO and LIFO with value iteration (cross-checked by policy iteration),
finds the best order-up-to rule, and saves everything to results/E1_dp.npz + results/E1_dp.json.
Run from the repo root:  .venv/bin/python -m experiments.e1_dp
"""
import datetime
import json
import subprocess
from pathlib import Path

import numpy as np

from baselines.base_stock import best_base_stock, constant_order_policy
from dp.evaluate import business_metrics, expected_flows, policy_value, stationary_distribution
from dp.policy_iteration import policy_iteration
from dp.value_iteration import value_iteration
from env.perishable import PerishableInventory

GAMMA, TOL = 0.99, 1e-10
PARAMS = dict(m=3, Q=10, lam=5.0, p=10, c=6, h=0.5, w=5, b=3, d_max=30)
OUT = Path(__file__).resolve().parent.parent / "results"


def git_state():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=OUT.parent).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=OUT.parent).stdout.strip())
        return sha + ("+uncommitted changes" if dirty else "")
    except OSError:
        return "unknown"


def main():
    arrays, table = {}, {}
    for issuing in ("FIFO", "LIFO"):
        env = PerishableInventory(issuing=issuing, **PARAMS)
        P, R = env.model()
        flows = expected_flows(env)
        V, Q, pol_opt, vi = value_iteration(P, R, GAMMA, tol=TOL)
        V_pi, _, pol_pi, pi = policy_iteration(P, R, GAMMA)
        rule = best_base_stock(env, P, R, GAMMA)
        pol_rule, pol_const = rule["policy"], constant_order_policy(env)
        idx = np.arange(len(V))
        mu_opt = stationary_distribution(P, pol_opt)
        metrics = {name: business_metrics(env, pol, P=P, flows=flows)
                   for name, pol in (("optimal", pol_opt), ("rule", pol_rule), ("constant", pol_const))}
        avg = {name: float(m["reward"]) for name, m in metrics.items()}
        arrays.update({
            f"{issuing}_V": V, f"{issuing}_Q": Q, f"{issuing}_mu_opt": mu_opt,
            f"{issuing}_policy_opt": pol_opt, f"{issuing}_policy_rule": pol_rule, f"{issuing}_policy_const": pol_const,
            f"{issuing}_S_values": rule["S_values"], f"{issuing}_rule_mean_value": rule["mean_value"],
            f"{issuing}_rule_avg_reward": rule["avg_reward"],
            f"{issuing}_V_rule": policy_value(P, R, pol_rule, GAMMA),
        })
        table[issuing] = {
            "optimal_avg_reward": avg["optimal"], "best_rule_avg_reward": avg["rule"], "constant_order_avg_reward": avg["constant"],
            "best_S": rule["best_S"], "gap_percent": 100 * (avg["optimal"] - avg["rule"]) / avg["optimal"],
            "vi_iterations": vi["iterations"], "vi_seconds": vi["seconds"], "pi_iterations": pi["iterations"], "pi_seconds": pi["seconds"],
            "vi_pi_max_value_difference": float(np.abs(V - V_pi).max()),
            "business": {n: {k: float(v) for k, v in m.items() if k != "mu"} for n, m in metrics.items()},
        }
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "E1_dp.npz", **arrays)
    meta = {"experiment": "E1", "what": "optimal policy vs best order-up-to rule, exact (value iteration, cross-checked by policy iteration)",
            "params": PARAMS, "gamma": GAMMA, "vi_tol": TOL, "seeds": "none (exact calculation, no randomness)",
            "avg_reward_means": "average daily training reward (with w and b penalties) in the long run, starting from a uniform state",
            "date": datetime.date.today().isoformat(), "git": git_state(), "table": table}
    (OUT / "E1_dp.json").write_text(json.dumps(meta, indent=2))
    print(f"{'issuing':8}{'optimal':>9}{'best rule':>11}{'S':>4}{'gap %':>8}{'VI it':>7}{'PI it':>7}")
    for k, t in table.items():
        print(f"{k:8}{t['optimal_avg_reward']:9.2f}{t['best_rule_avg_reward']:11.2f}{t['best_S']:4d}{t['gap_percent']:8.1f}{t['vi_iterations']:7d}{t['pi_iterations']:7d}")


if __name__ == "__main__":
    main()
