"""E8: how much waste can we cut, and at what cost in profit?

For each waste penalty w we re-solve the exact problem (value iteration), then score the resulting plan with the
SAME accounting profit every time: p*sales - c*q - h*carried. The penalties w and b only shape what the planner
chooses; they are not money, so they never enter the profit we report.
Saves results/E8_waste.npz + results/E8_waste.json. Run from the repo root:  .venv/bin/python -m experiments.e8_waste
"""
import datetime
import json
from pathlib import Path

import numpy as np

from dp.evaluate import business_metrics, expected_flows
from dp.value_iteration import value_iteration
from env.perishable import PerishableInventory
from experiments.e1_dp import GAMMA, PARAMS, TOL, git_state

W_VALUES = (0, 2, 5, 10, 20)
OUT = Path(__file__).resolve().parent.parent / "results"


def solve_for_w(issuing, w, flows=None, b=None):
    """Optimal plan when binned bread costs w (and lost sales cost b, default from PARAMS), scored with the fixed accounting profit."""
    env = PerishableInventory(issuing=issuing, **{**PARAMS, "w": w, **({} if b is None else {"b": b})})
    P, R = env.model()
    V, Q, policy, info = value_iteration(P, R, GAMMA, tol=TOL)
    m = business_metrics(env, policy, P=P, flows=flows)
    return {"w": w, "policy": policy, "profit": m["profit"], "waste_rate": m["waste_rate"], "fill_rate": m["fill_rate"],
            "mean_order": m["mean_order"], "training_reward": m["reward"], "vi_iterations": info["iterations"]}


def run_sweep(issuing, w_values=W_VALUES):
    flows = expected_flows(PerishableInventory(issuing=issuing, **PARAMS))   # demand outcomes do not depend on w
    return [solve_for_w(issuing, w, flows) for w in w_values]


def main():
    arrays, table, reference = {}, {}, {}
    for issuing in ("FIFO", "LIFO"):
        rows = run_sweep(issuing)
        arrays.update({f"{issuing}_w": np.array([r["w"] for r in rows], dtype=float),
                       f"{issuing}_policy": np.stack([r["policy"] for r in rows])})
        for k in ("profit", "waste_rate", "fill_rate", "mean_order", "training_reward"):
            arrays[f"{issuing}_{k}"] = np.array([r[k] for r in rows])
        table[issuing] = [{k: (float(v) if k != "vi_iterations" else int(v)) for k, v in r.items() if k != "policy"} for r in rows]
        # reference: a plan that ignores both penalties (w=0, b=0), i.e. tries to maximise accounting profit directly
        ref = solve_for_w(issuing, 0, b=0)
        arrays[f"{issuing}_reference_policy"] = ref["policy"]
        reference[issuing] = {k: (float(v) if k != "vi_iterations" else int(v)) for k, v in ref.items() if k != "policy"}
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "E8_waste.npz", **arrays)
    meta = {"experiment": "E8", "what": "optimal plan re-solved for each waste penalty w, scored with fixed accounting profit",
            "params": PARAMS, "w_values": list(W_VALUES), "gamma": GAMMA, "vi_tol": TOL, "seeds": "none (exact calculation)",
            "profit_means": "p*sales - c*q - h*carried per day in the long run from a uniform start (no w or b)",
            "waste_rate_means": "share of ordered loaves that expire", "fill_rate_means": "share of customers served",
            "reference_note": "reference = plan solved with w=0 and b=0 (no penalties); scored with the same accounting profit",
            "training_reward_note": "training_reward includes each run's own w; never compare it across w",
            "date": datetime.date.today().isoformat(), "git": git_state(), "table": table, "reference": reference}
    (OUT / "E8_waste.json").write_text(json.dumps(meta, indent=2))
    for issuing, rows in table.items():
        print(f"\n{issuing}\n{'w':>4}{'profit':>9}{'waste %':>9}{'fill %':>8}{'mean order':>12}")
        for r in rows:
            print(f"{r['w']:4.0f}{r['profit']:9.2f}{100 * r['waste_rate']:9.2f}{100 * r['fill_rate']:8.1f}{r['mean_order']:12.2f}")
        r = reference[issuing]
        print(f"{'ref':>4}{r['profit']:9.2f}{100 * r['waste_rate']:9.2f}{100 * r['fill_rate']:8.1f}{r['mean_order']:12.2f}   (no penalties at all)")


if __name__ == "__main__":
    main()
