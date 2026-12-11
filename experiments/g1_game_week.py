"""G1: the 7-day phone game (game/index.html) graded with the Python environment.

What it saves (results/G1_game_week.json):
  * the fixed customers of the game and what the best order-up-to rule and the optimal plan score on them
    (undiscounted sum of 7 daily scores, freshest-first customers, start shelf (2, 3));
  * how often the rule beats the optimal plan over 3,000 random 7-day weeks, so the talk can say that
    a single week is mostly luck.
Both plans come from results/E1_dp.npz (exact value iteration, best rule). No learning is involved.
Run from the repo root:  .venv/bin/python -m experiments.g1_game_week
"""
import datetime
import json

import numpy as np

from env.perishable import PerishableInventory
from experiments.e1_dp import GAMMA, OUT, PARAMS, git_state

DEMANDS = [7, 6, 5, 4, 4, 5, 4]       # the same customers for every player (game/index.html)
START = (2, 3)                        # 2 loaves on their last day, 3 with one more day
ISSUING = "LIFO"                      # customers dig for the freshest loaf
DAYS = len(DEMANDS)


def _policies():
    z = np.load(OUT / "E1_dp.npz")
    return z[f"{ISSUING}_policy_opt"], z[f"{ISSUING}_policy_rule"]


def _play(env, policy, demands):
    state, total, orders = START, 0.0, []
    for d in demands:
        q = int(policy[env.state_index(state)])
        state, reward, _ = env._outcome(state, q, d)
        total += reward
        orders.append(q)
    return total, orders


def fixed_week():
    env = PerishableInventory(issuing=ISSUING, **PARAMS)
    opt, rule = _policies()
    perfect_score, perfect_orders = _play(env, opt, DEMANDS)
    rule_score, rule_orders = _play(env, rule, DEMANDS)
    return {"demands": list(DEMANDS), "start": list(START), "issuing": ISSUING,
            "rule_score": rule_score, "rule_orders": rule_orders,
            "perfect_score": perfect_score, "perfect_orders": perfect_orders}


def random_weeks(n_weeks=3000, seed0=0):
    env = PerishableInventory(issuing=ISSUING, **PARAMS)
    opt, rule = _policies()
    rule_wins = perfect_wins = ties = 0
    rule_scores, perfect_scores = [], []
    for k in range(n_weeks):
        rng = np.random.default_rng(seed0 + k)
        demands = [min(int(x), PARAMS["d_max"]) for x in rng.poisson(PARAMS["lam"], DAYS)]
        a, _ = _play(env, rule, demands)
        b, _ = _play(env, opt, demands)
        rule_scores.append(a)
        perfect_scores.append(b)
        if a > b:
            rule_wins += 1
        elif b > a:
            perfect_wins += 1
        else:
            ties += 1
    return {"n_weeks": n_weeks, "seed0": seed0, "rule_wins": rule_wins, "perfect_wins": perfect_wins, "ties": ties,
            "mean_rule": float(np.mean(rule_scores)), "mean_perfect": float(np.mean(perfect_scores))}


def main():
    result = {
        "experiment": "G1",
        "what": "the 7-day phone game graded with the Python env: fixed customers, and how often the rule beats the optimal plan in a random week",
        "params": PARAMS, "gamma": GAMMA, "issuing": ISSUING,
        "score": "undiscounted sum of 7 daily scores (training reward, with the w and b penalties)",
        "fixed_week": fixed_week(),
        "random_weeks": random_weeks(),
        "seeds": "weeks use numpy default_rng(0..2999); the fixed week has no randomness",
        "date": datetime.date.today().isoformat(), "git": git_state(),
    }
    with open(OUT / "G1_game_week.json", "w") as f:
        json.dump(result, f, indent=2)
    fw, rw = result["fixed_week"], result["random_weeks"]
    print(f"fixed week: rule {fw['rule_score']}, perfect {fw['perfect_score']}")
    print(f"{rw['n_weeks']} random weeks: rule wins {rw['rule_wins']}, perfect wins {rw['perfect_wins']}, ties {rw['ties']}; "
          f"mean rule {rw['mean_rule']:.1f}, mean perfect {rw['mean_perfect']:.1f}")


if __name__ == "__main__":
    main()
