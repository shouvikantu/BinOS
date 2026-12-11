"""E6b (M5): can DQN beat the best order-up-to rule at m = 8?

At m = 8 there are 11^7 = 1.9e7 shelf states: no exact model, no V*. So everything is judged by
simulation, with common random numbers (spec 5.2):
  - every policy starts from an empty shelf, so the simulator's generator only draws demand and
    every policy faces exactly the same demand sequence on a given seed;
  - evaluation: 20 runs x 1000 days on seeds 1000..1019 (INTERFACE section 6);
  - tuning (best S, and which DQN checkpoint to keep) uses separate seeds 2000..2019, so the
    evaluation seeds are never used to choose anything.

DQN settings come from M6 (see SETTINGS below). Saves results/E6b_dqn_m8.npz + .json.
Run from the repo root:
    .venv/bin/python -m experiments.e6b_dqn_m8            # full run
    .venv/bin/python -m experiments.e6b_dqn_m8 --quick    # 30k steps, 1 seed, nothing saved
"""
import argparse
import copy
import json
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
from scipy import stats
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from env.gym_wrapper import PerishableGymEnv
from env.perishable import PerishableInventory, accounting_profit
from experiments.e6a_dqn_m3 import DQN_KWARGS, MAX_DAYS, REWARD_SCALE

M = 8
ISSUING = ["FIFO", "LIFO"]
SEEDS = [0, 1, 2, 3, 4]                       # learning seeds
EVAL_SEEDS = list(range(1000, 1020))          # final comparison (common random numbers)
TUNE_SEEDS = list(range(2000, 2020))          # choosing S
VAL_SEEDS = list(range(2000, 2005))           # choosing the DQN checkpoint (subset of tuning seeds)
DAYS = 1000
TOTAL_STEPS = 500_000                         # spec: 200k-500k
CHECK_EVERY = 25_000
S_GRID = range(0, 41)

# Settings chosen from M6 (filled in after M6; see PROJECT_LOG).
SETTINGS = dict(reward_offset=True, lr_decay=True)


# ---------- simulation with common random numbers ----------

def simulate(policy, issuing, seeds, days=DAYS):
    """Run one policy on several seeds side by side, each from an empty shelf.

    policy: function (n, m-1) int array of shelves -> (n,) orders.
    Returns per-seed averages: reward, accounting profit, waste rate, fill rate, mean order.
    """
    invs = [PerishableInventory(m=M, issuing=issuing, seed=s) for s in seeds]
    states = [tuple([0] * (M - 1)) for _ in seeds]
    tot = {k: np.zeros(len(seeds)) for k in ("reward", "profit", "sales", "lost", "waste", "order")}
    for _ in range(days):
        orders = np.asarray(policy(np.array(states)), dtype=int)
        for j, inv in enumerate(invs):
            q = int(orders[j])
            states[j], r, info = inv.step(states[j], q)
            tot["reward"][j] += r
            tot["profit"][j] += accounting_profit(info, q, inv.p, inv.c, inv.h)
            for k in ("sales", "lost", "waste"):
                tot[k][j] += info[k]
            tot["order"][j] += q
    return dict(reward=tot["reward"] / days, profit=tot["profit"] / days,
                waste_rate=tot["waste"] / np.maximum(tot["order"], 1),
                fill_rate=tot["sales"] / np.maximum(tot["sales"] + tot["lost"], 1),
                mean_order=tot["order"] / days)


def order_up_to(S, Q=10):
    """The retailer's rule, computed from the shelf (no state table needed)."""
    return lambda X: np.clip(S - X.sum(axis=1), 0, Q)


def dqn_policy(model, Q=10):
    return lambda X: model.predict((X / Q).astype(np.float32), deterministic=True)[0]


def best_order_up_to(issuing):
    """Grid search S on the tuning seeds by average daily reward."""
    scores = np.array([simulate(order_up_to(S), issuing, TUNE_SEEDS)["reward"].mean() for S in S_GRID])
    return int(list(S_GRID)[int(np.argmax(scores))]), scores


# ---------- DQN with checkpoint selection by simulation ----------

class ValidationCallback(BaseCallback):
    """Every CHECK_EVERY steps: simulate the greedy policy on VAL_SEEDS; keep the best weights."""

    def __init__(self, issuing):
        super().__init__()
        self.issuing = issuing
        self.steps, self.val_reward = [], []
        self.best_reward, self.best_state = -np.inf, None

    def _on_step(self):
        if self.num_timesteps % CHECK_EVERY == 0:
            r = simulate(dqn_policy(self.model), self.issuing, VAL_SEEDS)["reward"].mean()
            self.steps.append(self.num_timesteps)
            self.val_reward.append(r)
            if r > self.best_reward:
                self.best_reward = r
                self.best_state = copy.deepcopy(self.model.policy.state_dict())
        return True


def train(issuing, seed, steps, offset):
    env = PerishableGymEnv(m=M, issuing=issuing, seed=seed, reward_scale=REWARD_SCALE,
                           max_days=MAX_DAYS, reward_offset=offset)
    lr0 = DQN_KWARGS["learning_rate"]
    kwargs = dict(DQN_KWARGS, learning_rate=(lambda p: lr0 * p) if SETTINGS["lr_decay"] else lr0)
    model = DQN("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **kwargs)
    cb = ValidationCallback(issuing)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb)
    final_state = copy.deepcopy(model.policy.state_dict())
    return model, cb, final_state, time.time() - t0


def paired_ci(diff):
    """Mean and 95% t-interval half-width of per-seed paired differences."""
    n = len(diff)
    return float(diff.mean()), float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    steps = 30_000 if args.quick else TOTAL_STEPS
    seeds = [0] if args.quick else SEEDS

    out, summary = {}, {}
    for issuing in ISSUING:
        t0 = time.time()
        S, S_scores = best_order_up_to(issuing)
        offset = float(S_scores.max()) if SETTINGS["reward_offset"] else 0.0
        rule = simulate(order_up_to(S), issuing, EVAL_SEEDS)
        print(f"{issuing}: best S = {S} (tuning reward {S_scores.max():.3f}, {time.time() - t0:.0f} s); "
              f"eval reward {rule['reward'].mean():.3f}", flush=True)

        final_res, best_res, curves, secs = [], [], [], []
        for seed in seeds:
            model, cb, final_state, sec = train(issuing, seed, steps, offset)
            final_res.append(simulate(dqn_policy(model), issuing, EVAL_SEEDS))
            model.policy.load_state_dict(cb.best_state)
            best_res.append(simulate(dqn_policy(model), issuing, EVAL_SEEDS))
            curves.append(cb.val_reward)
            secs.append(sec)
            print(f"  seed {seed}: DQN final {final_res[-1]['reward'].mean():.3f}, "
                  f"best checkpoint {best_res[-1]['reward'].mean():.3f}, rule {rule['reward'].mean():.3f} "
                  f"({sec:.0f} s)", flush=True)

        # paired by evaluation seed: each DQN run vs the rule on the same 20 demand sequences
        d_final = np.array([r["reward"] - rule["reward"] for r in final_res]).mean(axis=0)
        d_best = np.array([r["reward"] - rule["reward"] for r in best_res]).mean(axis=0)
        out.update({
            f"{issuing}_S_grid": np.array(list(S_GRID)), f"{issuing}_S_scores": S_scores,
            f"{issuing}_val_steps": np.array(cb.steps), f"{issuing}_val_reward": np.array(curves),
            **{f"{issuing}_rule_{k}": v for k, v in rule.items()},
            **{f"{issuing}_dqn_final_{k}": np.array([r[k] for r in final_res]) for k in rule},
            **{f"{issuing}_dqn_best_{k}": np.array([r[k] for r in best_res]) for k in rule},
        })
        summary[issuing] = dict(
            best_S=S, offset=round(offset, 4),
            rule={k: round(float(v.mean()), 4) for k, v in rule.items()},
            dqn_final={k: round(float(np.mean([r[k].mean() for r in final_res])), 4) for k in rule},
            dqn_best_checkpoint={k: round(float(np.mean([r[k].mean() for r in best_res])), 4) for k in rule},
            reward_diff_final_vs_rule=dict(zip(("mean", "ci95"), map(lambda x: round(x, 4), paired_ci(d_final)))),
            reward_diff_best_vs_rule=dict(zip(("mean", "ci95"), map(lambda x: round(x, 4), paired_ci(d_best)))),
            train_seconds=[round(s, 1) for s in secs])
        print(json.dumps(summary[issuing], indent=1), flush=True)

    if args.quick:
        print("quick run: nothing saved")
        return
    res = Path("results")
    np.savez(res / "E6b_dqn_m8.npz", seeds=np.array(seeds), **out)
    commit = subprocess.run(["git", "describe", "--always", "--dirty=+uncommitted changes"],
                            capture_output=True, text=True).stdout.strip()
    (res / "E6b_dqn_m8.json").write_text(json.dumps(dict(
        experiment="E6b", what="SB3 DQN at m=8 vs best order-up-to rule, by simulation with common random numbers",
        params={**json.load(open("results/E1_dp.json"))["params"], "m": M},
        total_steps=steps, check_every=CHECK_EVERY, days=DAYS, eval_seeds=EVAL_SEEDS, tune_seeds=TUNE_SEEDS,
        val_seeds=VAL_SEEDS, learning_seeds=seeds, start_state="empty shelf", S_grid=[min(S_GRID), max(S_GRID)],
        dqn_kwargs={**DQN_KWARGS, "learning_rate": "linear 5e-4 -> 0" if SETTINGS["lr_decay"] else 5e-4},
        settings=SETTINGS, reward_scale=REWARD_SCALE, max_days=MAX_DAYS,
        offset_rule="c = best order-up-to rule's average daily reward on the tuning seeds",
        summary=summary, date=str(date.today()), git=commit,
    ), indent=2))
    print("saved results/E6b_dqn_m8.npz and .json")


if __name__ == "__main__":
    main()
