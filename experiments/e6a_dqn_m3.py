"""E6a (M4): can DQN match the exact optimum at m = 3?

At m = 3 there are only 121 shelf states, so we can grade DQN exactly: every EVAL_EVERY steps we
ask the network for its greedy order in all 121 states, then compute that policy's true value
V^pi with the exact model (dp/evaluate.py). No simulation noise, and V* comes from E1.

Runs FIFO and LIFO, learning seeds 0..4 (INTERFACE section 6).
Saves results/E6a_dqn_m3.npz + .json; the figure is made by plots/e6a_convergence.py.

Run from the repo root:
    .venv/bin/python -m experiments.e6a_dqn_m3            # full run, about 15 min
    .venv/bin/python -m experiments.e6a_dqn_m3 --quick    # 20k steps, 1 seed, nothing saved
"""
import argparse
import json
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from dp.evaluate import policy_value, stationary_distribution
from env.gym_wrapper import PerishableGymEnv
from env.perishable import PerishableInventory

ISSUING = ["FIFO", "LIFO"]
SEEDS = [0, 1, 2, 3, 4]
GAMMA = 0.99                 # must match E1, where V* was computed
TOTAL_STEPS = 300_000        # spec: 200k-500k on a CPU
EVAL_EVERY = 10_000
REWARD_SCALE = 50.0          # INTERFACE section 3
MAX_DAYS = 500               # episode cut (truncation, not termination)

# Our choices; the spec fixes none of these. SB3 defaults except where noted.
DQN_KWARGS = dict(
    gamma=GAMMA,
    learning_rate=5e-4,
    buffer_size=100_000,         # default 1M: far more than 300k steps can fill
    learning_starts=5_000,       # fill the buffer with random days before learning
    batch_size=64,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1_000,  # default 10k: too slow for a 300k-step run
    exploration_fraction=0.2,      # epsilon 1.0 -> 0.05 over the first 60k steps
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[64, 64]),
)


class ExactEvalCallback(BaseCallback):
    """Every `every` steps: greedy action in every state -> exact V^pi -> stored."""

    def __init__(self, inv, P, R, every):
        super().__init__()
        self.inv, self.P, self.R, self.every = inv, P, R, every
        self.obs = np.stack([np.asarray(s, np.float32) / inv.Q for s in inv.states()])
        self.steps, self.values, self.avg_rewards, self.policies = [], [], [], []

    def greedy_policy(self):
        actions, _ = self.model.predict(self.obs, deterministic=True)
        return actions.astype(int)

    def record(self):
        pi = self.greedy_policy()
        V = policy_value(self.P, self.R, pi, GAMMA)
        mu = stationary_distribution(self.P, pi)
        self.steps.append(self.num_timesteps)
        self.values.append(V)
        self.avg_rewards.append(float(mu @ self.R[np.arange(len(pi)), pi]))
        self.policies.append(pi)

    def _on_training_start(self):
        self.record()                       # step 0: the untrained network

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            self.record()
        return True


def run_one(issuing, seed, steps, P, R, dqn_kwargs=None, reward_offset=0.0):
    """Train one DQN and grade it exactly every EVAL_EVERY steps. M6 passes other settings."""
    inv = PerishableInventory(issuing=issuing, seed=seed)
    env = PerishableGymEnv(inventory=inv, reward_scale=REWARD_SCALE, max_days=MAX_DAYS,
                           reward_offset=reward_offset)
    kwargs = DQN_KWARGS if dqn_kwargs is None else dqn_kwargs
    model = DQN("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **kwargs)
    cb = ExactEvalCallback(inv, P, R, EVAL_EVERY)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb)
    return cb, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="20k steps, seed 0, nothing saved")
    args = parser.parse_args()
    steps = 20_000 if args.quick else TOTAL_STEPS
    seeds = [0] if args.quick else SEEDS

    e1 = np.load("results/E1_dp.npz")
    out = {}
    summary = {}
    for issuing in ISSUING:
        P, R = PerishableInventory(issuing=issuing).model()
        V_star = e1[f"{issuing}_V"]
        V_rule = e1[f"{issuing}_V_rule"]
        # sanity check: E1's saved V* is the value of E1's optimal policy under today's model
        pi_opt = e1[f"{issuing}_policy_opt"]
        assert np.allclose(policy_value(P, R, pi_opt, GAMMA), V_star, atol=1e-6)
        # long-run average daily reward of the optimum (the spec's pilot-table number)
        opt_avg_reward = float(e1[f"{issuing}_mu_opt"] @ R[np.arange(len(pi_opt)), pi_opt])

        values, avg_rewards, policies, secs = [], [], [], []
        for seed in seeds:
            cb, sec = run_one(issuing, seed, steps, P, R)
            values.append(cb.values)
            avg_rewards.append(cb.avg_rewards)
            policies.append(cb.policies)
            secs.append(sec)
            gap = 100 * (V_star.mean() - cb.values[-1].mean()) / V_star.mean()
            print(f"{issuing} seed {seed}: final gap {gap:5.2f}% of V*, "
                  f"best {100 * (V_star.mean() - max(v.mean() for v in cb.values)) / V_star.mean():5.2f}%, "
                  f"{sec:.0f} s", flush=True)

        values = np.array(values)                    # (seeds, evals, states)
        gap_pct = 100 * (V_star.mean() - values.mean(axis=2)) / V_star.mean()   # (seeds, evals)
        rule_gap_pct = 100 * (V_star.mean() - V_rule.mean()) / V_star.mean()
        out.update({
            f"{issuing}_steps": np.array(cb.steps),
            f"{issuing}_values": values,
            f"{issuing}_gap_pct": gap_pct,
            f"{issuing}_avg_reward": np.array(avg_rewards),
            f"{issuing}_policies": np.array(policies),
            f"{issuing}_V_star": V_star,
            f"{issuing}_rule_gap_pct": np.array(rule_gap_pct),
            f"{issuing}_opt_avg_reward": np.array(opt_avg_reward),
        })
        summary[issuing] = dict(
            V_star_mean=round(float(V_star.mean()), 2),
            rule_gap_pct=round(float(rule_gap_pct), 3),
            final_gap_pct_per_seed=[round(float(g), 3) for g in gap_pct[:, -1]],
            best_gap_pct_per_seed=[round(float(g), 3) for g in gap_pct.min(axis=1)],
            train_seconds=[round(s, 1) for s in secs],
        )

    if args.quick:
        print("quick run: nothing saved")
        return

    res = Path("results")
    np.savez(res / "E6a_dqn_m3.npz", seeds=np.array(seeds), **out)
    commit = subprocess.run(["git", "describe", "--always", "--dirty=+uncommitted changes"],
                            capture_output=True, text=True).stdout.strip()
    (res / "E6a_dqn_m3.json").write_text(json.dumps(dict(
        experiment="E6a", what="SB3 DQN at m=3 graded exactly against V* (E1) every eval step",
        params=json.load(open("results/E1_dp.json"))["params"], gamma=GAMMA,
        total_steps=steps, eval_every=EVAL_EVERY, reward_scale=REWARD_SCALE, max_days=MAX_DAYS,
        dqn_kwargs=DQN_KWARGS, seeds=seeds,
        metric="gap_pct = 100 * (mean_s V*(s) - mean_s V^pi(s)) / mean_s V*(s), uniform start like env.reset()",
        summary=summary, date=str(date.today()), git=commit,
    ), indent=2))
    print("saved results/E6a_dqn_m3.npz and .json")


if __name__ == "__main__":
    main()
