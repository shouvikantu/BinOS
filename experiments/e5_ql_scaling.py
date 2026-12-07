import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from datetime import date

import numpy as np
import psutil

from agents.qlearning import QLearningAgent
from env.perishable import PerishableInventory
from dp.value_iteration import value_iteration
from dp.evaluate import policy_value

OUT = Path("results")
GAMMA = 0.99
THRESHOLD = 100
INTERVAL = 50000


def peak_rss():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset

    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class ScalingAgent(QLearningAgent):

    def prepare(self, env, budget):
        self.env = env
        self.budget = budget
        self.saved_policies = []
        self.saved_steps = []
        self.saved_seconds = []
        self.capture_seconds = 0
        self.started = time.perf_counter()

    def snapshot(self):
        step = self.total_interactions

        if step % INTERVAL == 0 or step == self.budget:
            t = time.perf_counter()

            seconds = t - self.started - self.capture_seconds

            S = (self.env.Q + 1) ** (self.env.m - 1)
            policy = np.zeros(S, dtype=np.uint8)

            for state, values in self.Q.items():
                policy[self.env.state_index(state)] = np.argmax(values)

            self.saved_policies.append(policy)
            self.saved_steps.append(step)
            self.saved_seconds.append(seconds)

            self.capture_seconds += time.perf_counter() - t

        return {"interactions": step}


def train_one(m, seed, steps, tag):
    baseline = peak_rss()

    env = PerishableInventory(
        m=m, issuing="FIFO", lam=5, seed=seed
    )

    agent = ScalingAgent(
        n_actions=11,
        alpha=0.1,
        gamma=GAMMA,
        epsilon_min=0.05,
        seed=seed
    )

    agent.prepare(env, steps)

    agent.train(
        env,
        episodes=steps // 500,
        episode_length=500
    )

    training_seconds = (
        time.perf_counter()
        - agent.started
        - agent.capture_seconds
    )

    peak = peak_rss()

    assert agent.total_interactions == steps
    assert agent.saved_steps[-1] == steps

    prefix = OUT / f"E5_ql_m{m}_seed{seed}_{tag}"

    np.savez_compressed(
        str(prefix) + ".npz",
        policies=np.asarray(agent.saved_policies),
        steps=np.asarray(agent.saved_steps),
        seconds=np.asarray(agent.saved_seconds)
    )

    meta = {
        "m": m,
        "seed": seed,
        "lambda": 5,
        "gamma": GAMMA,
        "alpha": 0.1,
        "issuing": "FIFO",
        "states": 11 ** (m-1),
        "visited_qtable_states": len(agent.Q),
        "training_steps": steps,
        "training_seconds": training_seconds,
        "capture_seconds": agent.capture_seconds,
        "baseline_rss_bytes": baseline,
        "peak_rss_bytes": peak,
        "date": date.today().isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }

    with open(str(prefix) + ".json", "w") as f:
        json.dump(meta, f, indent=4)

    print(
        f"m={m}, seed={seed}, "
        f"training={training_seconds:.2f}s, "
        f"peak memory={peak/1e6:.1f}MB, "
        f"Q-table states={len(agent.Q)}",
        flush=True
    )


def grade_one(m, seeds, tag):
    env = PerishableInventory(
        m=m, issuing="FIFO", lam=5
    )

    P, R = env.model()

    V, Q, optimal, info = value_iteration(
        P, R, GAMMA
    )

    V_star = policy_value(P, R, optimal, GAMMA)

    rows = []
    results = {}

    for seed in range(seeds):
        prefix = OUT / f"E5_ql_m{m}_seed{seed}_{tag}"

        d = np.load(str(prefix) + ".npz")

        with open(str(prefix) + ".json") as f:
            meta = json.load(f)

        policies = d["policies"]
        steps = d["steps"]
        seconds = d["seconds"]

        t = time.perf_counter()
        gaps = []

        for policy in policies:
            V_pi = policy_value(
                P, R, policy.astype(int), GAMMA
            )

            gaps.append(float((V_star - V_pi).mean()))

        evaluation_seconds = time.perf_counter() - t
        gaps = np.asarray(gaps)

        assert gaps.min() >= -1e-5

        hits = np.where(gaps <= THRESHOLD)[0]

        sustained = [
            i+4 for i in range(len(gaps)-4)
            if np.all(gaps[i:i+5] <= THRESHOLD)
        ]

        first = int(hits[0]) if len(hits) else None
        stable = sustained[0] if sustained else None

        meta.update({
            "final_gap": float(gaps[-1]),
            "threshold": THRESHOLD,
            "first_hit_steps": int(steps[first])
                if first is not None else None,
            "first_hit_seconds": float(seconds[first])
                if first is not None else None,
            "sustained_hit_steps": int(steps[stable])
                if stable is not None else None,
            "evaluation_seconds": evaluation_seconds
        })

        rows.append(meta)

        results[f"seed{seed}_gaps"] = gaps
        results[f"seed{seed}_steps"] = steps
        results[f"seed{seed}_seconds"] = seconds

        print(
            f"m={m}, seed={seed}, "
            f"final gap={gaps[-1]:.3f}, "
            f"threshold hit={meta['first_hit_steps']}, "
            f"time to threshold={meta['first_hit_seconds']}, "
            f"grading={evaluation_seconds:.2f}s",
            flush=True
        )

    prefix = OUT / f"E5_ql_graded_m{m}_{tag}"

    np.savez_compressed(str(prefix)+".npz", **results)

    with open(str(prefix)+".json", "w") as f:
        json.dump(rows, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--phase",
        choices=["train", "train-one", "grade", "grade-one"],
        default="train")

    parser.add_argument("--m", nargs="+", type=int,
                        default=[2, 3, 4, 5, 6])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--tag", default="main")

    args = parser.parse_args()

    if args.steps <= 0 or args.steps % INTERVAL:
        parser.error("Steps must be a positive multiple of 50000")

    OUT.mkdir(exist_ok=True)

    if args.phase == "train-one":
        train_one(args.m[0], args.seed, args.steps, args.tag)

    elif args.phase == "grade-one":
        grade_one(args.m[0], args.seeds, args.tag)

    elif args.phase == "train":
        for m in args.m:
            for seed in range(args.seeds):
                subprocess.run([
                    sys.executable, "-m",
                    "experiments.e5_ql_scaling",
                    "--phase", "train-one",
                    "--m", str(m),
                    "--seed", str(seed),
                    "--steps", str(args.steps),
                    "--tag", args.tag
                ], check=True)

    elif args.phase == "grade":
        for m in args.m:
            subprocess.run([
                sys.executable, "-m",
                "experiments.e5_ql_scaling",
                "--phase", "grade-one",
                "--m", str(m),
                "--seeds", str(args.seeds),
                "--tag", args.tag
            ], check=True)
