import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from env.perishable import PerishableInventory
from agents.qlearning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.monte_carlo import MonteCarloAgent
from dp.value_iteration import value_iteration
from dp.evaluate import policy_value, business_metrics, expected_flows
from baselines.base_stock import best_base_stock


ALGORITHMS = {
    "Q-learning": QLearningAgent,
    "SARSA": SARSAAgent,
    "Monte Carlo": MonteCarloAgent
}

GAMMA = 0.99


def snapshot_policy(snapshot, states, n_actions):
    Q = snapshot["Q"]

    return np.array([
        np.argmax(Q.get(s, np.zeros(n_actions)))
        for s in states
    ], dtype=int)


def run_experiment(args):
    results = {}

    for issuing in ["FIFO", "LIFO"]:
        env = PerishableInventory(
            issuing=issuing, lam=args.lam
        )

        states = env.states()
        n_actions = env.Q + 1
        P, R = env.model()
        flows = expected_flows(env)

        _, Q_star, optimal, _ = value_iteration(
            P, R, GAMMA
        )

        V_star = policy_value(P, R, optimal, GAMMA)

        baseline = best_base_stock(
            env, P, R, GAMMA
        )

        results[f"{issuing}_V_star"] = V_star
        results[f"{issuing}_Q_star"] = Q_star
        results[f"{issuing}_optimal"] = optimal
        results[f"{issuing}_baseline"] = baseline["policy"]
        results[f"{issuing}_states"] = np.asarray(states)

        for name, Agent in ALGORITHMS.items():
            all_gaps = []

            for seed in range(args.seeds):
                train_env = PerishableInventory(
                    issuing=issuing,
                    lam=args.lam,
                    seed=seed
                )

                agent = Agent(
                    n_actions=n_actions,
                    seed=seed,
                    gamma=GAMMA,
                    alpha=0.1,
                    epsilon_min=0.05
                )

                agent.train(
                    train_env,
                    episodes=args.steps // 500,
                    episode_length=500
                )

                steps = []
                gaps = []
                policies = []

                for snapshot in agent.checkpoints:
                    policy = snapshot_policy(
                        snapshot, states, n_actions
                    )

                    V = policy_value(
                        P, R, policy, GAMMA
                    )

                    steps.append(snapshot["interactions"])
                    gaps.append(float((V_star - V).mean()))
                    policies.append(policy)

                final_policy = policies[-1]

                metrics = business_metrics(
                    env, final_policy, P=P, flows=flows
                )

                key = f"{issuing}_{name}_{seed}"

                results[f"{key}_steps"] = np.asarray(steps)
                results[f"{key}_gaps"] = np.asarray(gaps)
                results[f"{key}_policies"] = np.asarray(policies)

                results[f"{key}_Q"] = np.array([
                    agent.Q.get(s, np.zeros(n_actions))
                    for s in states
                ])

                results[f"{key}_visits"] = np.array([
                    [
                        agent.action_visits.get((s, a), 0)
                        for a in range(n_actions)
                    ]
                    for s in states
                ])

                results[f"{key}_updates"] = np.array([
                    [
                        agent.visits.get((s, a), 0)
                        for a in range(n_actions)
                    ]
                    for s in states
                ])

                results[f"{key}_metrics"] = np.array([
                    metrics["reward"],
                    metrics["profit"],
                    metrics["waste_rate"],
                    metrics["fill_rate"]
                ])

                all_gaps.append(gaps)

                print(
                    issuing, name, "Seed:", seed,
                    "Gap:", round(gaps[-1], 3),
                    "Reward:", round(metrics["reward"], 3),
                    "Fill rate:", round(metrics["fill_rate"], 3),
                    flush=True
                )

            results[f"{issuing}_{name}_gaps"] = np.array(
                all_gaps
            )

    Path("results").mkdir(exist_ok=True)

    filename = f"results/E2_tabular_{args.tag}"

    np.savez_compressed(filename + ".npz", **results)

    metadata = {
        "lambda": args.lam,
        "gamma": GAMMA,
        "alpha": 0.1,
        "epsilon_start": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay_steps": args.steps // 2,
        "episode_length": 500,
        "mc_update_length": 300,
        "training_steps": args.steps,
        "seeds": list(range(args.seeds)),
        "issuing": ["FIFO", "LIFO"],
        "initial_distribution": "uniform",
        "metrics": [
            "reward", "profit", "waste_rate", "fill_rate"
        ],
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }

    with open(filename + ".json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("Results saved:", filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--lam", type=float, default=5)
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--tag", default="main")

    args = parser.parse_args()

    if args.steps <= 0 or args.steps % 5000 != 0:
        parser.error("--steps must be a positive multiple of 5000")

    if args.seeds < 1:
        parser.error("--seeds must be positive")

    run_experiment(args)
