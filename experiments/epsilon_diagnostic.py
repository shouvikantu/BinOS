import numpy as np
import json
import subprocess

from env.perishable import PerishableInventory
from agents.sarsa import SARSAAgent
from agents.qlearning import QLearningAgent
from experiments.inventory_pilot import evaluate_policy


def main():
    results = {}

    for Agent in [SARSAAgent, QLearningAgent]:
        for epsilon_min in [0.05, 0.01]:
            values = []

            for seed in [0, 1, 2]:
                env = PerishableInventory(seed=seed)

                agent = Agent(
                    n_actions=env.Q + 1,
                    seed=seed,
                    alpha=0.1,
                    epsilon_min=epsilon_min
                )

                agent.train(
                    env,
                    episodes=400,
                    episode_length=500
                )

                metrics = evaluate_policy(agent.predict)
                values.append(metrics)

                print(
                    Agent.__name__,
                    "Epsilon:", epsilon_min,
                    "Seed:", seed,
                    "Metrics:", np.round(metrics, 3),
                    flush=True
                )

            key = f"{Agent.__name__}_{epsilon_min}"
            results[key] = np.asarray(values)

            print("MEAN:", key,
                  np.round(results[key].mean(axis=0), 3))

    np.savez("results/pilot_epsilon.npz", **results)

    metadata = {
        "training_seeds": [0, 1, 2],
        "evaluation_seeds": list(range(1000, 1020)),
        "training_interactions": 200000,
        "episode_length": 500,
        "alpha": 0.1,
        "gamma": 0.99,
        "epsilon_min_values": [0.05, 0.01],
        "issuing": "FIFO",
        "lambda": 5,
        "metrics": ["reward", "profit", "waste", "lost"],
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }

    with open("results/pilot_epsilon.json", "w") as f:
        json.dump(metadata, f, indent=4)


if __name__ == "__main__":
    main()
