import json
import numpy as np
from pathlib import Path

from tests.toy_env import ToyEnvironment
from tests.toy_evaluation import evaluate_snapshot

from agents.qlearning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.monte_carlo import MonteCarloAgent

from plots.make_figures import learning_curves


SEEDS = [0, 1, 2, 3, 4]

ALGORITHMS = {
    "Q-learning": (QLearningAgent, 200, 100),
    "SARSA": (SARSAAgent, 200, 100),
    "Monte Carlo": (MonteCarloAgent, 40, 500),
}


def main():
    results = {}
    steps = np.arange(0, 20001, 5000)

    for name, config in ALGORITHMS.items():
        agent_class, episodes, episode_length = config

        gaps = []

        for seed in SEEDS:
            env = ToyEnvironment(seed=seed)

            agent = agent_class(
                n_actions=2,
                seed=seed,
            )

            agent.train(
                env,
                episodes=episodes,
                episode_length=episode_length,
            )

            assert [
                c["interactions"]
                for c in agent.checkpoints
            ] == steps.tolist()

            evaluations = [
                evaluate_snapshot(checkpoint)
                for checkpoint in agent.checkpoints
            ]

            gaps.append([
                result["optimality_gap"]
                for result in evaluations
            ])

            print(
                name,
                "Seed:", seed,
                "Policy:", evaluations[-1]["policy"],
                "Final gap:",
                round(gaps[-1][-1], 4)
            )

        results[name] = np.asarray(gaps)

    Path("results").mkdir(exist_ok=True)

    np.savez(
        "results/toy_learning.npz",
        steps=steps,
        **results,
    )

    metadata = {
        "environment": "deterministic toy MDP",
        "seeds": SEEDS,
        "interactions_per_run": 20000,
        "gamma": 0.99,
        "alpha": 0.1,
        "epsilon_start": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay_steps": 10000,
        "mc_update_length": 300,
        "initial_distribution": "uniform",
        "metric": "mean discounted optimality gap",
        "algorithms": {
            name: {
                "episodes": config[1],
                "episode_length": config[2],
            }
            for name, config in ALGORITHMS.items()
        },
    }

    with open("results/toy_learning.json", "w") as f:
        json.dump(metadata, f, indent=4)

    learning_curves(
        steps,
        results,
        "results/toy_learning.png",
        ylabel="Discounted optimality gap",
        reference=0,
        title="Toy MDP: Tabular RL comparison",
    )


if __name__ == "__main__":
    main()
