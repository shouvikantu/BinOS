import json
import subprocess
import numpy as np

from env.perishable import PerishableInventory
from agents.qlearning import QLearningAgent
from dp.evaluate import policy_value, business_metrics, expected_flows
from experiments.e2_tabular import snapshot_policy


def main():
    original = np.load("results/E2_tabular_main.npz")

    results = {}

    configs = {
        "small_alpha": {
            "alpha": 0.01,
            "adaptive_alpha": False
        },
        "adaptive_alpha": {
            "alpha": 0.1,
            "adaptive_alpha": True
        }
    }

    for issuing in ["FIFO", "LIFO"]:
        env = PerishableInventory(issuing=issuing, lam=5)
        states = env.states()

        P, R = env.model()
        flows = expected_flows(env)

        V_star = original[f"{issuing}_V_star"]

        for config_name, config in configs.items():
            all_gaps = []

            for seed in range(5):
                train_env = PerishableInventory(
                    issuing=issuing,
                    lam=5,
                    seed=seed
                )

                agent = QLearningAgent(
                    n_actions=11,
                    seed=seed,
                    gamma=0.99,
                    epsilon_min=0.05,
                    **config
                )

                agent.train(
                    train_env,
                    episodes=2000,
                    episode_length=500
                )

                gaps = []
                policies = []

                for snapshot in agent.checkpoints:
                    policy = snapshot_policy(
                        snapshot, states, 11
                    )

                    V = policy_value(P, R, policy, 0.99)

                    gaps.append(float((V_star - V).mean()))
                    policies.append(policy)

                metrics = business_metrics(
                    env, policies[-1], P=P, flows=flows
                )

                key = f"{issuing}_{config_name}_{seed}"

                results[key+"_gaps"] = np.asarray(gaps)
                results[key+"_policies"] = np.asarray(policies)
                results[key+"_steps"] = np.array([
                    s["interactions"] for s in agent.checkpoints
                ])

                results[key+"_metrics"] = np.array([
                    metrics["reward"],
                    metrics["profit"],
                    metrics["waste_rate"],
                    metrics["fill_rate"]
                ])

                results[key+"_Q"] = np.array([
                    agent.Q.get(s, np.zeros(11))
                    for s in states
                ])

                all_gaps.append(gaps)

                print(
                    issuing, config_name,
                    "Seed:", seed,
                    "Gap:", round(gaps[-1], 3),
                    "Reward:", round(metrics["reward"], 3),
                    "Empty order:", policies[-1][0],
                    "Last 10 gap mean:",
                    round(np.mean(gaps[-10:]), 3),
                    flush=True
                )

            results[f"{issuing}_{config_name}_gaps"] = (
                np.asarray(all_gaps)
            )

            print(
                "MEAN FINAL GAP:",
                round(np.mean(np.asarray(all_gaps)[:, -1]), 3)
            )

            np.savez_compressed(
                "results/QL_stability.npz", **results
            )

    metadata = {
        "lambda": 5,
        "gamma": 0.99,
        "training_steps": 1000000,
        "episode_length": 500,
        "algorithm": "Q-learning",
        "epsilon_start": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay_steps": 500000,
        "seeds": list(range(5)),
        "issuing": ["FIFO", "LIFO"],
        "configs": configs,
        "adaptive_exponent": 0.6,
        "metrics": ["reward", "profit", "waste_rate", "fill_rate"],
        "original_reference": "results/E2_tabular_main.npz",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }

    with open("results/QL_stability.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("Stability experiment completed.")


if __name__ == "__main__":
    main()
