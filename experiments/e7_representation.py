import argparse
import json
import subprocess
from datetime import date

import numpy as np

from env.perishable import PerishableInventory
from agents.qlearning import QLearningAgent
from agents.observations import TotalStockObservation
from dp.evaluate import policy_value, business_metrics, expected_flows


def main(args):
    source = f"results/E2_tabular_{args.reference}"
    original = np.load(source + ".npz")

    with open(source + ".json") as f:
        reference = json.load(f)

    assert reference["lambda"] == 5
    assert reference["training_steps"] == args.steps
    assert reference["seeds"] == list(range(args.seeds))

    results = {}

    for issuing in ["FIFO", "LIFO"]:
        env = PerishableInventory(issuing=issuing, lam=5)
        states = env.states()

        assert np.array_equal(
            original[f"{issuing}_states"],
            np.asarray(states)
        )

        P, R = env.model()
        flows = expected_flows(env)
        V_star = original[f"{issuing}_V_star"]

        all_gaps = []

        for seed in range(args.seeds):
            train_env = TotalStockObservation(
                PerishableInventory(
                    issuing=issuing, lam=5, seed=seed
                )
            )

            agent = QLearningAgent(
                n_actions=11,
                seed=seed,
                gamma=0.99,
                alpha=0.1,
                epsilon_min=0.05
            )

            agent.train(
                train_env,
                episodes=args.steps // 500,
                episode_length=500
            )

            gaps = []
            policies = []

            for snapshot in agent.checkpoints:
                Q = snapshot["Q"]

                policy = np.array([
                    np.argmax(
                        Q.get((sum(s),), np.zeros(11))
                    )
                    for s in states
                ])

                V = policy_value(P, R, policy, 0.99)

                gaps.append(float((V_star - V).mean()))
                policies.append(policy)

            metrics = business_metrics(
                env, policies[-1], P=P, flows=flows
            )

            key = f"{issuing}_total_{seed}"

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
                agent.Q.get((s,), np.zeros(11))
                for s in range(21)
            ])

            reference_key = f"{issuing}_Q-learning_{seed}"

            full_gap = original[reference_key+"_gaps"][-1]

            assert agent.total_interactions == args.steps
            assert len(agent.Q) <= 21

            assert np.array_equal(
                results[key+"_steps"],
                original[reference_key+"_steps"]
            )

            assert all(
                policies[-1][i] ==
                agent.predict((sum(s),))
                for i, s in enumerate(states)
            )

            all_gaps.append(gaps)

            print(
                issuing, "Seed:", seed,
                "Age-aware gap:", round(full_gap, 3),
                "Total-stock gap:", round(gaps[-1], 3),
                "Reward:", round(metrics["reward"], 3),
                "Fill rate:", round(metrics["fill_rate"], 3),
                "Q-table states:", len(agent.Q),
                flush=True
            )

        results[f"{issuing}_total_gaps"] = np.asarray(all_gaps)

        results[f"{issuing}_age_aware_gaps"] = original[
            f"{issuing}_Q-learning_gaps"
        ]

        print(
            issuing,
            "Mean total-stock gap:",
            round(np.mean(np.asarray(all_gaps)[:, -1]), 3)
        )

    filename = f"results/E7_representation_{args.tag}"

    np.savez_compressed(filename + ".npz", **results)

    metadata = {
        "experiment": "E7 state representation",
        "lambda": 5,
        "gamma": 0.99,
        "alpha": 0.1,
        "epsilon_start": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay_steps": args.steps // 2,
        "episode_length": 500,
        "training_steps": args.steps,
        "seeds": list(range(args.seeds)),
        "issuing": ["FIFO", "LIFO"],
        "observations": ["age-aware", "total-stock"],
        "reference": source,
        "metrics": [
            "reward", "profit", "waste_rate", "fill_rate"
        ],
        "date": date.today().isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }

    with open(filename + ".json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("E7 results saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--reference", default="main")
    parser.add_argument("--tag", default="main")

    args = parser.parse_args()

    if args.steps <= 0 or args.steps % 5000 != 0:
        parser.error("--steps must be a positive multiple of 5000")

    main(args)
