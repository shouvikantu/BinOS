import numpy as np
import matplotlib.pyplot as plt
import json
import subprocess

from env.perishable import PerishableInventory
from dp.evaluate import stationary_distribution


def main():
    d = np.load("results/E2_tabular_main.npz")
    algorithms = ["Q-learning", "SARSA", "Monte Carlo"]

    results = {}

    for issuing in ["FIFO", "LIFO"]:
        env = PerishableInventory(issuing=issuing, lam=5)
        P, R = env.model()

        Q_star = d[f"{issuing}_Q_star"]
        optimal = d[f"{issuing}_optimal"]
        mu_star = stationary_distribution(P, optimal)

        idx = np.arange(len(env.states()))
        maps = []

        for name in algorithms:
            visits_all = []
            losses_all = []
            weighted_all = []
            metrics_all = []

            for seed in range(5):
                k = f"{issuing}_{name}_{seed}"

                policy = d[k+"_policies"][-1]
                visits = d[k+"_visits"]
                state_visits = visits.sum(axis=1)
                frequency = state_visits / state_visits.sum()

                loss = Q_star.max(axis=1) - Q_star[idx, policy]
                weighted = mu_star * loss

                visits_all.append(state_visits)
                losses_all.append(loss)
                weighted_all.append(weighted)

                metrics_all.append([
                    np.count_nonzero(visits) / visits.size,
                    loss.mean(),
                    frequency @ loss,
                    mu_star @ loss
                ])

            key = f"{issuing}_{name}"

            results[key+"_visits"] = np.asarray(visits_all)
            results[key+"_loss"] = np.asarray(losses_all)
            results[key+"_weighted_loss"] = np.asarray(weighted_all)
            results[key+"_metrics"] = np.asarray(metrics_all)

            maps.append([
                np.log10(np.mean(visits_all, axis=0)+1),
                np.mean(losses_all, axis=0),
                np.mean(weighted_all, axis=0)
            ])

        results[issuing+"_mu_star"] = mu_star

        fig, axes = plt.subplots(3, 3, figsize=(13, 11),
                                constrained_layout=True)

        labels = [
            "Log10(mean visits + 1)",
            "Action-value loss",
            "Optimal-weighted loss"
        ]

        for row in range(3):
            vmax = max(m[row].max() for m in maps)

            for col, name in enumerate(algorithms):
                ax = axes[row, col]

                im = ax.imshow(
                    maps[col][row].reshape(11, 11),
                    origin="lower",
                    cmap="viridis" if row == 0 else "magma",
                    vmin=0,
                    vmax=vmax if vmax > 0 else 1
                )

                ax.set_title(name)
                ax.set_xlabel("Stock with 2 days left")
                ax.set_ylabel("Stock expiring today")
                ax.set_xticks(range(0, 11, 2))
                ax.set_yticks(range(0, 11, 2))

            fig.colorbar(
                im, ax=axes[row, :],
                label=labels[row]
            )

        fig.suptitle(f"{issuing}: Visitation and action-value loss")

        fig.savefig(
            f"results/E3_heatmaps_{issuing}.png",
            dpi=300
        )

        plt.close(fig)

        print(issuing, "Heatmaps saved.")

    np.savez_compressed("results/E3_visitation.npz", **results)

    metadata = {
        "lambda": 5,
        "seeds": list(range(5)),
        "alpha": 0.1,
        "gamma": 0.99,
        "training_steps": 1000000,
        "source": "results/E2_tabular_main.npz",
        "weighting": "optimal policy stationary distribution",
        "metrics": [
            "state_action_coverage",
            "unweighted_loss",
            "training_weighted_loss",
            "optimal_weighted_loss"
        ],
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }

    with open("results/E3_visitation.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("E3 analysis completed.")


if __name__ == "__main__":
    main()
