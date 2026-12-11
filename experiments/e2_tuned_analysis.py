import numpy as np
from plots.make_figures import learning_curves


def main():
    original = np.load("results/E2_tabular_main.npz")
    mc = np.load("results/MC_stability.npz")
    sarsa = np.load("results/SARSA_stability.npz")
    ql = np.load("results/QL_stability.npz")

    for issuing in ["FIFO", "LIFO"]:
        steps = original[f"{issuing}_Q-learning_0_steps"]

        tuned = {
            "Q-learning": original[
                f"{issuing}_Q-learning_gaps"
            ],
            "SARSA": sarsa[
                f"{issuing}_adaptive_alpha_gaps"
            ],
            "Monte Carlo": mc[
                f"{issuing}_adaptive_alpha_gaps"
            ]
        }

        learning_curves(
            steps,
            tuned,
            f"results/E2_tuned_{issuing}.png",
            ylabel="Discounted optimality gap",
            reference=0,
            title=f"{issuing}: Selected step-size configurations"
        )

        for name, data in [
            ("Q-learning", ql),
            ("SARSA", sarsa),
            ("Monte Carlo", mc)
        ]:
            configs = {
                "Original": original[f"{issuing}_{name}_gaps"],
                "Small alpha": data[f"{issuing}_small_alpha_gaps"],
                "Adaptive alpha": data[f"{issuing}_adaptive_alpha_gaps"]
            }

            for config, gaps in configs.items():
                final = gaps[:, -1]
                ci = 2.776 * final.std(ddof=1) / np.sqrt(5)
                variability = gaps[:, -10:].std(
                    axis=1, ddof=1
                ).mean()

                print(
                    issuing, name, config,
                    "Final gap:", round(final.mean(), 3),
                    "CI half-width:", round(ci, 3),
                    "Late variability:", round(variability, 3)
                )

    print("Analysis completed.")


if __name__ == "__main__":
    main()
