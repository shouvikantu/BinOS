import numpy as np
from plots.make_figures import learning_curves


def main():
    original = np.load("results/E2_tabular_main.npz")
    fixed = np.load("results/MC_stability.npz")

    for issuing in ["FIFO", "LIFO"]:
        steps = original[f"{issuing}_Monte Carlo_0_steps"]

        results = {
            "Original MC": original[
                f"{issuing}_Monte Carlo_gaps"
            ],
            "Small alpha": fixed[
                f"{issuing}_small_alpha_gaps"
            ],
            "Adaptive alpha": fixed[
                f"{issuing}_adaptive_alpha_gaps"
            ]
        }

        for name, gaps in results.items():
            print(
                issuing, name,
                "Final mean:", round(gaps[:, -1].mean(), 3),
                "Late-training variability:",
                round(gaps[:, -10:].std(axis=1, ddof=1).mean(), 3)
            )

        learning_curves(
            steps,
            results,
            f"results/MC_stability_{issuing}.png",
            ylabel="Discounted optimality gap",
            reference=0,
            title=f"{issuing}: Monte Carlo stability"
        )


if __name__ == "__main__":
    main()
