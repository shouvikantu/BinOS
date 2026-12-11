import numpy as np
from plots.make_figures import learning_curves


def main():
    d = np.load("results/E2_tabular_main.npz")

    for issuing in ["FIFO", "LIFO"]:
        steps = d[f"{issuing}_Q-learning_0_steps"]

        results = {
            name: d[f"{issuing}_{name}_gaps"]
            for name in ["Q-learning", "SARSA", "Monte Carlo"]
        }

        learning_curves(
            steps,
            results,
            f"results/E2_learning_{issuing}.png",
            ylabel="Discounted optimality gap",
            reference=0,
            title=f"{issuing}: Common learning rate (alpha = 0.1)"
        )

        print(issuing, "Original comparison saved.")


if __name__ == "__main__":
    main()
