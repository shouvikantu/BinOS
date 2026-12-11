import numpy as np
from plots.make_figures import learning_curves


def main():
    d = np.load("results/E7_representation_main.npz")
    original = np.load("results/E2_tabular_main.npz")

    for issuing in ["FIFO", "LIFO"]:
        age = d[f"{issuing}_age_aware_gaps"]
        total = d[f"{issuing}_total_gaps"]
        steps = d[f"{issuing}_total_0_steps"]

        learning_curves(
            steps,
            {
                "Age-aware": age,
                "Total-stock": total
            },
            f"results/E7_learning_{issuing}.png",
            ylabel="Discounted optimality gap",
            reference=0,
            title=f"{issuing}: Effect of state representation"
        )

        difference = age[:, -1] - total[:, -1]
        ci = 2.776 * difference.std(ddof=1) / np.sqrt(5)

        print("\n" + issuing)
        print("Age-aware mean:", age[:, -1].mean())
        print("Total-stock mean:", total[:, -1].mean())
        print("Paired improvement:", difference.mean())
        print("95% CI:", difference.mean()-ci,
              difference.mean()+ci)

        for representation in ["Age-aware", "Total-stock"]:
            metrics = []

            for seed in range(5):
                if representation == "Age-aware":
                    key = f"{issuing}_Q-learning_{seed}"
                    metrics.append(original[key+"_metrics"])
                else:
                    key = f"{issuing}_total_{seed}"
                    metrics.append(d[key+"_metrics"])

            mean = np.mean(metrics, axis=0)

            print("\n" + representation)
            for label, value in zip(
                ["Reward", "Profit", "Waste rate", "Fill rate"],
                mean
            ):
                print(label + ":", round(value, 4))

    print("\nE7 analysis completed.")


if __name__ == "__main__":
    main()
