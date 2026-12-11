import json
import numpy as np
import matplotlib.pyplot as plt


def main():
    with open("results/E5_dp_scaling.json") as f:
        dp = json.load(f)["rows"]

    ms = np.array([2, 3, 4, 5, 6])

    training = []
    memory = []
    hit_time = []
    hit_steps = []
    final_gap = []
    final_ci = []
    success = []
    final_success = []
    coverage = []

    for m in ms:
        with open(f"results/E5_ql_graded_m{m}_main.json") as f:
            rows = json.load(f)

        hits = [
            r for r in rows
            if r["first_hit_steps"] is not None
        ]

        gaps = np.array([r["final_gap"] for r in rows])

        training.append(np.mean([
            r["training_seconds"] for r in rows
        ]))

        memory.append(np.mean([
            r["peak_rss_bytes"] for r in rows
        ]) / 1e6)

        hit_time.append(np.mean([
            r["first_hit_seconds"] for r in hits
        ]) if hits else np.nan)

        hit_steps.append(np.mean([
            r["first_hit_steps"] for r in hits
        ]) if hits else np.nan)

        coverage.append(np.mean([
            r["visited_qtable_states"] / r["states"]
            for r in rows
        ]))

        final_gap.append(gaps.mean())
        final_ci.append(2.776 * gaps.std(ddof=1) / np.sqrt(5))

        success.append(len(hits))
        final_success.append(int(np.sum(gaps <= 100)))

    dp_time = [
        r["build_seconds"] + r["vi_seconds"]
        for r in dp
    ]

    dp_memory = [
        r["peak_rss_bytes"] / 1e6 for r in dp
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9),
        constrained_layout=True
    )

    ax = axes[0, 0]

    ax.plot(ms, dp_time, "o-", label="DP: build + solve")
    ax.plot(ms, training, "s-", label="QL: full budget")
    ax.plot(ms, hit_time, "^-", label="QL: successful hits")
    ax.set_yscale("log")
    ax.set_ylabel("Wall-clock seconds")
    ax.set_title("Computational cost")
    ax.legend()

    ax = axes[0, 1]

    ax.plot(ms, dp_memory, "o-", label="DP")
    ax.plot(ms, memory, "s-", label="Q-learning")
    ax.set_yscale("log")
    ax.set_ylabel("Peak process memory (MB)")
    ax.set_title("Memory scalability")
    ax.legend()

    ax = axes[1, 0]

    ax.plot(ms, hit_steps, "o-")
    ax.axhline(1000000, linestyle="--",
               color="gray", label="Training budget")

    for m, steps, n in zip(ms, hit_steps, success):
        if np.isfinite(steps):
            ax.annotate(
                f"{n}/5", (m, steps),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center"
            )

    ax.set_ylabel("Environment interactions")
    ax.set_title("Mean first hit among successful seeds")
    ax.legend()

    ax = axes[1, 1]

    ax.errorbar(
        ms, final_gap, yerr=final_ci,
        fmt="o-", capsize=5
    )

    ax.axhline(100, linestyle="--",
               color="gray", label="Target gap")

    ax.set_ylabel("Discounted optimality gap")
    ax.set_title("Final policy quality (95% CI)")
    ax.legend()

    for ax in axes.flat:
        ax.set_xlabel("Shelf life (m)")
        ax.set_xticks(ms)
        ax.grid(alpha=0.25)

    fig.suptitle(
        "E5: Scalability of exact DP and tabular Q-learning\n"
        "Resource measurements collected on different machines"
    )

    fig.savefig("results/E5_combined_scaling.png", dpi=300)
    plt.close(fig)

    np.savez_compressed(
        "results/E5_ql_summary.npz",
        m=ms,
        training_seconds=training,
        peak_memory_mb=memory,
        first_hit_seconds=hit_time,
        first_hit_steps=hit_steps,
        final_gap=final_gap,
        final_ci=final_ci,
        successful_seeds=success,
        final_successful_seeds=final_success,
        coverage=coverage
    )

    print("E5 summary and figure saved.")


if __name__ == "__main__":
    main()
