import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


COLORS = {
    "Q-learning": "#397fba",
    "SARSA": "#38946b",
    "Monte Carlo": "#d97706",
    "DQN": "#806bb3",
    "DP": "#444444",
    "Base-stock": "#999999",
}


def save_figure(fig, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def learning_curves(
    steps, results, filename,
    ylabel="Optimality gap",
    reference=None,
    title="Learning comparison",
    critical_value=2.776,
):
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, values in results.items():
        values = np.asarray(values)

        mean = values.mean(axis=0)
        n_seeds = values.shape[0]

        color = COLORS.get(name)

        line, = ax.plot(
            steps, mean,
            label=name, color=color
        )

        if n_seeds > 1:
            sem = (
                values.std(axis=0, ddof=1)
                / np.sqrt(n_seeds)
            )
            ci = critical_value * sem

            ax.fill_between(
                steps,
                mean - ci,
                mean + ci,
                color=line.get_color(),
                alpha=0.15,
            )

    if reference is not None:
        ax.axhline(
            reference,
            linestyle="--",
            color="black",
            label="Reference",
        )

    ax.set_xlabel("Environment interactions")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, filename)


def heatmap(
    values, filename,
    title="Policy heatmap",
    colorbar_label="Order quantity",
    cmap="Blues",
):
    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        values,
        origin="lower",
        cmap=cmap,
        aspect="auto",
    )

    fig.colorbar(image, ax=ax, label=colorbar_label)

    ax.set_xlabel("Stock with 2 days remaining")
    ax.set_ylabel("Stock expiring today")
    ax.set_title(title)

    save_figure(fig, filename)


def scalability_plot(
    sizes, results, filename,
    ylabel="Runtime (seconds)",
    log_scale=True,
):
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, values in results.items():
        ax.plot(
            sizes, values,
            marker="o",
            label=name,
            color=COLORS.get(name),
        )

    if log_scale:
        ax.set_yscale("log")

    ax.set_xlabel("Shelf life (days)")
    ax.set_ylabel(ylabel)
    ax.set_title("Scalability comparison")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, filename)
