import json
import subprocess
from datetime import date

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from env.perishable import PerishableInventory
from dp.evaluate import policy_matrix, policy_value, q_values


def main():
    GAMMA = 0.99
    SOURCE = "results/E2_tabular_main.npz"

    d = np.load(SOURCE)
    results = {}
    errors = []

    for issuing in ["FIFO", "LIFO"]:
        env = PerishableInventory(issuing=issuing, lam=5)
        P, R = env.model()

        V_star = d[f"{issuing}_V_star"]
        Q_star = q_values(P, R, V_star, GAMMA)

        S = len(V_star)
        rho = np.full(S, 1 / S)
        idx = np.arange(S)

        assert np.array_equal(
            d[f"{issuing}_states"],
            np.asarray(env.states())
        )

        for name in ["Q-learning", "SARSA", "Monte Carlo"]:
            contributions = []
            occupancies = []
            gaps = []

            for seed in range(5):
                k = f"{issuing}_{name}_{seed}"
                policy = d[k+"_policies"][-1]

                P_pi = policy_matrix(P, policy)

                occupancy = spsolve(
                    sp.eye(S, format="csc")
                    - GAMMA * P_pi.T,
                    (1-GAMMA) * rho
                )

                assert np.isclose(occupancy.sum(), 1)
                assert occupancy.min() >= -1e-10

                loss = V_star - Q_star[idx, policy]

                contribution = (
                    occupancy * loss / (1-GAMMA)
                )

                reconstructed = contribution.sum()

                V_pi = policy_value(P, R, policy, GAMMA)
                exact_gap = rho @ (V_star - V_pi)
                saved_gap = d[k+"_gaps"][-1]

                error = abs(reconstructed - exact_gap)

                assert error < 1e-5
                assert abs(exact_gap - saved_gap) < 1e-5

                errors.append(error)
                contributions.append(contribution)
                occupancies.append(occupancy)
                gaps.append(reconstructed)

                print(
                    issuing, name, "Seed:", seed,
                    "Exact:", round(exact_gap, 6),
                    "Reconstructed:", round(reconstructed, 6),
                    "Error:", f"{error:.2e}"
                )

            key = f"{issuing}_{name}"

            results[key+"_contributions"] = np.array(
                contributions
            )
            results[key+"_occupancy"] = np.array(
                occupancies
            )
            results[key+"_gaps"] = np.array(gaps)

    np.savez_compressed(
        "results/E3_discounted_occupancy.npz",
        **results
    )

    metadata = {
        "experiment": "E3 exact performance gap decomposition",
        "source": SOURCE,
        "lambda": 5,
        "gamma": GAMMA,
        "seeds": list(range(5)),
        "initial_distribution": "uniform",
        "occupancy": "discounted occupancy of learned greedy policy",
        "max_reconstruction_error": float(max(errors)),
        "date": date.today().isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    }

    with open("results/E3_discounted_occupancy.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nAll 30 performance gap identities verified.")
    print("Maximum reconstruction error:", max(errors))


if __name__ == "__main__":
    main()
