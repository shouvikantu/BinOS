import json
import numpy as np
import scipy.sparse as sp

from scipy.sparse.linalg import bicgstab
from dp.evaluate import policy_matrix, policy_value
from env.perishable import PerishableInventory

import experiments.e5_ql_scaling as scaling

residuals = []


def iterative_policy_value(P, R, policy, gamma):
    P_pi = policy_matrix(P, policy).tocsr()
    S = len(policy)

    rewards = R[np.arange(S), policy]

    A = sp.eye(S, format="csr") - gamma * P_pi

    V, status = bicgstab(
        A, rewards,
        rtol=1e-12,
        atol=1e-10,
        maxiter=5000
    )

    residual = np.max(np.abs(A @ V - rewards))

    if not np.isfinite(residual) or residual > 1e-7:
        V = np.zeros(S)

        for _ in range(10000):
            next_V = rewards + gamma * (P_pi @ V)

            if np.max(np.abs(next_V - V)) < 1e-8:
                V = next_V
                break

            V = next_V

        residual = np.max(np.abs(A @ V - rewards))

    assert np.isfinite(residual)
    assert residual <= 1e-7, residual

    residuals.append(float(residual))

    return V


if __name__ == "__main__":

    import sys

    if "--validate" in sys.argv:
        env = PerishableInventory(m=3, issuing="FIFO")
        P, R = env.model()

        d = np.load(
            "results/E5_ql_m3_seed0_main.npz"
        )

        policy = d["policies"][-1].astype(int)

        direct = policy_value(P, R, policy, 0.99)

        iterative = iterative_policy_value(
            P, R, policy, 0.99
        )

        error = np.max(np.abs(direct - iterative))

        print("Maximum value difference:", error)
        assert error < 1e-5

        print("Iterative evaluator validated.")

    else:
        scaling.policy_value = iterative_policy_value

        scaling.grade_one(6, 5, "main")

        metadata_path = "results/E5_ql_graded_m6_main.json"

        with open(metadata_path) as f:
            metadata = json.load(f)

        for row in metadata:
            row["evaluation_method"] = "BiCGSTAB with fixed-point fallback"
            row["max_bellman_residual"] = max(residuals)

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4)

        print("Maximum Bellman residual:", max(residuals))
