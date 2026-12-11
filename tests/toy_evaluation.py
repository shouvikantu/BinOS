import numpy as np
from tests.toy_env import ToyEnvironment


def evaluate_policy(policy, gamma=0.99):
    env = ToyEnvironment()
    states = env.states()

    P = np.zeros((3, 3))
    r = np.zeros(3)

    for i, state in enumerate(states):
        action = policy[i]

        next_state, reward, _ = env.step(
            state, action
        )

        j = next_state[0]

        P[i, j] = 1.0
        r[i] = reward

    V = np.linalg.solve(
        np.eye(3) - gamma * P,
        r
    )

    return V


def evaluate_snapshot(snapshot, gamma=0.99):
    Q = snapshot["Q"]

    policy = [
        int(np.argmax(Q.get((s,), np.zeros(2))))
        for s in range(3)
    ]

    V = evaluate_policy(policy, gamma)
    optimal_V = evaluate_policy([1, 1, 1], gamma)

    return {
        "policy": policy,
        "value": float(V.mean()),
        "optimality_gap": float(
            (optimal_V - V).mean()
        ),
    }
