"""Policy iteration (from scratch, NumPy + sparse matrices).

RL idea (evaluate, then improve):
- Take any plan. Work out exactly how good it is (policy evaluation: solve a linear system).
- Then, in every shelf situation, switch to the order that looks best given those values (policy improvement).
- Repeat. Each round the plan can only get better, and when no shelf wants to change, the plan is optimal.
- It usually needs far fewer rounds than value iteration, but each round does more work.
"""
import time

import numpy as np

from dp.evaluate import policy_value, q_values


def policy_iteration(P, R, gamma, max_iter=1000):
    """Returns (V, Q, policy, info). Starts from 'never order'. Switches only on a strict improvement (no ping-pong on ties)."""
    S = R.shape[0]
    idx = np.arange(S)
    policy = np.zeros(S, dtype=int)
    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        V = policy_value(P, R, policy, gamma)
        Q = q_values(P, R, V, gamma)
        best = Q.argmax(axis=1)
        new_policy = np.where(Q[idx, best] > Q[idx, policy] + 1e-10, best, policy)
        if np.array_equal(new_policy, policy):
            return V, Q, policy, {"iterations": it, "seconds": time.perf_counter() - t0}
        policy = new_policy
    raise RuntimeError("policy_iteration did not settle")
