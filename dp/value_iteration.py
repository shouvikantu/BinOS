"""Value iteration (from scratch, NumPy + sparse matrices).

RL idea (Bellman optimality):
- The best total score from a shelf is: the best order today of (today's expected score + gamma * expected best
  score from tomorrow's shelf). V*(s) = max_a [ R(s,a) + gamma * sum_s' P(s'|s,a) V*(s') ].
- Start with V = 0 and apply that formula over and over. Each pass makes the values more accurate
  (the error shrinks by a factor gamma), until they stop changing. Then the best order in each shelf is read off.
- It needs the whole rulebook (P and R), which is why it only works for small shops.
"""
import time

import numpy as np
import scipy.sparse as sp


def value_iteration(P, R, gamma, tol=1e-10, max_iter=100_000):
    """Returns (V, Q, policy, info). Ties between equally good orders go to the smaller order."""
    S, A = R.shape
    PA = sp.vstack(P).tocsr()                      # all actions stacked: one matrix-vector product per sweep
    V = np.zeros(S)
    t0 = time.perf_counter()
    residual = np.inf
    for it in range(1, max_iter + 1):
        Q = R + gamma * (PA @ V).reshape(A, S).T
        V_new = Q.max(axis=1)
        residual = float(np.abs(V_new - V).max())
        V = V_new
        if residual < tol:
            break
    Q = R + gamma * (PA @ V).reshape(A, S).T
    policy = Q.argmax(axis=1)
    return V, Q, policy, {"iterations": it, "residual": residual, "seconds": time.perf_counter() - t0}
