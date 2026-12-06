"""Perishable-inventory MDP (spec v2, sections 2 and 7; contract in docs/INTERFACE.md).

One day: observe stock by age -> order q (arrives fresh) -> demand D ~ Poisson(lam),
clipped at d_max -> sell (FIFO or LIFO) -> units with 1 day left expire -> rest ages.

State  x = (x_1, ..., x_{m-1}); x_i = units with i days left (x_1 expires today).
Action q in {0, ..., Q}.
"""
import itertools

import numpy as np
import scipy.sparse as sp
from scipy.stats import poisson


class PerishableInventory:
    def __init__(self, m=3, Q=10, lam=5.0, p=10, c=6, h=0.5, w=5, b=3,
                 issuing="FIFO", rho=None, seed=0, d_max=30):
        if m < 2:
            raise ValueError("m must be at least 2")
        if issuing not in ("FIFO", "LIFO"):
            raise ValueError("issuing must be 'FIFO' or 'LIFO'")
        if rho is not None:
            raise NotImplementedError("mixed customers (rho, E9) are optional and not built yet")
        self.m, self.Q, self.lam = m, Q, lam
        self.p, self.c, self.h, self.w, self.b = p, c, h, w, b
        self.issuing, self.rho, self.d_max = issuing, rho, d_max
        self.rng = np.random.default_rng(seed)
        # Number of states. We do not store the state list: at m=8 it has 1.9e7 tuples (GBs of memory).
        # A state's index is its value as a base-(Q+1) number, which gives the same order as states().
        self._S = (Q + 1) ** (m - 1)

    # ----- state space -----

    def states(self):
        """All states, built on demand (small m only). Last coordinate changes fastest."""
        return list(itertools.product(range(self.Q + 1), repeat=self.m - 1))

    def state_index(self, state):
        """Position of `state` in states(): read (x_1, ..., x_{m-1}) as digits in base Q+1."""
        state = tuple(state)
        if len(state) != self.m - 1 or any(not 0 <= x <= self.Q for x in state):
            raise KeyError(state)
        i = 0
        for x in state:
            i = i * (self.Q + 1) + int(x)
        return i

    def _decode(self, i):
        """Inverse of state_index: index -> state tuple."""
        digits = []
        for _ in range(self.m - 1):
            i, x = divmod(i, self.Q + 1)
            digits.append(x)
        return tuple(reversed(digits))

    def reset(self):
        """Random start state, uniform over all states (also what exploring starts need).
        Draws one integer in [0, S), exactly as the old list-based version did, so seeds give the same states."""
        return self._decode(int(self.rng.integers(self._S)))

    # ----- one day, with the demand given (deterministic) -----

    def _outcome(self, state, q, d):
        """Everything that does not involve randomness: shelf + order + demand d -> result."""
        if not 0 <= q <= self.Q:
            raise ValueError(f"order q must be in 0..{self.Q}, got {q}")
        shelf = list(state) + [q]          # shelf[0] = 1 day left (oldest) ... shelf[-1] = fresh
        order = range(len(shelf)) if self.issuing == "FIFO" else reversed(range(len(shelf)))
        left = d
        for i in order:                    # serve demand in issuing order
            sold = min(shelf[i], left)
            shelf[i] -= sold
            left -= sold
        sales, lost = d - left, left
        waste = shelf[0]                   # leftover with 1 day left expires
        next_state = tuple(shelf[1:])      # everything else loses one day
        carried = sum(next_state)
        reward = (self.p * sales - self.c * q - self.h * carried
                  - self.w * waste - self.b * lost)
        info = {"sales": sales, "lost": lost, "waste": waste, "carried": carried}
        return next_state, float(reward), info

    # ----- the simulator -----

    def step(self, state, q):
        d = min(int(self.rng.poisson(self.lam)), self.d_max)
        return self._outcome(state, q, d)

    # ----- the exact model (small m only) -----

    def model(self):
        """P: list over actions of sparse (S,S) matrices; R: dense (S,A) expected reward."""
        states = self.states()          # built once here; index i = position in this list
        S, A = len(states), self.Q + 1
        pmf = poisson.pmf(np.arange(self.d_max + 1), self.lam)
        pmf[-1] += poisson.sf(self.d_max, self.lam)   # tail mass on d_max (same as clipping)
        R = np.zeros((S, A))
        P = []
        for q in range(A):
            rows, cols, vals = [], [], []
            for i, s in enumerate(states):
                for d, pd in enumerate(pmf):
                    ns, r, _ = self._outcome(s, q, d)
                    rows.append(i)
                    cols.append(self.state_index(ns))
                    vals.append(pd)
                    R[i, q] += pd * r
            # duplicate (row, col) entries are summed when converting to CSR
            P.append(sp.coo_matrix((vals, (rows, cols)), shape=(S, S)).tocsr())
        return P, R


def accounting_profit(info, q, p=10, c=6, h=0.5):
    """Business profit: p*sales - c*q - h*carried. No waste/lost penalties (they only shape training)."""
    return p * info["sales"] - c * q - h * info["carried"]
