"""Exact evaluation tools (H4). Everything here works on the exact model (P, R) from env.model().

RL ideas used here:
- V^pi (value of a policy): the total discounted score you expect if you follow pi forever.
  It satisfies V = R_pi + gamma * P_pi V, a linear system, so we solve it exactly (no simulation noise).
- Q(s, a): the value of ordering a today and then following the values V afterwards.
- mu (stationary distribution): how often a policy finds the shop in each shelf situation in the long run.
  Used to weight mistakes by how much they matter (E3) and to compute business numbers (profit, waste, fill rate).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import poisson


def q_values(P, R, V, gamma):
    """Q[s, a] = R[s, a] + gamma * sum_s' P[a][s, s'] V[s']."""
    S, A = R.shape
    return R + gamma * (sp.vstack(P).tocsr() @ V).reshape(A, S).T


def policy_matrix(P, policy):
    """P_pi: row s is row s of P[policy[s]] (the transitions you get by following the policy)."""
    policy = np.asarray(policy)
    Pp = None
    for a, Pa in enumerate(P):
        part = sp.diags((policy == a).astype(float)) @ Pa
        Pp = part if Pp is None else Pp + part
    return Pp.tocsr()


def policy_value(P, R, policy, gamma):
    """Exact V^pi: solve (I - gamma P_pi) V = R_pi."""
    policy = np.asarray(policy)
    Rp = R[np.arange(len(policy)), policy]
    A = (sp.identity(len(policy), format="csc") - gamma * policy_matrix(P, policy)).tocsc()
    return spla.spsolve(A, Rp)


def stationary_distribution(P, policy, start=None, tol=1e-13, max_iter=200_000):
    """Long-run share of days spent in each shelf situation when following `policy`.

    Starts from `start` (default: uniform, like env.reset()) and moves the distribution forward until it stops
    changing. We use the 'lazy' chain (stay put with prob 1/2) which has the same long-run behaviour but
    cannot oscillate, so the loop always settles.
    """
    Pp = policy_matrix(P, policy)
    S = Pp.shape[0]
    lazy = (0.5 * (sp.identity(S, format="csr") + Pp)).T.tocsr()
    d = np.full(S, 1.0 / S) if start is None else np.asarray(start, dtype=float)
    for _ in range(max_iter):
        d_next = lazy @ d
        if np.abs(d_next - d).sum() < tol:
            return d_next
        d = d_next
    raise RuntimeError("stationary_distribution did not settle")


def expected_flows(env):
    """Expected sales, lost, waste and carried for every (state, order), averaging over demand."""
    pmf = poisson.pmf(np.arange(env.d_max + 1), env.lam)
    pmf[-1] += poisson.sf(env.d_max, env.lam)       # same tail rule as env.model()
    states = env.states()
    out = {k: np.zeros((len(states), env.Q + 1)) for k in ("sales", "lost", "waste", "carried")}
    for i, s in enumerate(states):
        for q in range(env.Q + 1):
            for d, pd in enumerate(pmf):
                _, _, info = env._outcome(s, q, d)
                for k in out:
                    out[k][i, q] += pd * info[k]
    return out


def business_metrics(env, policy, P=None, flows=None, start=None):
    """Per-day numbers in the long run: accounting profit, training reward, waste rate, fill rate.

    profit = p*sales - c*q - h*carried (no w or b penalties: those only shape training).
    waste rate = share of ordered loaves that expire. fill rate = share of customers served.
    """
    policy = np.asarray(policy)
    P = env.model()[0] if P is None else P
    flows = expected_flows(env) if flows is None else flows
    mu = stationary_distribution(P, policy, start)
    idx = np.arange(len(policy))
    e = {k: float(mu @ flows[k][idx, policy]) for k in flows}
    e_q = float(mu @ policy)
    profit = env.p * e["sales"] - env.c * e_q - env.h * e["carried"]
    demand = e["sales"] + e["lost"]
    return {
        "profit": profit,
        "reward": profit - env.w * e["waste"] - env.b * e["lost"],
        "waste_rate": e["waste"] / e_q if e_q > 0 else 0.0,
        "fill_rate": e["sales"] / demand if demand > 0 else 1.0,
        "mean_order": e_q,
        "mu": mu,
    }
