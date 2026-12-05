"""Tests for the exact methods. Run from the repo root:

    .venv/bin/python -m pytest dp/test_dp.py

Plan: a tiny 2-state problem with a hand-worked answer, then consistency checks on the real shop
(two independent algorithms must agree, the optimum must beat every other policy, and the exact
values must match simulated returns, as in spec section 10).
"""
import math

import numpy as np
import pytest
import scipy.sparse as sp

from dp.evaluate import (business_metrics, expected_flows, policy_matrix, policy_value, q_values,
                         stationary_distribution)
from dp.policy_iteration import policy_iteration
from dp.value_iteration import value_iteration
from env.perishable import PerishableInventory

GAMMA = 0.99


# ---------- a tiny problem solved by hand ----------
# s0: a0 stays (reward 1), a1 moves to s1 (reward 0).  s1: a0 stays (reward 3), a1 moves to s0 (reward 0).
# gamma = 0.5.  Best: sit in s1 and collect 3 forever = 3/(1-0.5) = 6.  So V*(s1)=6, V*(s0)=0+0.5*6=3, policy [1, 0].

@pytest.fixture
def toy():
    P = [sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]])),   # action 0: stay
         sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))]   # action 1: move
    R = np.array([[1.0, 0.0],
                  [3.0, 0.0]])
    return P, R, 0.5


def test_toy_value_iteration_finds_hand_answer(toy):
    P, R, g = toy
    V, Q, policy, info = value_iteration(P, R, g, tol=1e-12)
    assert V == pytest.approx([3.0, 6.0], abs=1e-9)
    assert list(policy) == [1, 0]


def test_toy_policy_iteration_finds_hand_answer(toy):
    P, R, g = toy
    V, Q, policy, info = policy_iteration(P, R, g)
    assert V == pytest.approx([3.0, 6.0], abs=1e-9)
    assert list(policy) == [1, 0]


def test_toy_policy_value_for_a_bad_policy(toy):
    P, R, g = toy
    # always stay: s0 earns 1 forever = 2, s1 earns 3 forever = 6
    assert policy_value(P, R, np.array([0, 0]), g) == pytest.approx([2.0, 6.0])


def test_toy_q_values(toy):
    P, R, g = toy
    Q = q_values(P, R, np.array([3.0, 6.0]), g)
    assert Q == pytest.approx(np.array([[1 + 0.5 * 3, 0 + 0.5 * 6], [3 + 0.5 * 6, 0 + 0.5 * 3]]))


def test_toy_policy_matrix_picks_the_chosen_row_of_each_state(toy):
    P, R, g = toy
    Pp = policy_matrix(P, np.array([1, 0])).toarray()
    assert Pp.tolist() == [[0.0, 1.0], [0.0, 1.0]]


def test_toy_stationary_distribution_ends_where_the_policy_ends(toy):
    P, R, g = toy
    mu = stationary_distribution(P, np.array([1, 0]))   # s0 -> s1, s1 stays: everything ends in s1
    assert mu == pytest.approx([0.0, 1.0], abs=1e-6)


# ---------- the real shop ----------

@pytest.fixture(scope="module", params=["FIFO", "LIFO"])
def shop(request):
    env = PerishableInventory(issuing=request.param)
    P, R = env.model()
    V, Q, policy, info = value_iteration(P, R, GAMMA, tol=1e-10)
    return env, P, R, V, Q, policy, info


def test_value_iteration_converges(shop):
    env, P, R, V, Q, policy, info = shop
    assert info["residual"] < 1e-10 and info["iterations"] < 100_000


def test_value_iteration_satisfies_the_bellman_optimality_equation(shop):
    env, P, R, V, Q, policy, info = shop
    assert np.max(np.abs(V - q_values(P, R, V, GAMMA).max(axis=1))) < 1e-6


def test_policy_iteration_agrees_with_value_iteration(shop):
    env, P, R, V, Q, policy, info = shop
    V2, Q2, policy2, info2 = policy_iteration(P, R, GAMMA)
    assert np.max(np.abs(V - V2)) < 1e-6
    # any difference in the chosen order must be a tie (same Q value)
    idx = np.arange(len(V))
    assert np.max(np.abs(Q[idx, policy] - Q[idx, policy2])) < 1e-6


def test_policy_iteration_needs_few_rounds(shop):
    env, P, R, V, Q, policy, info = shop
    assert policy_iteration(P, R, GAMMA)[3]["iterations"] < 30


def test_exact_value_of_the_optimal_policy_equals_v_star(shop):
    env, P, R, V, Q, policy, info = shop
    assert np.max(np.abs(policy_value(P, R, policy, GAMMA) - V)) < 1e-6


def test_no_policy_beats_the_optimum(shop):
    env, P, R, V, Q, policy, info = shop
    rng = np.random.default_rng(0)
    for _ in range(5):
        pol = rng.integers(0, env.Q + 1, size=len(V))
        assert np.all(policy_value(P, R, pol, GAMMA) <= V + 1e-8)


def test_stationary_distribution_is_a_distribution_that_stays_put(shop):
    env, P, R, V, Q, policy, info = shop
    mu = stationary_distribution(P, policy)
    assert mu.sum() == pytest.approx(1.0) and np.all(mu >= 0)
    assert np.max(np.abs(mu @ policy_matrix(P, policy) - mu)) < 1e-8


def test_expected_flows_conserve_units(shop):
    env, P, R, V, Q, policy, info = shop
    f = expected_flows(env)
    for i, s in enumerate(env.states()):
        for q in (0, 4, 10):
            assert f["sales"][i, q] + f["waste"][i, q] + f["carried"][i, q] == pytest.approx(sum(s) + q)


def test_expected_flows_rebuild_the_model_reward(shop):
    env, P, R, V, Q, policy, info = shop
    f = expected_flows(env)
    q = np.arange(env.Q + 1)[None, :]
    rebuilt = (env.p * f["sales"] - env.c * q - env.h * f["carried"] - env.w * f["waste"] - env.b * f["lost"])
    assert np.max(np.abs(rebuilt - R)) < 1e-9


def test_expected_flows_put_demand_tail_mass_on_d_max():
    # small d_max makes the tail large, so a dropped tail would show up here (at d_max=30 it is about 1e-15)
    env = PerishableInventory(lam=5.0, d_max=3)
    P, R = env.model()
    f = expected_flows(env)
    q = np.arange(env.Q + 1)[None, :]
    rebuilt = env.p * f["sales"] - env.c * q - env.h * f["carried"] - env.w * f["waste"] - env.b * f["lost"]
    assert np.max(np.abs(rebuilt - R)) < 1e-9


def test_business_metrics_reward_equals_model_average_reward(shop):
    env, P, R, V, Q, policy, info = shop
    m = business_metrics(env, policy, P=P)
    assert m["reward"] == pytest.approx(float(m["mu"] @ R[np.arange(len(policy)), policy]), abs=1e-9)


def test_business_metrics_are_sensible(shop):
    env, P, R, V, Q, policy, info = shop
    m = business_metrics(env, policy, P=P)
    assert 0.0 <= m["waste_rate"] <= 1.0 and 0.0 <= m["fill_rate"] <= 1.0
    assert m["profit"] > 0
    # training reward = profit - w*waste - b*lost, so it can only be lower than profit
    assert m["reward"] <= m["profit"] + 1e-9


def test_business_metrics_when_never_ordering(shop):
    env, P, R, V, Q, policy, info = shop
    m = business_metrics(env, np.zeros(len(V), dtype=int), P=P)
    # the shelf empties out; a last ~1e-12 of probability may still sit on non-empty shelves, so allow 1e-9
    assert m["fill_rate"] == pytest.approx(0.0, abs=1e-9) and m["profit"] == pytest.approx(0.0, abs=1e-9)
    assert m["waste_rate"] == 0.0


def test_exact_value_matches_simulated_discounted_return(shop):
    """Spec section 10: compare the exact value with returns simulated from the same policy."""
    env, P, R, V, Q, policy, info = shop
    start, n_eps, days = (0, 0), 300, 1000      # gamma^1000 is about 4e-5, so truncation is negligible
    sim = PerishableInventory(issuing=env.issuing, seed=123)
    returns = np.empty(n_eps)
    for e in range(n_eps):
        s, g, total = start, 1.0, 0.0
        for _ in range(days):
            s, r, _ = sim.step(s, int(policy[env.state_index(s)]))
            total += g * r
            g *= GAMMA
        returns[e] = total
    se = returns.std(ddof=1) / math.sqrt(n_eps)
    assert abs(returns.mean() - V[env.state_index(start)]) < 4 * se
