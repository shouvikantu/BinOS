"""Simulator tests (spec v2, section 7). Run from the repo root:

    .venv/bin/python -m pytest env/test_env.py

Hand-computed cases use m=3, Q=10, p=10, c=6, h=0.5, w=5, b=3.
"""
import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp

from env.perishable import PerishableInventory, accounting_profit


# ---------- states and indexing ----------

def test_states_are_product_order():
    env = PerishableInventory()
    assert env.states() == list(itertools.product(range(11), repeat=2))
    assert len(env.states()) == 121


def test_state_index_is_position_in_states():
    env = PerishableInventory()
    for i, s in enumerate(env.states()):
        assert env.state_index(s) == i


def test_m2_has_one_dimensional_states():
    env = PerishableInventory(m=2)
    assert env.states() == [(x,) for x in range(11)]


def test_reset_returns_valid_state():
    env = PerishableInventory(seed=1)
    valid = set(env.states())
    assert all(env.reset() in valid for _ in range(50))


# ---------- hand-computed transitions (deterministic demand) ----------
# state (2, 3): 2 units with 1 day left, 3 units with 2 days left. Order q=4 arrives fresh.
# shelf by age (oldest first) = [2, 3, 4], total 9.

def test_fifo_sells_oldest_first():
    env = PerishableInventory(issuing="FIFO")
    next_state, reward, info = env._outcome((2, 3), 4, 4)
    assert info == {"sales": 4, "lost": 0, "waste": 0, "carried": 5}
    assert next_state == (1, 4)
    assert reward == pytest.approx(13.5)  # 10*4 - 6*4 - 0.5*5


def test_lifo_sells_freshest_first():
    env = PerishableInventory(issuing="LIFO")
    next_state, reward, info = env._outcome((2, 3), 4, 4)
    assert info == {"sales": 4, "lost": 0, "waste": 2, "carried": 3}
    assert next_state == (3, 0)
    assert reward == pytest.approx(4.5)  # 40 - 24 - 0.5*3 - 5*2


def test_zero_demand_everything_ages_and_oldest_is_wasted():
    env = PerishableInventory()
    next_state, reward, info = env._outcome((2, 3), 4, 0)
    assert info == {"sales": 0, "lost": 0, "waste": 2, "carried": 7}
    assert next_state == (3, 4)
    assert reward == pytest.approx(-37.5)  # -24 - 0.5*7 - 5*2


def test_demand_above_stock_sells_everything_and_loses_the_rest():
    env = PerishableInventory()
    next_state, reward, info = env._outcome((2, 3), 4, 12)
    assert info == {"sales": 9, "lost": 3, "waste": 0, "carried": 0}
    assert next_state == (0, 0)
    assert reward == pytest.approx(57.0)  # 90 - 24 - 3*3


def test_empty_shelf_and_no_order_loses_all_demand():
    env = PerishableInventory()
    next_state, reward, info = env._outcome((0, 0), 0, 5)
    assert info == {"sales": 0, "lost": 5, "waste": 0, "carried": 0}
    assert next_state == (0, 0)
    assert reward == pytest.approx(-15.0)  # -3*5


# ---------- step() with the random demand ----------

def test_step_zero_mean_demand_is_deterministic():
    env = PerishableInventory(lam=0.0)
    next_state, reward, info = env.step((2, 3), 4)
    assert next_state == (3, 4) and info["sales"] == 0


def test_step_huge_demand_is_clipped_at_d_max():
    env = PerishableInventory(lam=1000.0, d_max=7)
    _, _, info = env.step((0, 0), 10)
    assert info["sales"] + info["lost"] == 7


def test_step_same_seed_same_trajectory():
    def rollout(seed):
        env = PerishableInventory(seed=seed)
        s, out = env.reset(), []
        for _ in range(20):
            s, r, info = env.step(s, 5)
            out.append((s, r))
        return out
    assert rollout(3) == rollout(3)
    assert rollout(3) != rollout(4)


@pytest.mark.parametrize("issuing", ["FIFO", "LIFO"])
def test_every_step_conserves_units_and_stays_in_grid(issuing):
    env = PerishableInventory(issuing=issuing)
    valid = set(env.states())
    for s in env.states():
        for q in (0, 3, 10):
            for d in (0, 1, 5, 12, 30):
                ns, _, info = env._outcome(s, q, d)
                assert sum(s) + q == info["sales"] + info["waste"] + info["carried"]
                assert info["sales"] + info["lost"] == d
                assert ns in valid


# ---------- input checks ----------

def test_bad_action_is_rejected():
    env = PerishableInventory()
    with pytest.raises(ValueError):
        env.step((0, 0), 11)
    with pytest.raises(ValueError):
        env.step((0, 0), -1)


def test_bad_issuing_is_rejected():
    with pytest.raises(ValueError):
        PerishableInventory(issuing="RANDOM")


def test_mixed_customers_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        PerishableInventory(rho=0.5)


def test_accounting_profit_has_no_waste_or_lost_penalty():
    info = {"sales": 4, "lost": 7, "waste": 9, "carried": 5}
    assert accounting_profit(info, 4) == pytest.approx(13.5)  # 40 - 24 - 2.5


# ---------- model() ----------

@pytest.fixture(scope="module", params=["FIFO", "LIFO"])
def env_and_model(request):
    env = PerishableInventory(issuing=request.param, seed=0)
    return env, env.model()


def test_model_shapes_and_rows_sum_to_one(env_and_model):
    env, (P, R) = env_and_model
    S, A = 121, 11
    assert len(P) == A and R.shape == (S, A)
    for Pa in P:
        assert sp.issparse(Pa) and Pa.shape == (S, S)
        assert np.allclose(np.asarray(Pa.sum(axis=1)).ravel(), 1.0)


def test_model_puts_demand_tail_mass_on_d_max():
    # with a small d_max the tail is large, so a missing tail would break the row sums
    env = PerishableInventory(lam=5.0, d_max=3)
    P, R = env.model()
    for Pa in P:
        assert np.allclose(np.asarray(Pa.sum(axis=1)).ravel(), 1.0)
    pmf = [math.exp(-5) * 5**d / math.factorial(d) for d in range(3)]
    mean_clipped = sum(d * pmf[d] for d in range(3)) + 3 * (1 - sum(pmf))
    assert R[env.state_index((0, 0)), 0] == pytest.approx(-3 * mean_clipped, abs=1e-9)


def test_model_empty_shelf_no_order_stays_empty(env_and_model):
    env, (P, R) = env_and_model
    i = env.state_index((0, 0))
    assert P[0][i, i] == pytest.approx(1.0)


def test_model_reward_for_empty_shelf_is_minus_b_times_clipped_mean_demand():
    # independent formula: E[min(D, d_max)] = sum_d<dmax d*pmf(d) + d_max*P(D>=d_max)
    env = PerishableInventory(lam=5.0, d_max=30)
    _, R = env.model()
    pmf = [math.exp(-5) * 5**d / math.factorial(d) for d in range(30)]
    mean_clipped = sum(d * pmf[d] for d in range(30)) + 30 * (1 - sum(pmf))
    assert R[env.state_index((0, 0)), 0] == pytest.approx(-3 * mean_clipped, abs=1e-9)


@pytest.mark.parametrize("state,q", [((2, 3), 4), ((0, 0), 5), ((10, 10), 0), ((1, 9), 7)])
def test_simulated_transitions_match_model(env_and_model, state, q):
    env, (P, R) = env_and_model
    n = 100_000
    i = env.state_index(state)
    counts = np.zeros(121)
    rewards = np.empty(n)
    for k in range(n):
        ns, r, _ = env.step(state, q)
        counts[env.state_index(ns)] += 1
        rewards[k] = r
    empirical = counts / n
    exact = P[q][i].toarray().ravel()
    assert np.max(np.abs(empirical - exact)) < 0.01
    # expected reward within 4 standard errors
    se = rewards.std(ddof=1) / math.sqrt(n)
    assert abs(rewards.mean() - R[i, q]) < 4 * se


# ---------- large m: index computed, not stored (approved by Shouvik, 2026-12-05) ----------

@pytest.mark.parametrize("m", [2, 3, 4])
def test_state_index_and_decode_are_inverses_and_match_states(m):
    env = PerishableInventory(m=m)
    for i, s in enumerate(env.states()):
        assert env.state_index(s) == i
        assert env._decode(i) == s


# First 5 reset() draws per seed, recorded from the old list-based version before the change.
# Same draws => Act 1 seeds and saved results are unaffected.
OLD_RESET_DRAWS = {
    3: {
        0: [(9, 3), (7, 0), (5, 6), (2, 10), (3, 4)],
        1: [(5, 2), (5, 6), (8, 3), (10, 5), (0, 4)],
        2: [(9, 2), (2, 9), (1, 2), (3, 3), (4, 6)],
        3: [(8, 10), (0, 10), (1, 10), (2, 6), (1, 10)],
        4: [(7, 10), (10, 4), (9, 7), (5, 6), (10, 3)],
    },
    4: {
        0: [(9, 3, 10), (7, 0, 0), (5, 6, 9), (2, 10, 7), (3, 4, 2)],
        1: [(5, 2, 2), (5, 6, 10), (8, 3, 4), (10, 5, 0), (0, 4, 2)],
        2: [(9, 2, 3), (2, 9, 7), (1, 2, 2), (3, 3, 1), (4, 6, 0)],
        3: [(8, 10, 2), (0, 10, 3), (1, 10, 7), (2, 6, 7), (1, 10, 10)],
        4: [(7, 10, 9), (10, 4, 1), (9, 7, 7), (5, 6, 9), (10, 3, 8)],
    },
}


@pytest.mark.parametrize("m", [3, 4])
@pytest.mark.parametrize("seed", range(5))
def test_reset_draws_match_old_implementation(m, seed):
    env = PerishableInventory(m=m, seed=seed)
    assert [env.reset() for _ in range(5)] == OLD_RESET_DRAWS[m][seed]


@pytest.mark.parametrize("bad", [(1,), (1, 2, 3), (0, 11), (-1, 0)])
def test_state_index_rejects_bad_states(bad):
    with pytest.raises(KeyError):
        PerishableInventory(m=3, Q=10).state_index(bad)


def test_m8_builds_and_steps_fast():
    import time
    t0 = time.perf_counter()
    env = PerishableInventory(m=8, seed=0)
    state = env.reset()
    for _ in range(10_000):
        state, _, _ = env.step(state, 5)
    assert time.perf_counter() - t0 < 2.0
    assert len(state) == 7
