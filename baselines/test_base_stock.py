"""Tests for the simple rules (order-up-to and constant order). Run from the repo root:

    .venv/bin/python -m pytest baselines/test_base_stock.py

The last tests check the spec's pilot run (section 3): best S = 8 (FIFO) and 6 (LIFO), the rule is
essentially optimal under FIFO and loses a few percent under LIFO.
"""
import numpy as np
import pytest

from baselines.base_stock import best_base_stock, constant_order_policy, order_up_to_policy
from dp.evaluate import policy_value, stationary_distribution
from dp.value_iteration import value_iteration
from env.perishable import PerishableInventory

GAMMA = 0.99


def test_order_up_to_tops_the_shelf_up_to_S():
    env = PerishableInventory()
    pol = order_up_to_policy(env, 8)
    assert pol[env.state_index((2, 3))] == 3       # 8 - 5
    assert pol[env.state_index((0, 0))] == 8
    assert pol[env.state_index((5, 5))] == 0       # already above S: order nothing, never a negative number


def test_order_up_to_never_orders_more_than_Q():
    env = PerishableInventory()
    assert order_up_to_policy(env, 25).max() == 10
    assert order_up_to_policy(env, 25)[env.state_index((0, 0))] == 10


def test_order_up_to_zero_means_never_order():
    env = PerishableInventory()
    assert not order_up_to_policy(env, 0).any()


def test_constant_order_is_floor_of_mean_demand():
    env = PerishableInventory(lam=5.7)
    assert set(constant_order_policy(env)) == {5}


@pytest.fixture(scope="module", params=["FIFO", "LIFO"])
def shop(request):
    env = PerishableInventory(issuing=request.param)
    P, R = env.model()
    V, Q, policy, info = value_iteration(P, R, GAMMA)
    return env, P, R, V, policy, best_base_stock(env, P, R, GAMMA)


def test_search_picks_the_best_value_in_its_table(shop):
    env, P, R, V, policy, res = shop
    assert res["mean_value"][list(res["S_values"]).index(res["best_S"])] == res["mean_value"].max()
    assert np.array_equal(res["policy"], order_up_to_policy(env, res["best_S"]))


def test_table_value_matches_exact_policy_evaluation(shop):
    env, P, R, V, policy, res = shop
    i = list(res["S_values"]).index(5)
    assert res["mean_value"][i] == pytest.approx(policy_value(P, R, order_up_to_policy(env, 5), GAMMA).mean())


def test_no_rule_beats_the_optimum_in_any_shelf(shop):
    env, P, R, V, policy, res = shop
    for S in res["S_values"]:
        assert np.all(policy_value(P, R, order_up_to_policy(env, int(S)), GAMMA) <= V + 1e-8)


def test_both_ways_of_picking_S_agree(shop):
    env, P, R, V, policy, res = shop
    assert res["S_values"][np.argmax(res["avg_reward"])] == res["best_S"]


def test_pilot_best_S_matches_the_spec(shop):
    env, P, R, V, policy, res = shop
    assert res["best_S"] == {"FIFO": 8, "LIFO": 6}[env.issuing]


def test_pilot_gap_fifo_is_zero_and_lifo_is_a_few_percent(shop):
    env, P, R, V, policy, res = shop
    mu = stationary_distribution(P, policy)
    opt = float(mu @ R[np.arange(len(policy)), policy])
    best = float(res["avg_reward"].max())
    gap = (opt - best) / opt
    if env.issuing == "FIFO":
        assert gap < 0.001
    else:
        assert 0.03 < gap < 0.07
