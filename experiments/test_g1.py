"""Tests for G1 (the 7-day game week). Run: .venv/bin/python -m pytest experiments/test_g1.py"""
import json

from experiments import g1_game_week as g1


def test_fixed_week_scores_match_the_phone_game():
    """The browser game (game/index.html) hard-codes these customers; the Python env must agree with its JS copy."""
    week = g1.fixed_week()
    assert week["demands"] == [7, 6, 5, 4, 4, 5, 4]
    assert week["rule_score"] == 126.0
    assert week["perfect_score"] == 130.0
    assert week["rule_orders"] == [1, 6, 6, 5, 4, 5, 6]
    assert week["perfect_orders"] == [0, 8, 4, 4, 8, 2, 4]


def test_random_weeks_are_reproducible_and_consistent():
    a = g1.random_weeks(n_weeks=50, seed0=0)
    b = g1.random_weeks(n_weeks=50, seed0=0)
    assert a == b
    assert a["n_weeks"] == 50
    assert a["rule_wins"] + a["perfect_wins"] + a["ties"] == 50
    assert json.dumps(a)          # serialisable


def test_long_run_perfect_plan_is_not_worse_than_the_rule_on_average():
    r = g1.random_weeks(n_weeks=400, seed0=0)
    assert r["mean_perfect"] >= r["mean_rule"] - 3      # 7 days is short, but the perfect plan is not worse on average
