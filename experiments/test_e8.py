"""Tests for the E8 sweep (waste penalty w vs accounting profit). Run from the repo root:

    .venv/bin/python -m pytest experiments/test_e8.py
"""
import json
from pathlib import Path

import numpy as np
import pytest

from dp.evaluate import business_metrics
from env.perishable import PerishableInventory
from experiments.e8_waste import run_sweep, solve_for_w

W_VALUES = (0, 2, 5, 10, 20)
E1 = json.loads((Path(__file__).resolve().parent.parent / "results" / "E1_dp.json").read_text())


@pytest.fixture(scope="module", params=["FIFO", "LIFO"])
def sweep(request):
    return request.param, run_sweep(request.param, W_VALUES)


def test_sweep_has_one_row_per_w_in_order(sweep):
    issuing, rows = sweep
    assert [r["w"] for r in rows] == list(W_VALUES)


def test_w5_row_matches_the_saved_E1_result(sweep):
    issuing, rows = sweep
    row = next(r for r in rows if r["w"] == 5)
    saved = E1["table"][issuing]["business"]["optimal"]
    for k in ("profit", "waste_rate", "fill_rate", "mean_order"):
        assert row[k] == pytest.approx(saved[k], abs=1e-6)


def test_higher_waste_penalty_never_raises_the_waste_rate(sweep):
    issuing, rows = sweep
    waste = [r["waste_rate"] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(waste, waste[1:]))


def test_higher_waste_penalty_never_raises_the_fill_rate(sweep):
    issuing, rows = sweep
    fill = [r["fill_rate"] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(fill, fill[1:]))


def test_huge_penalty_nearly_eliminates_waste():
    row = solve_for_w("FIFO", 1000)
    assert row["waste_rate"] < 0.002


def test_profit_is_measured_with_the_same_definition_whatever_w_was_used_to_train():
    # same policy scored inside a w=0 world and a w=20 world must give the same accounting profit
    policy = solve_for_w("LIFO", 20)["policy"]
    a = business_metrics(PerishableInventory(issuing="LIFO", w=0), policy)["profit"]
    b = business_metrics(PerishableInventory(issuing="LIFO", w=20), policy)["profit"]
    assert a == pytest.approx(b, abs=1e-9)


def test_rows_are_plain_numbers_ready_to_save(sweep):
    issuing, rows = sweep
    json.dumps([{k: v for k, v in r.items() if k != "policy"} for r in rows])   # must not raise
    assert all(isinstance(r["policy"], np.ndarray) for r in rows)


def test_profit_only_reference_beats_every_penalised_plan_under_lifo():
    # a plan that ignores both penalties (w=0, b=0) should earn at least as much accounting profit as any penalised plan
    ref = solve_for_w("LIFO", 0, b=0)
    assert all(ref["profit"] >= r["profit"] - 1e-9 for r in run_sweep("LIFO", W_VALUES))


def test_lost_sales_penalty_alone_makes_lifo_plan_over_order():
    # w=0 with b=3 wastes more than the profit-only plan, because the b penalty pushes ordering up
    assert solve_for_w("LIFO", 0)["waste_rate"] > solve_for_w("LIFO", 0, b=0)["waste_rate"]
