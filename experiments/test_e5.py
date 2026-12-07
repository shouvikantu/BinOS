"""Tests for the E5 scaling measurement (exact methods vs shelf life m). Run from the repo root:

    .venv/bin/python -m pytest experiments/test_e5.py
"""
from pathlib import Path

import numpy as np
import pytest

from env.perishable import PerishableInventory
from experiments.e1_dp import PARAMS
from experiments.e5_scaling import dense_model_bytes, measure, measure_in_fresh_process

E1 = np.load(Path(__file__).resolve().parent.parent / "results" / "E1_dp.npz")


@pytest.fixture(scope="module")
def rows():
    return {m: measure(m) for m in (2, 3)}


def test_counts_match_the_state_space(rows):
    for m, r in rows.items():
        assert r["states"] == 11 ** (m - 1)
        assert r["actions"] == 11


def test_nnz_and_model_bytes_describe_the_real_matrices(rows):
    env = PerishableInventory(issuing="FIFO", **{**PARAMS, "m": 3})
    P, R = env.model()
    r = rows[3]
    assert r["nnz"] == sum(p.nnz for p in P)
    assert r["model_bytes"] == sum(p.data.nbytes + p.indices.nbytes + p.indptr.nbytes for p in P) + R.nbytes


def test_dense_bytes_is_actions_times_states_squared_times_8():
    assert dense_model_bytes(S=121, A=11) == 11 * 121 * 121 * 8
    assert dense_model_bytes(S=14641, A=11) == pytest.approx(1.9e10, rel=0.02)   # m=5: ~2.4e9 floats, what the sparse format avoids


def test_dense_bytes_is_far_bigger_than_sparse_bytes_at_m3(rows):
    assert dense_model_bytes(rows[3]["states"], rows[3]["actions"]) > rows[3]["model_bytes"]


def test_times_are_positive_and_the_solver_converges(rows):
    for r in rows.values():
        assert r["build_seconds"] > 0 and r["vi_seconds"] > 0
        assert 2000 < r["vi_iterations"] < 3000          # about log(tol)/log(gamma): set by gamma, not by m


def test_m3_solution_is_the_saved_E1_fifo_plan(rows):
    assert np.array_equal(rows[3]["policy"], E1["FIFO_policy_opt"])


def test_rows_are_plain_numbers_ready_to_save(rows):
    import json
    json.dumps({k: v for k, v in rows[3].items() if k != "policy"})        # must not raise


def test_fresh_process_measurement_agrees_and_reports_memory():
    r = measure_in_fresh_process(2)
    assert r["states"] == 11 and r["actions"] == 11
    assert r["peak_rss_bytes"] >= r["baseline_rss_bytes"] > 0
    assert "policy" not in r                                               # only plain numbers cross the process boundary
