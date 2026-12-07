"""E5 (exact-methods part): how do time and memory grow with the shelf life m?

For m = 2..6 we build the exact model and run value iteration, and record:
- how many shelf situations there are (S = 11^(m-1)),
- how long building the model took and how long value iteration took,
- how big the sparse model is, and how big the dense version would be,
- the biggest the process's memory got (each m runs in a fresh process so the numbers are not mixed up).
Rey adds the Q-learning column on the same axes. Saves results/E5_dp_scaling.json.
Run from the repo root:  .venv/bin/python -m experiments.e5_scaling
"""
import datetime
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

from dp.value_iteration import value_iteration
from env.perishable import PerishableInventory
from experiments.e1_dp import GAMMA, PARAMS, TOL, git_state

M_VALUES = (2, 3, 4, 5, 6)
ISSUING = "FIFO"       # the cost of the exact methods does not depend on who is served first (same sizes either way)
OUT = Path(__file__).resolve().parent.parent / "results"


def dense_model_bytes(S, A):
    """Size of the rulebook if stored as a full (A, S, S) table of 8-byte numbers instead of sparse matrices."""
    return A * S * S * 8


def _peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024      # macOS reports bytes, Linux kilobytes


def measure(m, issuing=ISSUING):
    """Build the exact model for this m, solve it by value iteration, and report sizes and times."""
    env = PerishableInventory(issuing=issuing, **{**PARAMS, "m": m})
    t0 = time.perf_counter()
    P, R = env.model()
    build_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    V, Q, policy, info = value_iteration(P, R, GAMMA, tol=TOL)
    vi_seconds = time.perf_counter() - t0
    S, A = R.shape
    return {"m": m, "states": int(S), "actions": int(A), "nnz": int(sum(p.nnz for p in P)),
            "build_seconds": build_seconds, "vi_seconds": vi_seconds, "vi_iterations": int(info["iterations"]),
            "model_bytes": int(sum(p.data.nbytes + p.indices.nbytes + p.indptr.nbytes for p in P) + R.nbytes),
            "dense_model_bytes": dense_model_bytes(S, A), "qtable_bytes": int(Q.nbytes),
            "optimal_value_mean": float(V.mean()), "policy": policy}


def measure_in_fresh_process(m, issuing=ISSUING):
    """Run measure(m) in a new Python process so peak memory belongs to this m only."""
    out = subprocess.run([sys.executable, "-m", "experiments.e5_scaling", "--one", str(m), issuing],
                         capture_output=True, text=True, cwd=OUT.parent, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _one(m, issuing):
    baseline = _peak_rss_bytes()                  # after imports, before any model exists
    r = measure(m, issuing)
    r.pop("policy")
    r.update(baseline_rss_bytes=baseline, peak_rss_bytes=_peak_rss_bytes())
    print(json.dumps(r))


def main():
    rows = []
    for m in M_VALUES:
        print(f"m={m} ...", flush=True)
        rows.append(measure_in_fresh_process(m))
        r = rows[-1]
        print(f"  S={r['states']:,}  build {r['build_seconds']:.1f}s  VI {r['vi_seconds']:.1f}s  "
              f"model {r['model_bytes'] / 1e6:.1f} MB  peak memory {r['peak_rss_bytes'] / 1e6:.0f} MB", flush=True)
    OUT.mkdir(exist_ok=True)
    meta = {"experiment": "E5 (exact-methods part)", "what": "time and memory of building the exact model and running value iteration vs m",
            "params": PARAMS, "issuing": ISSUING, "gamma": GAMMA, "vi_tol": TOL, "seeds": "none (exact calculation)",
            "seconds_mean": "wall-clock seconds on one machine, one run each (no repeats), so treat small times as rough",
            "peak_rss_bytes_means": "peak memory of the whole Python process; baseline_rss_bytes is the same process before building anything",
            "dense_model_bytes_means": "size if the rulebook were a full (actions, S, S) table of 8-byte numbers (computed, not allocated)",
            "date": datetime.date.today().isoformat(), "git": git_state(), "rows": rows}
    (OUT / "E5_dp_scaling.json").write_text(json.dumps(meta, indent=2))
    print("saved", OUT / "E5_dp_scaling.json")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--one":
        _one(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ISSUING)
    else:
        main()
