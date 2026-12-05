# PROJECT LOG

Log every decision (and why) and every problem (and every fix tried, including failures).
Newest entries at the bottom of each section. Talk: Tue 15 Dec 2026. Report: Tue 22 Dec 2026.

## Decisions

### 2026-12-05 — Repo setup
- **`CLAUDE.md` stays out of git** (listed in `.gitignore`). Why: team decision; everyone keeps their own local copy.
- **Python environment:** `.venv/` in the repo root (git-ignored), built with the system Python 3.15.2. Dependencies in `requirements.txt`, unpinned. Why: simplest option; each person rebuilds the venv locally.
  - Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
  - Versions installed on Shouvik's machine: numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pandas 3.1.2, pytest 9.2.0, gymnasium 1.4.0, stable-baselines3 2.9.2, torch 2.15.0.
- **`.gitignore`** now also ignores `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.DS_Store`. `results/` is deliberately NOT ignored: frozen results must be pushed (H6).
- **`TODO.md`** holds one checklist per team member, copied from the work plan (IDs S/R/M match it).

### 2026-12-05 — H1 interface decisions (details in `docs/INTERFACE.md`)
- **`model()` format:** `P` = list of `scipy.sparse.csr_matrix` (one S×S per action), `R` = dense `(S, A)`. Why: same code for m=3..6 (E5); dense `(A,S,S)` is ~2.4e9 floats at m=5. Cost: scipy is a hard dependency.
- **Demand clipped at `d_max=30` in both `step()` and `model()`.** Why: the simulator and model are then the same MDP, so the expected-reward test can agree exactly.
- **State order:** `itertools.product(range(Q+1), repeat=m-1)`; state index = position. Why: everyone's Q-table rows line up.
- **Order-up-to baseline moves to Tue 8 (with H4).** Why: H4 promised it Tue, but S5 was scheduled Wed, and Marcos needs it Wed–Thu.
- **Seeds:** learning runs 0..4; evaluation simulations 1000..1019 (common random numbers). Why: spec asks for ≥5 seeds and shared random demand.
- **Constructor gets `d_max` argument and a `state_index()` helper** (small additions to the spec's interface). Why: make the cut-off visible and give one place for the index mapping.
- **`reset()` draws uniformly from all states.** Why: the spec says "random start state", and it matches exploring starts.
- Parameter defaults are unchanged.
- Status: written by Shouvik with Claude; Rey and Marcos confirmed (reported by Shouvik, 2026-12-05). H1 done.

## Problems and fixes
- _None yet._

## Results
- Only numbers saved in `results/` (with settings) go here. _None yet._
