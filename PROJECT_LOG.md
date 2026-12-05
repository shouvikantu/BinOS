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

## Open questions (settle at kickoff, then move to Decisions)
- `model()` return type: dense, scipy sparse or dict? How are states mapped to indices?
- Should `step()` clip demand at `d_max`, so the simulator and `model()` are the same MDP? (Suggested: yes.)
- H4 promises the best order-up-to rule on Tue 8, but S5 builds it on Wed 9. Move S5 earlier or change H4?
- Add `data/` and `results/` to the repo layout (the work plan uses them, the spec layout omits them).

## Problems and fixes
- _None yet._

## Results
- Only numbers saved in `results/` (with settings) go here. _None yet._
