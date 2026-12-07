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

### 2026-12-05 — S1/S2 simulator (`env/perishable.py`, `env/test_env.py`)
- **`model()` (S3) built now, not Monday.** Why: the spec's S2 tests (transition frequencies, expected reward) compare `step()` against `model()`, so H2 can't pass without it.
- **One shared function `_outcome(state, q, d)`** does all non-random work (sell, waste, age, reward). `step()` draws `d` and calls it; `model()` loops over every `d`. Why: one copy of the logic, so simulator and model cannot drift apart. Cost: the frequency tests can't catch a logic bug in `_outcome` itself, so those are covered by hand-computed cases (FIFO, LIFO, zero demand, demand above stock, empty shelf) and a conservation check over all states.
- **`rho` not None raises `NotImplementedError`.** Why: E9 is optional; failing loudly beats silently ignoring it.
- **Bad actions raise `ValueError`.**
- **Speed:** about 1.1 µs per `step()` call (100k steps in 0.11 s), so the 1M-step runs in Act 1 are cheap.
- **Tests:** 32 pass (`.venv/bin/python -m pytest env/test_env.py`, ~2 s), covering every test in spec §7.
- **`.gitignore` updated:** also ignores `data/raw/`, `*.zip`, `*.7z`, `.ipynb_checkpoints/`. Why: the Favorita data is many GB and must not go into git; derived small files can still be committed.
- **H2 ticked in TODO** on the basis that Shouvik merges `shouvik` into `main` right after (tests: 32/32). If the merge does not happen, untick it.

### 2026-12-05 — Explainer website (`site/index.html`, `site/engine.js`)
- **What:** an interactive page for people outside the course: play the baker for 14 days, see the perfect-plan map, watch a Q-learning learner practise, plain-words learner cards, the questions we want to answer, and our status. Published as a private artifact (link given to Shouvik); the files live in `site/` so anyone can edit them.
- **`site/engine.js` is a small JavaScript copy of the shop, for the website only.** Why: the page must run in a browser with no server. It is NOT used for any result. Official numbers still come from the Python code and `results/`.
- **Checked against Python:** expected one-day rewards for 5 (state, order) pairs match `env.model()` to 6 decimals. A quick value iteration in JS gave 17.34 (oldest first) and 14.41 (freshest first) per day for the perfect plan, and 17.34 / 13.72 for the best simple rule (S=8 and S=6), close to the spec's pilot table (17.35, 14.39, 13.71). These are unofficial cross-checks, not saved results.
- **Status text is data at the top of `index.html`** (`STATUS_NEXT`, `STATUS`, `LEARNERS`, `QUESTIONS`, `TEAM`). Update those arrays as work moves, then republish. Marcos's items are marked "planned" because nothing from his lane is on `main` yet.
- **Page shows no official results**, on purpose (rule 6). All numbers on it are labelled live demo.
- **Website updated after S4/S5:** status columns, scoreboard (81 checks, 4 of 5 learner types written, 1 saved result), the "right now" note, the Planner card (now written and tested) and Question 1 (now answers with the saved E1 result). New panel "Our first saved result" shows only numbers from `results/E1_dp.json`. The page's "How many mutation checks" text says 14 breaks, 3 missed at first (1 in `env.model()`, 2 in `dp/evaluate.py`); the 4th unresolved case (policy iteration tie guard) is treated as harmless and is not counted as missed.

### 2026-12-05 — S4/S5: exact methods, simple rule, E1 (`dp/`, `baselines/`, `experiments/e1_dp.py`, `plots/e1_heatmaps.py`)
- **Value iteration and policy iteration written from scratch** (NumPy + scipy sparse for the `P` matrices). Policy evaluation solves the linear system `(I - gamma P_pi) V = R_pi` with scipy's sparse solver instead of looping. Why: exact (no simulation noise) and fast; this is the standard way to evaluate a policy and still our own code for the algorithms.
- **Value iteration stops when the largest change is below 1e-10.** About 2,560 passes at gamma 0.99 (0.05 s). Ties between equally good orders go to the smaller order. Policy iteration starts from "never order", switches only on a strict improvement (so ties cannot ping-pong), and needs 5 rounds.
- **Stationary distribution (`mu`) is computed from a uniform start** (same as `env.reset()`), by moving the distribution forward in a "lazy" chain (stay put with probability 1/2). Why: it has the same long-run behaviour but cannot oscillate on periodic chains. Because some policies have several long-run groups of shelves, `mu` depends on the start; uniform is our fixed choice.
- **`expected_flows` in `dp/evaluate.py` uses `env._outcome`** (a private method) instead of adding a public method to `env/`, to avoid changing shared code. Tests check that the flows rebuild `R` exactly and conserve units.
- **Best order-up-to S is chosen by the exact discounted value averaged over a uniform start**, the same metric learners are judged on. The long-run average daily reward is reported alongside (the spec's pilot-table number). Both pick the same S (8 for FIFO, 6 for LIFO).
- **E1 saves `results/E1_dp.npz` + `.json` and `results/E1_policy_heatmaps.png`.** The figure is plain matplotlib from the saved file, because Rey's shared plotting style (H3) is not on `main` yet. Swap it in once merged.
- **Tests:** `dp/test_dp.py` (33) and `baselines/test_base_stock.py` (16), plus the 32 env tests. Includes the spec section 10 check: exact V vs 300 simulated 1000-day returns.

### 2026-12-05 — S6: E8 waste vs profit (`experiments/e8_waste.py`, `plots/e8_tradeoff.py`)
- **For each w in {0, 2, 5, 10, 20} we re-solve the exact problem and score the plan with the fixed accounting profit** `p*sales - c*q - h*carried`. The penalties `w` and `b` only shape the plan and never enter the reported profit. A test checks the same plan gets the same profit whatever `w` it was solved with. Lost-sales penalty `b` stays 3.
- **Added a "profit-only" reference plan (w=0, b=0).** Why: with `b=3` fixed, the w=0 plan is not a profit-maximiser (the lost-sales penalty pushes it to over-order), so "w=0" is a misleading baseline for "what does cutting waste cost?". The reference is what a plan that cares only about money does.
- **Same exact methods and model as E1**, nothing randomised. Cost: about 1 s for the whole sweep.
- **Tests:** `experiments/test_e8.py` (14), including: w=5 row equals the saved E1 result, waste and fill rate never rise with `w`, huge penalty (1000) nearly removes waste.

### 2026-12-05 — Website updated with the E8 result
- **Scoreboard now 95 checks, 4 of 5 tools, 2 saved results; 18 deliberate breaks (3 slipped through).** S7 moved to "Doing now"; "Second result: waste versus profit" added to Done; Q5 answers with the saved E8 finding.
- **New panel "Our second saved result"** with the LIFO table. Every number was checked against `results/E8_waste.json` before publishing (typed by hand into the page, so re-check if E8 is rerun).
- **Published as a new version of the same private Artifact** (link unchanged).

### 2026-12-05 — S7: E5 exact-methods scaling (`experiments/e5_scaling.py`, `plots/e5_scaling.py`)
- **Measure for m = 2..6: model build time, value-iteration time, size of the sparse model, size the dense table would be, peak process memory.** FIFO only: the sizes and number of sweeps do not depend on who is served first.
- **Each m runs in a fresh Python process.** Why: peak memory (`ru_maxrss`) never goes down, so one process would show the biggest m's peak for everything after it. We also record the memory before building, so the Python/library baseline (~100 MB) is visible.
- **Dense size is computed, not allocated** (`A*S*S*8` bytes). It is the "why we need sparse matrices" number.
- **Did not touch `env/` or `dp/`.** The model builder is plain Python loops; speeding it up would change shared code, so we ask first (see results).
- **Tests:** `experiments/test_e5.py` (8): state counts, nnz and bytes equal the real matrices, dense formula, solver sweeps set by gamma, m=3 plan equals the saved E1 FIFO plan, fresh-process path. One deliberate break (drop `indptr` from the byte count) was caught. Suite: 103 pass.

### 2026-12-05 — Website updated with the E5 result
- **New panel "Our third saved result"** (time and memory table for m=2..6), scoreboard now 103 checks / 3 results, Q6 answered for the exact part, S7 moved to Done, Shouvik's "Doing now" is the talk prep (S8/S9). Numbers were typed by hand from `results/E5_dp_scaling.json`: time column = build + value iteration (e.g. m=6: 75.2 + 80.1 = 155 s). Re-check if E5 is rerun.
- **The m=7 line on the page is labelled a guess** (11x extrapolation, not measured).
- Published as a new version of the same private Artifact.

### 2026-12-07 — Website updated with Rey's and Marcos's results
- **Added two panels:** first learning results (E2 and E6a) and the real-data check (Marcos's demand fit). Board, learner cards, Q2/Q6/Q7, scoreboard (5 of 5 built, 5 experiments) and "next step" updated.
- **The page says these are not merged into `main` and not re-run by a second person** (`origin/rey` at 6cbf9de, `origin/marcos` at cc51cc8).
- **E2 percentages were computed by us** from `E2_tabular_main`, `QL_stability`, `SARSA_stability`, `MC_stability` `.npz` on `origin/rey`: final `gaps` (mean over 5 seeds) divided by mean `V_star`, the same definition as E6a's `gap_pct`. Rey's files do not store the percentages.
- **Correction to the 2026-12-06 spoken status:** a decaying step size does not help every learner. It helps Monte Carlo and SARSA but makes Q-learning worse (2.6%/3.6% fixed 0.1 vs 8.1%/6.9% decaying, oldest/freshest first).
- All numbers typed by hand into the page; re-check after any rerun.

## Problems and fixes
### 2026-12-05 — Tests did not catch a missing demand tail in `model()`
- Check: I broke the code in 5 ways (wrong waste age, FIFO/LIFO swapped, no demand clip in `step()`, no tail mass in `model()`, wrong sign on the lost penalty) and re-ran the tests.
- Result: 4 of 5 were caught. Dropping the tail mass was NOT caught: at lam=5, d_max=30 the tail is about 1e-15, below test tolerance.
- Fix: added `test_model_puts_demand_tail_mass_on_d_max` (d_max=3, where the tail is large). It fails when the tail is dropped, and passes with the code as written.

### 2026-12-05 — Demo learner stalled about 6% below the perfect plan
- Symptom: in the website's JS Q-learning demo, 8 different seeds all plateaued at 16.2 (oldest first) against 17.43 for the perfect plan, and 15x more practice (20k to 300k days) did not help.
- Tried: removing the step-size floor (0.02) did nothing (same scores).
- Cause (likely): scores start at 0 but true values are about 1700 (a daily score of 17 over a horizon of 100 days), so untried choices look worse than tried ones and are rarely revisited.
- Fix: start every value at 1500 ("optimistic start"). Result over 8 seeds at 300k days: 17.0 to 17.3 (oldest first, perfect 17.43) and 13.6 to 14.3 (freshest first, perfect 14.55). Starting at 2500 was worse (9 to 15), so the starting value matters.
- Note for Rey: if the Python Q-learning plateaus below the optimum with a gamma of 0.99, try an optimistic start before blaming the code.
- Also fixed in the page: the `hidden` attribute was overridden by `display:grid` in CSS (panels showed when they should not), found while testing in the browser.

### 2026-12-05 — Tests missed two bugs in `dp/evaluate.py` until we broke the code on purpose
- Check: 9 deliberate breaks (wrong discount, wrong rows in `policy_matrix`, dropped demand tail in `expected_flows`, missing lost-sales penalty in `business_metrics`, un-normalised start, VI stopping early, PI switching on worse actions, PI stopping after one round).
- Missed at first: (1) dropping the demand tail in `expected_flows` (tail is about 1e-15 at `d_max=30`, same reason as the earlier `model()` gap) and (2) forgetting the lost-sales penalty in `business_metrics` (my test only checked reward <= profit).
- Fix: a `d_max=3` test for the tail, and a test that `business_metrics` reward equals `mu @ R_pi` from the model. Both now fail when broken.
- Not fixed: "PI switches on worse actions" still passes. In this problem it behaves like the standard rule because the tie guard only matters when two orders tie exactly. Treated as an equivalent change, not a test gap.
- Also: the first "never order" test failed on 1e-12 noise (the last sliver of probability on non-empty shelves). Loosened to 1e-9. Not a code bug.
- Process slip: my first mutation script mangled its arguments and "passed" without applying any change. Rewrote it in Python and checked each target text exists.

## Results
- Only numbers saved in `results/` (with settings) go here.
- **E1 (exact, saved in `results/E1_dp.npz` and `.json`; gamma 0.99, m=3, Q=10, lam=5, p=10, c=6, h=0.5, w=5, b=3, d_max=30, no randomness).** Average daily training reward in the long run from a uniform start:

  | Customers | Optimal | Best order-up-to | Best S | Gap | Constant order (always 5) |
  |---|---|---|---|---|---|
  | Oldest first (FIFO) | 17.35 | 17.35 | 8 | 0.0% | 13.89 |
  | Freshest first (LIFO) | 14.39 | 13.71 | 6 | 4.7% | 10.03 |

  This reproduces the spec's pilot table (17.35/17.35 at S=8; 14.39/13.71 at S=6, 4.7%).
- **Business numbers from the same file** (accounting profit per day, waste rate = share of ordered loaves that expire, fill rate = share of customers served):
  - FIFO, optimal and rule are identical: profit 17.83, waste 0.5%, fill 97.6%.
  - LIFO, optimal: profit 16.43, waste 2.8%, fill 90.7%. LIFO, best rule: profit 16.18, waste 4.2%, fill 90.1%.
- **Solver cost:** value iteration about 2,570 passes (0.05 s); policy iteration 5 rounds (0.007 s); the two agree on V.
- **Caveat:** `E1_dp.json` records `git: ...+uncommitted changes` because it was run before committing. Re-run `python -m experiments.e1_dp` after the commit to stamp the real hash.
- **E8 (exact, saved in `results/E8_waste.npz` and `.json`; same settings as E1).** Accounting profit per day, waste rate, fill rate, from a uniform start:

  | Customers | w | Profit | Waste rate | Fill rate | Mean order |
  |---|---|---|---|---|---|
  | Oldest first | 0, 2, 5, 10, 20 | 17.83 | 0.46% | 97.6% | 4.90 |
  | Freshest first | 0 | 16.26 | 4.86% | 93.5% | 4.92 |
  | Freshest first | 2 | 16.39 | 3.82% | 92.3% | 4.80 |
  | Freshest first | 5 | 16.43 | 2.78% | 90.7% | 4.67 |
  | Freshest first | 10 | 16.46 | 2.06% | 88.9% | 4.54 |
  | Freshest first | 20 | 16.21 | 1.04% | 86.0% | 4.34 |
  | Freshest first, profit-only plan (w=0, b=0) | | 16.48 | 2.53% | 89.8% | 4.60 |

  What it shows:
  - **Oldest first:** the plan is identical for every w (0 shelf situations differ), because waste is already only 0.46%. Nothing to cut.
  - **Freshest first:** w=0 to w=10 cuts waste from 4.86% to 2.06% (down 58%) and profit goes UP from 16.26 to 16.46 (+1.2%). The reason is that the w=0 plan, with its non-money lost-sales penalty, over-orders. The real cost of cutting waste shows up as fewer customers served: 93.5% to 88.9%.
  - **Going further:** w=20 gets waste to 1.04% (down 79% from w=0) but profit falls to 16.21 (1.5% below the w=10 plan) and only 86.0% of customers are served.
  - **Reference:** the profit-only plan earns 16.48, just above any penalised plan, with 2.53% waste.
- **Caveat:** under FIFO the profit-only plan scores 17.80, slightly below the penalised plan's 17.83. Plans are optimal for the discounted score from all start states, while the table reports long-run profit from a uniform start, so tiny ordering differences like this are possible. Not a bug.
- **E5 exact part (`results/E5_dp_scaling.json`, `results/E5_scaling.png`; FIFO, default params, gamma 0.99, tol 1e-10, one run per m, no randomness).**

  | m | shelf situations | model entries | build (s) | value iteration (s) | sparse model (MB) | full table would be | peak memory (MB) |
  |---|---|---|---|---|---|---|---|
  | 2 | 11 | 726 | 0.01 | 0.02 | 0.0 | 0.01 MB | 100 |
  | 3 | 121 | 14,641 | 0.05 | 0.05 | 0.2 | 1.3 MB | 101 |
  | 4 | 1,331 | 232,254 | 0.55 | 0.45 | 3.0 | 156 MB | 111 |
  | 5 | 14,641 | 3,219,986 | 6.5 | 6.2 | 40.6 | 18.9 GB | 245 |
  | 6 | 161,051 | 40,545,626 | 75.2 | 80.1 | 507.8 | 2.3 TB | 1,976 |

  What it shows:
  - **Everything grows about 11x per extra day of shelf life** (shelf situations = 11^(m-1)). Value iteration always needs ~2,578 sweeps (set by gamma and the tolerance, not by m), so time grows with the number of entries.
  - **Sparse matrices are what keep m=6 possible:** the full table would be 2.3 TB, the sparse one is 0.5 GB.
  - **At m=6 the process peaks at ~2 GB, about 4x the sparse model.** The extra is the Python lists used while building the model. Building takes as long as solving.
  - **m=6 still runs on this laptop (about 2.5 minutes in total).** Extrapolating by 11x (NOT measured): m=7 would be ~1.8 million situations, ~15 min per solve and several GB for the model, with a peak likely above 20 GB, so it would likely stop here for lack of memory.
  - **Caveats:** one run per m on a laptop that was also doing other things, so small times (m<=3) are rough. Peak memory includes ~100 MB of Python and libraries. Q-learning part (Rey) is not included.
- **Caveat:** `E1_dp.json` and `E8_waste.json` record `git: ...+uncommitted changes` when run before committing. Re-run both (`python -m experiments.e1_dp`, `python -m experiments.e8_waste`) after committing to stamp the real hash.
