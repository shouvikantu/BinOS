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

### 2026-12-05 — M1 DQN smoke test (`experiments/m1_cartpole_smoke.py`) — Marcos
- **Marcos's venv uses Python 3.14.7** (Homebrew), not 3.15.2. Same package versions as Shouvik; the 32 env tests pass in it.
- **Smoke test = SB3 DQN on CartPole-v1, 50k steps, RL-Zoo tuned hyperparameters, CPU.** Why: a known-solvable task checks the SB3/torch install before M3/M4.
- **Pass rule: at least 3 of 5 learning seeds (0..4) reach a mean greedy return of 195 or more over eval seeds 1000..1019.** Why: one seed is not enough to judge DQN (see Problems).
- **`device="cpu"`.** Why: the networks are small; MPS works but is not needed.

### 2026-12-05 — Explainer website (`site/index.html`, `site/engine.js`)
- **What:** an interactive page for people outside the course: play the baker for 14 days, see the perfect-plan map, watch a Q-learning learner practise, plain-words learner cards, the questions we want to answer, and our status. Published as a private artifact (link given to Shouvik); the files live in `site/` so anyone can edit them.
- **`site/engine.js` is a small JavaScript copy of the shop, for the website only.** Why: the page must run in a browser with no server. It is NOT used for any result. Official numbers still come from the Python code and `results/`.
- **Checked against Python:** expected one-day rewards for 5 (state, order) pairs match `env.model()` to 6 decimals. A quick value iteration in JS gave 17.34 (oldest first) and 14.41 (freshest first) per day for the perfect plan, and 17.34 / 13.72 for the best simple rule (S=8 and S=6), close to the spec's pilot table (17.35, 14.39, 13.71). These are unofficial cross-checks, not saved results.
- **Status text is data at the top of `index.html`** (`STATUS_NEXT`, `STATUS`, `LEARNERS`, `QUESTIONS`, `TEAM`). Update those arrays as work moves, then republish. Marcos's items are marked "planned" because nothing from his lane is on `main` yet.
- **Page shows no official results**, on purpose (rule 6). All numbers on it are labelled live demo.
- **Website updated after S4/S5:** status columns, scoreboard (81 checks, 4 of 5 learner types written, 1 saved result), the "right now" note, the Planner card (now written and tested) and Question 1 (now answers with the saved E1 result). New panel "Our first saved result" shows only numbers from `results/E1_dp.json`. The page's "How many mutation checks" text says 14 breaks, 3 missed at first (1 in `env.model()`, 2 in `dp/evaluate.py`); the 4th unresolved case (policy iteration tie guard) is treated as harmless and is not counted as missed.

### 2026-12-05 — M1 Favorita data downloaded (Marcos)
- **Kaggle "Corporación Favorita Grocery Sales Forecasting" (2018), all 8 `.7z` files, in `data/raw/`** (git-ignored). Extracted only `items.csv` (4,100 items), `stores.csv` (54 stores), `train.csv` (4.7 GB). Why: the spec (§6) needs only these; the rest stay compressed.
- **Unpacked with `7zz` (Homebrew `sevenzip`).** Not a Python dependency, so not in `requirements.txt`.

### 2026-12-05 — M2 demand fit (`experiments/m2_demand_fit.py`) — Marcos
- **Window: 2017-01-01..2017-08-15 (227 days), perishable items only.** Why: recent data, no multi-year trend; the slice is cached in `data/raw/train_2017_perishable.pkl` (6.1M rows, 36 s to build).
- **Pick rules (in code, not by hand):** BREAD/BAKERY; whole units; no returns; never on promotion in 2017; sold on every day the store was open; then mean closest to 5. Why: fits the bakery story, the integer MDP and Q=10. **Bias:** "closest to 5" pulls the pick toward the default lam.
- **Small bias: the "sold on every open day" filter removes all zero-sales days.** It keeps only items that never had a zero day, so the fitted series (226 days) has no zeros by construction. The picked item is likely steadier and higher-selling than a typical perishable item.
- **Missing row = 0 sales only on days the store was open** (store sold any perishable that day). Why: dates like Jan 1 are closures, not zero demand.
- **Picked: store 51, item 153398** (91 pairs passed the filters).
- **H5 decided 2026-12-07: keep lam = 5** (see the H5 entry below).

### 2026-12-05 — S4/S5: exact methods, simple rule, E1 (`dp/`, `baselines/`, `experiments/e1_dp.py`, `plots/e1_heatmaps.py`)
- **Value iteration and policy iteration written from scratch** (NumPy + scipy sparse for the `P` matrices). Policy evaluation solves the linear system `(I - gamma P_pi) V = R_pi` with scipy's sparse solver instead of looping. Why: exact (no simulation noise) and fast; this is the standard way to evaluate a policy and still our own code for the algorithms.
- **Value iteration stops when the largest change is below 1e-10.** About 2,560 passes at gamma 0.99 (0.05 s). Ties between equally good orders go to the smaller order. Policy iteration starts from "never order", switches only on a strict improvement (so ties cannot ping-pong), and needs 5 rounds.
- **Stationary distribution (`mu`) is computed from a uniform start** (same as `env.reset()`), by moving the distribution forward in a "lazy" chain (stay put with probability 1/2). Why: it has the same long-run behaviour but cannot oscillate on periodic chains. Because some policies have several long-run groups of shelves, `mu` depends on the start; uniform is our fixed choice.
- **`expected_flows` in `dp/evaluate.py` uses `env._outcome`** (a private method) instead of adding a public method to `env/`, to avoid changing shared code. Tests check that the flows rebuild `R` exactly and conserve units.
- **Best order-up-to S is chosen by the exact discounted value averaged over a uniform start**, the same metric learners are judged on. The long-run average daily reward is reported alongside (the spec's pilot-table number). Both pick the same S (8 for FIFO, 6 for LIFO).
- **E1 saves `results/E1_dp.npz` + `.json` and `results/E1_policy_heatmaps.png`.** The figure is plain matplotlib from the saved file, because Rey's shared plotting style (H3) is not on `main` yet. Swap it in once merged.
- **Tests:** `dp/test_dp.py` (33) and `baselines/test_base_stock.py` (16), plus the 32 env tests. Includes the spec section 10 check: exact V vs 300 simulated 1000-day returns.

### 2026-12-05 — M3 Gymnasium wrapper (`env/gym_wrapper.py`, `env/test_gym_wrapper.py`) — Marcos
- **New files only; no change to Shouvik's `env/perishable.py`.** INTERFACE §3 assigns the wrapper to Marcos.
- **Follows INTERFACE §3:** observation `x / Q` (float32, `[0,1]^(m-1)`), `Discrete(Q+1)`, reward divided by `reward_scale=50`.
- **Episodes of `max_days=500`, marked `truncated`, never `terminated`.** Why: the task never ends; SB3's DQN bootstraps through a truncation, so the cut does not make it think the shop closes. 500 matches the spec's MC episode length.
- **`reset(seed=...)` reseeds the simulator's own generator.** Why: INTERFACE says all randomness comes from `env.rng`; one seed then fixes demand and start states.
- **`reset(options={"state": ...})` starts from a given shelf; `observe(state)` is public.** Why: M4 needs to score the DQN's greedy action in every state against V*.
- **`info` keeps unscaled `reward`, `profit` (accounting) and the flows.** Why: evaluation must never undo the scaling by hand.
- **Tests: 15**, including Gymnasium's and SB3's env checkers and a step-by-step match against the raw simulator (FIFO and LIFO). Planted 6 bugs one at a time (no reward scaling, obs not divided by Q, cut marked terminated, seed ignored, state not advanced, wrong obs): all 6 caught.
- **Speed:** 5k DQN steps in 1.4 s on CPU, so 300k steps is about 1.5 min per seed.

### 2026-12-05 — S6: E8 waste vs profit (`experiments/e8_waste.py`, `plots/e8_tradeoff.py`)
- **For each w in {0, 2, 5, 10, 20} we re-solve the exact problem and score the plan with the fixed accounting profit** `p*sales - c*q - h*carried`. The penalties `w` and `b` only shape the plan and never enter the reported profit. A test checks the same plan gets the same profit whatever `w` it was solved with. Lost-sales penalty `b` stays 3.
- **Added a "profit-only" reference plan (w=0, b=0).** Why: with `b=3` fixed, the w=0 plan is not a profit-maximiser (the lost-sales penalty pushes it to over-order), so "w=0" is a misleading baseline for "what does cutting waste cost?". The reference is what a plan that cares only about money does.
- **Same exact methods and model as E1**, nothing randomised. Cost: about 1 s for the whole sweep.
- **Tests:** `experiments/test_e8.py` (14), including: w=5 row equals the saved E1 result, waste and fill rate never rise with `w`, huge penalty (1000) nearly removes waste.

### 2026-12-05 — Website updated with the E8 result
- **Scoreboard now 95 checks, 4 of 5 tools, 2 saved results; 18 deliberate breaks (3 slipped through).** S7 moved to "Doing now"; "Second result: waste versus profit" added to Done; Q5 answers with the saved E8 finding.
- **New panel "Our second saved result"** with the LIFO table. Every number was checked against `results/E8_waste.json` before publishing (typed by hand into the page, so re-check if E8 is rerun).
- **Published as a new version of the same private Artifact** (link unchanged).

### 2026-12-05 — M4 / E6a: DQN at m=3 vs V* (`experiments/e6a_dqn_m3.py`, `plots/e6a_convergence.py`) — Marcos
- **Run at lam=5.** Confirmed by H5 (2026-12-07), so no rerun needed.
- **Graded exactly, not by simulation:** every 10k steps, the greedy action in all 121 states -> `policy_value` (exact V^pi) and long-run average daily reward. Metric: gap = (mean V* - mean V^pi) / mean V*, uniform start (same as `best_base_stock`).
- **DQN settings (our choice; spec fixes none):** 300k steps, lr 5e-4, buffer 100k, learning_starts 5k, batch 64, train_freq 4, target update every 1k steps, epsilon 1 -> 0.05 over the first 60k steps, net [64, 64], gamma 0.99, reward / 50, 500-day truncated episodes. Seeds 0..4, FIFO and LIFO.
- **Sanity check in the script:** E1's saved V* equals the exact value of E1's optimal policy under today's model.
- **Figure on a linear axis.** A log axis turned the 5-seed CI's below-zero edge into fake dips toward 0.

### 2026-12-05 — `env/perishable.py`: state index computed, not stored (for E6b, m=8) — Marcos, approved by Shouvik
- **Change:** `__init__` no longer builds the state list and index dict; it stores `_S = (Q+1)**(m-1)`. `state_index` reads the state as a base-(Q+1) number; new `_decode(i)` is its inverse; `states()` is built on demand (same order); `model()` builds the list once locally. Public interface (INTERFACE.md) unchanged.
- **Why:** the stored list grows 11x per m and blocked DQN at m=8. A base-(Q+1) number gives exactly the same order as `itertools.product`, with no memory.
- **Approved by Shouvik (owner of `env/`) on 2026-12-05**; made on `marcos`, he reviews.
- **Act 1 unchanged:** `reset()` still draws one integer in [0, S), so draws are identical (1000 draws × seeds 0..4 × m=3,4 compared with the old code). `model()` gives identical P and R at m=3 and m=4. E1 re-run: every saved array identical; only run times differ. Saved E1 files left as they were.
- **Cost:** `model()` is about 1.5x slower (m=4: 0.61 s vs 0.41 s) because each index is computed instead of looked up. Matters only for E5's DP part at m=5-6; a local dict inside `model()` would undo it if needed.
- **Tests:** 18 new in `env/test_env.py` (index/decode inverse vs `states()` at m=2,3,4; reset draws match the old code; bad states raise KeyError; m=8 builds and runs 10k steps under 2 s). `env/`: 65 pass; whole repo: 128 pass.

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

### 2026-12-07 — E5 rerun on merged `main` (9f1e2d7), website updated
- **Why:** the merged `env/perishable.py` computes state indices instead of storing them, which changes model build time and memory. Env tests first (full suite, 136 pass). `results/E5_*` replaced; the file now has a clean git hash.
- **Model entries and sparse size are identical.** Changed: build at m=6 75 s -> 131 s (1.75x; 1.4x at m=5), solve time about the same, peak memory 1,976 -> 1,512 MB (no stored state list).
- **Correction:** we had said m=7 would likely stop for lack of memory (guess: over 20 GB peak). With the lower peak the guess is ~17 GB on a 24 GB machine: near the limit, not clearly over. The wall is between m=7 and m=8. Still a guess.
- **Website:** E5 table and text updated, checks 136, Marcos's work shown as merged, Rey's as still separate.

### 2026-12-07 — M6: fix for DQN oscillation = reward offset + learning-rate decay (`experiments/m6_dqn_fixes.py`, `plots/m6_fixes.py`) — Marcos
- **Wrapper gets `reward_offset` (default 0, so nothing changes for others):** reward fed to DQN = (r - c) / 50. Shifting every reward by c shifts every Q(s, a) by c/(1-gamma), the same for all orders, so the optimal policy is unchanged. c = the best order-up-to rule's average daily reward (17.35 FIFO, 13.71 LIFO at m=3). +1 wrapper test.
- **`experiments/e6a_dqn_m3.run_one` takes optional DQN settings and offset;** defaults unchanged (E6a quick run gives the same numbers as before).
- **Tested at m=3, same 5 seeds × FIFO/LIFO × 300k steps as E6a, graded exactly:** offset alone, lr decay alone (linear 5e-4 -> 0), both. Baseline = the saved E6a runs.
- **Chosen for M5: both.** Best final gap and the steadiest curve (see Results).

### 2026-12-07 — M5 / E6b: DQN at m=8 vs best order-up-to (`experiments/e6b_dqn_m8.py`, `plots/e6b_dqn_m8.py`) — Marcos
- **No V* at m=8 (1.9e7 states), so judged by simulation with common random numbers:** every policy starts from an empty shelf, so the generator draws only demand; same 20 × 1000-day demand sequences (eval seeds 1000..1019) for every policy; differences are paired per seed.
- **Nothing is chosen on the eval seeds:** best S by grid search 0..40 on tuning seeds 2000..2019 (average daily reward); DQN checkpoint kept by simulated reward on seeds 2000..2004 every 25k steps. Both "final" and "best checkpoint" are reported.
- **Order-up-to rule computed from the shelf** (`clip(S - sum(x), 0, Q)`), since `baselines.order_up_to_policy` needs the full state list.
- **DQN settings = E6a's + M6's fix:** reward offset (c = best rule's tuning reward: 17.60 FIFO, 16.61 LIFO) and lr 5e-4 -> 0; 500k steps (spec 200k-500k); 5 seeds; lam=5.

### 2026-12-07 — H5: keep lam = 5 (Poisson) — team decision, reported by Marcos
- **Decision:** the environment keeps Poisson demand with lam = 5. The Favorita fit (lam = 5.83, var/mean 1.75) is reported as a reality check, not used in the model.
- **Why:** the pilot table, E1, E5, E6a, E6b, E8 and everyone's code use lam = 5; the spec says nothing else depends on it; switching to 5.83 or a negative binomial would mean reruns and a change to shared `env/` code.
- **What the fit is used for:** the talk and report (real demand about 17% higher and 1.75x as variable), the prepared Q&A ("Why Poisson?", "Doesn't sales data understate demand?"), and optional E10 (lam 3..8).
- **Consequence:** no reruns. All results so far stand.

## Problems and fixes
### 2026-12-05 — Tests did not catch a missing demand tail in `model()`
- Check: I broke the code in 5 ways (wrong waste age, FIFO/LIFO swapped, no demand clip in `step()`, no tail mass in `model()`, wrong sign on the lost penalty) and re-ran the tests.
- Result: 4 of 5 were caught. Dropping the tail mass was NOT caught: at lam=5, d_max=30 the tail is about 1e-15, below test tolerance.
- Fix: added `test_model_puts_demand_tail_mass_on_d_max` (d_max=3, where the tail is large). It fails when the tail is dropped, and passes with the code as written.

### 2026-12-05 — M1: DQN failed CartPole with seed 0 (Marcos)
- First version used only seed 0: mean return 96.5 (random policy 21.7), below the 195 bar. Rerun gave the same 96.5, so it is reproducible, not a bad install.
- Per-episode returns were bimodal: most around 110, three episodes at 16–21.
- Tried 3 seeds × {50k, 100k} steps: 50k gave 96.5 / 357.4 / 500.0; 100k gave 18.9 / 308.4 / 401.9. **Training longer made seed 0 worse** (collapse after learning).
- Fix: judge over all 5 seeds instead of one (see Decisions). Not a fix for the instability itself.
- Lesson for M4–M6: report DQN as mean ± CI over seeds, and save/evaluate checkpoints during training rather than only the final network. Candidate material for the M6 failure write-up.

### 2026-12-05 — Demo learner stalled about 6% below the perfect plan
- Symptom: in the website's JS Q-learning demo, 8 different seeds all plateaued at 16.2 (oldest first) against 17.43 for the perfect plan, and 15x more practice (20k to 300k days) did not help.
- Tried: removing the step-size floor (0.02) did nothing (same scores).
- Cause (likely): scores start at 0 but true values are about 1700 (a daily score of 17 over a horizon of 100 days), so untried choices look worse than tried ones and are rarely revisited.
- Fix: start every value at 1500 ("optimistic start"). Result over 8 seeds at 300k days: 17.0 to 17.3 (oldest first, perfect 17.43) and 13.6 to 14.3 (freshest first, perfect 14.55). Starting at 2500 was worse (9 to 15), so the starting value matters.
- Note for Rey: if the Python Q-learning plateaus below the optimum with a gamma of 0.99, try an optimistic start before blaming the code.
- Also fixed in the page: the `hidden` attribute was overridden by `display:grid` in CSS (panels showed when they should not), found while testing in the browser.

### 2026-12-05 — M2: real demand is over-dispersed; Poisson underfits the tail (Marcos)
- **Known limitation: Poisson vs negative binomial.** Picked item: var/mean 1.75 (Poisson = 1; dispersion test p = 3e-11). Negative binomial (r = 7.8) wins on AIC: 1140.9 vs 1180.1 for Poisson.
- Not a weekday effect: var/mean within weekdays is still 1.69.
- **Known limitation: weekday effect, and the state has no weekday.** Weekday means run from 4.6 (Thu) to 7.3 (Wed). Our state is stock by age only, so if demand depends on the weekday, the state is not fully Markov: the same shelf calls for different orders on different days. Weekday demand stays optional (spec scope control); not modelled.
- Not a fluke of the pick: across all 91 candidates, median var/mean 2.95 (10–90%: 1.78–6.76); 99% are above 1.2. The picked item is one of the *least* over-dispersed.
- Consequence: Poisson(5.83) says P(D > 10) = 3.6%; the data show 9.3% of days above 10. Our env's lost-sales risk is too optimistic for real items.
- Censored demand: sales ≤ demand, so lam = 5.83 is a lower bound. Shelf stock is not in the data, so stock-out days cannot be identified. By construction this item has no zero-sale days (see the filter bias under Decisions).
- Not fixed: adding negative-binomial demand would change shared code (`env/`, `step()` and `model()`). Only do it if the group agrees (rule 4).

### 2026-12-05 — Tests missed two bugs in `dp/evaluate.py` until we broke the code on purpose
- Check: 9 deliberate breaks (wrong discount, wrong rows in `policy_matrix`, dropped demand tail in `expected_flows`, missing lost-sales penalty in `business_metrics`, un-normalised start, VI stopping early, PI switching on worse actions, PI stopping after one round).
- Missed at first: (1) dropping the demand tail in `expected_flows` (tail is about 1e-15 at `d_max=30`, same reason as the earlier `model()` gap) and (2) forgetting the lost-sales penalty in `business_metrics` (my test only checked reward <= profit).
- Fix: a `d_max=3` test for the tail, and a test that `business_metrics` reward equals `mu @ R_pi` from the model. Both now fail when broken.
- Not fixed: "PI switches on worse actions" still passes. In this problem it behaves like the standard rule because the tie guard only matters when two orders tie exactly. Treated as an equivalent change, not a test gap.
- Also: the first "never order" test failed on 1e-12 noise (the last sliver of probability on non-empty shelves). Loosened to 1e-9. Not a code bug.
- Process slip: my first mutation script mangled its arguments and "passed" without applying any change. Rewrote it in Python and checked each target text exists.

### 2026-12-05 — E6a: DQN gets near the optimum fast, then oscillates instead of converging (Marcos)
- Within 10k steps the gap drops from about 110-125% (untrained) to 3-4%. After that it does not improve: it jumps between about 1% and 10% for the rest of the 300k steps.
- Every seed found a good policy at some checkpoint (best gap 0.8-2.1%), but none kept it. Final gap: FIFO 3.76%, LIFO 4.27% (mean of 5).
- Unstable greedy policy: between two checkpoints 10k steps apart, the order changes in 76% of states (FIFO) and 33% (LIFO).
- Likely causes (not yet tested): constant learning rate, epsilon stays at 0.05, frequent target updates; under FIFO many orders are nearly tied, so small Q changes flip the greedy action.
- Not fixed yet. Candidate for M6 (diagnose one DQN failure): try a lower or decaying learning rate, slower or soft target updates, and keeping the best checkpoint. At m=8 there is no V*, so the checkpoint would have to be picked by simulation.

### 2026-12-05 — `PerishableInventory` could not be built at m=8 (found in M3 review) — Marcos
- `__init__` stored every state tuple and a dict of their indices. Measured before the fix: m=6 0.16 s / 26 MB, m=7 1.8 s / 356 MB (tracemalloc peak). m=8 not run: about 11x more again (roughly 20-35 s and 4-5 GB). That blocks E6b.
- Fix: see Decisions (index computed, not stored). After: building the env at m=7 or m=8 takes under 1 ms and about 2 kB.

### 2026-12-07 — M6 diagnosis: why DQN oscillated at m=3 (E6a) — Marcos
- **How found:** compared DQN's Q-values with the exact Q* (E1) every 20k steps (one run per issuing rule, seed 0, 200k steps).
- **Cause 1, tiny action gaps:** in Q*, best minus second-best order has median 0.48 (FIFO) and 4.24 (LIFO), on values of ~1700 (0.03% and 0.3%). For ~100% of the optimal policy's visits the gap is under 1.
- **Cause 2, value level still drifting:** DQN's overall Q error fell from ~1455 to ~40 over 200k steps (values learned up from 0 toward ~1700 through gamma=0.99 bootstrapping). Each target update moves all Q-values.
- **Together:** the within-state error that decides the ranking stayed at ~3-8, larger than the true gap in 100% of FIFO states and 80-100% of LIFO states. The greedy order was set by noise; it matched Q*'s best order in only 7-76% of states (FIFO).
- **Fixes, one per cause:** reward offset (values start near 0; removes cause 2) and learning-rate decay (shrinks the noise; helps with cause 1).
- **Result:** offset + lr decay cuts the final gap from 3.76% to 0.35% (FIFO) and 4.27% to 0.22% (LIFO); churn falls from 76% to 38% and 33% to 16%. Each fix alone helps less (Results).
- **Not fully fixed:** churn is still 16-38%: near-tied orders keep flipping, but they now cost little. LR decay alone looks good only at the very end (the rate reaches 0 and freezes the net); its last-100k average stays ~1.9%.

### 2026-12-07 — E6b: notes on the m=8 result (Marcos)
- **FIFO: DQN does not beat the rule** (final -0.06 reward/day, CI ±0.02; best checkpoint -0.02 ± 0.01). Expected: at m=3 FIFO the rule is optimal, and an 8-day shelf life wastes nothing under either policy.
- **LIFO: DQN beats the rule on every seed** (+0.19 reward/day, ±0.04, about +1.1%). The learning curve is still rising at 500k steps, so more training might add more (not tested).
- **Reward vs profit differ:** under LIFO, DQN's training reward is higher, but its accounting profit is slightly lower (17.64 vs 17.69). It sells more (fill 96.1% vs 94.9%) and wastes less (0.59% vs 0.81%), which the w and b penalties reward but plain profit does not. Report both.
- **Figure caveat:** the dashed rule line in the learning curves is the rule's reward on tuning seeds 2000..2019, while DQN's curve uses 2000..2004 (labelled).

### 2026-12-07 — M6 code review: Marcos → Rey (`origin/rey` at 71e4c67) — Marcos
- **Scope (about 30 min, spec):** `agents/` (MC, SARSA, Q-learning, base, observations), `tests/test_agents.py`, `experiments/e2_tabular.py`, `experiments/e7_representation.py`, the E5 memory helper. Read-only; nothing changed on `rey`.
- **Checks run:** Rey's 150 tests pass on his branch (Marcos's venv). His branch merges into `main` with no conflicts.
- **Must fix before merging to `main`:** `.gitignore` has committed merge-conflict markers (lines 1-7 and 23). All rules still apply (checked: `data/raw/` and `*.zip` are ignored), but the markers would be merged into `main` as-is.
- **Correct, no change needed:** Q-learning (max target) and SARSA (next-action target) updates; every-visit MC with 500-day episodes, update on the first 300 steps, exploring starts with a uniform first action; E2 grades every checkpoint exactly with `policy_value`; E7 lifts the total-stock policy to full states as INTERFACE §4 says and reuses E2's seeds and steps (asserted).
- **Suggestions (not bugs):** (1) Q starts at 0 while true values are ~1700; the website's JS demo stalled 6% below optimal for that reason, so an optimistic start may help Q-learning (cheap to test). (2) Unvisited states get order 0 in graded policies (argmax of zeros); fine, but worth one line in the report since E2 averages V over all states. (3) `psutil` is imported at top level and pinned (`psutil==7.2.2`) but only used on Windows; the team keeps requirements unpinned. (4) E5 memory: `peak_wset` (Windows) vs `ru_maxrss` (Shouvik's Mac) are not the same measure; say so if both go on one plot. (5) Files start with a UTF-8 byte-order mark; harmless.

### 2026-12-08 — Talk deck: Marcos's slides drafted (Marcos)
- **Format:** Claude slide deck (team choice). Sources are outside the repo in `Final Project/deck-src/`, because the publish tool reads only files it is allowed to read.
- **Slides written:** E5 scaling wall, DQN at m=3 (gap 0.35% FIFO / 0.22% LIFO), DQN at m=8 (LIFO +1.1%, FIFO −0.3%), "what failed" (LIFO gap chart, before vs after the fix), causes → fixes, takeaways, and a backup slide on the demand data. Shouvik's and Rey's sections are placeholder slides until H7.
- **Numbers:** taken only from `results/M6_dqn_fixes.*`, `results/E6b_dqn_m8.*`, `results/E5_dp_scaling.json` and `results/M2_demand_fit.json`. Re-checked per seed: all 5 LIFO seeds beat the rule at m=3 (0.14–0.30% vs 4.50%) and at m=8 (+0.13 to +0.23 reward/day).
- **Honesty note on the m=8 slide:** under LIFO, accounting profit is level with the rule (17.64 vs 17.69); this is in the source line and the speaker notes.

### 2026-12-10 — Talk deck: DQN settings slide added (Marcos)
- **Why:** results mean little without the setup behind them, so the audience should see the main settings before the numbers.
- **What:** a "How we trained DQN" slide, placed before the m=3 results. It shows:
  - training length: 300k days at m=3, 500k days at m=8, 5 seeds each;
  - learning rate: 5e-4, decaying linearly to 0 with the fix;
  - one gradient step every 4 days (batch 64, 100k-day buffer);
  - target network refreshed every 1,000 days;
  - exploration ε from 1.0 to 0.05 over the first 20% of training;
  - network 2×64, γ = 0.99, reward ÷ 50, plus the reward offset.
- **Source:** every value is read from the settings saved in `results/E6a_dqn_m3.json`, `results/M6_dqn_fixes.json` and `results/E6b_dqn_m8.json`.

### 2026-12-12 — Shared deck (`deck/index.html`): Marcos's slides 11–15 rewritten (Marcos)
- **Why:** the shared deck's DQN part did not follow the storyline Marcos wants to present.
- **New order:**
  1. scaling up (E5), motivating DQN;
  2. how DQN is set up, with its settings (learning rate, update every 4 days, target network every 1,000 days, exploration, training length);
  3. first results at m=3 against V* (E6a);
  4. the two problems and their fixes (M6);
  5. final results at m=3 and m=8 (M6, E6b).
- **Kept:** the takeaways slide is unchanged. The Poisson check (M2) moved to the backup slides, with its content unchanged. Total time for this part stays 4:50.
- **Code:**
  - new chart `m6first`;
  - `m6chart` now drops the untrained point (gap above 100%) and clips the seed band at the top of the axis;
  - one CSS rule for the settings table.
- **Numbers:** still read from `window.DATA` (built by `deck/make_data.py` from `results/`). The settings come from the result JSONs. No Shouvik or Rey slide changed; the deck loads without script errors.
- **Problem found:** Marcos's commits did not count as his on GitHub. Git had no `user.email`, so it used a hostname address (`...@eduroamcp.upf.edu`). Fix: set `user.email` to his GitHub noreply address.

### 2026-12-12 — Deck slide 12: SB3 defaults vs our DQN settings (Marcos)
- **Why:** to show that we used SB3's DQN as it ships and changed only settings, each with its reason.
- **What:** a 4-column table (Setting | SB3 default | Ours | Why).
  - The learning-rate and reward rows are bold, since they are the M6 fixes.
  - Settings equal to SB3's default go in one grey "unchanged" row: γ, train freq., grad. steps, final ε, network.
  - Caption: "Same algorithm as SB3's DQN: we changed settings, not the method." Speaker notes updated.
- **No hand-typed numbers.** `deck/make_data.py` has a new `dqn_settings()`:
  - SB3's defaults come from `inspect.signature(stable_baselines3.DQN.__init__)`;
  - our values come from `results/M6_dqn_fixes.json` → `base_dqn_kwargs`, plus the `both` variant (learning rate 5e-4 → 0, reward offset);
  - the table is built in the page from `window.DATA.dqn`.
- **Two values are not in M6's `base_dqn_kwargs`:**
  - `net_arch`: the signature says `None`, and SB3 only picks [64, 64] when it builds the network. So the script builds a throwaway default model (CartPole, buffer of 1) and reads `policy.net_arch` back.
  - Reward scale (÷ 50): M6 does not save it. M6 reuses E6a's `run_one`, so the value is read from `results/E6a_dqn_m3.json`.
- **Reasons ("Why" column):**
  - memory size, learning starts and target update come from the comments in `experiments/e6a_dqn_m3.py`;
  - γ must equal E1's for the exact grading;
  - batch size and exploration length were never justified or tuned, so the slide says "Our choice, not tuned".
- **Checked:** rebuilding the data added only the `dqn` block; every other block is identical. The deck loads without script errors, and the slide fits (rendered).
- **Superseded** the same day by the deck revision below: slide 12 is now a 3-column, 5-row table, with the reasons moved to the speaker notes.

### 2026-12-12 — Deck revision: UPF theme (whole deck) and more evidence on Marcos's slides (Marcos)
- **Why:** follow the deck revision brief. A sober academic look (UPF red for structure, bakery tones for data), and each of Marcos's slides carries its own evidence.
- **Theme (styling only, all slides):**
  - **Colours:**
    - white background;
    - UPF red `#C8102E` (Pantone 186, upf.edu/web/marca) only for structure: section label, the rule under each title, callout bars, slide number;
    - FIFO = crust `#7A4419`, LIFO = wheat `#D49A2A` (text `#9C6B12`);
    - rule = dashed `#8C857E`, first try = `#BDB6AE`.
  - **Fonts:** Inter for body, Source Serif 4 for titles. Bricolage Grotesque and Instrument Sans removed.
  - **Components:**
    - the pill chips are now red uppercase labels (initial hidden by CSS);
    - cards have 1px hairlines with no shadow, and butter cards are now callouts with a red left bar;
    - no decorative circle;
    - slide number `n / N` bottom right.
  - **Old colour names:** they stay as aliases, so the markup on Shouvik's and Rey's slides is untouched:
    - berry → wheat;
    - blue → slate `#56656D`, a third series colour;
    - `.good` / `.bad` → ink, so there is no green or red.
  - **Charts:** shared chart code got new colour constants (`C.*`), lighter gridlines and axes.
  - **Verified:** Shouvik's, Rey's, the Q&A and the untouched backup sections are byte-identical to `HEAD` (text, numbers, timing, notes, order).
- **Marcos's slides (11–16, new 14b) rebuilt with assertion titles:**
  - **11 (scaling):** an E5 table by m; the m = 8 state count is computed as (Q+1)^(m−1) = 19,487,171.
  - **12 (DQN setup):** a 3-column, 5-row table (SB3 default vs ours), a red dot on the two fixes, one footnote; the reasons are in the notes.
  - **13 (first try):** both cases with min–max bands, and the LIFO rule at 4.5% of V*.
  - **14 (diagnosis):** a new histogram of exact action gaps from `E1_dp.npz`. The medians 0.48 / 4.24 match `M6_dqn_fixes.json` (checked by an assert in `make_data.py`).
  - **14b (new, skippable):** a 4-variant ablation (final gap, mean over the last 10 checkpoints, churn).
  - **15 (final results):** m = 3 numbers, the fixed m = 8 chart and a business table.
  - **16 (takeaways):** three numbered findings and a limits line.
  - **New backups:** "Which DQN we used" (library facts read from SB3) and "DQN: what we can't claim". The real-demand backup got the theme only.
- **Numbers that moved (slide 15, m = 8):**
  - **The error bars were mislabelled.** The old `ci` came from `E6b_dqn_m8.json`, an interval over the 20 evaluation runs with the 5 training runs averaged, but the footer said "over 5 seeds". `make_data.py` now computes the interval over the 5 training runs from `E6b_dqn_m8.npz` (t, 4 degrees of freedom):
    - LIFO: **+0.19 ± 0.04**, the same to two decimals (all 5 runs positive);
    - FIFO: **−0.06 ± 0.07** (was ± 0.02), so it now **includes 0**, and the text says "level with the rule … within run-to-run noise".
  - **Rounding:** the FIFO rule reward now shows 17.65 (it showed 17.64: the value was rounded to 3 decimals, 17.6452 → 17.645, then again to 2). `e6b` now keeps the saved 4 decimals.
  - **Last-10 mean:** for "decay only" under FIFO it shows 1.89, computed from the npz; the json's `last100k_mean_gap_pct` is 1.895.
- **No hand-typed numbers on Marcos's slides.** Everything comes from `window.DATA`, including the small numbers in titles and captions.
  - `make_data.py` gained: `e6b_runs`, `action_gaps`, `m6_ablation`; extra E5 fields (issuing rule, threshold, seeds, days, m = 8 states); and library facts in `dqn_settings` (loss, optimizer, clip, τ, timeout handling).
  - The speaker notes still contain hand-written numbers.
- **Timing:** the deck total stays 14:05 and Marcos's part stays 4:50 (11 → 0:40, 12 → 0:35, 13 → 0:40, 14 → 0:55, 14b → 0:30, 15 → 0:50, 16 → 0:40). Skipping 14b gives 4:20.
- **Checked:**
  - all 24 slides rendered at 1280×720 with no overflow, and no console errors;
  - `make_data.py` runs cleanly;
  - every number placeholder on Marcos's slides is filled.

### 2026-12-12 — Deck: simpler titles, slide-12 reasons revealed by click, bigger charts (Marcos)
- **Why:** Marcos's request: show why each setting changed, use plain titles (no words like "wobble"), and let the charts fill the slides.
- **Titles (Marcos's slides only):**
  - 11 "Every extra day of shelf life makes the problem 11× bigger";
  - 12 "We used standard DQN and changed only its settings";
  - 13 "First try: close to the best plan early, but it never settled";
  - 14 "Why: the best orders are nearly tied, and the values were still growing";
  - 14b "Each fix helps; both together work best";
  - 15 "At 8 days, DQN beats the rule under LIFO and ties it under FIFO".
  - "wobble" is also gone from the notes ("keeps jumping around").
- **Slide 12:**
  - new "Why" column, revealed one row per click (5 clicks), top to bottom;
  - the reasons are built in `dqnTable()` from `window.DATA` (e.g. "1,000,000 could never fill in 300k days");
  - the notes say to click through.
- **Charts made bigger:** slides 11, 13, 14, 14b and 15 (wider SVGs, and more width for the chart column). On slide 15, "same 20 × 1,000 days" moved from the chart note to the source line.
- **Checked:**
  - slides 11–16 and 22 at 1280×720: nothing overflows;
  - the page title shows no error;
  - Shouvik's and Rey's slides were not touched.

### 2026-12-14 — Deck: Marcos's part retold as a 5-step story (Marcos)
- **Why:** Marcos asked for a clear story: 1 why DQN, 2 DQN settings vs SB3, 3 first-run problems and why, 4 the fix, 5 final results and next steps. Keep slides simple. He couldn't read the m = 8 chart (bars + run dots + CI whiskers).
- **Slides (still 7, still 4:50; titles and section labels follow the 5 steps):**
  - **1 Why DQN?** The scaling chart plus two big numbers: exact time 0.11 s → 212 s (3 → 6 days), and Q-learning visits only 30% of states at 6 days. The E5 table moved to a backup.
  - **2 Settings:** unchanged (reasons revealed by click).
  - **3a First run:** mean lines only (min–max bands removed), plus two big numbers: final gap and churn.
  - **3b Why:** the histogram is replaced by two cards: near ties (median gap 0.03% / 0.3% of the value) and growing values (0 → about 1,700). Cause 2 appears on click. The histogram moved to a backup.
  - **4 The fix (new):** the two fixes, plus a before/after chart (first run in grey vs both fixes, per case, from `M6_dqn_fixes.npz`). It also shows the honest last-10-checks numbers (0.65% / 0.86%). The ablation moved to a backup.
  - **5a Final results:** the m = 8 chart is replaced by two cards (LIFO +0.19 ± 0.04 a day, 5 of 5 runs better; FIFO −0.06 ± 0.07, a tie) above the business table. The m = 3 numbers moved to slide 4.
  - **5b Learned + next steps:** three findings, and next steps taken from the limits we already list: more seeds and a second person, real demand (1.75×), lead time and products, a plain-DQN baseline at 8 days.
- **Backups added:** the scaling table, the near-ties histogram, and each fix alone. The deck now has 27 slides.
- **Numbers:** all still come from `window.DATA`; no new results.
- **Checked:**
  - Shouvik's, Rey's, the Q&A and the other backup sections are identical to `HEAD`;
  - no console error;
  - slides 11–17 and 25–27 render at 1280×720 without overflow.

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
- **M1 CartPole smoke test** (`results/M1_cartpole_smoke.{npz,json}`): DQN mean greedy return per seed 0..4 = 96.5, 357.4, 500.0, 306.9, 426.9; random policy 21.7. 4/5 seeds ≥ 195 → PASS. ~16 s training per seed.
- **M2 demand fit** (`results/M2_demand_fit.{npz,json}`, series in `data/favorita_store51_item153398_2017.csv`): store 51, item 153398 (BREAD/BAKERY), 226 open days. Poisson lam = 5.83 (95% CI 5.51–6.14; excludes 5). Variance 10.19, var/mean 1.75. NB r = 7.82; AIC 1180.1 (Poisson) vs 1140.9 (NB). Weekday means 4.59 (Thu) to 7.28 (Wed).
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
  | 3 | 121 | 14,641 | 0.06 | 0.05 | 0.2 | 1.3 MB | 101 |
  | 4 | 1,331 | 232,254 | 0.75 | 0.46 | 3.0 | 156 MB | 109 |
  | 5 | 14,641 | 3,219,986 | 9.2 | 5.8 | 40.6 | 18.9 GB | 240 |
  | 6 | 161,051 | 40,545,626 | 131.2 | 80.9 | 507.8 | 2.3 TB | 1,512 |

  What it shows:
  - **Everything grows about 11x per extra day of shelf life** (shelf situations = 11^(m-1)). Value iteration always needs ~2,578 sweeps (set by gamma and the tolerance, not by m), so time grows with the number of entries.
  - **Sparse matrices are what keep m=6 possible:** the full table would be 2.3 TB, the sparse one is 0.5 GB.
  - **At m=6 the process peaks at ~1.5 GB, about 3x the sparse model.** The extra is the Python lists used while building. Building (131 s) now takes longer than solving (81 s).
  - **m=6 runs on this 24 GB laptop in about 3.5 minutes.** Extrapolating by 11x (NOT measured): m=7 would be ~1.8 million situations, ~40 minutes (build + solve), ~5.6 GB for the model and a peak near 17 GB, close to this laptop's limit; m=8 would not fit.
  - **Caveats:** one run per m on a laptop that was also doing other things, so small times (m<=3) are rough. Peak memory includes ~100 MB of Python and libraries. Q-learning part (Rey) is not included.
- **Caveat:** `E1_dp.json` and `E8_waste.json` record `git: ...+uncommitted changes` when run before committing. Re-run both (`python -m experiments.e1_dp`, `python -m experiments.e8_waste`) after committing to stamp the real hash.
- **E6a DQN at m=3** (`results/E6a_dqn_m3.{npz,json}`, figure `results/E6a_convergence.png`): 300k steps, 5 seeds, lam=5.
  | Customers | Final gap to V* (mean, 5 seeds) | Best checkpoint gap (mean) | Best order-up-to gap | Final avg daily reward | Optimum |
  |---|---|---|---|---|---|
  | FIFO | 3.76% (1.41-8.44) | 1.23% | 0% | 16.71 | 17.35 |
  | LIFO | 4.27% (2.14-5.65) | 1.15% | 4.50% | 13.77 | 14.39 |
  - LIFO: after the first 60k steps, 56% of checkpoints beat the best order-up-to rule; the final policies are on average level with it (4.27% vs 4.50%).
  - FIFO: no checkpoint after 60k steps matches the rule (which is optimal here).
- **M6 DQN fixes at m=3** (`results/M6_dqn_fixes.{npz,json}`, figure `results/M6_dqn_fixes.png`): 5 seeds, 300k steps, lam=5; gap = % of mean V*. Churn = share of states whose greedy order changes between checkpoints 10k steps apart (after 60k).

  | Customers | Setting | Final gap | Mean gap, last 100k steps | Churn |
  |---|---|---|---|---|
  | FIFO | baseline (E6a) | 3.76% | 5.04% | 76% |
  | FIFO | reward offset | 1.00% | 1.40% | 51% |
  | FIFO | lr decay | 0.37% | 1.90% | 60% |
  | FIFO | offset + lr decay | **0.35%** | **0.66%** | **38%** |
  | LIFO | baseline (E6a) | 4.27% | 4.62% | 33% |
  | LIFO | reward offset | 1.79% | 1.88% | 24% |
  | LIFO | lr decay | 0.23% | 1.90% | 23% |
  | LIFO | offset + lr decay | **0.22%** | **0.86%** | **16%** |

  - LIFO: with both fixes all 5 seeds end far better than the best order-up-to rule (0.22% vs 4.50% gap).
  - FIFO: the rule is optimal; DQN ends 0.35% below it.
- **E6b DQN at m=8** (`results/E6b_dqn_m8.{npz,json}`, figure `results/E6b_dqn_m8.png`): 500k steps, 5 learning seeds, 20 × 1000 days on eval seeds 1000..1019, empty-shelf start, lam=5.

  | Customers | Policy | Reward/day | Profit/day | Waste rate | Fill rate | DQN − rule, reward (95% CI) |
  |---|---|---|---|---|---|---|
  | FIFO | best rule (S=9) | 17.65 | 17.80 | 0.00% | 98.9% | |
  | FIFO | DQN final | 17.59 | 17.92 | 0.00% | 97.8% | −0.059 ± 0.023 |
  | FIFO | DQN best checkpoint | 17.63 | 17.88 | 0.00% | 98.4% | −0.017 ± 0.015 |
  | LIFO | best rule (S=7) | 16.72 | 17.69 | 0.81% | 94.9% | |
  | LIFO | DQN final | 16.91 | 17.64 | 0.59% | 96.1% | +0.187 ± 0.043 |
  | LIFO | DQN best checkpoint | 16.92 | 17.67 | 0.56% | 95.9% | +0.192 ± 0.049 |

### 2026-12-07 — Check of `origin/rey` (016a3b1), not merged yet
- Trial merge into `main` (temporary copy): no conflicts, 150 tests pass. No change to `env/` or `dp/`.
- **Problem:** `.gitignore` on `rey` has leftover merge markers (`<<<<<<< HEAD`, `=======`, `>>>>>>> origin/main`) committed. Git merges it without complaint. Fix before merging (keep the `main` version). Not fixed yet.
- E7 read from saved results: age-aware vs total-stock Q-learning, final gap 2.55% vs 1.67% (FIFO), 3.64% vs 3.15% (LIFO); the 95% interval of the difference includes 0 in both, so no clear difference at 1M steps.

### 2026-12-11 — Integration of `marcos` (7f23104) and `rey` (71e4c67) into `shouvik`, before merging to `main`
- **Merged on `shouvik`:** my E5 rerun, Marcos's PR #7 work, Rey's work. Only conflict: `PROJECT_LOG.md` (both sides append); kept both sides, newer E5 numbers over the older ones. 151 tests pass.
- **Fixed in the merge:** `.gitignore` on `rey` had committed merge markers; restored `main`'s version (checked: `CLAUDE.md`, `.venv/`, `data/raw/` still ignored). Rey was not asked; Rey's branch itself is unchanged.
- **Installed `psutil`** (pinned in Rey's `requirements.txt`) so `experiments/e5_ql_scaling.py` imports on this machine. It is only used for Windows memory measurement.
- **Problem (mine):** to check that every module imports, I imported Rey's experiment scripts. They have no `if __name__ == "__main__"` guard, so importing re-ran them and overwrote saved results. Fix: restored every file with `git checkout -- results` and deleted the two stray files (`pilot_epsilon.*`).
  - **Useful by-product:** the reruns reproduce Rey's saved results on this Mac. Integer arrays (policies, visit counts) are identical; float arrays differ by at most ~1e-12 (absolute) for E3, ~1e-13 (relative) for the stability runs. Only `E2`/`E7` main runs and Marcos's DQN runs were not rerun.
  - **For Rey:** add a `main` guard to the experiment scripts so importing them does not run them.
- **E5 combined figure** regenerated with `python -m experiments.e5_analysis` so the exact-method lines use the rerun timings (m=6: 131 s build + 81 s solve). Rey's Q-learning numbers are unchanged. Memory is still measured by different methods on different machines (the figure title says so).
- **E1 and E8 rerun** on a clean tree to replace the "+uncommitted changes" stamps. Numbers unchanged (only date, git hash and timings differ). `M6_dqn_fixes.json` (Marcos) still carries such a stamp; left alone.
- **Not done:** `TODO.md` boxes for Rey's R1-R7 are still unticked (Rey's call). The website does not show E3, E7, E6b, the DQN fix, H5 or Rey's E5 yet.

### 2026-12-11 — Website updated with everything now on `main` (artifact version 1796997826-59b4)
- **Added:** E5 Q-learning table (Rey), "Two follow-up questions" card (E7 age, E3 where the shortfall sits), "Big shop" card (E6b), the DQN diagnosis and fix, the H5 decision. Board, Q2/Q3/Q4/Q6/Q7, scoreboard (151 checks, 8 experiments) and the "next step" rewritten.
- **Every number was recomputed from saved results** (`E5_ql_summary.npz`, `E5_dp_scaling.json`, `E3_discounted_occupancy.npz`, `E7_representation_main.npz`, `E6b_dqn_m8.{npz,json}`, `M6_dqn_fixes.json`), not copied from the log.
- **Correction:** the page and our earlier notes said the optimistic step learner ends 2.6% (oldest first) short. The saved value is 2.549%, which rounds to 2.5%. Page fixed; earlier log lines left as written.
- **Caveats written on the page:** Rey's E5 timings and memory come from a different computer than the exact-method ones, so only the trend is comparable; the DQN's very last figure (0.3% / 0.2%) is flattered because the learning rate reaches 0 (last-third average 0.7% / 0.9%); E7 difference is within luck (95% range includes 0); the DQN beats the rule at m=8 on all 5 learning seeds only under LIFO; DQN results not re-run by a second person.
- **E3 claim:** top 10 of 121 shelves carry 77%-99% of each learner's gap (mean over 5 seeds, 3 learners x 2 customer types).

### 2026-12-11 — Decisions before the talk (Shouvik, one by one)
- **Course spreadsheet:** already filled in (per Shouvik). `S8` ticked; Marcos's code was reviewed through PR #5.
- **Slides:** Shouvik drafts the whole deck; Rey and Marcos then refine their sections. Replaces "each writes a section, Marcos merges". `H7`, `S9`, `M7` annotated.
- **Freeze:** results frozen Friday night (2026-12-11). `H6` ticked once Rey and Marcos confirm.
- **Code review Rey → Shouvik:** skipped, by decision. To be stated honestly in the report (Shouvik → Marcos and Marcos → Rey were done).
- **E7 framing:** honest negative result. The spec's hypothesis (age matters under LIFO) is not supported at 1,000,000 steps; the total-only learner keeps up. Reasons are offered as possibilities, not facts.
- **DQN at m=3, headline:** quote both, labelled: final checkpoint 0.3% (FIFO) / 0.2% (LIFO), and last-third average 0.7% / 0.9%. The final one is flattered because the learning rate reaches 0.
- **DQN re-run by a second person:** no. Slide says the DQN results were run by one person, 5 seeds.
- **Optional E4, E9, E10:** report only, if time. Not before the talk.
- **Housekeeping done:** ticked `H3`, `R1`-`R7` (work is on `main`, tests pass). Added `if __name__ == "__main__"` guards (body moved into `main()`) to 11 of Rey's scripts: `e2_analysis`, `e2_tuned_analysis`, `e3_discounted_occupancy`, `e3_visitation`, `e5_analysis`, `e7_analysis`, `epsilon_diagnostic`, `mc_stability`, `mc_stability_analysis`, `ql_stability`, `sarsa_stability`. Code otherwise unchanged.
  - **Checked:** importing each is silent and writes nothing; 151 tests pass; ran all 11 and compared with the saved results: integer arrays identical, floats within 2e-11. This also retrained MC, Q-learning and SARSA stability runs (150-180 s each) on this Mac and reproduced Rey's saved numbers. Re-run files were restored from git afterwards, so `results/` is unchanged.

### 2026-12-11 — Phone game and talk deck built (not yet published)
- **Decisions (Shouvik):** GitHub Pages hosting (not enabled yet); HTML deck with left/right control; play first, reveal later (hands up, no server); audience is RL classmates and the instructor; 5 minutes each (Shouvik: game, problem, MDP, exact solution, E1, E8; Rey: MC/SARSA/Q-learning, E2, E3, E7; Marcos: E5, DQN m=3, E6b, real data, takeaways); bakery look; the player sees their own score at the end.
- **Game (`game/index.html`, one file, no server):** 7 days, same customers for everyone (7,6,5,4,4,5,4), start shelf (2,3), freshest-first customers. Rules are inlined; checked against `site/engine.js` on 82,522 (mode, shelf, order, demand) cases: 0 differences. Played through the UI with the rule's orders: 126; perfect orders: 130.
  - **Problem found and fixed:** my first customer sequence came from a seed search that favoured the perfect plan by +60 over the rule: cherry-picked. Replaced with a typical sequence (+4). Over random weeks the rule beats the perfect plan about 43% of the time.
- **New saved result `results/G1_game_week.json`** (`experiments/g1_game_week.py`, tests in `experiments/test_g1.py`, 3 tests, written first): the fixed week (rule 126, perfect 130, orders listed) and 3,000 random weeks (rule wins 1276, perfect plan wins 1673, ties 51; mean 109.5 against 112.8). The deck quotes only these.
- **Deck (`deck/index.html`, 19 slides: 16 main + 3 backup):** self-contained; the charts are drawn in the page from `window.DATA`, which `deck/make_data.py` writes from `results/` (run it again if a result changes). Keys: right/space next, left back, N notes, T timer, F fullscreen; swipe on phones. Speaker notes with a time budget are inside each slide (Shouvik 4:30, Rey 4:45, Marcos 4:50).
- **QR code:** drawn by a small encoder inside the deck (no library: `pip install segno` was blocked, so I did not install anything). Checked by decoding the page's QR with Apple's Vision framework: it reads `https://shouvikantu.github.io/BinOS/game/`. It only works once Pages is on.
- **Wording choices on the slides:** E7 is called "hypothesis not supported"; the DQN slide quotes both the final and the last-third numbers; E8's "waste down 58%, profit up 1.2%" is relative to the w=0 plan and says so; nothing is claimed about 7 or 8 days of exact solving (only measured to 6 days).
- **Corrections while checking the deck against saved results:** the first draft said exact solving "is near our laptop's limit at 7 days" and "waste can be cut by more than half at no profit loss": the first was never measured, the second compared with the wrong baseline. Both rewritten.
- **Not done:** GitHub Pages is off; Rey and Marcos have not read their sections; no run-through with a timer.
- **GitHub Pages enabled (2026-12-11, at Shouvik's request)** with `gh api`: source `main`, path `/`, at https://shouvikantu.github.io/BinOS/. The repo was already public. `game/` and `deck/` are not on `main` yet (they sit uncommitted on `guards-and-ticks`), so `/game/` will 404 until that branch is merged.


### 2026-12-14 — Three design versions of the talk deck, to choose from
- **What:** `deck/designs/1-chalkboard.html` (menu board), `2-shop-sign.html` (colour title band, one colour per speaker), `3-pastry-box.html` (pistachio with a striped awning). Built by `deck/designs/build.py` from `deck/designs/source.html`, an exact copy of the team's file (Marcos's branch plus Rey's unpushed edits to slides 7-10).
- **Constraint (Shouvik):** no information changes. Only colours, fonts and layout styling differ. Checked: outside the styling each version is identical to the source; in the browser all 27 slides have the same text and chart geometry, and nothing overflows.
- **Fonts:** built into macOS, so no Wi-Fi is needed. On Windows they fall back to other fonts, which was not tested.
- **One visual difference besides theme:** chart labels now show the colour the chart code gives them (before, a CSS rule painted them all black).
- **Not done:** no version chosen; `deck/index.html` is unchanged; the content points raised in review (E7 headline, takeaways) are untouched.
- **Chosen (2026-12-14):** the team likes the pastry box. At Shouvik's request all its boxes are now white (checked: 48 boxes on 27 slides, same content as the source, nothing overflows). The two key-message box styles keep an apricot outline so they still stand out. Not yet copied to `deck/index.html`.
- **Made the main deck (2026-12-14, Shouvik):** `deck/index.html` is now the pastry box version on top of Marcos's branch plus Rey's edits to slides 7-10. Checked: 27 slides, same content as the team's file, no overflow, 154 tests pass, `deck/make_data.py` rebuilds the same data. The other two designs and the build script stay on Shouvik's computer (`deck/designs/`), not in the repo. Pushed straight to `main`.

### 2026-12-15 — Deck: "Source:" lines hidden (Shouvik)
- **Decision:** the "Source: ..." line at the bottom of every slide is not shown any more. Why: Shouvik did not want it on the slides.
- **How:** one CSS rule (`.src { display:none !important; }`) at the end of the theme block in `deck/index.html`. The text is still in the file; delete the rule to show it again.
- **Checked:** 27 slides, no source line visible, nothing overflows.
- **Caveats that only lived in those lines (now not on screen):** slide 9 "paired 95% CI for final difference includes zero in both settings; curves clipped to 0–40%"; slide 7 "gap as % of mean V*; pointwise 95% CI, 5 seeds"; slide 22 "sales are not demand: empty shelves hide the true demand"; the scaling slide "timed on different computers". Say them aloud if asked.
