# TODO

Source: `docs/` (spec v2 + work plan). IDs match the work plan.
Tick a box when it is done AND pushed to `main` with tests passing.

## Team handoffs
- [x] **H1** Kickoff: agree interface, parameters, repo layout, file formats (all). Written in `docs/INTERFACE.md`; done when Rey and Marcos confirm it
- [x] **H2** `step()` + all tests pass, pushed (Shouvik → Rey, Marcos). 32/32 tests pass; ticked when `shouvik` is merged to `main`
- [x] **H3** Shared plotting style `make_figures.py` (Rey → all)
- [x] **H4** `evaluate.py` (V*, Q*, mu*, policy eval, accounting profit, best order-up-to) (Shouvik → Rey, Marcos). 81/81 tests pass; ticked when `shouvik` is merged to `main`
- [x] **H5** Lambda decision — keep 5 or fitted (Marcos → all) (decided 2026-12-07: keep lam = 5)
- [ ] **H6** Results frozen: every `results/*.npz` + final figure pushed (all) (agreed 2026-12-11: freeze Friday night; tick when Rey and Marcos confirm)
- [ ] **H7** Slide sections sent to Marcos (Shouvik, Rey) (changed 2026-12-11: Shouvik drafts the whole deck, Rey and Marcos refine their sections)
- [ ] **H8** Timed rehearsal (all)

## Kickoff decisions (H1) — written in `docs/INTERFACE.md`
- [x] `model()` returns `P` = list of scipy CSR matrices, `R` = dense `(S, A)`; state index = position in `states()`
- [x] `step()` clips demand at `d_max` so simulator and model are the same MDP
- [x] Order-up-to baseline delivered with H4 (code moved from S5)
- [x] `data/` and `results/` added to the layout
- [x] Results format: `results/<ID>_<name>.npz` + `.json` with parameters, seeds, commit hash
- [x] Rey and Marcos read `docs/INTERFACE.md` and confirm (or object) in the group chat

---

## Shouvik (A) — Environment & exact methods
**Rule: do H2 and H4 before anything else in this lane.**
- [x] **S1** `env/perishable.py`: `step()`, `reset()`, `states()`, info dict (sales, lost, waste, carried); FIFO/LIFO
- [x] **S2** `env/test_env.py`: transition frequencies, expected reward, edge cases (zero demand, huge demand, empty shelf), conservation. Push = **H2**
- [x] **S3** `model()` with sparse transitions, demand truncated at `d_max` — done early with S2, its tests need it
- [x] **S4** `dp/value_iteration.py`, `dp/policy_iteration.py`, `dp/evaluate.py`. Push = **H4**
- [x] **S5** `baselines/base_stock.py`: best S by grid search (**done with H4**); reproduce pilot table (matches); **E1** heatmaps FIFO vs LIFO (`results/E1_policy_heatmaps.png`)
- [x] **S6** **E8**: re-solve for w in {0, 2, 5, 10, 20}; evaluate all with accounting profit; trade-off plot (`results/E8_waste.*`, `results/E8_tradeoff.png`)
- [x] **S7** **E5** DP part: runtime and memory vs m = 2..6 (`results/E5_dp_scaling.json`, `results/E5_scaling.png`). Rey adds the Q-learning lines on the same axes (R-item for E5)
- [x] **S8** Fill in course spreadsheet; review Marcos's code (spreadsheet filled in, per Shouvik 2026-12-11; Marcos's code reviewed via PR #5)
- [ ] **S9** Slides: problem, MDP, exact solution, E8 (Shouvik drafts the whole deck; Rey and Marcos refine, decided 2026-12-11)
- [ ] **S10** Rehearsal
- [ ] Report: Intro, MDP, DP, E1, E8; final edit of the whole report
- [ ] Optional: E10 (DP part) (report only, if time; decided 2026-12-11)

## Rey (B) — Tabular RL
Start without waiting: test agents on a toy env (3 states, 2 actions, known answer) until H2. Evaluate by simulation until H4.
- [x] **R1** Agent skeletons in `agents/`: MC control, SARSA, Q-learning with epsilon schedule, step-size options, seeding, logging
- [x] **R2** `plots/make_figures.py` shared style (fonts, colours, CI bands). Push = **H3**
- [x] **R3** Run all three agents on the real env: 500-day MC episodes (update first 300 steps), exploring starts, 5 seeds
- [x] **R4** **E2**: value gap V* − V^pi vs episodes, mean ± 95% CI over 5 seeds
- [x] **R5** **E3**: visit-weighted value loss and visit-count heatmap
- [x] **R6** **E7**: Q-learning on total stock vs stock by age, FIFO and LIFO
- [x] **R7** **E5** Q-learning part: time to reach a fixed gap vs m; review Shouvik's code (review of Shouvik's code skipped, decided 2026-12-11)
- [ ] **R8** Slides: learning vs optimum, E7
- [ ] **R9** Rehearsal
- [ ] Report: tabular methods, E2, E3, E7
- [ ] Optional: E4 (epsilon schedule × alpha sweep) (report only, if time; decided 2026-12-11)
- [ ] If behind: drop MC from E3 and E5, keep it in E2; E7 stays

## Marcos (C) — Data & deep RL
Start without waiting: SB3 install, DQN smoke test, data work. The wrapper starts after H2.
- [x] **M1** Install SB3 (see `requirements.txt`); DQN smoke test on CartPole; download Favorita files (on `main` via PR #5, 2026-12-07)
- [x] **M2** Demand fit: one store, one perishable item; Poisson vs over-dispersion; note censored demand. **Hard stop at 2 hours.** Recommendation = **H5** (done; H5 decided 2026-12-07: keep lam = 5)
- [x] **M3** `env/gym_wrapper.py`: observation x/Q, `Discrete(Q+1)`, reward scaled by ~1/50 (on `main` via PR #5, 2026-12-07)
- [x] **M4** **E6a**: DQN at m = 3 vs V* (on `main` via PR #5, 2026-12-07; DQN oscillates, see log)
- [x] **M5** **E6b**: DQN at m = 8 vs best order-up-to, common random numbers (on `marcos`, 2026-12-07; LIFO DQN +1.1% over rule, FIFO slightly below)
- [x] **M6** Diagnose one DQN failure in depth (what broke, how found, what fixed); review Rey's code (DQN diagnosis done 2026-12-07, see log; Rey's code reviewed 2026-12-07, findings in log)
- [ ] **M7** Slides: scaling up, what failed, takeaways; **merge the deck** (changed 2026-12-11: Shouvik drafts the whole deck, Marcos refines his sections)
- [ ] **M8** Rehearsal
- [ ] Report: data, DQN, E5/E6, Q&A answers
- [ ] Optional: E9 (mixed FIFO/LIFO customers) (report only, if time; decided 2026-12-11)
- [ ] If behind: drop E6b; present E6a plus the documented failure

## Everyone
- [x] After the H2 merge: Rey and Marcos pull `main` into their branches and run `.venv/bin/python -m pytest env/test_env.py` (Marcos: done)
- [x] Marcos: keep raw Kaggle downloads in `data/raw/` (git-ignored), commit only the small fitted-demand file
- [x] Code review before results are frozen: Shouvik → Marcos, Rey → Shouvik, Marcos → Rey (Marcos → Rey done 2026-12-07); Rey → Shouvik skipped by decision 2026-12-11. Shouvik → Marcos done via PR #5
- [ ] Check-ins: after kickoff, after H4 and H5, before the results freeze
- [ ] Keep the explainer site (`site/`) up to date as work moves: edit the status lists at the top of `site/index.html`, then republish
- [ ] Slides, then rehearsal
- [ ] After the talk: write down every question asked
- [ ] Report: each person writes their sections; Shouvik does the final edit; submit
