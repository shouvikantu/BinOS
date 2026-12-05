# TODO

Source: `docs/` (spec v2 + work plan). IDs match the work plan. Hours are estimates before the talk (Tue 15 Dec).
Tick a box when it is done AND pushed to `main` with tests passing.

## Team handoffs
- [x] **H1** Sat 5: kickoff — agree interface, parameters, repo layout, file formats (all). Written in `docs/INTERFACE.md`; done when Rey and Marcos confirm it
- [x] **H2** Sun 6 night: `step()` + all tests pass, pushed (Shouvik → Rey, Marcos). 32/32 tests pass; ticked when `shouvik` is merged to `main`
- [ ] **H3** Mon 7: shared plotting style `make_figures.py` (Rey → all)
- [ ] **H4** Tue 8: `evaluate.py` (V*, Q*, mu*, policy eval, accounting profit, best order-up-to) (Shouvik → Rey, Marcos)
- [ ] **H5** Tue 8: lambda decision — keep 5 or fitted (Marcos → all)
- [ ] **H6** Fri 11 night: results frozen, every `results/*.npz` + final figure pushed (all)
- [ ] **H7** Sun 13 night: slide sections sent to Marcos (Shouvik, Rey)
- [ ] **H8** Mon 14: timed rehearsal (all)

## Kickoff decisions (H1) — written in `docs/INTERFACE.md`
- [x] `model()` returns `P` = list of scipy CSR matrices, `R` = dense `(S, A)`; state index = position in `states()`
- [x] `step()` clips demand at `d_max` so simulator and model are the same MDP
- [x] Order-up-to baseline delivered with H4 on Tue 8 (code moved from S5)
- [x] `data/` and `results/` added to the layout
- [x] Results format: `results/<ID>_<name>.npz` + `.json` with parameters, seeds, commit hash
- [x] Rey and Marcos read `docs/INTERFACE.md` and confirm (or object) in the group chat

---

## Shouvik (A) — Environment & exact methods (13.5 h)
**Rule: do H2 and H4 before anything else in this lane.**
- [x] **S1** `env/perishable.py`: `step()`, `reset()`, `states()`, info dict (sales, lost, waste, carried); FIFO/LIFO (2 h, Sat–Sun)
- [x] **S2** `env/test_env.py`: transition frequencies, expected reward, edge cases (zero demand, huge demand, empty shelf), conservation. Push = **H2** (1 h, Sun)
- [x] **S3** `model()` with sparse transitions, demand truncated at `d_max` (1.5 h, Mon) — done early with S2, its tests need it
- [ ] **S4** `dp/value_iteration.py`, `dp/policy_iteration.py`, `dp/evaluate.py`. Push = **H4** (2 h, Mon–Tue)
- [ ] **S5** `baselines/base_stock.py`: best S by grid search (**done with H4, Tue**); reproduce pilot table; **E1** heatmaps FIFO vs LIFO (1.5 h, Tue–Wed)
- [ ] **S6** **E8**: re-solve for w in {0, 2, 5, 10, 20}; evaluate all with accounting profit; trade-off plot (1 h, Wed–Thu)
- [ ] **S7** **E5** DP part: runtime and memory vs m = 2..6 (0.5 h, Thu–Fri)
- [ ] **S8** Fill in course spreadsheet (Tue 8); review Marcos's code (Fri) (0.5 h)
- [ ] **S9** Slides: problem, MDP, exact solution, E8 (2 h, Sat–Sun 12–13)
- [ ] **S10** Rehearsal (1.5 h, Mon 14)
- [ ] Report: Intro, MDP, DP, E1, E8; final edit by Mon 21
- [ ] Optional: E10 (DP part)

## Rey (B) — Tabular RL (13 h)
Start without waiting: test agents on a toy env (3 states, 2 actions, known answer) until H2. Evaluate by simulation until H4.
- [ ] **R1** Agent skeletons in `agents/`: MC control, SARSA, Q-learning with epsilon schedule, step-size options, seeding, logging (1.5 h, Sat–Sun)
- [ ] **R2** `plots/make_figures.py` shared style (fonts, colours, CI bands). Push = **H3** (0.5 h, Mon)
- [ ] **R3** Run all three agents on the real env: 500-day MC episodes (update first 300 steps), exploring starts, 5 seeds (3 h, Mon–Wed)
- [ ] **R4** **E2**: value gap V* − V^pi vs episodes, mean ± 95% CI over 5 seeds (1.5 h, Wed–Thu)
- [ ] **R5** **E3**: visit-weighted value loss and visit-count heatmap (1 h, Thu)
- [ ] **R6** **E7**: Q-learning on total stock vs stock by age, FIFO and LIFO (1 h, Thu–Fri)
- [ ] **R7** **E5** Q-learning part: time to reach a fixed gap vs m; review Shouvik's code (1 h, Fri)
- [ ] **R8** Slides: learning vs optimum, E7 (2 h, Sat–Sun 12–13)
- [ ] **R9** Rehearsal (1.5 h, Mon 14)
- [ ] Report: tabular methods, E2, E3, E7
- [ ] Optional: E4 (epsilon schedule × alpha sweep)
- [ ] If behind on Wed: drop MC from E3 and E5, keep it in E2; E7 stays

## Marcos (C) — Data & deep RL (12.5 h)
Start without waiting: SB3 install, DQN smoke test, data work. The wrapper starts after H2.
- [ ] **M1** Install SB3 (see `requirements.txt`); DQN smoke test on CartPole; download Favorita files (1 h, Sat–Sun)
- [ ] **M2** Demand fit: one store, one perishable item; Poisson vs over-dispersion; note censored demand. **Hard stop 2 h.** Recommendation = **H5** (2 h, Mon–Tue)
- [ ] **M3** `env/gym_wrapper.py`: observation x/Q, `Discrete(Q+1)`, reward scaled by ~1/50 (1 h, Wed)
- [ ] **M4** **E6a**: DQN at m = 3 vs V* (1.5 h, Wed–Thu)
- [ ] **M5** **E6b**: DQN at m = 8 vs best order-up-to, common random numbers (1.5 h, Thu–Fri)
- [ ] **M6** Diagnose one DQN failure in depth (what broke, how found, what fixed); review Rey's code (1 h, Fri)
- [ ] **M7** Slides: scaling up, what failed, takeaways; **merge the deck** (3 h, Sat–Sun 12–13)
- [ ] **M8** Rehearsal (1.5 h, Mon 14)
- [ ] Report: data, DQN, E5/E6, Q&A answers
- [ ] Optional: E9 (mixed FIFO/LIFO customers)
- [ ] If behind on Thu: drop E6b; present E6a plus the documented failure

## Everyone
- [ ] After the H2 merge: Rey and Marcos pull `main` into their branches and run `.venv/bin/python -m pytest env/test_env.py`
- [ ] Marcos: keep raw Kaggle downloads in `data/raw/` (git-ignored), commit only the small fitted-demand file
- [ ] Code review: Shouvik → Marcos, Rey → Shouvik, Marcos → Rey (30 min, Fri, before freeze)
- [ ] Check-ins (15 min): Sat 5, Tue 8, Fri 11
- [ ] Slides Sat 12 – Sun 13; rehearsal Mon 14
- [ ] Tue 15 evening: write down every question asked from the talk
- [ ] Report sections by Sat 19; submit Tue 22
