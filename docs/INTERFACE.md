# INTERFACE — shared contract (H1)

Source of truth for code that crosses lanes. Based on spec v2 §7 and work plan §7.
**Changing anything here needs a message to the group first.** Items marked *(call)* are choices made at kickoff that the spec left open.

## 1. Default parameters (unchanged from spec §2.3)
| m | Q | lam | p | c | h | w | b | gamma |
|---|---|-----|---|---|---|---|---|-------|
| 3 | 10 | 5 | 10 | 6 | 0.5 | 5 | 3 | 0.99 |

- Only the H5 decision (Tue 8) may change `lam`, and only on Tue 8.
- `d_max = 30` (demand cut-off, spec §2.2). *(call)* It is a constructor argument so it is visible, default 30.

## 2. Environment — `env/perishable.py`
```python
class PerishableInventory:
    def __init__(self, m=3, Q=10, lam=5.0, p=10, c=6, h=0.5, w=5, b=3,
                 issuing="FIFO", rho=None, seed=0, d_max=30): ...
    def reset(self) -> tuple                       # state drawn uniformly from states()
    def step(self, state, q) -> (next_state, reward, info)
    def states(self) -> list[tuple]
    def state_index(self, state) -> int            # (call) helper, position in states()
    def model(self) -> (P, R)                      # exact, small m only
def accounting_profit(info, q, p=10, c=6, h=0.5) -> float   # p*sales - c*q - h*carried
```
- **State** = tuple of `m-1` ints `(x_1, ..., x_{m-1})`; `x_i` = units with `i` days left, so `x_1` expires today. Each `x_i` in `0..Q`.
- **Action** = int `q` in `0..Q`. Every action is allowed in every state.
- **`step` is stateless in `state`** (takes the state, returns the next one), so exploring starts and MC work. Randomness comes only from the `seed` given to `__init__` (`numpy.random.default_rng`).
- **Demand** `D ~ Poisson(lam)`, **clipped at `d_max`** in `step()` and in `model()`, so the simulator and the model are the same MDP. *(call)*
- **Issuing:** `"FIFO"` oldest first, `"LIFO"` freshest first. `rho` (mixed customers, E9) is `None` by default and unused in Act 1.
- **`info`** is a dict of ints: `sales`, `lost`, `waste`, `carried`. Conservation: `sum(state) + q == sales + waste + carried`.
- **Reward** `r = p*sales - c*q - h*carried - w*waste - b*lost` (training signal). Profit for reporting is only `accounting_profit` (no `w`, `b`).
- **Closure:** next states always stay inside the grid (`x'_i <= Q`), so `states()` is closed under `step()`.

### `states()` order and indexing *(call)*
- `states() == list(itertools.product(range(Q+1), repeat=m-1))`; the last coordinate changes fastest.
- State index = position in that list. Q-tables have shape `(S, A)` with `S=(Q+1)**(m-1)`, `A=Q+1`. A policy is an int array of shape `(S,)`.

### `model()` format *(call)*
- `P`: list of length `A`; `P[a]` is a `scipy.sparse.csr_matrix` of shape `(S, S)` with `P[a][i, j] = Pr(next=j | state=i, action=a)`. Rows sum to 1.
- `R`: dense `numpy` array of shape `(S, A)`, expected immediate reward (training reward, including `-c*q`).
- Why sparse: same code from `m=3` to `m=6` (E5); dense `(A,S,S)` is ~2.4e9 floats at `m=5`.

## 3. Gymnasium wrapper — `env/gym_wrapper.py` (Marcos)
- Observation: `x / Q` as `float32` vector in `[0,1]^(m-1)`. Action space: `Discrete(Q+1)`. Reward divided by a `reward_scale` argument (default `50`).
- Thin layer over `step()`: holds the current state, calls `reset()` for the start state.

## 4. Policies and agents (`agents/`, `baselines/`)
- Agents only call `env.reset()`, `env.step(state, q)` and `env.states()`. They return a Q-table `(S, A)` and the greedy policy `(S,)`.
- **E7 (observe total):** the agent's table is indexed by `sum(state)`, but the saved policy is lifted to full states, `policy[i] = policy_total[sum(states[i])]`, so `evaluate.py` can score it exactly.
- Order-up-to rule: `q = max(0, min(Q, S - sum(state)))`.

## 5. Exact methods: `dp/` and `baselines/` (final, H4)
All take the exact model `(P, R)` from `env.model()`. Policies are int arrays of shape `(S,)`; `gamma` is 0.99.
- `dp/value_iteration.py`: `value_iteration(P, R, gamma, tol=1e-10)` returns `(V, Q, policy, info)`; `info` has `iterations`, `residual`, `seconds`. Ties go to the smaller order.
- `dp/policy_iteration.py`: `policy_iteration(P, R, gamma)` returns `(V, Q, policy, info)` (`iterations`, `seconds`).
- `dp/evaluate.py`:
  - `policy_value(P, R, policy, gamma)` is the exact `V^pi` (no simulation noise).
  - `q_values(P, R, V, gamma)` is `Q[s, a]` given values `V`. For the optimum use `Q` from `value_iteration`.
  - `stationary_distribution(P, policy, start=None)` is `mu`: long-run share of days per shelf, from a uniform start by default (like `reset()`). `mu*` is `mu` of the optimal policy.
  - `policy_matrix(P, policy)` is `P_pi`.
  - `expected_flows(env)` gives expected `sales`, `lost`, `waste`, `carried`, each `(S, A)`.
  - `business_metrics(env, policy, P=None, flows=None)` returns `profit` (accounting, no `w` or `b`), `reward` (training reward), `waste_rate`, `fill_rate`, `mean_order`, `mu`. Pass `P` and `flows` to avoid recomputing them.
- `baselines/base_stock.py`:
  - `order_up_to_policy(env, S)`.
  - `constant_order_policy(env)` (always order `floor(lam)`).
  - `best_base_stock(env, P, R, gamma)` grid-searches `S` and returns `best_S`, `S_values`, `mean_value`, `avg_reward` and `policy`. `S` is chosen by the discounted value averaged over a uniform start; `avg_reward` is the long-run average daily reward (the pilot table's number).
- Saved E5 exact-methods results (`results/E5_dp_scaling.json`): `rows`, one per `m` in 2..6, each with `states`, `actions`, `nnz`, `build_seconds`, `vi_seconds`, `vi_iterations`, `model_bytes`, `dense_model_bytes`, `qtable_bytes`, `baseline_rss_bytes`, `peak_rss_bytes`. FIFO, default params, one run per `m` in a fresh process. For the Q-learning part, add the same `m` and the same seconds / peak-memory fields so both go on one plot (`plots/e5_scaling.py` draws the exact part).
- Saved E8 results (`results/E8_waste.npz`, `E8_waste.json`) hold, per issuing rule, the optimal plan for each `w` in {0, 2, 5, 10, 20} (`FIFO_policy`, shape `(5, S)`) and its accounting profit, waste rate, fill rate and mean order, plus a profit-only reference plan (`w=0, b=0`).
- Saved E1 results (`results/E1_dp.npz`, `E1_dp.json`) hold `V`, `Q`, `mu*`, the optimal and best-rule policies for FIFO and LIFO, keyed `FIFO_...` and `LIFO_...`.
- For simulation-based work, `env.step` is all you need; the exact tools are for grading.

## 6. Results and figures
- Each experiment saves `results/<ID>_<name>.npz` plus `results/<ID>_<name>.json`.
- The `.json` holds: env parameters, agent settings, seeds, date, git commit hash.
- Figures are made only from `results/*.npz` by `plots/make_figures.py`. Report only numbers that came from saved results.
- **Seeds** *(call)*: learning runs use seeds `0..4`. Evaluation simulations use fixed seeds `1000..1019` (common random numbers across policies).

## 7. Repo layout and workflow
```
env/  dp/  agents/  baselines/  experiments/  plots/  data/  results/  docs/
```
- Raw Kaggle files go in `data/raw/` (git-ignored, too big for git); commit only small derived files.
- `data/` and `results/` are added to the spec's layout. *(call)* `results/` is not git-ignored: frozen results are pushed (H6).
- Branches: `shouvik`, `rey`, `marcos`. Merge to `main` only with tests passing. Shouvik owns `env/` and `dp/`; others read them.
- Run from the repo root so imports work: `.venv/bin/python -m pytest env/test_env.py`.
- Check-ins: Sat 5, Tue 8, Fri 11 (freeze). Post blockers in the group chat immediately.
- Test list for the simulator is spec §7 (transition frequencies, expected reward, edge cases, conservation).
