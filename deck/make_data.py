"""Put the numbers for the talk deck's charts into deck/index.html, straight from the saved results.

Every chart and number in the deck reads window.DATA, which this script writes between the markers
/*DATA-START*/ and /*DATA-END*/ in deck/index.html. If a result file changes, run it again:
    .venv/bin/python deck/make_data.py
Sources are named in DATA.sources so each slide can say where its numbers come from.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
T95 = 2.776          # t value for 95% with 5 seeds (4 degrees of freedom), as in the other experiments


def r(x, n=3):
    return [round(float(v), n) for v in np.asarray(x).ravel()]


def band(curves, v_star_mean, every=4):
    """curves: (seeds, points) absolute gaps -> mean and 95% half-width in % of mean V*, every `every`-th point."""
    pct = 100 * np.asarray(curves) / v_star_mean
    mean = pct.mean(axis=0)
    ci = T95 * pct.std(axis=0, ddof=1) / np.sqrt(pct.shape[0])
    sl = slice(0, None, every)
    return r(mean[sl], 2), r(ci[sl], 2)


DQN_KEYS = ("learning_rate", "buffer_size", "learning_starts", "batch_size", "gamma", "train_freq", "gradient_steps",
            "target_update_interval", "exploration_fraction", "exploration_final_eps")


def dqn_settings():
    """SB3's DQN defaults and our M6 settings, side by side. No number here is typed by hand."""
    import inspect
    import gymnasium as gym
    import stable_baselines3 as sb3

    sig = inspect.signature(sb3.DQN.__init__).parameters
    default = {k: sig[k].default for k in DQN_KEYS}
    # The signature leaves net_arch as None; SB3 picks the layers when it builds the network,
    # so build a throwaway model with default settings (tiny buffer to save memory) and read them back.
    probe = sb3.DQN("MlpPolicy", gym.make("CartPole-v1"), buffer_size=1)
    default["net_arch"] = list(probe.policy.net_arch)
    lib = {"max_grad_norm": sig["max_grad_norm"].default,        # gradient-norm clip
           "tau": sig["tau"].default,                            # 1.0 = hard copy into the target network
           "eps_start": sig["exploration_initial_eps"].default,
           "optimizer": type(probe.policy.optimizer).__name__,   # Adam
           # the loss is not a setting: it is written into DQN.train(), so look it up there
           "loss": "Huber" if "smooth_l1_loss" in inspect.getsource(sb3.DQN.train) else "see DQN.train",
           # the replay buffer keeps bootstrapping at a time-limit cut when this is True
           "timeouts": inspect.signature(sb3.common.buffers.ReplayBuffer.__init__).parameters["handle_timeout_termination"].default}

    j6 = json.load(open(R / "M6_dqn_fixes.json"))
    base, fixed = j6["base_dqn_kwargs"], j6["variants"]["both"]      # "both" = the two M6 fixes together
    ours = {k: base[k] for k in DQN_KEYS}
    ours["net_arch"] = base["policy_kwargs"]["net_arch"]
    ours["lr_end"] = float(fixed["lr"].split("->")[1]) if "linear" in fixed["lr"] else None   # "linear 5e-4 -> 0"
    ours["reward_offset"] = bool(fixed["offset"])
    # M6 reuses E6a's run_one, so its reward scale is the one E6a saved.
    ours["reward_scale"] = json.load(open(R / "E6a_dqn_m3.json"))["reward_scale"]
    # Training length at both shelf lives (not an SB3 setting: it is passed to learn()).
    j6a, j8 = json.load(open(R / "E6a_dqn_m3.json")), json.load(open(R / "E6b_dqn_m8.json"))
    train = {"m3": j6["total_steps"], "m8": j8["total_steps"], "seeds": len(j6["seeds"]),
             "maxDays": j6a["max_days"], "maxDays8": j8["max_days"], "evalRuns": len(j8["eval_seeds"]), "evalDays": j8["days"]}
    return {"sb3": sb3.__version__, "default": default, "ours": ours, "train": train, "lib": lib}


def e6b_runs(iss):
    """DQN minus best rule at m = 8, per training run: mean over the 20 evaluation runs (same demand for both).
    The 95% interval is over the 5 training runs (t, 4 degrees of freedom), not over the evaluation runs."""
    z = np.load(R / "E6b_dqn_m8.npz")
    per_run = (z[f"{iss}_dqn_final_reward"] - z[f"{iss}_rule_reward"][None, :]).mean(axis=1)
    half = T95 * per_run.std(ddof=1) / np.sqrt(len(per_run))
    return {"runs": r(per_run, 3), "mean": round(float(per_run.mean()), 3), "ci": round(float(half), 3)}


def action_gaps():
    """Q*(s, best) - Q*(s, second best) over the 121 states at m = 3, from E1's exact Q*."""
    e1 = np.load(R / "E1_dp.npz"); j6 = json.load(open(R / "M6_dqn_fixes.json"))["action_gaps"]
    out = {}
    for iss in ("FIFO", "LIFO"):
        q = np.sort(e1[f"{iss}_Q"], axis=1)
        gaps = q[:, -1] - q[:, -2]
        assert round(float(np.median(gaps)), 2) == j6[iss]["median_action_gap"], "E1 and M6 disagree on the median gap"
        out[iss] = {"gaps": r(gaps, 3), "median": j6[iss]["median_action_gap"], "level": j6[iss]["mean_abs_Q"]}
    return out


def m6_ablation():
    """Final gap, mean over the last 10 checkpoints (days 210k-300k) and churn, for the four M6 variants."""
    z = np.load(R / "M6_dqn_fixes.npz"); j = json.load(open(R / "M6_dqn_fixes.json"))["summary"]
    out = {}
    for iss in ("FIFO", "LIFO"):
        out[iss] = {}
        for v in ("baseline", "offset", "lr_decay", "both"):
            a = z[f"{iss}_{v}_gap_pct"]
            out[iss][v] = {"final": round(float(a[:, -1].mean()), 2), "last10": round(float(a[:, -10:].mean()), 2),
                           "churn": round(j[iss][v]["churn"], 2)}
        out[iss]["last10From"] = int(z[f"{iss}_steps"][-10])
    return out


def build():
    D = {"sources": {}}
    # ---- E1: exact solution
    e1 = np.load(R / "E1_dp.npz"); j1 = json.load(open(R / "E1_dp.json"))
    D["e1"] = {}
    for iss in ("FIFO", "LIFO"):
        t = j1["table"][iss]
        D["e1"][iss] = {"opt": [int(v) for v in e1[f"{iss}_policy_opt"]], "rule": [int(v) for v in e1[f"{iss}_policy_rule"]],
                        "optAvg": round(t["optimal_avg_reward"], 2), "ruleAvg": round(t["best_rule_avg_reward"], 2), "S": t["best_S"],
                        "gapPct": round(t["gap_percent"], 1), "viIter": t["vi_iterations"], "viSec": round(t["vi_seconds"], 3),
                        "piIter": t["pi_iterations"], "piSec": round(t["pi_seconds"], 3),
                        "waste": {k: round(100 * t["business"][k]["waste_rate"], 1) for k in ("optimal", "rule")}}
    D["sources"]["e1"] = "results/E1_dp.json, E1_dp.npz"
    # ---- E8: waste versus profit (LIFO)
    j8 = json.load(open(R / "E8_waste.json"))
    D["e8"] = {iss: [{"w": x["w"], "profit": round(x["profit"], 2), "waste": round(100 * x["waste_rate"], 2), "fill": round(100 * x["fill_rate"], 1)}
                     for x in j8["table"][iss]] for iss in ("FIFO", "LIFO")}
    ref = j8["reference"]["LIFO"]
    D["e8"]["ref"] = {"profit": round(ref["profit"], 2), "waste": round(100 * ref["waste_rate"], 2), "fill": round(100 * ref["fill_rate"], 1)}
    D["sources"]["e8"] = "results/E8_waste.json"
    # ---- G1: the phone game week
    g1 = json.load(open(R / "G1_game_week.json"))
    D["g1"] = {"fixed": g1["fixed_week"], "random": g1["random_weeks"]}
    D["sources"]["g1"] = "results/G1_game_week.json"
    # ---- E2: tabular learners
    e2 = np.load(R / "E2_tabular_main.npz")
    D["e2"] = {}
    for iss in ("FIFO", "LIFO"):
        v = float(e2[f"{iss}_V_star"].mean())
        d = {"steps": [int(s) for s in e2[f"{iss}_Q-learning_0_steps"][0::4]]}
        for alg in ("Q-learning", "SARSA", "Monte Carlo"):
            curves = np.stack([e2[f"{iss}_{alg}_{s}_gaps"] for s in range(5)])
            m, c = band(curves, v)
            d[alg] = {"mean": m, "ci": c, "final": round(float(100 * curves[:, -1].mean() / v), 1)}
        D["e2"][iss] = d
    # decaying step size (alpha = 1 / N^0.6) from the stability runs, final gap in % of mean V*
    D["e2adaptive"] = {}
    for iss in ("FIFO", "LIFO"):
        v = float(e2[f"{iss}_V_star"].mean())
        D["e2adaptive"][iss] = {}
        for alg, f in (("Q-learning", "QL_stability"), ("SARSA", "SARSA_stability"), ("Monte Carlo", "MC_stability")):
            z = np.load(R / f"{f}.npz")
            D["e2adaptive"][iss][alg] = round(float(100 * np.mean([z[f"{iss}_adaptive_alpha_{s}_gaps"][-1] for s in range(5)]) / v), 1)
    D["sources"]["e2"] = "results/E2_tabular_main.npz, QL/SARSA/MC_stability.npz"
    # ---- E3: where the shortfall sits
    e3 = np.load(R / "E3_discounted_occupancy.npz")
    D["e3"] = {}
    for iss in ("FIFO", "LIFO"):
        D["e3"][iss] = {}
        for alg in ("Q-learning", "SARSA", "Monte Carlo"):
            c = np.sort(e3[f"{iss}_{alg}_contributions"], axis=1)[:, ::-1]
            share = np.cumsum(c, axis=1) / c.sum(axis=1, keepdims=True)
            D["e3"][iss][alg] = {"cum": r(share.mean(axis=0), 3), "top10": round(float(share[:, 9].mean()), 3)}
    D["sources"]["e3"] = "results/E3_discounted_occupancy.npz"
    # ---- E7: age versus total stock
    e7 = np.load(R / "E7_representation_main.npz")
    D["e7"] = {}
    for iss in ("FIFO", "LIFO"):
        v = float(e2[f"{iss}_V_star"].mean())
        am, ac = band(e7[f"{iss}_age_aware_gaps"], v)
        tm, tc = band(e7[f"{iss}_total_gaps"], v)
        diff = (e7[f"{iss}_age_aware_gaps"][:, -1] - e7[f"{iss}_total_gaps"][:, -1]) / v * 100
        half = T95 * diff.std(ddof=1) / np.sqrt(5)
        D["e7"][iss] = {"steps": [int(s) for s in e7[f"{iss}_total_0_steps"][0::4]], "age": {"mean": am, "ci": ac}, "total": {"mean": tm, "ci": tc},
                        "ageFinal": round(float(100 * e7[f"{iss}_age_aware_gaps"][:, -1].mean() / v), 1),
                        "totalFinal": round(float(100 * e7[f"{iss}_total_gaps"][:, -1].mean() / v), 1),
                        "diffMean": round(float(diff.mean()), 2), "diffLo": round(float(diff.mean() - half), 2), "diffHi": round(float(diff.mean() + half), 2)}
    D["sources"]["e7"] = "results/E7_representation_main.npz"
    # ---- E5: where exact and tabular methods break
    dp = json.load(open(R / "E5_dp_scaling.json"))["rows"]
    ql = np.load(R / "E5_ql_summary.npz")
    D["e5"] = {"m": [int(x["m"]) for x in dp], "states": [int(x["states"]) for x in dp],
               "dpSec": [round(x["build_seconds"] + x["vi_seconds"], 2) for x in dp],
               "dpMB": [round(x["peak_rss_bytes"] / 1e6) for x in dp],
               "qlSec": r(ql["training_seconds"], 1), "qlMB": r(ql["peak_memory_mb"], 0),
               "qlGapPct": [round(100 * float(g) / x["optimal_value_mean"], 1) for g, x in zip(ql["final_gap"], dp)],
               "qlCoverage": [round(100 * float(c)) for c in ql["coverage"]],
               "qlWithin": [int(x) for x in ql["final_successful_seeds"]]}
    q_run = json.load(open(R / "E5_ql_graded_m3_main.json"))[0]
    p8 = json.load(open(R / "E6b_dqn_m8.json"))["params"]
    D["e5"].update({"qlIssuing": q_run["issuing"], "qlThreshold": q_run["threshold"],
                    "qlSeeds": len(json.load(open(R / "E5_ql_graded_m3_main.json"))), "qlDays": q_run["training_steps"],
                    "m8": p8["m"], "statesM8": (p8["Q"] + 1) ** (p8["m"] - 1)})
    D["sources"]["e5"] = "results/E5_dp_scaling.json, results/E5_ql_summary.npz"
    # ---- M6: DQN failure and fix (m = 3)
    m6 = np.load(R / "M6_dqn_fixes.npz")
    D["m6"] = {}
    for iss in ("FIFO", "LIFO"):
        D["m6"][iss] = {"steps": [int(s) for s in m6[f"{iss}_steps"]], "rule": round(float(m6[f"{iss}_rule_gap_pct"]), 2)}
        for k in ("baseline", "both"):
            a = m6[f"{iss}_{k}_gap_pct"]
            D["m6"][iss][k] = {"mean": r(a.mean(axis=0), 2), "lo": r(a.min(axis=0), 2), "hi": r(a.max(axis=0), 2),
                               "final": round(float(a[:, -1].mean()), 2), "last3": round(float(a[:, -10:].mean()), 2)}
    jm6 = json.load(open(R / "M6_dqn_fixes.json"))["summary"]
    for iss in ("FIFO", "LIFO"):
        D["m6"][iss]["churn"] = {"baseline": round(jm6[iss]["baseline"]["churn"], 2), "both": round(jm6[iss]["both"]["churn"], 2)}
    D["sources"]["m6"] = "results/M6_dqn_fixes.npz, M6_dqn_fixes.json"
    # ---- E6b: DQN at m = 8 against the best rule
    jb = json.load(open(R / "E6b_dqn_m8.json"))["summary"]
    D["e6b"] = {}
    for iss in ("FIFO", "LIFO"):
        s = jb[iss]
        # 4 decimals as saved: rounding to 3 first turned 17.6452 into 17.645 and then "17.64" on the slide
        D["e6b"][iss] = {"S": s["best_S"], "rule": {k: s["rule"][k] for k in ("reward", "profit", "waste_rate", "fill_rate")},
                         "dqn": {k: s["dqn_final"][k] for k in ("reward", "profit", "waste_rate", "fill_rate")},
                         "diff": round(s["reward_diff_final_vs_rule"]["mean"], 3)}
        D["e6b"][iss].update(e6b_runs(iss))   # runs, mean, ci: 95% interval over the 5 training runs
    D["sources"]["e6b"] = "results/E6b_dqn_m8.json, E6b_dqn_m8.npz"
    D["m6abl"] = m6_ablation()
    D["gaps"] = action_gaps()
    D["sources"]["gaps"] = "results/E1_dp.npz (Q*), M6_dqn_fixes.json (action_gaps)"
    # ---- DQN settings: SB3's defaults (read from the installed library) next to ours (read from M6)
    D["dqn"] = dqn_settings()
    D["sources"]["dqn"] = "stable_baselines3.DQN defaults, results/M6_dqn_fixes.json, E6a_dqn_m3.json (reward scale)"
    # ---- M2: real demand
    j2 = json.load(open(R / "M2_demand_fit.json")); z2 = np.load(R / "M2_demand_fit.npz")
    series = np.genfromtxt(ROOT / j2["series_file"], delimiter=",", skip_header=1, usecols=1)
    D["m2"] = {"days": j2["n_days"], "lam": round(j2["poisson_lam"], 2), "varOverMean": round(j2["var_over_mean"], 2),
               "k": [int(x) for x in z2["k"]], "obs": r(z2["observed_freq"], 4), "poisson": r(z2["poisson_pmf"], 4), "nbinom": r(z2["nbinom_pmf"], 4),
               "weekday": {k: round(v, 1) for k, v in j2["weekday_mean"].items()},
               "shareOver10": round(float((series > 10).mean()), 3), "poissonOver10": round(j2["poisson_p_demand_above_10"], 3),
               "aicPoisson": round(j2["aic_poisson"]), "aicNB": round(j2["aic_nbinom"])}
    D["sources"]["m2"] = "results/M2_demand_fit.json, data/favorita_store51_item153398_2017.csv"
    return D


def main():
    path = ROOT / "deck" / "index.html"
    html = path.read_text(encoding="utf-8")
    block = "/*DATA-START*/\nwindow.DATA = " + json.dumps(build(), separators=(",", ":")) + ";\n/*DATA-END*/"
    new, n = re.subn(r"/\*DATA-START\*/.*?/\*DATA-END\*/", lambda m: block, html, flags=re.S)
    assert n == 1, "markers not found in deck/index.html"
    path.write_text(new, encoding="utf-8")
    print(f"wrote {len(block):,} characters of data into deck/index.html")


if __name__ == "__main__":
    main()
