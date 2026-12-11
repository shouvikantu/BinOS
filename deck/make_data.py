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
        D["e6b"][iss] = {"S": s["best_S"], "rule": {k: round(s["rule"][k], 3) for k in ("reward", "profit", "waste_rate", "fill_rate")},
                         "dqn": {k: round(s["dqn_final"][k], 3) for k in ("reward", "profit", "waste_rate", "fill_rate")},
                         "diff": round(s["reward_diff_final_vs_rule"]["mean"], 3), "ci": round(s["reward_diff_final_vs_rule"]["ci95"], 3)}
    D["sources"]["e6b"] = "results/E6b_dqn_m8.json"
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
