"""M2: fit daily demand for one store and one perishable item (Favorita, Kaggle 2018).

Steps (each prints what it found):
  1. Slice: 2017 rows of perishable items from train.csv, cached in data/raw/.
  2. Pick one (store, item) by fixed rules (see pick()).
  3. Build the daily sales series (missing day = 0 sales).
  4. Fit Poisson, check over-dispersion, compare with negative binomial.
  5. Save the series to data/ and the fit to results/M2_demand_fit.{npz,json}.

Run from the repo root:
    .venv/bin/python experiments/m2_demand_fit.py
"""

import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAW = Path("data/raw")
SLICE = RAW / "train_2017_perishable.pkl"
FIRST_2017_LINE = 101_688_781     # 1-based line in train.csv of the first 2017 row (header = line 1)
START, END = "2017-01-01", "2017-08-15"


# ---------- step 1: slice ----------
def load_slice():
    if SLICE.exists():
        return pd.read_pickle(SLICE)
    items = pd.read_csv(RAW / "items.csv")
    perishable = set(items.loc[items.perishable == 1, "item_nbr"])
    parts = []
    reader = pd.read_csv(
        RAW / "train.csv", skiprows=FIRST_2017_LINE - 1, header=None,
        names=["id", "date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
        usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
        dtype={"store_nbr": "int16", "item_nbr": "int32", "unit_sales": "float32"},
        chunksize=2_000_000,
    )
    for chunk in reader:
        parts.append(chunk[chunk.item_nbr.isin(perishable)])
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["onpromotion"] = df["onpromotion"].astype(str).str.lower().eq("true")
    assert df.date.min() == pd.Timestamp(START), df.date.min()
    df.to_pickle(SLICE)
    return df


# ---------- step 2: pick one (store, item) ----------
FAMILY = "BREAD/BAKERY"   # matches the spec's bakery story; 99% of its items sell in whole units
TARGET_MEAN = 5.0         # closest to the model's lam=5 so demand fits inside Q=10 (a selection bias: logged)


def open_days(df):
    """Days each store was open = days it sold anything (perishable) at all."""
    return df.groupby("store_nbr").date.unique().apply(lambda d: pd.DatetimeIndex(np.sort(d)))


def pick(df, items, opened):
    fam = set(items.loc[items.family == FAMILY, "item_nbr"])
    sub = df[df.item_nbr.isin(fam)]
    g = sub.groupby(["store_nbr", "item_nbr"])
    s = pd.DataFrame({
        "days": g.date.nunique(),
        "sum": g.unit_sales.sum(),
        "whole": g.unit_sales.apply(lambda x: bool(np.all(x == np.round(x)))),
        "neg": g.unit_sales.apply(lambda x: bool((x < 0).any())),
        "promo": g.onpromotion.any(),
    }).reset_index()
    s["open"] = s.store_nbr.map(opened.apply(len))
    s["mean"] = s["sum"] / s["open"]
    ok = s[s.whole & ~s.neg & ~s.promo & (s.days == s.open)].copy()
    ok["dist"] = (ok["mean"] - TARGET_MEAN).abs()
    ok = ok.sort_values(["dist", "store_nbr", "item_nbr"])
    return ok, ok.iloc[0]


# ---------- step 4: fit ----------
def nb_fit(y):
    """Negative binomial MLE. Parametrised by r (size) and mean mu = y.mean() (the MLE of mu)."""
    from scipy.optimize import minimize_scalar
    mu = y.mean()
    nll = lambda log_r: -stats.nbinom.logpmf(y, np.exp(log_r), np.exp(log_r) / (np.exp(log_r) + mu)).sum()
    res = minimize_scalar(nll, bounds=(-5, 12), method="bounded")
    r = float(np.exp(res.x))
    return r, r / (r + mu), -res.fun


def main():
    df = load_slice()
    items = pd.read_csv(RAW / "items.csv")
    print(f"step 1: {len(df):,} rows, {df.item_nbr.nunique()} perishable items, "
          f"{df.store_nbr.nunique()} stores, {df.date.nunique()} days ({df.date.min().date()} .. {df.date.max().date()})")

    opened = open_days(df)
    cands, best = pick(df, items, opened)
    store, item = int(best.store_nbr), int(best.item_nbr)
    print(f"step 2: {len(cands)} {FAMILY} pairs pass the filters; picked store {store}, item {item} "
          f"(mean {best['mean']:.2f}, class {items.set_index('item_nbr').loc[item, 'class']})")
    print("        next 4 candidates:", ", ".join(f"({int(r.store_nbr)},{int(r.item_nbr)}) {r['mean']:.2f}"
                                               for _, r in cands.iloc[1:5].iterrows()))

    days = opened[store]
    rows = df[(df.store_nbr == store) & (df.item_nbr == item)].set_index("date").unit_sales
    y_series = rows.reindex(days, fill_value=0).astype(int)
    y = y_series.to_numpy()
    n = len(y)
    print(f"step 3: {n} open days, {int((y == 0).sum())} with zero sales, min {y.min()}, max {y.max()}")

    lam = y.mean()
    var = y.var(ddof=1)
    disp = var / lam
    # dispersion test: (n-1) * var / mean ~ chi2(n-1) under Poisson
    p_disp = float(stats.chi2.sf((n - 1) * disp, n - 1))
    ci = 1.96 * np.sqrt(lam / n)
    ll_pois = stats.poisson.logpmf(y, lam).sum()
    r, p, ll_nb = nb_fit(y)
    aic_pois, aic_nb = 2 * 1 - 2 * ll_pois, 2 * 2 - 2 * ll_nb
    by_wd = y_series.groupby(y_series.index.day_of_week).agg(["mean", "var", "size"])
    by_wd.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    p_tail = float(stats.poisson.sf(10, lam))
    print(f"step 4: Poisson lam = {lam:.3f} (95% CI {lam - ci:.2f}..{lam + ci:.2f})")
    print(f"        variance {var:.3f}, var/mean {disp:.2f} (Poisson = 1), dispersion test p = {p_disp:.2g}")
    print(f"        neg. binomial r = {r:.2f}; AIC Poisson {aic_pois:.1f} vs NB {aic_nb:.1f} "
          f"(lower is better, diff {aic_pois - aic_nb:.1f})")
    print(f"        P(D > 10) under fitted Poisson = {p_tail:.3f}; observed share of days > 10 = {(y > 10).mean():.3f}")
    print("        by weekday:\n" + by_wd.round(2).to_string())

    k = np.arange(0, max(16, y.max() + 1))
    obs = np.bincount(y, minlength=len(k))[: len(k)] / n
    pois_pmf = stats.poisson.pmf(k, lam)
    nb_pmf = stats.nbinom.pmf(k, r, p)

    # ---------- step 5: save ----------
    Path("data").mkdir(exist_ok=True)
    series_path = Path(f"data/favorita_store{store}_item{item}_2017.csv")
    y_series.rename_axis("date").rename("unit_sales").to_csv(series_path)
    out = Path("results"); out.mkdir(exist_ok=True)
    np.savez(out / "M2_demand_fit.npz", y=y, k=k, observed_freq=obs, poisson_pmf=pois_pmf,
             nbinom_pmf=nb_pmf, weekday_mean=by_wd["mean"].to_numpy(), weekday_var=by_wd["var"].to_numpy())
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "M2_demand_fit.json").write_text(json.dumps(dict(
        source="Kaggle Corporacion Favorita Grocery Sales Forecasting (2018), train.csv + items.csv",
        window=[START, END], family=FAMILY, target_mean=TARGET_MEAN,
        filters="whole units, no returns, never on promotion, sold on every open store day; mean closest to target",
        n_candidates=int(len(cands)), store=store, item=item, n_days=n, zero_days=int((y == 0).sum()),
        series_file=str(series_path),
        poisson_lam=round(float(lam), 4), poisson_lam_ci95=[round(float(lam - ci), 4), round(float(lam + ci), 4)],
        variance=round(float(var), 4), var_over_mean=round(float(disp), 4), dispersion_test_p=p_disp,
        nbinom_r=round(r, 4), nbinom_p=round(p, 4),
        aic_poisson=round(float(aic_pois), 2), aic_nbinom=round(float(aic_nb), 2),
        weekday_mean=by_wd["mean"].round(3).to_dict(),
        poisson_p_demand_above_10=round(p_tail, 4),
        date=str(date.today()), git_commit=commit,
    ), indent=2))
    print(f"step 5: saved {series_path}, results/M2_demand_fit.npz/.json")


if __name__ == "__main__":
    main()
