"""
src/data_analysis.py

FR-01: Patient Data Analysis
FR-02: Probability Modeling

Loads data/synthetic_patients.csv, computes descriptive statistics,
fits arrival and service-time distributions, and tests goodness of fit.

Outputs
-------
results/descriptive_summary.csv
results/hourly_arrivals.csv
results/fitted_distributions.json
results/goodness_of_fit.csv
results/history_plots.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")   # headless backend, safe on Windows/macOS/Linux
import matplotlib.pyplot as plt

# --------------------------------------------------------------
# Paths
# --------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_patients.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Reproducibility — must match RANDOM_SEED in data_generator.py
SEED = 1041

# --------------------------------------------------------------
# Load
# --------------------------------------------------------------
def load_patients() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["arrival_datetime"])
    df["triage"] = df["priority"].astype(int)
    df["needs_diag"] = df["needs_diagnostic"].astype(str).str.lower() == "true"
    df["admit"] = df["admission_required"].astype(str).str.lower() == "true"
    return df

# --------------------------------------------------------------
# FR-01: descriptive statistics
# --------------------------------------------------------------
def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, col, sub in [
        ("registration_min", "registration_service_min", df),
        ("triage_min", "triage_service_min", df),
        ("doctor_min", "doctor_service_min", df),
        ("diagnostic_min", "diagnostic_service_min", df[df["needs_diag"]]),
        ("bed_stay_min", "bed_stay_min", df[df["admit"]]),
    ]:
        s = sub[col].dropna()
        if col == "diagnostic_service_min":
            s = s[s > 0]
        rows.append({
            "variable": name,
            "n": int(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "descriptive_summary.csv", index=False)
    return out

def waiting_stats(df: pd.DataFrame) -> pd.DataFrame:
    """FR-01: observed waiting time by stage and triage level."""
    cols = [c for c in df.columns if c.startswith("wait_") and c.endswith("_obs_min")]
    total = df[cols].sum(axis=1)
    rows = []
    for level, name in [(1, "Critical"), (2, "Urgent"), (3, "Non-urgent"), (None, "All")]:
        m = (df["triage"] == level) if level else pd.Series(True, index=df.index)
        for c, series in [(c, df[c]) for c in cols] + [("wait_total_obs_min", total)]:
            s = series[m]
            rows.append({"triage": name, "measure": c, "n": int(len(s)), "mean": float(s.mean()),
                         "median": float(s.median()), "p95": float(s.quantile(0.95)), "max": float(s.max())})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "waiting_summary.csv", index=False)
    return out

# --------------------------------------------------------------
# Arrival analysis — hourly counts, filling empty hours with 0
# --------------------------------------------------------------
def hourly_arrivals(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Hourly counts with empty hours filled with 0. save=False avoids overwriting the CSV."""
    df = df.copy()
    df["hour_bucket"] = df["arrival_datetime"].dt.floor("h")
    counts = df.groupby("hour_bucket").size().rename("count").reset_index()

    full_range = pd.date_range(df["hour_bucket"].min(),
                               df["hour_bucket"].max(), freq="h")
    counts = (counts.set_index("hour_bucket")
                    .reindex(full_range, fill_value=0)
                    .reset_index())
    counts.columns = ["hour_bucket", "count"]
    counts["hour_of_day"] = counts["hour_bucket"].dt.hour
    counts["day_number"] = (counts["hour_bucket"]
                            - counts["hour_bucket"].min()).dt.days + 1
    if save:
        counts.to_csv(RESULTS / "hourly_arrivals.csv", index=False)
    return counts

def hourly_mean_rate(counts: pd.DataFrame) -> np.ndarray:
    by_hour = counts.groupby("hour_of_day")["count"].mean()
    return by_hour.reindex(range(24), fill_value=0.0).to_numpy()

def detect_surge(counts: pd.DataFrame, min_len: int = 3, alpha: float = 1e-4):
    """
    Find an unusual surge window: for every day and every run of >= min_len
    consecutive hours, compare the observed total with the expected total
    (hour-of-day mean from the OTHER days) using a one-sided Poisson test.
    The most significant window is a surge if p < alpha (Bonferroni-style strict).
    Returns dict(day, hour_start, hour_end, p_value) or None.
    """
    c = counts.copy()
    days = sorted(c["day_number"].unique())
    best = None
    for d in days:
        others = c[c["day_number"] != d].groupby("hour_of_day")["count"].mean()
        today = c[c["day_number"] == d].set_index("hour_of_day")["count"]
        for a in range(24):
            for b in range(a + min_len - 1, 24):
                obs = int(today.reindex(range(a, b + 1), fill_value=0).sum())
                exp = float(others.reindex(range(a, b + 1), fill_value=0).sum())
                if exp <= 0:
                    continue
                p = float(st.poisson.sf(obs - 1, exp))   # P(X >= obs)
                if best is None or p < best["p_value"]:
                    best = {"day": int(d), "hour_start": a, "hour_end": b, "p_value": p}
    if best is not None and best["p_value"] < alpha:
        return best
    return None

def arrival_model(df: pd.DataFrame, save: bool = True) -> dict:
    """
    Non-homogeneous Poisson arrival model.
      rates  : mean arrivals/hour for each hour of day, estimated WITHOUT the surge
      surge  : detected surge window + estimated multiplier (or None)
      counts : hourly counts (all data)
      normal : hourly counts excluding the surge window (used for the GOF test)
    """
    counts = hourly_arrivals(df, save=save)
    surge = detect_surge(counts)
    in_surge = pd.Series(False, index=counts.index)
    if surge:
        in_surge = ((counts["day_number"] == surge["day"]) &
                    counts["hour_of_day"].between(surge["hour_start"], surge["hour_end"]))
    normal = counts[~in_surge].copy()
    rates = hourly_mean_rate(normal)
    if surge:
        obs = counts[in_surge]["count"].sum()
        exp = rates[surge["hour_start"]:surge["hour_end"] + 1].sum()
        surge["multiplier"] = float(obs / exp)
    return {"rates": rates, "surge": surge, "counts": counts, "normal": normal}

# --------------------------------------------------------------
# FR-02: fit candidates and compute K-S
# --------------------------------------------------------------
def fit_candidates(values: np.ndarray) -> dict:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 20:
        return {}
    out = {}
    try:
        a, loc, scale = st.gamma.fit(x, floc=0)
        ll = float(np.sum(st.gamma.logpdf(x, a, loc=0, scale=scale)))
        out["gamma"] = {"shape": float(a), "loc": 0.0,
                        "scale": float(scale), "loglik": ll, "aic": 4.0 - 2.0 * ll}
    except Exception:
        pass
    try:
        s, loc, scale = st.lognorm.fit(x, floc=0)
        ll = float(np.sum(st.lognorm.logpdf(x, s, loc=0, scale=scale)))
        out["lognormal"] = {"sigma": float(s), "loc": 0.0,
                            "scale": float(scale), "loglik": ll, "aic": 4.0 - 2.0 * ll}
    except Exception:
        pass
    return out

def ks_test(values, dist_name, params):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if dist_name == "gamma":
        r = st.kstest(x, "gamma", args=(params["shape"], 0, params["scale"]))
    elif dist_name == "lognormal":
        r = st.kstest(x, "lognorm", args=(params["sigma"], 0, params["scale"]))
    else:
        return None
    return {"statistic": float(r.statistic), "pvalue": float(r.pvalue)}

def ks_bootstrap(values, dist_name, params, n_boot=1000):
    """K-S p-value that stays valid when parameters are fitted from the same data:
    simulate from the fitted law, refit each sample, and compare the statistics."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    dist = st.gamma if dist_name == "gamma" else st.lognorm
    shape = params["shape"] if dist_name == "gamma" else params["sigma"]
    observed = st.kstest(x, dist.cdf, args=(shape, 0, params["scale"])).statistic
    rng = np.random.default_rng(SEED)
    exceed = 0
    for _ in range(n_boot):
        sample = dist.rvs(shape, 0, params["scale"], size=len(x), random_state=rng)
        refit = dist.fit(sample, floc=0)
        exceed += st.kstest(sample, dist.cdf, args=refit).statistic >= observed
    return float((exceed + 1) / (n_boot + 1))

# --------------------------------------------------------------
# Fit everything and run goodness-of-fit
# --------------------------------------------------------------
def fit_all(df: pd.DataFrame):
    fitted = {"service": {}}
    gof_rows = []

    # --- arrivals: non-homogeneous Poisson (hourly rates) + explicit surge ---
    am = arrival_model(df, save=True)
    fitted["arrival_rates_per_hour"] = am["rates"].tolist()
    fitted["surge"] = am["surge"]

    def pearson(c):
        c = c.copy()
        c["mu"] = c.groupby("hour_of_day")["count"].transform("mean")
        stat = float(((c["count"] - c["mu"]) ** 2 / c["mu"].clip(lower=0.01)).sum())
        dof = len(c) - 24
        return stat, float(1 - st.chi2.cdf(stat, dof)), int(len(c))

    # (a) ALL data: expected to FAIL because of the surge -> not chosen
    stat, p, n = pearson(am["counts"])
    gof_rows.append({"stage": "arrivals", "distribution": "poisson_hourly_all_data",
                     "test": "chi2_pearson", "statistic": stat, "pvalue": p,
                     "n": n, "chosen": False})
    # (b) surge excluded: the model actually used
    stat, p, n = pearson(am["normal"])
    gof_rows.append({"stage": "arrivals", "distribution": "poisson_hourly_excl_surge",
                     "test": "chi2_pearson", "statistic": stat, "pvalue": p,
                     "n": n, "chosen": True})

    # --- service stages ---
    stages = [
        ("registration", "registration_service_min", df),
        ("triage",       "triage_service_min",       df),
        ("doctor",       "doctor_service_min",       df),
        ("diagnostic",   "diagnostic_service_min",   df[df["needs_diag"]]),
        ("bed",          "bed_stay_min",             df[df["admit"]]),
    ]
    for name, col, sub in stages:
        vals = sub[col].to_numpy()
        candidates = fit_candidates(vals)
        if not candidates:
            continue
        best = min(candidates, key=lambda k: candidates[k]["aic"])
        fitted["service"][name] = {
            "distribution": best,
            "params": candidates[best],
            "candidates": candidates,
        }
        for cand_name, cand in candidates.items():
            ks = ks_test(vals, cand_name, cand)
            gof_rows.append({
                "stage": name, "distribution": cand_name, "test": "ks",
                "statistic": ks["statistic"] if ks else np.nan,
                "pvalue": ks_bootstrap(vals, cand_name, cand),
                "pvalue_naive": ks["pvalue"] if ks else np.nan,
                "n": int(len(vals)),
                "chosen": cand_name == best,
            })

    gof = pd.DataFrame(gof_rows)
    gof.to_csv(RESULTS / "goodness_of_fit.csv", index=False)
    with open(RESULTS / "fitted_distributions.json", "w") as f:
        json.dump(fitted, f, indent=2)
    return fitted, gof

# --------------------------------------------------------------
# Plots
# --------------------------------------------------------------
def plot_history(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for t, label in [(1, "Critical"), (2, "Urgent"), (3, "Non-urgent")]:
        s = df[df["triage"] == t]["doctor_service_min"].dropna()
        if len(s):
            axes[0].hist(s, bins=30, alpha=0.5, density=True,
                         label=f"{label} (n={len(s)})")
    axes[0].set_xlabel("Doctor service time (min)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Doctor consultation time by triage")
    axes[0].legend()

    n_days = df["arrival_datetime"].dt.date.nunique()
    hourly = df.groupby(df["arrival_datetime"].dt.hour).size().reindex(range(24), fill_value=0)
    axes[1].bar(hourly.index, hourly.values / n_days)
    axes[1].set_xlabel("Hour of day")
    axes[1].set_ylabel("Mean arrivals per hour")
    axes[1].set_title("Average hourly arrival rate")

    plt.tight_layout()
    plt.savefig(RESULTS / "history_plots.png", dpi=150)
    plt.close()

# --------------------------------------------------------------
# Main
# --------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(SEED)
    df = load_patients()
    print(f"Loaded {len(df)} patients from {DATA_PATH.name}")
    print(f"Date range: {df['arrival_datetime'].min()} -> {df['arrival_datetime'].max()}")
    print(f"Days covered: {df['arrival_datetime'].dt.date.nunique()}")

    print("\n--- Descriptive statistics ---")
    print(descriptive_stats(df).to_string(index=False))

    print("\n--- Observed waiting time (min) ---")
    print(waiting_stats(df).round(2).to_string(index=False))

    print("\n--- Fitting + goodness of fit ---")
    fitted, gof = fit_all(df)
    print(gof.to_string(index=False))

    plot_history(df)
    print(f"\nOutputs written to {RESULTS.resolve()}")