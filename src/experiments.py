"""
src/experiments.py

FR-05: Monte Carlo Experiments (30 replications, 95% CIs)
FR-06: Verification & Validation (held-out split, K-S, math model comparison)
FR-07: Scenario Analysis (baseline, 30% surge, added staff, changed triage)
NFR-02: CI half-width <= 10% of mean wait
NFR-08: Visualisation
"""
from __future__ import annotations
import sys
import json
from pathlib import Path

# Make src/ importable when run as `python src/experiments.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hospital_simulation import simulate, load_fitted
from data_analysis import fit_candidates, arrival_model
from config import SEED, N_REPS, BASE_CAPACITY

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_patients.csv"
RESULTS = ROOT / "results"


# --------------------------------------------------------------
# Fitting helpers (re-fit on TRAINING subset only)
# --------------------------------------------------------------
def fit_service(df_train):
    out = {"service": {}}
    for name, col, sub in [
        ("triage",       "triage_service_min",       df_train),
        ("registration", "registration_service_min", df_train),
        ("doctor",       "doctor_service_min",       df_train),
        ("diagnostic",   "diagnostic_service_min",
         df_train[df_train["needs_diag"]]),
        ("bed",          "bed_stay_min",
         df_train[df_train["admission_required"].astype(str).str.lower() == "true"]),
    ]:
        cands = fit_candidates(sub[col].to_numpy())
        if not cands:
            continue
        best = min(cands, key=lambda k: cands[k]["aic"])
        out["service"][name] = {
            "distribution": best,
            "params": cands[best],
            "candidates": cands,
        }
    return out

def fit_arrival_rates(df_train):
    """Hourly rates (surge excluded) fitted on TRAIN only. save=False -> no CSV overwrite."""
    am = arrival_model(df_train, save=False)
    return am["rates"], am["surge"]

# --------------------------------------------------------------
# Per-replication aggregation
# --------------------------------------------------------------
WAIT_COLS = ["wait_triage", "wait_reg", "wait_doctor", "wait_diag", "wait_bed"]

def aggregate_rep(df, name, days, capacity):
    row = {"scenario": name, "n_patients": len(df)}
    for col in WAIT_COLS + ["total_los"]:
        row[f"mean_{col}"] = df[col].mean()
    # total waiting time per patient = sum of the queueing delays at every stage
    row["mean_wait_total"] = df[WAIT_COLS].sum(axis=1).mean()
    for t, nm in [(1, "critical"), (2, "urgent"), (3, "nonurgent")]:
        s = df[df["triage"] == t]["wait_doctor"]
        row[f"wait_doctor_{nm}"] = s.mean()
        row[f"max_wait_{nm}"] = s.max()
    minutes = days * 24 * 60
    row["doctor_util"] = df["doctor_time"].sum() / (minutes * capacity["doctor"])
    row["bed_util"]    = df["bed_time"].sum()    / (minutes * capacity["bed"])
    return row

def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan, np.nan)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))

# --------------------------------------------------------------
# Run one scenario
# --------------------------------------------------------------
def run_scenario(name, fitted, capacity, triage_rule=None,
                 mult=1.0, days=7, n_reps=N_REPS, surge=None):
    rows = []
    for i in range(n_reps):
        df = simulate(fitted, capacity, days=days,
                      seed=SEED + 500 + i,
                      triage_rule=triage_rule,
                      arrival_multiplier=mult, surge=surge)
        rows.append(aggregate_rep(df, name, days, capacity))
    return pd.DataFrame(rows)

def summarize(reps):
    s = {"scenario": reps["scenario"].iloc[0], "n_reps": len(reps),
         "n_patients_mean": reps["n_patients"].mean()}
    for col in reps.columns:
        if col in ("scenario", "n_patients"):
            continue
        m, h = ci95(reps[col])
        s[f"{col}_mean"] = m
        s[f"{col}_ci95"] = h
    return s

# --------------------------------------------------------------
# Validation: simulate 2 days with TRAIN fit, compare to HOLDOUT
# --------------------------------------------------------------
def validate_holdout(fitted_train, holdout_df, days_holdout=2):
    sim_service = {"doctor": [], "registration": [], "triage": [],
                   "diagnostic": [], "triage_mix": [], "admit_rate": [],
                   "arr_day1": [], "arr_day2": []}
    for i in range(N_REPS):
        df = simulate(fitted_train, BASE_CAPACITY, days=days_holdout,
                      seed=SEED + 9000 + i)
        sim_service["doctor"].extend(df["doctor_time"].tolist())
        sim_service["registration"].extend(df["reg_time"].tolist())
        sim_service["triage"].extend(df["triage_time"].tolist())
        sim_service["diagnostic"].extend(
            df.loc[df["diag_time"] > 0, "diag_time"].tolist())
        day_idx = (df["arrival"] // 1440).astype(int)
        sim_service["arr_day1"].append(int((day_idx == 0).sum()))
        sim_service["arr_day2"].append(int((day_idx == 1).sum()))
        sim_service["triage_mix"].append(df["triage"].mean())
        sim_service["admit_rate"].append(df["admit"].mean())

    rows = []
    # service-time K-S tests
    for name, col in [("doctor", "doctor_service_min"),
                      ("registration", "registration_service_min"),
                      ("triage", "triage_service_min"),
                      ("diagnostic", "diagnostic_service_min")]:
        sim_vals = np.array(sim_service[name])
        sim_vals = sim_vals[sim_vals > 0]
        obs = holdout_df[col].dropna()
        if name == "diagnostic":
            obs = obs[obs > 0]
        if len(obs) < 10:
            continue
        ks = st.ks_2samp(sim_vals, obs.to_numpy())
        rows.append({
            "metric": name,
            "observed_mean": float(obs.mean()),
            "simulated_mean": float(sim_vals.mean()),
            "relative_error_pct": float(abs(sim_vals.mean() - obs.mean()) / obs.mean() * 100),
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "verdict": "PASS" if ks.pvalue > 0.05 else "DIFFERS",
        })
    # mix validation
    rows.append({
        "metric": "triage_mix_mean", "observed_mean": float(holdout_df["triage"].mean()),
        "simulated_mean": float(np.mean(sim_service["triage_mix"])),
        "relative_error_pct": np.nan, "ks_stat": np.nan, "ks_pvalue": np.nan,
        "verdict": "INFO",
    })
    admit_obs = (holdout_df["admission_required"].astype(str).str.lower() == "true").mean()
    rows.append({
        "metric": "admit_rate", "observed_mean": float(admit_obs),
        "simulated_mean": float(np.mean(sim_service["admit_rate"])),
        "relative_error_pct": np.nan, "ks_stat": np.nan, "ks_pvalue": np.nan,
        "verdict": "INFO",
    })
    # arrival-volume validation. Holdout day 1 (= data day 6) contains the surge,
    # which the TRAIN-only model cannot know about; holdout day 2 (= data day 7) is normal.
    obs_day = holdout_df["arrival_datetime"].dt.normalize()
    d = sorted(obs_day.unique())
    obs1, obs2 = int((obs_day == d[0]).sum()), int((obs_day == d[1]).sum())
    sim2 = float(np.mean(sim_service["arr_day2"]))
    z = (obs2 - sim2) / np.sqrt(sim2)      # Poisson count: sd ~ sqrt(mean)
    rows.append({"metric": "arrivals_day7_normal", "observed_mean": obs2,
                 "simulated_mean": sim2,
                 "relative_error_pct": abs(sim2 - obs2) / obs2 * 100,
                 "ks_stat": np.nan, "ks_pvalue": np.nan,
                 "verdict": f"PASS (z={z:.2f}, within Poisson noise)" if abs(z) < 2
                            else f"DIFFERS (z={z:.2f})"})
    rows.append({"metric": "arrivals_day6_surge_day", "observed_mean": obs1,
                 "simulated_mean": float(np.mean(sim_service["arr_day1"])),
                 "relative_error_pct": abs(np.mean(sim_service["arr_day1"]) - obs1) / obs1 * 100,
                 "ks_stat": np.nan, "ks_pvalue": np.nan,
                 "verdict": "EXPECTED GAP (surge not in training data)"})
    return pd.DataFrame(rows), sim_service["doctor"]

def validate_waiting(fitted_train, surge, df):
    """Compare logged waiting times with the spread of simulated weeks.

    Service laws and arrival rates come from days 1-5 only; the surge window is
    replayed because it cannot be learned from those days. One logged week is one
    random sample, so the test is whether it lies inside the 95% range of replications."""
    stages = [("wait_reg", "wait_registration_obs_min"), ("wait_triage", "wait_triage_obs_min"),
              ("wait_doctor", "wait_doctor_obs_min"), ("wait_diag", "wait_diagnostic_obs_min"),
              ("wait_bed", "wait_bed_obs_min")]
    sim = {"days 1-5": [], "days 6-7": []}
    for i in range(N_REPS):
        out = simulate(fitted_train, BASE_CAPACITY, days=7, seed=SEED + 12000 + i, surge=surge)
        late = out["arrival"] >= 5 * 1440
        for label, m in [("days 1-5", ~late), ("days 6-7", late)]:
            r = {s: out.loc[m, s].mean() for s, _ in stages}
            r["wait_total"] = out.loc[m, [s for s, _ in stages]].sum(axis=1).mean()
            sim[label].append(r)
    rows = []
    for label, m in [("days 1-5", df["day_number"] <= 5), ("days 6-7", df["day_number"] > 5)]:
        reps = pd.DataFrame(sim[label])
        obs = {s: df.loc[m, o].mean() for s, o in stages}
        obs["wait_total"] = df.loc[m, [o for _, o in stages]].sum(axis=1).mean()
        for k, v in obs.items():
            lo, hi = reps[k].quantile([0.025, 0.975])
            rows.append({"period": label, "measure": k, "observed_mean": v,
                         "simulated_mean": reps[k].mean(), "sim_2.5pct": lo, "sim_97.5pct": hi,
                         "percentile_of_observed": float((reps[k] < v).mean() * 100),
                         "verdict": "PASS" if lo <= v <= hi else "DIFFERS"})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "validation_waiting.csv", index=False)
    totals = {k: pd.DataFrame(v)["wait_total"] for k, v in sim.items()}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, (label, x) in zip(ax, totals.items()):
        a.hist(x, bins=30, alpha=0.6, label="Simulated weeks")
        o = res[(res.period == label) & (res.measure == "wait_total")]["observed_mean"].iloc[0]
        a.axvline(o, color="red", label="Observed")
        a.set_title(f"Mean total wait, {label}"); a.set_xlabel("minutes"); a.legend()
    plt.tight_layout(); plt.savefig(RESULTS / "fig_waiting.png", dpi=140); plt.close()
    return res

# --------------------------------------------------------------
# Load math-model comparison (from Step 4)
# --------------------------------------------------------------
def math_model_baseline():
    f = RESULTS / "math_model_priority.csv"
    if not f.exists():
        return None
    return pd.read_csv(f)

# --------------------------------------------------------------
# Plotting
# --------------------------------------------------------------
def make_plot(summ, sim_doctor, holdout_df):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    scenarios = summ["scenario"].tolist()
    x = np.arange(len(scenarios))

    # ---- Panel 1: total wait per scenario
    means = summ["mean_wait_total_mean"].to_numpy()
    cis   = summ["mean_wait_total_ci95"].to_numpy()
    ax[0, 0].bar(x, means, yerr=cis, capsize=4, color="steelblue")
    ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(scenarios, rotation=25, ha="right")
    ax[0, 0].set_ylabel("Mean total wait per patient (min)")
    ax[0, 0].set_title("Total waiting time by scenario (95% CI)")

    # ---- Panel 2: wait by triage (grouped)
    w = 0.27
    for j, (col, nm) in enumerate([
        ("wait_doctor_critical_mean", "Critical"),
        ("wait_doctor_urgent_mean", "Urgent"),
        ("wait_doctor_nonurgent_mean", "Non-urgent"),
    ]):
        ax[0, 1].bar(x + (j - 1) * w, summ[col], width=w, label=nm)
    ax[0, 1].set_xticks(x); ax[0, 1].set_xticklabels(scenarios, rotation=25, ha="right")
    ax[0, 1].set_ylabel("Mean doctor wait (min)")
    ax[0, 1].set_title("Doctor wait by triage × scenario")
    ax[0, 1].legend()

    # ---- Panel 3: validation — sim vs holdout doctor service
    ax[1, 0].hist(sim_doctor, bins=30, density=True, alpha=0.55,
                  label=f"Simulated (n={len(sim_doctor)})")
    ax[1, 0].hist(holdout_df["doctor_service_min"].dropna(), bins=30,
                  density=True, alpha=0.55,
                  label=f"Held-out observed (n={holdout_df.shape[0]})")
    ax[1, 0].set_xlabel("Doctor service time (min)")
    ax[1, 0].set_title("Validation: doctor service time distribution")
    ax[1, 0].legend()

    # ---- Panel 4: utilization across scenarios
    util_cols = [("doctor_util_mean", "Doctor"),
                 ("bed_util_mean", "Bed")]
    for j, (col, nm) in enumerate(util_cols):
        ax[1, 1].bar(x + (j - 0.5) * 0.35, summ[col], width=0.35, label=nm)
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(scenarios, rotation=25, ha="right")
    ax[1, 1].set_ylabel("Utilisation")
    ax[1, 1].set_title("Resource utilisation by scenario")
    ax[1, 1].legend()

    plt.tight_layout()
    plt.savefig(RESULTS / "results.png", dpi=150)
    plt.close()

# --------------------------------------------------------------
# Main
# --------------------------------------------------------------
def slug(name):
    for ch, rep in [(" ", "_"), ("%", "pct"), ("/", "_"), ("+", "plus"), ("(", ""), (")", "")]:
        name = name.replace(ch, rep)
    return name

def main():
    print("=== Loading data ===")
    df = pd.read_csv(DATA_PATH, parse_dates=["arrival_datetime"])
    df["triage"] = df["priority"].astype(int)
    df["needs_diag"] = df["needs_diagnostic"].astype(str).str.lower() == "true"

    cutoff = df["arrival_datetime"].min().normalize() + pd.Timedelta(days=5)
    train   = df[df["arrival_datetime"] <  cutoff].copy()
    holdout = df[df["arrival_datetime"] >= cutoff].copy()
    print(f"Train (days 1-5): {len(train)} patients")
    print(f"Holdout (days 6-7): {len(holdout)} patients")

    print("\n=== Re-fitting on training subset ===")
    fitted_train = fit_service(train)
    rates, surge_train = fit_arrival_rates(train)
    fitted_train["arrival_rates_per_hour"] = rates.tolist()
    print(f"  surge detected in TRAIN data: {surge_train}")

    print("\n=== FR-06 validation vs held-out data ===")
    val_df, sim_doctor = validate_holdout(fitted_train, holdout, days_holdout=2)
    print(val_df.to_string(index=False))
    val_df.to_csv(RESULTS / "validation.csv", index=False)

    print("\n=== FR-06 validation: waiting times ===")
    print(validate_waiting(fitted_train, load_fitted()["surge"], df).round(2).to_string(index=False))

    print(f"\n=== FR-07 scenario analysis: {N_REPS} replications each ===")
    # Scenario modelling uses the FULL-data fit (incl. the detected surge window)
    fitted_full = load_fitted()
    surge = fitted_full["surge"]
    print(f"  surge used for replay: {surge}")
    ADDED = {**BASE_CAPACITY, "doctor": BASE_CAPACITY["doctor"] + 1, "bed": BASE_CAPACITY["bed"] + 2}
    scenarios = [
        ("Baseline",               dict(capacity=BASE_CAPACITY, triage_rule=None, mult=1.0, surge=None)),
        ("30% surge",              dict(capacity=BASE_CAPACITY, triage_rule=None, mult=1.3, surge=None)),
        ("Day-6 surge replay",     dict(capacity=BASE_CAPACITY, triage_rule=None, mult=1.0, surge=surge)),
        ("Added staff/beds",       dict(capacity=ADDED, triage_rule=None, mult=1.0, surge=None)),
        ("Added staff/beds + day-6 surge", dict(capacity=ADDED, triage_rule=None, mult=1.0, surge=surge)),
        ("Critical-only priority", dict(capacity=BASE_CAPACITY,
                                        triage_rule=lambda t: 1 if t == 1 else 2,
                                        mult=1.0, surge=None)),
    ]

    all_reps, summaries = [], []
    for name, cfg in scenarios:
        print(f"  running {name}...")
        reps = run_scenario(name, fitted_full, days=7, n_reps=N_REPS, **cfg)
        reps.to_csv(RESULTS / f"scenario_{slug(name)}.csv", index=False)
        all_reps.append(reps)
        summaries.append(summarize(reps))

    summ = pd.DataFrame(summaries)
    summ.to_csv(RESULTS / "scenario_summary.csv", index=False)
    print("\n=== Scenario summary ===")
    cols = ["scenario", "mean_wait_total_mean", "mean_wait_doctor_mean",
            "mean_wait_bed_mean", "wait_doctor_critical_mean",
            "wait_doctor_urgent_mean", "wait_doctor_nonurgent_mean",
            "max_wait_nonurgent_mean", "doctor_util_mean", "bed_util_mean"]
    print(summ[[c for c in cols if c in summ.columns]].round(3).to_string(index=False))

    # ---- NFR-02: CI half-width <= 10% of mean, ALL scenarios, key metrics ----
    print("\n=== NFR-02 reliability check (CI half-width / mean, target <= 10%) ===")
    nfr = []
    for _, r in summ.iterrows():
        for metric in ["mean_wait_total", "mean_wait_doctor", "mean_wait_bed"]:
            m, h = r[f"{metric}_mean"], r[f"{metric}_ci95"]
            ratio = h / m * 100 if m > 0 else np.nan
            nfr.append({"scenario": r["scenario"], "metric": metric, "mean": m,
                        "ci95_halfwidth": h, "ratio_pct": ratio,
                        "verdict": "PASS" if ratio <= 10 else "FAIL"})
    nfr = pd.DataFrame(nfr)
    nfr.to_csv(RESULTS / "nfr02_check.csv", index=False)
    print(nfr.round(3).to_string(index=False))
    primary = nfr[nfr["metric"] == "mean_wait_total"]
    print("  NFR-02 (primary metric = mean total wait):",
          "PASS in all scenarios" if (primary["verdict"] == "PASS").all()
          else "FAIL in: " + ", ".join(primary[primary["verdict"] == "FAIL"]["scenario"]))

    # ---- Math-model cross-check ----
    mm = math_model_baseline()
    base = summ[summ["scenario"] == "Baseline"].iloc[0]
    if mm is not None:
        print("\n=== FR-06 comparison: analytical vs simulated (doctor wait) ===")
        print("  Analytical priority approximation (M/G/c, c from math model):")
        print(mm.to_string(index=False))
        print("  Simulated baseline:")
        print(f"    Critical    {base['wait_doctor_critical_mean']:.3f} min")
        print(f"    Urgent      {base['wait_doctor_urgent_mean']:.3f} min")
        print(f"    Non-urgent  {base['wait_doctor_nonurgent_mean']:.3f} min")
        print("  NOTE: the analytical model assumes a constant arrival rate and ignores the")
        print("  hour-of-day pattern; compare the two carefully and report the gap.")

    make_plot(summ, sim_doctor, holdout)
    print(f"\nOutputs written to {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
