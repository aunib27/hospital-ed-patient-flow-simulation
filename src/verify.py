"""
src/verify.py  -  automatic PASS/FAIL checklist against the assignment.

Run after the pipeline (run_all.py does this for you):   python src/verify.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from hospital_simulation import simulate, load_fitted
from config import BASE_CAPACITY, SEED, AGEING, TARGETS

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
checks = []

def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))

df = pd.read_csv(ROOT / "data" / "synthetic_patients.csv", parse_dates=["arrival_datetime"])

# ---- Dataset constraints
check("Data: >= 500 records", len(df) >= 500, f"{len(df)} records")
check("Data: >= 7 days", df["arrival_datetime"].dt.date.nunique() >= 7,
      f"{df['arrival_datetime'].dt.date.nunique()} days")
check("Data: unique anonymous IDs", df["patient_id"].is_unique)
pii = [c for c in df.columns if any(k in c.lower() for k in ("name", "phone", "address", "email", "nid"))]
check("Data: no PII columns", not pii, f"columns={list(df.columns)}")

# ---- FR-02: distributions tested, not assumed
fit = json.load(open(R / "fitted_distributions.json"))
gof = pd.read_csv(R / "goodness_of_fit.csv")
chosen = gof[gof["chosen"]]
check("FR-02: every chosen distribution passes its test (p > 0.05)",
      (chosen["pvalue"] > 0.05).all(),
      "; ".join(f"{r.stage}:{r.distribution} p={r.pvalue:.3f}" for r in chosen.itertuples()))
check("FR-02: surge detected from data", fit.get("surge") is not None, str(fit.get("surge")))

# ---- FR-05 / NFR-02
summ = pd.read_csv(R / "scenario_summary.csv")
check("FR-05: >= 30 replications per scenario", (summ["n_reps"] >= 30).all(),
      f"n_reps={int(summ['n_reps'].min())}")
nfr = pd.read_csv(R / "nfr02_check.csv")
prim = nfr[nfr["metric"] == "mean_wait_total"]
check("NFR-02: CI half-width <= 10% of mean total wait (all scenarios)",
      (prim["verdict"] == "PASS").all(), f"worst ratio {prim['ratio_pct'].max():.2f}%")
other = nfr[nfr["metric"] != "mean_wait_total"]
check("NFR-02 (extra): doctor-wait and bed-wait CIs also <= 10%",
      (other["verdict"] == "PASS").all(), f"worst ratio {other['ratio_pct'].max():.2f}%")

# ---- FR-06 / NFR-01
val = pd.read_csv(R / "validation.csv")
ks = val[val["metric"].isin(["doctor", "registration", "triage", "diagnostic"])]
check("NFR-01/FR-06: service-time K-S vs held-out all PASS", (ks["verdict"] == "PASS").all(),
      f"max mean error {ks['relative_error_pct'].max():.2f}%")
arr = val[val["metric"] == "arrivals_day7_normal"].iloc[0]
check("FR-06: held-out normal-day arrivals within Poisson noise",
      str(arr["verdict"]).startswith("PASS"), str(arr["verdict"]))

wv = pd.read_csv(R / "validation_waiting.csv")
tot = wv[wv["measure"] == "wait_total"]
check("FR-06/NFR-01: observed mean total wait inside simulated 95% range", (tot["verdict"] == "PASS").all(),
      "; ".join(f"{r.period}: {r.observed_mean:.1f} vs {r.simulated_mean:.1f} min" for r in tot.itertuples()))
check("FR-01: observed waiting-time statistics produced", (R / "waiting_summary.csv").exists())

# ---- NFR-04 reproducibility
fitted = load_fitted()
a = simulate(fitted, BASE_CAPACITY, days=7, seed=SEED)
b = simulate(fitted, BASE_CAPACITY, days=7, seed=SEED)
c = simulate(fitted, BASE_CAPACITY, days=7, seed=SEED + 1)
check("NFR-04: same seed -> identical results", a.equals(b))
check("NFR-04: different seed -> different results", not a.equals(c))

# ---- NFR-03 speed (~10,000 patients)
t0 = time.time()
big = simulate(fitted, BASE_CAPACITY, days=97, seed=2024)
dt = time.time() - t0
check("NFR-03: ~10,000 patients in < 60 s", dt < 60 and len(big) >= 9500,
      f"{len(big)} patients in {dt:.2f}s")

# ---- FR-07 scenarios present
need = {"Baseline", "30% surge", "Added staff/beds", "Critical-only priority"}
check("FR-07: required scenarios present", need.issubset(set(summ["scenario"])),
      ", ".join(summ["scenario"]))

# ---- Starvation protection (priority ageing)
ag = pd.read_csv(R / "ageing_sweep.csv")
strict = ag.iloc[0]
chosen = ag[(ag["after_min"] == AGEING["after"]) & (ag["floor"] == AGEING["floor"])].iloc[0]
check("Ageing: caps the worst non-urgent doctor wait (surge week)",
      chosen["max_wait_doctor_nonurgent_mean"] < strict["max_wait_doctor_nonurgent_mean"],
      f"max {strict['max_wait_doctor_nonurgent_mean']:.0f} -> {chosen['max_wait_doctor_nonurgent_mean']:.0f} min")
check("Ageing: critical patients' wait not worsened by more than 10%",
      chosen["wait_doctor_critical_mean"] <= 1.10 * strict["wait_doctor_critical_mean"],
      f"{strict['wait_doctor_critical_mean']:.2f} -> {chosen['wait_doctor_critical_mean']:.2f} min")

# ---- FR-09 decision support
fin = pd.read_csv(R / "final_comparison.csv")
rec = json.load(open(R / "recommended_plan.json"))["capacity"]
base_s = fin[(fin["plan"] == "Baseline, strict priority") & (fin["demand"] == "day-6 surge week")].iloc[0]
check("Priority: strict baseline serves Critical < Urgent < Non-urgent (surge week)",
      base_s["wait_doctor_critical"] < base_s["wait_doctor_urgent"] < base_s["wait_doctor_nonurgent"],
      f"{base_s['wait_doctor_critical']:.2f} < {base_s['wait_doctor_urgent']:.2f} < {base_s['wait_doctor_nonurgent']:.2f} min")
rank = pd.read_csv(R / "plan_ranking.csv")
mask = pd.Series(True, index=rank.index)
for k, v_ in rec.items():
    mask &= rank[f"c_{k}"] == v_
check("FR-09: recommended plan meets every target and the budget cap",
      bool(rank[mask]["feasible"].iloc[0]), f"plan={rec}, feasible plans={int(rank['feasible'].sum())}/72")
rs = fin[(fin["plan"] == "Recommended plan + ageing") & (fin["demand"] == "day-6 surge week")].iloc[0]
check("FR-09: recommended plan, 400-run confirmation: non-urgent p95 doctor wait within target",
      rs["p95_wait_doctor_nonurgent"] <= TARGETS["nonurgent_doctor_p95_max"],
      f"{rs['p95_wait_doctor_nonurgent']:.1f} min (target {TARGETS['nonurgent_doctor_p95_max']:.0f})")
check("FR-09: recommended plan cuts surge-week total wait vs baseline",
      rs["mean_wait_total"] < base_s["mean_wait_total"],
      f"{base_s['mean_wait_total']:.1f} -> {rs['mean_wait_total']:.1f} min")
check("NFR-02: final comparison CIs <= 10% of mean total wait",
      ((fin["mean_wait_total_ci95"] / fin["mean_wait_total"]) <= 0.10).all(),
      f"worst {(fin['mean_wait_total_ci95'] / fin['mean_wait_total']).max() * 100:.2f}%")

# ---- FR-08 figures
for fn in ("results.png", "history_plots.png", "fig_distributions.png", "fig_queues.png", "fig_decision.png", "fig_waiting.png"):
    check(f"FR-08: {fn} exists", (R / fn).exists())

# ---- known gaps (reported, not hidden)
gaps = ["Waiting times and bed stays are synthetic; real hospital timestamps are needed",
        "Written report must be updated to these results"]

print("\n" + "=" * 78 + "\nVERIFICATION CHECKLIST\n" + "=" * 78)
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n         {detail}" if detail else ""))
print("\nKnown open items (next phase):")
for g in gaps:
    print("  [TODO]", g)
n_fail = sum(1 for _, ok, _ in checks if not ok)
print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed.")
sys.exit(1 if n_fail else 0)
