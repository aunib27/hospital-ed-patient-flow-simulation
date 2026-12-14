"""
src/plots.py   -  FR-08 Visualisation

Run AFTER policy_analysis.py (needs plan_search.csv, recommended_plan.json, ageing_sweep.csv).

  results/fig_distributions.png : observed vs simulated service-time + arrival distributions
  results/fig_queues.png        : queue length over the week and by hour of day
  results/fig_decision.png      : cost-vs-wait trade-off, cost breakdown, ageing effect
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hospital_simulation import simulate, load_fitted
from config import SEED, BASE_CAPACITY, AGEING, weekly_resource_cost, WAIT_COST_PER_MIN

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
REPS = 40
WAITS = ["wait_triage", "wait_reg", "wait_doctor", "wait_diag", "wait_bed"]


def collect(fitted, cap, surge, ageing, reps=REPS, seed0=SEED + 1300, monitor=None):
    dfs, qs = [], []
    for i in range(reps):
        d = simulate(fitted, cap, 7, seed0 + i, surge=surge, ageing=ageing, monitor=monitor)
        dfs.append(d)
        if monitor:
            qs.append(d.attrs["queue_log"])
    return dfs, qs


def fig_distributions(fitted, obs):
    dfs, _ = collect(fitted, BASE_CAPACITY, fitted["surge"], None)
    sim = pd.concat(dfs, ignore_index=True)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    panels = [("registration_service_min", "reg_time", "Registration time (min)"),
              ("triage_service_min", "triage_time", "Triage time (min)"),
              ("doctor_service_min", "doctor_time", "Doctor consultation (min)")]
    for a, (oc, sc, title) in zip(ax.flat, panels):
        a.hist(sim[sc], bins=40, density=True, alpha=0.5, label=f"Simulated (n={len(sim)})")
        a.hist(obs[oc], bins=40, density=True, alpha=0.5, label=f"Observed (n={len(obs)})")
        a.set_title(title); a.set_xlabel("minutes"); a.legend()
    # diagnostic
    a = ax[1, 0]
    a.hist(sim.loc[sim.diag_time > 0, "diag_time"], bins=40, density=True, alpha=0.5, label="Simulated")
    a.hist(obs.loc[obs.diagnostic_service_min > 0, "diagnostic_service_min"], bins=40, density=True,
           alpha=0.5, label="Observed")
    a.set_title("Diagnostic time (min)"); a.set_xlabel("minutes"); a.legend()
    # arrivals by hour (all 7 days observed incl. surge vs simulated surge replay)
    a = ax[1, 1]
    obs_h = obs.groupby(obs["arrival_datetime"].dt.hour).size().reindex(range(24), fill_value=0) / 7
    sim_h = np.array([np.bincount(((d["arrival"] % 1440) // 60).astype(int), minlength=24)[:24] / 7 for d in dfs])
    m, s = sim_h.mean(0), sim_h.std(0)
    a.bar(range(24), obs_h.values, alpha=0.5, label="Observed (7 days)")
    a.plot(range(24), m, "r-", label="Simulated mean (incl. surge)")
    a.fill_between(range(24), m - 1.96 * s, m + 1.96 * s, color="r", alpha=0.15, label="95% band of one simulated week")
    a.set_title("Arrivals per hour of day (daily average)"); a.set_xlabel("hour"); a.legend(fontsize=8)
    # total wait distribution
    a = ax[1, 2]
    rec = json.load(open(R / "recommended_plan.json"))["capacity"]
    dr, _ = collect(fitted, rec, fitted["surge"], AGEING)
    w_b = pd.concat(dfs)[WAITS].sum(axis=1)
    w_r = pd.concat(dr)[WAITS].sum(axis=1)
    bins = np.linspace(0, 250, 60)
    a.hist(w_b, bins=bins, alpha=0.5, label=f"Baseline (mean {w_b.mean():.0f})")
    a.hist(w_r, bins=bins, alpha=0.5, label=f"Recommended (mean {w_r.mean():.0f})")
    a.set_yscale("log"); a.set_title("Total wait per patient, day-6 surge week"); a.set_xlabel("minutes"); a.legend()
    plt.tight_layout(); plt.savefig(R / "fig_distributions.png", dpi=140); plt.close()


def fig_queues(fitted):
    rec = json.load(open(R / "recommended_plan.json"))["capacity"]
    out = {}
    for name, cap, ag in [("Baseline", BASE_CAPACITY, None), ("Recommended + ageing", rec, AGEING)]:
        for dem, surge in [("typ", None), ("surge", fitted["surge"])]:
            _, qs = collect(fitted, cap, surge, ag, reps=30, monitor=15)
            out[(name, dem)] = pd.concat(qs)
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    colors = {"Baseline": "tab:red", "Recommended + ageing": "tab:green"}
    for (col, row_title, a) in [("doctor_q", "Doctor queue", ax[0, 0]), ("bed_q", "Bed queue", ax[0, 1])]:
        for name in colors:
            q = out[(name, "surge")]
            q = q.assign(hour=(q.t_min // 60).astype(int))
            h = q.groupby("hour")[col].mean()
            a.plot(h.index / 24 + 1, h.values, color=colors[name], label=name)
        a.axvspan(fitted["surge"]["day"] + fitted["surge"]["hour_start"] / 24,
                   fitted["surge"]["day"] + (fitted["surge"]["hour_end"] + 1) / 24, color="orange", alpha=0.25, label="surge window")
        a.set_title(f"{row_title} over the surge week (mean of 30 runs)")
        a.set_xlabel("day"); a.set_ylabel("patients waiting"); a.legend(fontsize=8)
    for (col, title, a) in [("doctor_q", "Mean doctor queue by hour of day (typical week)", ax[1, 0]),
                            ("bed_q", "Mean bed queue by hour of day (typical week)", ax[1, 1])]:
        for name in colors:
            q = out[(name, "typ")]
            h = q.assign(hod=((q.t_min % 1440) // 60).astype(int)).groupby("hod")[col].mean()
            a.plot(h.index, h.values, color=colors[name], marker="o", ms=3, label=name)
        a.set_title(title); a.set_xlabel("hour of day"); a.set_ylabel("patients waiting"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(R / "fig_queues.png", dpi=140); plt.close()


def fig_decision():
    plans = pd.read_csv(R / "plan_ranking.csv")
    rec = json.load(open(R / "recommended_plan.json"))["capacity"]
    base_cost = weekly_resource_cost(BASE_CAPACITY)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    a = ax[0]
    inf = plans[~plans["feasible"]]; fe = plans[plans["feasible"]]
    a.scatter(inf["weekly_resource_cost"] / 1000, inf["surge_mean_wait_total"], c="lightgray", label="fails a target")
    a.scatter(fe["weekly_resource_cost"] / 1000, fe["surge_mean_wait_total"], c="tab:blue", label="meets all targets")
    b = plans[(plans.c_triage == 1) & (plans.c_registration == 1) & (plans.c_doctor == 3) &
              (plans.c_diagnostic == 2) & (plans.c_bed == 8)].iloc[0]
    r = plans[(plans.c_triage == rec["triage"]) & (plans.c_registration == rec["registration"]) &
              (plans.c_doctor == rec["doctor"]) & (plans.c_diagnostic == rec["diagnostic"]) &
              (plans.c_bed == rec["bed"])].iloc[0]
    a.scatter(b.weekly_resource_cost / 1000, b.surge_mean_wait_total, c="red", s=120, marker="s", label="Baseline")
    a.scatter(r.weekly_resource_cost / 1000, r.surge_mean_wait_total, c="green", s=160, marker="*", label="Recommended")
    a.set_xlabel("weekly resource cost (thousand BDT)"); a.set_ylabel("mean total wait, surge week (min)")
    a.set_title("72 resource plans: cost vs waiting"); a.legend(fontsize=8)

    f = pd.read_csv(R / "final_comparison.csv")
    a = ax[1]
    labels = [f"{p}\n{d}" for p, d in zip(f["plan"], f["demand"])]
    labels = [l.replace("Baseline, strict priority", "Base").replace("Baseline + ageing", "Base+age")
               .replace("Recommended plan + ageing", "Recom.").replace("day-6 surge week", "surge")
               .replace("typical week", "typical") for l in labels]
    x = np.arange(len(f))
    a.bar(x, f["weekly_resource_cost"] / 1000, label="resource cost", color="steelblue")
    a.bar(x, f["weekly_wait_cost"] / 1000, bottom=f["weekly_resource_cost"] / 1000, label=f"waiting cost ({WAIT_COST_PER_MIN} BDT/min)", color="salmon")
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=8); a.set_ylabel("thousand BDT per week")
    a.set_title("Weekly cost breakdown"); a.legend(fontsize=8)

    ag = pd.read_csv(R / "ageing_sweep.csv")
    strict = ag.iloc[0]
    chosen = ag[(ag.after_min == AGEING["after"]) & (ag["floor"] == AGEING["floor"])].iloc[0]
    a = ax[2]
    cats = ["Critical", "Urgent", "Non-urgent\n(mean)", "Non-urgent\n(95th pct)", "Non-urgent\n(max)"]
    keys = ["wait_doctor_critical_mean", "wait_doctor_urgent_mean", "wait_doctor_nonurgent_mean",
            "p95_wait_doctor_nonurgent_mean", "max_wait_doctor_nonurgent_mean"]
    x = np.arange(len(cats)); w = 0.38
    a.bar(x - w / 2, [strict[k] for k in keys], w, label="strict priority", color="tab:red")
    a.bar(x + w / 2, [chosen[k] for k in keys], w, label=f"ageing {AGEING['after']} min, floor={AGEING['floor']}", color="tab:green")
    a.set_xticks(x); a.set_xticklabels(cats, fontsize=8); a.set_ylabel("doctor wait (min)")
    a.set_title("Starvation protection, baseline staffing, surge week"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(R / "fig_decision.png", dpi=140); plt.close()


if __name__ == "__main__":
    fitted = load_fitted()
    obs = pd.read_csv(ROOT / "data" / "synthetic_patients.csv", parse_dates=["arrival_datetime"])
    for name, fn in [("fig_distributions", lambda: fig_distributions(fitted, obs)),
                     ("fig_queues", lambda: fig_queues(fitted)),
                     ("fig_decision", fig_decision)]:
        fn(); print("wrote", R / f"{name}.png", flush=True)
