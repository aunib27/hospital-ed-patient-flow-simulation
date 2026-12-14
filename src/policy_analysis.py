"""
src/policy_analysis.py

FR-09 Decision support:  starvation protection (ageing), cost model, resource-plan search.

Stages (each writes CSVs to results/, can be run separately):
  ageing : sweep ageing rules on the day-6 surge week          -> ageing_sweep.csv
  search : evaluate every resource plan in PLAN_GRID           -> plan_search.csv
  choose : filter by TARGETS + budget, pick cheapest feasible  -> recommended_plan.json, plan_ranking.csv
  final  : 400-replication confirmation + CIs + cost summary   -> final_comparison.csv, cost_sensitivity.csv

Usage:  python src/policy_analysis.py            (all stages, ~5 min)
        python src/policy_analysis.py --stage search
"""
from __future__ import annotations
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from hospital_simulation import simulate, load_fitted
from config import (SEED, N_REPS, BASE_CAPACITY, AGEING, WAIT_COST_PER_MIN,
                    WAIT_COST_SENSITIVITY, TARGETS, PLAN_GRID, weekly_resource_cost)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCREEN_REPS = 30                       # screening replications per plan and demand (>= 30)
WAIT_COLS = ["wait_triage", "wait_reg", "wait_doctor", "wait_diag", "wait_bed"]


def one_rep(fitted, capacity, seed, surge, ageing):
    df = simulate(fitted, capacity, days=7, seed=seed, surge=surge, ageing=ageing)
    non = df[df["triage"] == 3]["wait_doctor"]
    crit = df[df["triage"] == 1]["wait_doctor"]
    urg = df[df["triage"] == 2]["wait_doctor"]
    return {
        "n_patients": len(df),
        "mean_wait_total": df[WAIT_COLS].sum(axis=1).mean(),
        "mean_wait_doctor": df["wait_doctor"].mean(),
        "wait_doctor_critical": crit.mean(), "wait_doctor_urgent": urg.mean(),
        "wait_doctor_nonurgent": non.mean(),
        "p95_wait_doctor_nonurgent": non.quantile(0.95),
        "max_wait_doctor_nonurgent": non.max(),
        "doctor_util": df["doctor_time"].sum() / (7 * 1440 * capacity["doctor"]),
        "bed_util": df["bed_time"].sum() / (7 * 1440 * capacity["bed"]),
    }


def evaluate(fitted, capacity, surge, ageing, reps, seed0):
    rows = [one_rep(fitted, capacity, seed0 + i, surge, ageing) for i in range(reps)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ stage: ageing
def stage_ageing():
    fitted = load_fitted()
    rules = [("strict priority (no ageing)", None)]
    for after in (15, 30, 60):
        for floor in (1, 2):
            rules.append((f"ageing after {after} min, floor={floor}", {"after": after, "floor": floor}))
    out = []
    for name, rule in rules:
        r = evaluate(fitted, BASE_CAPACITY, fitted["surge"], rule, 100, SEED + 500)
        out.append({"rule": name, "after_min": rule["after"] if rule else np.nan,
                    "floor": rule["floor"] if rule else np.nan,
                    **{f"{c}_mean": r[c].mean() for c in
                       ["wait_doctor_critical", "wait_doctor_urgent", "wait_doctor_nonurgent",
                        "p95_wait_doctor_nonurgent", "max_wait_doctor_nonurgent"]}})
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "ageing_sweep.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(2).to_string(index=False))


# ------------------------------------------------------------------ stage: search
def all_plans():
    keys = list(PLAN_GRID)
    for vals in itertools.product(*[PLAN_GRID[k] for k in keys]):
        yield dict(zip(keys, vals))


def stage_search():
    fitted = load_fitted()
    rows = []
    plans = list(all_plans())
    for k, cap in enumerate(plans, 1):
        row = {**{f"c_{key}": v for key, v in cap.items()},
               "weekly_resource_cost": weekly_resource_cost(cap)}
        for label, surge in [("typ", None), ("surge", fitted["surge"])]:
            r = evaluate(fitted, cap, surge, AGEING, SCREEN_REPS, SEED + 700)
            for c in r.columns:
                row[f"{label}_{c}"] = r[c].mean()
        rows.append(row)
        if k % 12 == 0:
            print(f"  evaluated {k}/{len(plans)} plans", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "plan_search.csv", index=False)
    print(f"saved plan_search.csv ({len(res)} plans)")


# ------------------------------------------------------------------ stage: choose
def add_costs(res, wait_cost=WAIT_COST_PER_MIN):
    res = res.copy()
    for label in ("typ", "surge"):
        res[f"{label}_wait_cost"] = res[f"{label}_mean_wait_total"] * res[f"{label}_n_patients"] * wait_cost
        res[f"{label}_total_cost"] = res["weekly_resource_cost"] + res[f"{label}_wait_cost"]
    return res


def stage_choose():
    res = add_costs(pd.read_csv(RESULTS / "plan_search.csv"))
    base_cost = weekly_resource_cost(BASE_CAPACITY)
    T = TARGETS
    res["ok_typ_wait"] = res["typ_mean_wait_total"] <= T["typical_mean_total_wait_max"]
    res["ok_surge_wait"] = res["surge_mean_total_wait"] <= T["surge_mean_total_wait_max"] if "surge_mean_total_wait" in res else res["surge_mean_wait_total"] <= T["surge_mean_total_wait_max"]
    res["ok_critical"] = (res["typ_wait_doctor_critical"] <= T["critical_doctor_wait_max"]) & \
                         (res["surge_wait_doctor_critical"] <= T["critical_doctor_wait_max"])
    res["ok_starvation"] = res["surge_p95_wait_doctor_nonurgent"] <= T["nonurgent_doctor_p95_max"]
    res["ok_beds"] = res["surge_bed_util"] <= T["surge_bed_util_max"]
    res["ok_budget"] = res["weekly_resource_cost"] <= T["budget_cap_factor"] * base_cost
    res["feasible"] = res[[c for c in res.columns if c.startswith("ok_")]].all(axis=1)
    res["cost_vs_baseline_pct"] = (res["weekly_resource_cost"] / base_cost - 1) * 100
    res = res.sort_values(["feasible", "typ_total_cost"], ascending=[False, True])
    res.to_csv(RESULTS / "plan_ranking.csv", index=False)

    feas = res[res["feasible"]]
    print(f"{len(feas)} of {len(res)} plans meet every target (baseline weekly cost {base_cost:,.0f} BDT).")
    cols = ["c_triage", "c_registration", "c_doctor", "c_diagnostic", "c_bed", "weekly_resource_cost",
            "cost_vs_baseline_pct", "typ_mean_wait_total", "surge_mean_wait_total",
            "surge_p95_wait_doctor_nonurgent", "surge_bed_util", "typ_total_cost"]
    pd.set_option("display.width", 250)
    if len(feas) == 0:
        print("No plan meets all targets. Closest by number of targets met:")
        okc = [c for c in res.columns if c.startswith("ok_") and c != "feasible"]
        res["n_ok"] = res[okc].sum(axis=1)
        print(res.sort_values(["n_ok", "typ_total_cost"], ascending=[False, True]).head(8)[cols + ["n_ok"]].round(2).to_string(index=False))
        return
    print("Top feasible plans (cheapest total typical-week cost first):")
    print(feas.head(8)[cols].round(2).to_string(index=False))
    best = feas.iloc[0]
    rec = {k.replace("c_", ""): int(best[k]) for k in best.index if k.startswith("c_")}
    json.dump({"capacity": rec, "ageing": AGEING}, open(RESULTS / "recommended_plan.json", "w"), indent=2)
    print("\nRECOMMENDED:", rec)


# ------------------------------------------------------------------ stage: final
def summarize(r):
    out = {}
    for c in r.columns:
        x = r[c].to_numpy(float)
        out[f"{c}"] = x.mean()
        out[f"{c}_ci95"] = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return out


def stage_final():
    fitted = load_fitted()
    rec = json.load(open(RESULTS / "recommended_plan.json"))["capacity"]
    configs = [("Baseline, strict priority", BASE_CAPACITY, None),
               ("Baseline + ageing", BASE_CAPACITY, AGEING),
               ("Recommended plan + ageing", rec, AGEING)]
    rows = []
    for name, cap, ag in configs:
        for label, surge in [("typical week", None), ("day-6 surge week", fitted["surge"])]:
            r = evaluate(fitted, cap, surge, ag, N_REPS, SEED + 900)
            s = summarize(r)
            wc = s["mean_wait_total"] * s["n_patients"] * WAIT_COST_PER_MIN
            rows.append({"plan": name, "demand": label,
                         "weekly_resource_cost": weekly_resource_cost(cap),
                         "weekly_wait_cost": wc,
                         "weekly_total_cost": weekly_resource_cost(cap) + wc, **s})
    fin = pd.DataFrame(rows)
    fin.to_csv(RESULTS / "final_comparison.csv", index=False)
    show = ["plan", "demand", "weekly_resource_cost", "weekly_wait_cost", "weekly_total_cost",
            "mean_wait_total", "mean_wait_total_ci95", "wait_doctor_critical", "wait_doctor_urgent",
            "wait_doctor_nonurgent", "p95_wait_doctor_nonurgent", "max_wait_doctor_nonurgent", "bed_util"]
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(fin[show].round(2).to_string(index=False))
    ratio = (fin["mean_wait_total_ci95"] / fin["mean_wait_total"] * 100)
    print(f"\nNFR-02 on total wait: worst CI half-width ratio = {ratio.max():.2f}% (target <= 10%)")

    # sensitivity of the cost-optimal plan to the (uncertain) waiting-cost assumption
    srch = pd.read_csv(RESULTS / "plan_search.csv")
    sens = []
    for w in WAIT_COST_SENSITIVITY:
        c = add_costs(srch, w)
        for label in ("typ", "surge"):
            b = c.sort_values(f"{label}_total_cost").iloc[0]
            sens.append({"wait_cost_bdt_per_min": w, "demand": label,
                         "cheapest_plan": f"tri{int(b.c_triage)}/reg{int(b.c_registration)}/doc{int(b.c_doctor)}"
                                          f"/diag{int(b.c_diagnostic)}/bed{int(b.c_bed)}",
                         "total_cost": b[f"{label}_total_cost"]})
    sens = pd.DataFrame(sens)
    sens.to_csv(RESULTS / "cost_sensitivity.csv", index=False)
    print("\nCost-optimal plan vs waiting-cost assumption (no target filter):")
    print(sens.round(0).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "ageing", "search", "choose", "final"])
    a = ap.parse_args()
    stages = {"ageing": stage_ageing, "search": stage_search, "choose": stage_choose, "final": stage_final}
    for name in (stages if a.stage == "all" else [a.stage]):
        print(f"\n=== stage: {name} ===", flush=True)
        stages[name]()
