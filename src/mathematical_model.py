"""
src/mathematical_model.py

FR-03: Mathematical Modeling

Analytical queueing analysis for the ED:
  - M/M/c (Erlang-C) per stage
  - Sakasegawa M/G/c (service is Gamma, not Exponential)
  - Priority M/G/c approximation per triage class
  - Capacity sweep: Wq vs number of doctors

Outputs
-------
results/math_model_stages.csv
results/math_model_priority.csv
results/math_model_sweep.csv
"""
from __future__ import annotations
from math import factorial, sqrt
from pathlib import Path

import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_patients.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE_CAPACITY  # noqa: E402


# ---------- M/M/c (Erlang-C) ----------
def mmc_metrics(lam, mu, c):
    a = lam / mu
    rho = lam / (c * mu)
    if rho >= 1:
        return {"rho": rho, "Pwait": np.nan, "Wq": np.inf, "Lq": np.inf, "W": np.inf}
    s = sum(a**k / factorial(k) for k in range(c))
    last = (a**c / factorial(c)) * (c / (c - a))
    P0 = 1.0 / (s + last)
    Pwait = last * P0
    Wq = Pwait / (c * mu - lam)
    return {"rho": rho, "Pwait": Pwait, "Wq": Wq, "Lq": lam * Wq, "W": Wq + 1.0 / mu}


# ---------- Sakasegawa M/G/c approximation ----------
def sakasegawa(lam, mu, c, Ca2=1.0, Cs2=1.0):
    rho = lam / (c * mu)
    if rho >= 1:
        return {"rho": rho, "Wq": np.inf}
    factor = rho ** (sqrt(2 * (c + 1)) - 1) / (c * (1 - rho))
    Wq = factor * ((Ca2 + Cs2) / 2.0) * (1.0 / mu)
    return {"rho": rho, "Wq": Wq}


# ---------- Priority M/G/c approximation ----------
def priority_mgc(classes, c, pooled_wq):
    """
    classes   : list sorted by priority (highest first), each
                {"class","priority","lambda","ES","ES2"}
    pooled_wq : mean wait of the pooled (class-blind) M/G/c queue, e.g. Sakasegawa.

    Two approximations are reported per class:
      Wq_cobham_c_scaled  : Cobham's M/G/1 non-preemptive formula divided by c (crude).
      Wq_scaled_fifo      : pooled M/G/c wait x (1-rho)/((1-sigma_{k-1})(1-sigma_k)),
                            where sigma = cumulative per-server load. For one class it
                            reduces exactly to the FIFO wait; across classes it
                            redistributes that wait by priority (heuristic).
    """
    num = sum(cl["lambda"] * cl["ES2"] for cl in classes)
    rho_total = sum(x["lambda"] * x["ES"] for x in classes) / c
    rows = []
    for i, cl in enumerate(classes):
        rho_prev = sum(x["lambda"] * x["ES"] for x in classes[:i]) / c
        rho_cum = sum(x["lambda"] * x["ES"] for x in classes[:i + 1]) / c
        if rho_cum < 1:
            wq_cob = num / (2.0 * c * (1 - rho_prev) * (1 - rho_cum))
            wq_sc = pooled_wq * (1 - rho_total) / ((1 - rho_prev) * (1 - rho_cum))
        else:
            wq_cob = wq_sc = np.inf
        rows.append({
            "class": cl["class"], "priority": cl["priority"],
            "lambda_per_min": cl["lambda"], "mean_service_min": cl["ES"],
            "Wq_cobham_c_scaled_min": wq_cob, "Wq_scaled_fifo_min": wq_sc,
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["arrival_datetime"])
    df["triage"] = df["priority"].astype(int)
    df["needs_diag"] = df["needs_diagnostic"].astype(str).str.lower() == "true"

    n_days = df["arrival_datetime"].dt.date.nunique()
    T_min = n_days * 24 * 60
    # Typical-week arrival rate = mean of the fitted hourly rates (surge excluded),
    # so the analytical model and the baseline simulation describe the same demand.
    with open(RESULTS / "fitted_distributions.json") as f:
        rates = np.array(json.load(f)["arrival_rates_per_hour"])
    lam = float(rates.mean()) / 60.0
    lam_all = len(df) / T_min

    print(f"Data: {len(df)} patients over {n_days} days ({T_min:.0f} min)")
    print(f"lambda (typical, surge excluded) = {lam:.4f}/min = {lam * 60:.2f}/hour")
    print(f"lambda (all data, incl. surge)   = {lam_all:.4f}/min = {lam_all * 60:.2f}/hour")
    print(f"Capacity = {BASE_CAPACITY}\n")

    # --- stage-wise analysis ---
    rows = []
    for stage, col in [
        ("doctor", "doctor_service_min"),
        ("triage", "triage_service_min"),
        ("registration", "registration_service_min"),
    ]:
        s = df[col].dropna()
        mean_s = float(s.mean())
        var_s = float(s.var(ddof=1))
        mu = 1.0 / mean_s
        c = BASE_CAPACITY[stage]
        m = mmc_metrics(lam, mu, c)
        sk = sakasegawa(lam, mu, c, Ca2=1.0, Cs2=var_s / mean_s**2)
        rows.append({
            "stage": stage, "c": c,
            "mean_service_min": mean_s, "CV2_service": var_s / mean_s**2,
            "rho": m["rho"], "Pwait_MMc": m["Pwait"],
            "Wq_MMc_min": m["Wq"], "Wq_MGc_min": sk["Wq"],
            "Lq_MMc": m["Lq"],
        })

    diag = df[df["needs_diag"]]
    lam_d = lam * len(diag) / len(df)
    mean_d = float(diag["diagnostic_service_min"].mean())
    var_d = float(diag["diagnostic_service_min"].var(ddof=1))
    c_d = BASE_CAPACITY["diagnostic"]
    m_d = mmc_metrics(lam_d, 1.0 / mean_d, c_d)
    sk_d = sakasegawa(lam_d, 1.0 / mean_d, c_d, Ca2=1.0, Cs2=var_d / mean_d**2)
    rows.append({
        "stage": "diagnostic", "c": c_d,
        "mean_service_min": mean_d, "CV2_service": var_d / mean_d**2,
        "rho": m_d["rho"], "Pwait_MMc": m_d["Pwait"],
        "Wq_MMc_min": m_d["Wq"], "Wq_MGc_min": sk_d["Wq"],
        "Lq_MMc": m_d["Lq"],
    })

    adm = df[df["admission_required"].astype(str).str.lower() == "true"]
    lam_b = lam * len(adm) / len(df)
    mean_b = float(adm["bed_stay_min"].mean())
    cv2_b = float(adm["bed_stay_min"].var(ddof=1)) / mean_b**2
    c_b = BASE_CAPACITY["bed"]
    m_b = mmc_metrics(lam_b, 1.0 / mean_b, c_b)
    sk_b = sakasegawa(lam_b, 1.0 / mean_b, c_b, Ca2=1.0, Cs2=cv2_b)
    rows.append({
        "stage": "bed", "c": c_b, "mean_service_min": mean_b, "CV2_service": cv2_b,
        "rho": m_b["rho"], "Pwait_MMc": m_b["Pwait"],
        "Wq_MMc_min": m_b["Wq"], "Wq_MGc_min": sk_b["Wq"], "Lq_MMc": m_b["Lq"],
    })

    stage_df = pd.DataFrame(rows)
    stage_df.to_csv(RESULTS / "math_model_stages.csv", index=False)
    print("--- Stage-wise M/M/c and Sakasegawa M/G/c ---")
    print(stage_df.to_string(index=False))
    print()

    # --- priority M/G/c for DOCTOR ---
    classes = []
    for t, name in [(1, "Critical"), (2, "Urgent"), (3, "Non-urgent")]:
        sub = df[df["triage"] == t]
        classes.append({
            "class": name, "priority": t,
            "lambda": lam * len(sub) / len(df),
            "ES": float(sub["doctor_service_min"].mean()),
            "ES2": float((sub["doctor_service_min"] ** 2).mean()),
        })

    c_doc = BASE_CAPACITY["doctor"]
    sd = df["doctor_service_min"]
    pooled = sakasegawa(lam, 1.0 / sd.mean(), c_doc, Ca2=1.0, Cs2=sd.var(ddof=1) / sd.mean() ** 2)
    pri = priority_mgc(classes, c_doc, pooled["Wq"])
    pri.to_csv(RESULTS / "math_model_priority.csv", index=False)
    print(f"--- Priority M/G/c approximation (doctor, c={c_doc}) ---")
    print(pri.to_string(index=False))
    print()

    # --- time-varying demand: pointwise-stationary approximation (PSA) ---
    # Apply the M/G/c formula hour by hour with that hour's rate, then average
    # weighted by arrivals. Captures peak hours that one average rate hides.
    mu_d = 1.0 / sd.mean()
    cs2_d = sd.var(ddof=1) / sd.mean() ** 2
    psa = []
    for h in range(24):
        lam_h = rates[h] / 60.0
        r = sakasegawa(lam_h, mu_d, c_doc, Ca2=1.0, Cs2=cs2_d)
        psa.append({"hour": h, "lambda_per_hour": rates[h], "rho": r["rho"], "Wq_min": r["Wq"]})
    psa_df = pd.DataFrame(psa)
    psa_df.to_csv(RESULTS / "math_model_psa.csv", index=False)
    psa_mean = float((psa_df["lambda_per_hour"] * psa_df["Wq_min"]).sum() / psa_df["lambda_per_hour"].sum())
    print(f"--- Time-varying (PSA) doctor wait, c={c_doc}: {psa_mean:.3f} min "
          f"(single average-rate M/G/c: {pooled['Wq']:.3f} min); peak hour rho = {psa_df['rho'].max():.2f}")
    print()

    # --- capacity sweep for DOCTOR ---
    mu_doc = 1.0 / df["doctor_service_min"].mean()
    sweep = []
    for c in [2, 3, 4, 5, 6, 8]:
        m = mmc_metrics(lam, mu_doc, c)
        sweep.append({
            "doctors": c, "rho": m["rho"],
            "Wq_MMc_min": m["Wq"], "W_MMc_min": m["W"],
        })
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(RESULTS / "math_model_sweep.csv", index=False)
    print("--- Doctor capacity sweep (M/M/c) ---")
    print(sweep_df.to_string(index=False))


if __name__ == "__main__":
    main()