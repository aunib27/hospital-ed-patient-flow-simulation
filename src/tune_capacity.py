"""
src/tune_capacity.py

Justifies the baseline capacity in config.py. Sweeps staffing levels and reports
utilisation and waits for a typical week and for the observed day-6 surge.
Output: results/capacity_sweep.csv

Run:  python src/tune_capacity.py
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from hospital_simulation import simulate, load_fitted
from config import SEED

ROOT = Path(__file__).resolve().parents[1]
REPS = 20

def evaluate(fitted, cap, surge):
    rows = []
    for i in range(REPS):
        df = simulate(fitted, cap, days=7, seed=SEED + 100 + i, surge=surge)
        rows.append({
            "wait_triage": df.wait_triage.mean(), "wait_reg": df.wait_reg.mean(),
            "wait_doctor": df.wait_doctor.mean(), "wait_diag": df.wait_diag.mean(),
            "wait_bed": df.wait_bed.mean(), "max_wait_doctor": df.wait_doctor.max(),
            "doc_util": df.doctor_time.sum() / (7*1440*cap["doctor"]),
            "bed_util": df.bed_time.sum() / (7*1440*cap["bed"]),
        })
    return pd.DataFrame(rows).mean()

if __name__ == "__main__":
    fitted = load_fitted()
    out = []
    for doc, bed, diag in itertools.product([2, 3, 4], [6, 8, 10], [1, 2, 3]):
        cap = {"triage": 1, "registration": 1, "doctor": doc, "diagnostic": diag, "bed": bed}
        for label, surge in [("typical week", None), ("day-6 surge", fitted["surge"])]:
            r = evaluate(fitted, cap, surge)
            out.append({"doctors": doc, "beds": bed, "diagnostic": diag, "demand": label, **r.round(3).to_dict()})
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "results" / "capacity_sweep.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))
