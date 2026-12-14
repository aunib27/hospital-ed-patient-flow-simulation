"""
run_all.py  -  reproduces EVERYTHING in one command.

    python run_all.py                 # full pipeline (about 8-9 minutes on one CPU core)
    python run_all.py --from 6        # resume from step 6 (appends to run_log.txt)
    python run_all.py --from 1 --to 5 # only steps 1..5

Steps:
  1 data_generator      -> data/synthetic_patients.csv      (seed 1041)
  2 data_analysis       -> FR-01, FR-02: statistics, fitted distributions, goodness of fit
  3 mathematical_model  -> FR-03: M/M/c, M/G/c, priority and time-varying queueing model
  4 hospital_simulation -> FR-04: one DES run + NFR-03 timing
  5 experiments         -> FR-05/06/07, NFR-02: replications, validation, scenarios
  6 ageing sweep        -> starvation protection rule
  7 plan search         -> 72 resource plans, cost model
  8 choose plan         -> filter by targets + budget, recommendation
  9 final confirmation  -> 400-replication comparison, cost sensitivity
 10 plots               -> FR-08 figures
 11 verify              -> automatic PASS/FAIL checklist
All console output is also saved to run_log.txt.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PA = "src/policy_analysis.py"
STEPS = [
    (1, "Generate synthetic data", "src/data_generator.py", []),
    (2, "Data analysis + distribution fitting", "src/data_analysis.py", []),
    (3, "Mathematical (queueing) model", "src/mathematical_model.py", []),
    (4, "Single DES run + NFR-03 timing", "src/hospital_simulation.py", []),
    (5, "Monte Carlo experiments, validation, scenarios", "src/experiments.py", []),
    (6, "Policy: priority-ageing sweep", PA, ["--stage", "ageing"]),
    (7, "Policy: resource-plan search (72 plans)", PA, ["--stage", "search"]),
    (8, "Policy: choose plan against targets and budget", PA, ["--stage", "choose"]),
    (9, "Policy: final confirmation + cost sensitivity", PA, ["--stage", "final"]),
    (10, "Figures", "src/plots.py", []),
    (11, "Verification checklist", "src/verify.py", []),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="first", type=int, default=1)
    ap.add_argument("--to", dest="last", type=int, default=len(STEPS))
    a = ap.parse_args()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    failed = False
    t_all = time.time()
    mode = "w" if a.first == 1 else "a"
    with open(ROOT / "run_log.txt", mode, encoding="utf-8") as log:
        def out(text):
            print(text, end="", flush=True)
            log.write(text)
        for n, title, script, args in STEPS:
            if not (a.first <= n <= a.last):
                continue
            out(f"\n{'=' * 70}\nSTEP {n}/{len(STEPS)}: {title}   [{script} {' '.join(args)}]\n{'=' * 70}\n")
            t0 = time.time()
            p = subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, env=env,
                               capture_output=True, text=True, encoding="utf-8")
            out(p.stdout)
            if p.stderr.strip():
                out("\n[stderr]\n" + p.stderr)
            out(f"\n-- finished in {time.time() - t0:.1f}s (exit code {p.returncode})\n")
            if p.returncode != 0:
                failed = True
                if "verify" not in script:
                    out("\nStopped: fix the error above and re-run (use --from N to resume).\n")
                    break
        out(f"\nTotal time this run: {time.time() - t_all:.1f}s\n")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
