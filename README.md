# Hospital ED Simulation  (CSE 413 - Simulation & Modeling Lab)

Simulation-based patient-flow and resource-planning model for the MetroCare General Hospital ED.
Combines a queueing-theory model (M/M/c, Sakasegawa M/G/c, priority approximation) with a
SimPy discrete-event simulation and Monte Carlo replications. Random seed = **1041**.

## 1. Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```
(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)

## 2. Run everything (one command, ~8-9 minutes on one CPU core)
```powershell
py run_all.py                 # all 11 steps
py run_all.py --from 8        # resume from a step (appends to run_log.txt)
py run_all.py --from 1 --to 5 # only some steps
```
Writes everything to `results/` and `run_log.txt`, and ends with an automatic PASS/FAIL checklist
(`src/verify.py`). Expected last line: `29/30 checks passed.`
(The one open check is the triage distribution, see section 6).

## 3. Run steps individually
| Step | Command | Covers |
|---|---|---|
| 1 Data | `py src/data_generator.py` | dataset (>=500 records, 7 days, surge) |
| 2 Analysis | `py src/data_analysis.py` | FR-01, FR-02 |
| 3 Math model | `py src/mathematical_model.py` | FR-03 |
| 4 One run + speed | `py src/hospital_simulation.py` | FR-04, NFR-03 |
| 5 Experiments | `py src/experiments.py` | FR-05, FR-06, FR-07, NFR-02 |
| 6-9 Policy | `py src/policy_analysis.py --stage ageing/search/choose/final` | starvation protection, cost model, FR-09 |
| 10 Figures | `py src/plots.py` | FR-08 |
| 11 Checklist | `py src/verify.py` | automatic requirement checks |
(`py src/tune_capacity.py` is an optional extra sweep that justifies the baseline staffing.)

## 4. Where to change settings
`src/config.py` holds the seed, replications, baseline capacities, ageing rule, **all cost
assumptions**, management targets and the plan grid. Change a cost or target there and re-run
steps 7-11. Add a resource there and in `hospital_simulation.ED` to extend the model (NFR-05).

## 5. Data assumptions (all fictional, no personal information)
- 798 records over 7 days, hourly Poisson arrivals with a daily pattern (peak ~18:00).
- Surge on day 6, 16:00-21:59 (2x arrivals, more critical/urgent cases).
- Triage: Critical 8%, Urgent 32%, Non-urgent 60% (12/38/50% during the surge).
- Gamma service times, limited to fixed minimum and maximum values.
- Bed stay for admitted patients: generated as lognormal, mean 8 h, CV 0.6, then fitted and tested.
- Observed waiting times come from a small event-queue emulator in `data_generator.py`
  (baseline staff, strict priority). They are synthetic, not hospital measurements.

## 6. Method summary
- Patient order: registration -> triage -> doctor -> diagnostic -> bed. All queues use triage priority.
- Arrivals: non-homogeneous Poisson; surge detected from data; Pearson chi-square test.
- Service times and bed stay: Gamma vs Lognormal, chosen by AIC, tested with a
  parametric-bootstrap K-S test (1000 samples).
- Triage time is rejected by the bootstrap test (p = 0.021). Recorded times have a 1-minute
  floor, which neither Gamma nor Lognormal describes. Lognormal is kept as the closer fit.
- Validation: fit on days 1-5; compare service times with days 6-7, and logged waiting
  times with the 95% range of 400 simulated weeks. The ranges are wide, so this is a weak test.

## 7. Key results (seed 1041; 400 replications)
| Mean total wait | Typical week | Day-6 surge week |
|---|---|---|
| Baseline (1 triage, 1 reg, 3 doctors, 2 diagnostic, 8 beds), strict priority | 28.3 min | 74.3 min |
| Recommended (4 doctors, 10 beds + ageing) | 12.1 min | 39.5 min |
| Weekly resource cost | 655,200 -> 789,600 BDT (+20.5%) | |

Cost figures are assumptions (`config.py`), not real hospital data.
