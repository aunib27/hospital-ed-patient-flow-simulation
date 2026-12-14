"""
src/hospital_simulation.py

FR-04: Discrete-Event Simulation
NFR-03: Computational Efficiency
NFR-04: Reproducibility (via seed)

SimPy DES for the MetroCare ED.
One call = one replication over `days` days.
"""
from __future__ import annotations
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import simpy
from simpy.resources.resource import PriorityRequest, Request

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_patients.csv"
RESULTS = ROOT / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE_CAPACITY, SEED  # noqa: E402

@lru_cache(maxsize=1)
def _load_patients():
    return pd.read_csv(DATA_PATH)


def load_fitted():
    with open(RESULTS / "fitted_distributions.json") as f:
        return json.load(f)


def _sample_service(rng, params):
    if params["distribution"] == "gamma":
        p = params["params"]
        return float(rng.gamma(shape=p["shape"], scale=p["scale"]))
    if params["distribution"] == "lognormal":
        p = params["params"]
        return float(rng.lognormal(mean=np.log(p["scale"]), sigma=p["sigma"]))
    raise ValueError(f"Unknown distribution: {params['distribution']}")


class AgedRequest(PriorityRequest):
    """
    PriorityRequest that keeps its ORIGINAL queue-entry time when re-issued at a higher
    priority, so a promoted patient is ahead of anyone who arrived later at that level.
    (Standard PriorityRequest stamps env.now, which would send promoted patients to the back.)
    """
    def __init__(self, resource, priority, time):
        self.priority = priority
        self.preempt = False
        self.time = time
        self.key = (priority, time, True)
        Request.__init__(self, resource)       # skip PriorityRequest.__init__ on purpose


class ED:
    def __init__(self, env, fitted, capacity, triage_rule, ageing=None):
        """ageing: None (strict priority) or {"after": minutes, "floor": best priority reachable}."""
        self.env = env
        self.ageing = ageing
        self.fitted = fitted
        self.triage_rule = triage_rule
        self.triage_res = simpy.PriorityResource(env, capacity=capacity["triage"])
        self.reg_res    = simpy.PriorityResource(env, capacity=capacity["registration"])
        self.doctor_res = simpy.PriorityResource(env, capacity=capacity["doctor"])
        self.diag_res   = simpy.PriorityResource(env, capacity=capacity["diagnostic"])
        self.bed_res    = simpy.PriorityResource(env, capacity=capacity["bed"])
        self.records = []

    def monitor(self, interval, horizon):
        """Sample queue lengths / busy servers every `interval` minutes (FR-08)."""
        self.queue_log = []
        while self.env.now <= horizon:
            self.queue_log.append({
                "t_min": self.env.now,
                "triage_q": len(self.triage_res.queue), "triage_busy": self.triage_res.count,
                "reg_q": len(self.reg_res.queue), "reg_busy": self.reg_res.count,
                "doctor_q": len(self.doctor_res.queue), "doctor_busy": self.doctor_res.count,
                "diag_q": len(self.diag_res.queue), "diag_busy": self.diag_res.count,
                "bed_q": len(self.bed_res.queue), "bed_busy": self.bed_res.count,
            })
            yield self.env.timeout(interval)

    def _seize(self, res, pri):
        """
        Generator: acquire `res` at priority `pri`. With ageing, every `after` minutes spent
        waiting the patient is promoted one level (never better than `floor`) - this is the
        starvation protection. Returns the granted request; caller must release it.
        """
        t0 = self.env.now
        cur = pri
        while True:
            req = AgedRequest(res, cur, t0)
            if self.ageing is None or cur <= self.ageing["floor"]:
                yield req
                return req
            timer = self.env.timeout(self.ageing["after"])
            fired = yield req | timer
            if req in fired:
                return req
            req.cancel()
            cur -= 1

    def patient(self, pid, arrival, triage, needs_diag, admit, rng):
        env = self.env
        pri = self.triage_rule(triage)
        service = self.fitted["service"]

        t_triage = _sample_service(rng, service["triage"])
        t_reg    = _sample_service(rng, service["registration"])
        t_doctor = _sample_service(rng, service["doctor"])
        t_diag   = _sample_service(rng, service["diagnostic"]) if needs_diag else 0.0
        t_bed    = _sample_service(rng, service["bed"]) if admit else 0.0

        yield env.timeout(max(0.0, arrival - env.now))
        arrival_actual = env.now

        req = yield from self._seize(self.reg_res, pri)
        reg_start = env.now
        yield env.timeout(t_reg)
        self.reg_res.release(req)
        wait_reg = reg_start - arrival_actual
        reg_end = env.now

        req = yield from self._seize(self.triage_res, pri)
        triage_start = env.now
        yield env.timeout(t_triage)
        self.triage_res.release(req)
        wait_triage = triage_start - reg_end
        triage_end = env.now

        req = yield from self._seize(self.doctor_res, pri)
        doctor_start = env.now
        yield env.timeout(t_doctor)
        self.doctor_res.release(req)
        wait_doctor = doctor_start - triage_end
        doctor_end = env.now

        wait_diag = 0.0
        if needs_diag:
            req = yield from self._seize(self.diag_res, pri)
            diag_start = env.now
            yield env.timeout(t_diag)
            self.diag_res.release(req)
            wait_diag = diag_start - doctor_end
            diag_end = env.now
        else:
            diag_end = doctor_end

        wait_bed = 0.0
        if admit:
            req = yield from self._seize(self.bed_res, pri)
            bed_start = env.now
            yield env.timeout(t_bed)
            self.bed_res.release(req)
            wait_bed = bed_start - diag_end

        self.records.append({
            "patient_id": pid, "arrival": arrival_actual,
            "triage": triage, "priority_used": pri,
            "needs_diag": needs_diag, "admit": admit,
            "triage_time": t_triage, "reg_time": t_reg,
            "doctor_time": t_doctor, "diag_time": t_diag, "bed_time": t_bed,
            "wait_triage": wait_triage, "wait_reg": wait_reg,
            "wait_doctor": wait_doctor, "wait_diag": wait_diag, "wait_bed": wait_bed,
            "total_los": env.now - arrival_actual,
        })

def _build_poisson_arrivals(fitted, days, multiplier, rng, df_data, surge=None, verbose=False):
    """
    Non-homogeneous Poisson arrivals: hour-of-day rates (fitted WITHOUT the surge),
    scaled by `multiplier`. If `surge` is given (dict with day, hour_start, hour_end,
    multiplier; day is 1-based) the rate in that window is multiplied again, and
    patient attributes in the window are resampled from the observed surge-window
    patients (higher share of critical/urgent cases).
    """
    tri = df_data["priority"].to_numpy()
    diag_flags = (df_data["needs_diagnostic"].astype(str).str.lower() == "true").to_numpy()
    admit_flags = (df_data["admission_required"].astype(str).str.lower() == "true").to_numpy()
    rates = np.array(fitted["arrival_rates_per_hour"]) * multiplier

    surge_idx = None
    if surge:
        m = ((df_data["day_number"] == surge["day"]) &
             df_data["hour"].between(surge["hour_start"], surge["hour_end"]))
        surge_idx = np.flatnonzero(m.to_numpy())

    arrivals = []
    for day in range(days):
        for hour in range(24):
            lam = max(0.01, rates[hour])
            use_surge_pool = False
            if surge and day + 1 == surge["day"] and surge["hour_start"] <= hour <= surge["hour_end"]:
                lam *= surge["multiplier"]
                use_surge_pool = len(surge_idx) > 0
            n = int(rng.poisson(lam))
            for _ in range(n):
                t = day * 24 * 60 + hour * 60 + rng.uniform(0, 60)
                idx = int(rng.choice(surge_idx)) if use_surge_pool else int(rng.integers(0, len(tri)))
                arrivals.append((t, int(tri[idx]),
                                 bool(diag_flags[idx]), bool(admit_flags[idx])))
    arrivals.sort(key=lambda x: x[0])
    if arrivals and verbose:
        print(f"  [arrivals] n={len(arrivals)}  first={arrivals[0][0]:.1f} min  "
              f"last={arrivals[-1][0]:.1f} min  (horizon = {days*24*60} min)")
    return arrivals

def simulate(fitted, capacity, days, seed, triage_rule=None,
             arrival_multiplier=1.0, empirical_arrivals=None, surge=None,
             ageing=None, monitor=None, verbose=False):
    """
    Run ONE replication.

    triage_rule:      function triage->priority. Default identity (1<2<3).
    arrival_multiplier: 1.0 baseline, 1.3 = 30% surge.
    surge:            None (typical week) or fitted["surge"] to replay the observed surge.
    ageing:           None (strict priority) or {"after": minutes, "floor": 1} (starvation protection).
    monitor:          None or sampling interval (min); queue log is returned in df.attrs["queue_log"].
    empirical_arrivals: optional list of (arrival_min, triage, needs_diag, admit)
                        to override Poisson sampling (used for validation).
    """
    rng = np.random.default_rng(seed)
    if triage_rule is None:
        triage_rule = lambda t: t
    env = simpy.Environment()
    ed = ED(env, fitted, capacity, triage_rule, ageing=ageing)
    if monitor:
        env.process(ed.monitor(monitor, days * 24 * 60))

    if empirical_arrivals is None:
        df_data = _load_patients()
        arrivals = _build_poisson_arrivals(fitted, days, arrival_multiplier, rng, df_data,
                                          surge=surge, verbose=verbose)
    else:
        arrivals = list(empirical_arrivals)

    for i, (t, tri, diag, adm) in enumerate(arrivals):
        env.process(ed.patient(f"P{i+1:05d}", t, tri, diag, adm, rng))

    env.run(until=(days + 2) * 24 * 60)
    out = pd.DataFrame(ed.records)
    if monitor:
        out.attrs["queue_log"] = pd.DataFrame(ed.queue_log)
    return out


if __name__ == "__main__":
    fitted = load_fitted()
    capacity = BASE_CAPACITY

    print("Running one 7-day replication...")
    t0 = time.time()
    df = simulate(fitted, capacity, days=7, seed=SEED, verbose=True)
    elapsed = time.time() - t0

    print(f"\nPatients: {len(df)}")
    print(f"Elapsed:  {elapsed:.2f}s")

    print("\n--- Simulated service times (min) ---")
    for col in ["triage_time", "reg_time", "doctor_time", "diag_time", "bed_time"]:
        s = df[df[col] > 0][col]
        if len(s):
            print(f"  {col:12s} n={len(s):4d} mean={s.mean():7.2f}  std={s.std():6.2f}")

    print("\n--- Wait times (min) ---")
    for col in ["wait_triage", "wait_reg", "wait_doctor", "wait_diag", "wait_bed", "total_los"]:
        s = df[col].dropna()
        print(f"  {col:12s} mean={s.mean():7.2f}  p95={s.quantile(0.95):8.2f}  max={s.max():8.2f}")

    print("\n--- Doctor wait by triage (min) ---")
    for t, name in [(1, "Critical"), (2, "Urgent"), (3, "Non-urgent")]:
        sub = df[df["triage"] == t]["wait_doctor"]
        print(f"  {name:12s} n={len(sub):4d} mean={sub.mean():6.2f}  max={sub.max():8.2f}")

    df.to_csv(RESULTS / "sim_baseline_single.csv", index=False)
    print(f"\nSaved {RESULTS / 'sim_baseline_single.csv'}")

    # NFR-03 timing check (approximate 10,000 patients)
    print("\nNFR-03: ~10,000-patient timing check...")
    t0 = time.time()
    df_big = simulate(fitted, capacity, days=97, seed=2024)
    elapsed_big = time.time() - t0
    print(f"  {len(df_big)} patients in {elapsed_big:.2f}s")
    print("  NFR-03 PASS" if elapsed_big < 60 else "  NFR-03 FAIL")