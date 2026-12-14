"""
Synthetic patient-data generator for the MetroCare General Hospital ED project.

All records are fictional and contain no personally identifiable information.
Replace RANDOM_SEED with the last four digits of your student ID before final runs.
"""
import heapq
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 1041  # Last four digits of the student's ID, as required
START_DATE = "2026-01-05"
DAYS = 7
TARGET_MINIMUM_RECORDS = 500

def hourly_arrival_rate(hour: int, day_number: int) -> float:
    """Expected arrivals/hour: lower overnight, higher daytime/evening."""
    hour_rates = {
        0: 2.0, 1: 1.7, 2: 1.5, 3: 1.4, 4: 1.5, 5: 1.8,
        6: 2.5, 7: 3.5, 8: 4.8, 9: 5.8, 10: 6.2, 11: 6.0,
        12: 5.7, 13: 5.5, 14: 5.6, 15: 6.0, 16: 6.7, 17: 7.2,
        18: 7.5, 19: 7.0, 20: 6.0, 21: 4.8, 22: 3.5, 23: 2.7
    }
    day_factor = 1.0 if day_number < 5 else 1.08
    rate = hour_rates[hour] * day_factor

    # Deliberate unusual surge: day 5, 16:00–21:59, 2.0x expected demand.
    if day_number == 5 and 16 <= hour <= 21:
        rate *= 2.0
    return rate

BED_MEAN_MIN, BED_CV = 8 * 60, 0.6          # generating assumption for admitted patients
STAFF_ON_DUTY = {"registration": 1, "triage": 1, "doctor": 3, "diagnostic": 2, "bed": 8}
STAGES = [("registration", "registration_service_min"), ("triage", "triage_service_min"),
          ("doctor", "doctor_service_min"), ("diagnostic", "diagnostic_service_min"),
          ("bed", "bed_stay_min")]

def add_bed_stay_and_waits(df: pd.DataFrame) -> pd.DataFrame:
    """Add bed-stay durations and the waiting time each patient would have logged.

    A separate random stream keeps the other columns unchanged. Waits come from a
    small event-queue emulator of the current practice (registration -> triage ->
    doctor -> diagnostic -> bed, strict triage priority), written independently of
    the SimPy model. They are synthetic, not real hospital measurements.
    """
    rng = np.random.default_rng([RANDOM_SEED, 1])
    s2 = np.log(1 + BED_CV ** 2)
    stay = rng.lognormal(np.log(BED_MEAN_MIN) - s2 / 2, np.sqrt(s2), len(df))
    df["bed_stay_min"] = np.where(df["admission_required"], stay, 0.0).round(2)
    arrival = ((df["arrival_datetime"] - pd.Timestamp(START_DATE)).dt.total_seconds() / 60).to_numpy()
    service = [df[col].to_numpy() for _, col in STAGES]
    priority = df["priority"].to_numpy()
    free = [STAFF_ON_DUTY[name] for name, _ in STAGES]
    queues = [[] for _ in STAGES]
    waits = np.zeros((len(df), len(STAGES)))
    events = [(t, i, 0, i) for i, t in enumerate(arrival)]   # (time, order, stage finished+1, patient)
    heapq.heapify(events)
    order = len(df)

    def start(k, i, now, joined):
        nonlocal order
        free[k] -= 1
        waits[i, k] = now - joined
        order += 1
        heapq.heappush(events, (now + service[k][i], order, k + 1, i))

    def join(k, i, now):
        while k < len(STAGES) and service[k][i] <= 0:        # stage not needed
            k += 1
        if k == len(STAGES):
            return
        if free[k] > 0:
            start(k, i, now, now)
        else:
            heapq.heappush(queues[k], (priority[i], now, i))

    while events:
        now, _, done, i = heapq.heappop(events)
        if done > 0:
            free[done - 1] += 1
            if queues[done - 1]:
                _, joined, j = heapq.heappop(queues[done - 1])
                start(done - 1, j, now, joined)
        join(done, i, now)

    for k, (name, _) in enumerate(STAGES):
        df[f"wait_{name}_obs_min"] = waits[:, k].round(2)
    return df

def generate_dataset(output_path: str | Path | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    start = pd.Timestamp(START_DATE)
    records = []
    patient_number = 1

    for day in range(DAYS):
        for hour in range(24):
            count = rng.poisson(hourly_arrival_rate(hour, day))
            for _ in range(count):
                minute = int(rng.integers(0, 60))
                second = int(rng.integers(0, 60))
                arrival = start + pd.Timedelta(days=day, hours=hour,
                                               minutes=minute, seconds=second)

                # Triage mix: a small critical group, with more urgent cases during surge.
                critical_p = 0.08
                urgent_p = 0.32
                if day == 5 and 16 <= hour <= 21:
                    critical_p, urgent_p = 0.12, 0.38
                triage = rng.choice(
                    ["Critical", "Urgent", "Non-urgent"],
                    p=[critical_p, urgent_p, 1 - critical_p - urgent_p]
                )

                # Service durations are positive and right-skewed (Gamma-generated).
                registration = float(np.clip(rng.gamma(shape=2.5, scale=2.0), 1, 15))
                triage_minutes = float(np.clip(rng.gamma(shape=2.2, scale=2.0), 1, 18))

                doctor_params = {
                    "Critical": (5.0, 5.0),       # mean 25 min
                    "Urgent": (4.0, 5.0),         # mean 20 min
                    "Non-urgent": (3.0, 5.0),     # mean 15 min
                }
                shape, scale = doctor_params[triage]
                doctor_minutes = float(np.clip(rng.gamma(shape, scale), 3, 90))

                diagnostic_probability = {
                    "Critical": 0.85, "Urgent": 0.60, "Non-urgent": 0.25
                }[triage]
                needs_diagnostic = bool(rng.random() < diagnostic_probability)
                diagnostic_minutes = (
                    float(np.clip(rng.gamma(3.0, 8.0), 5, 90))
                    if needs_diagnostic else 0.0
                )

                admission_probability = {
                    "Critical": 0.70, "Urgent": 0.30, "Non-urgent": 0.05
                }[triage]
                admission_required = bool(rng.random() < admission_probability)

                records.append({
                    "patient_id": f"P{patient_number:04d}",
                    "arrival_datetime": arrival,
                    "day_number": day + 1,
                    "hour": hour,
                    "triage_level": triage,
                    "priority": {"Critical": 1, "Urgent": 2, "Non-urgent": 3}[triage],
                    "registration_service_min": round(registration, 2),
                    "triage_service_min": round(triage_minutes, 2),
                    "doctor_service_min": round(doctor_minutes, 2),
                    "needs_diagnostic": needs_diagnostic,
                    "diagnostic_service_min": round(diagnostic_minutes, 2),
                    "admission_required": admission_required,
                })
                patient_number += 1

    df = pd.DataFrame(records).sort_values("arrival_datetime").reset_index(drop=True)
    if len(df) < TARGET_MINIMUM_RECORDS:
        raise RuntimeError(
            f"Generated only {len(df)} records; increase arrival rates or change the seed."
        )

    # Reassign IDs after sorting to keep the file tidy and sequential.
    df["patient_id"] = [f"P{i:04d}" for i in range(1, len(df) + 1)]

    df = add_bed_stay_and_waits(df)

    if output_path is None:
        output_path = Path(__file__).resolve().parents[1] / "data" / "synthetic_patients.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    return df

if __name__ == "__main__":
    data = generate_dataset()
    print(f"Dataset created: {len(data)} patient records")
    print(f"Date range: {data['arrival_datetime'].min()} to {data['arrival_datetime'].max()}")
    print(f"Saved to: {Path(__file__).resolve().parents[1] / 'data' / 'synthetic_patients.csv'}")
