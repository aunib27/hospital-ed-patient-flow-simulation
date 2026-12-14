"""
src/config.py

Single source of truth for settings used by every module (NFR-05: scalability).
To add a department/resource, add a key to BASE_CAPACITY and use it in
hospital_simulation.ED.
"""

SEED = 1041            # last four digits of the student ID
N_REPS = 400           # replications per scenario (minimum 30; 400 needed so heavy-tailed bed waits meet NFR-02)
SIM_DAYS = 7

# Baseline resources (justified in the report; see tune_capacity.py)
BASE_CAPACITY = {
    "triage": 1,
    "registration": 1,
    "doctor": 3,
    "diagnostic": 2,
    "bed": 8,
}

# ---------------------------------------------------------------------------
# Starvation protection (priority ageing), chosen by the sweep in policy_analysis.py:
# a patient waiting `after` minutes is promoted one level, but never above `floor`
# (floor=2 -> aged non-urgent patients rise to "Urgent", never ahead of "Critical").
# ---------------------------------------------------------------------------
AGEING = {"after": 30, "floor": 2}

# ---------------------------------------------------------------------------
# COST ASSUMPTIONS (hypothetical; Bangladeshi taka, BDT). Replace with real hospital
# figures if available - everything downstream recomputes from these numbers.
# Cost per unit per hour of operation (salary + overhead, or bed/equipment cost).
# ---------------------------------------------------------------------------
HOURLY_COST = {
    "triage": 250,        # triage nurse
    "registration": 150,  # registration clerk
    "doctor": 600,        # ED physician
    "diagnostic": 450,    # diagnostic station (technician + equipment time)
    "bed": 100,           # ED observation bed-hour
}
HOURS_PER_WEEK = 168
WAIT_COST_PER_MIN = 10    # BDT per patient-minute of waiting (value of time + clinical risk proxy)
WAIT_COST_SENSITIVITY = [2, 5, 10, 20, 50]

# Management targets used to filter resource plans (assumed, stated in the report).
TARGETS = {
    "typical_mean_total_wait_max": 20.0,    # min, typical week
    "surge_mean_total_wait_max": 40.0,      # min, day-6 surge week
    "critical_doctor_wait_max": 2.0,        # min, both weeks
    "nonurgent_doctor_p95_max": 45.0,       # min, surge week (nobody waits indefinitely)
    "surge_bed_util_max": 0.90,             # headroom so beds do not block the department
    "budget_cap_factor": 1.35,              # weekly resource cost <= 1.35 x baseline
}

# Plans searched (full grid)
PLAN_GRID = {
    "triage": [1, 2],
    "registration": [1, 2],
    "doctor": [3, 4, 5],
    "diagnostic": [2, 3],
    "bed": [8, 10, 12],
}

def weekly_resource_cost(capacity):
    """Weekly cost (BDT) of keeping a capacity plan staffed/available all week."""
    return sum(HOURLY_COST[k] * v for k, v in capacity.items()) * HOURS_PER_WEEK
