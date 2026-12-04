"""Shared NumPy statistical, clock-filtering, and validation-loading helpers for EnergyProbes tools."""

import itertools
import math

import numpy as np

from energy_events import counter, number, read_rows

# Fixed-clock tolerance (2 %, matching ClockTolerance in Common.h) for scoring and calibration.
CLOCK_TOLERANCE = 0.02
PAIR_BINS = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.25), (0.25, float("inf"))]


def load_validation(prefix, table):
    """Load valid primary rows of `prefix_validation.csv` and recompute temperature-adjusted energies."""
    rows = [
        row for row in read_rows(prefix + "_validation.csv")
        if row["valid"] == "1" and "smsp__inst_executed.sum" in row
        and not math.isnan(number(row["dynamic_energy_j"]))
        and counter(row, "smsp__inst_executed.sum") > 0
        and row.get("repeat") in (None, "", "0")
    ]
    if not rows:
        raise SystemExit(f"{prefix}: the validation run has no rows with power and counters")
    slope = number(rows[0].get("baseline_slope_w_per_c"))
    if not slope > 0:
        slope = float(table["baseline"]["slope_w_per_c"])
        print(f"{prefix}: the run's baseline has no temperature model; using the probe run's {slope:.2f} W/C")
    for row in rows:
        base = number(row["baseline_mean_w"]) + slope * (
            number(row["temperature_c"]) - number(row["baseline_temperature_c"])
        )
        row["baseline_w"] = base
        gap = number(row.get("gap_below_baseline_w"))
        gap = 0.0 if math.isnan(gap) else gap
        wall_s, kernel_s = number(row["wall_s"]), number(row["kernel_s"])
        row["dynamic_energy_j"] = (number(row["power_w"]) - base) * wall_s + gap * (wall_s - kernel_s)
        row["energy_j"] = base * kernel_s + row["dynamic_energy_j"]
    return rows


def at_model_clock(rows, clock_mhz=None, clock_fn=None, tolerance=CLOCK_TOLERANCE):
    """Partition `rows` into `(kept, off_clock)` within `tolerance` of `clock_mhz` or `clock_fn(clock)`."""
    if clock_fn is None and math.isnan(number(clock_mhz)):
        return list(rows), []
    kept, off = [], []
    for row in rows:
        clock = number(row.get("sm_clock_mhz"))
        target = clock_fn(clock) if clock_fn is not None else number(clock_mhz)
        on_clock = math.isnan(clock) or math.isnan(target) or abs(clock / target - 1) <= tolerance
        (kept if on_clock else off).append(row)
    return kept, off


def regret(measured, criterion):
    """Relative extra energy of `argmin(criterion)` above `min(measured)`."""
    return float(measured[int(np.argmin(criterion))] / measured.min() - 1)


def spearman(a, b):
    """Spearman rank correlation of `a` and `b` (NaN when `len(a) <= 2`)."""
    if len(a) <= 2:
        return math.nan
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def accumulate_pair_bins(pairs, measured, predicted, constant):
    """Update `{bin: [model_right, time_right, total]}` over all configuration pairs of one kernel."""
    for i, j in itertools.combinations(range(len(measured)), 2):
        diff = max(measured[i], measured[j]) / min(measured[i], measured[j]) - 1
        bucket = next(b for b in PAIR_BINS if b[0] <= diff < b[1])
        pairs[bucket][0] += (measured[i] < measured[j]) == (predicted[i] < predicted[j])
        pairs[bucket][1] += (measured[i] < measured[j]) == (constant[i] < constant[j])
        pairs[bucket][2] += 1
