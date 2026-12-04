#!/usr/bin/env python3
"""Scan the DRAM busy event's rate scale (`DRAM busy ns`) across probes and check dependent-load rows."""

import argparse
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as m  # noqa: E402


def clock_ok(difference_pct):
    return math.isnan(difference_pct) or abs(difference_pct) <= 100 * m.CLOCK_TOLERANCE


def chase_fit(power_prefixes):
    """Direct nonlinear cross-check fit on full-rate DRAM pointer-chase rows."""
    from scipy.optimize import curve_fit
    rows = [r for prefix in power_prefixes for r in m.read_rows(prefix + ".csv")
            if r["operation"].startswith("chase") and r["level"] == "DRAM" and r["duty_pct"] == "100"
            and clock_ok(m.number(r.get("clock_difference_pct")))]
    rate = np.array([m.number(r["bandwidth_gbs"]) for r in rows])
    dynamic = np.array([m.number(r["power_w"]) - m.number(r["baseline_w"]) for r in rows])
    keep = np.isfinite(rate) & np.isfinite(dynamic)
    rate, dynamic = rate[keep], dynamic[keep]
    if len(rate) < 4:
        return f"{len(rate)} DRAM chase rows: too few for the cross-check"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, covariance = curve_fit(lambda r, e, f, s: e * r + f * -np.expm1(-r / s),
                                      rate, dynamic, p0=(0.17, 10.0, 100.0), maxfev=20000)
    except RuntimeError:
        return f"{len(rate)} DRAM chase rows ({rate.min():.0f}-{rate.max():.0f} GB/s): no fit"
    sd = np.sqrt(np.diag(covariance))
    text = (f"{len(rate)} DRAM chase rows ({rate.min():.0f}-{rate.max():.0f} GB/s): {1000 * p[0]:.0f} pJ/B + {p[1]:.1f} W "
            f"x (1 - exp(-rate / {p[2]:.0f} GB/s))")
    if not np.all(np.isfinite(sd)) or sd[2] > p[2] or p[2] > rate.max() or p[2] <= 0:
        return text + " - not identifiable from these rows"
    return text + f" (sd of the scale {sd[2]:.0f} GB/s)"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power", required=True, help="probe runs, comma-separated (as for energy_model.py)")
    parser.add_argument("--counters", required=True, help="--profile runs of the probes, comma-separated")
    args = parser.parse_args()
    power, counters = args.power.split(","), args.counters.split(",")
    scale, source, result = m.busy_scale_choice(power, counters)
    print("Probe fit per DRAM busy scale (sum of squared relative errors; * inside the 95 % interval):")
    for value, error in result["scan"]:
        print(f"  {value:7g} GB/s  {error:.4f}" + ("  *" if error <= result["bound"] else ""))
    print(f"  without the event: {result['none']:.4f}")
    print(m.describe_busy_scan(result))
    print(f"build_model.py uses {scale:g} GB/s: {source}")
    print("Cross-check, dependent loads alone: " + chase_fit(power))


if __name__ == "__main__":
    main()
