#!/usr/bin/env python3
"""Add another operating clock to a model file from a short probe run at it: another SM clock, or another memory clock
(the run's memory_clock_mhz differs from the model's; 2026-12-04), at any SM clock including the calibration's."""

import argparse
import contextlib
import copy
import datetime
import io
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_model  # noqa: E402
import energy_model as m  # noqa: E402
import energy_predictor  # noqa: E402
import ep_core  # noqa: E402
from energy_predictor import CLOCK_DOMAINS, clock_domain  # noqa: E402

SHORT_PROBES = (
    "compute ffma3", "compute imad", "compute mufu", "L1 ld w4", "L1 ld w16", "shared ld.shared w16",
    "shared st.shared w16", "L2 ld w4", "L2 ld w16", "L2 st w16", "DRAM ld w4", "DRAM ld w16", "DRAM st w16",
)
MIN_PROBES_PER_DOMAIN = 2
MAJORITY = 0.5


def domain_parts(counts, pj, grow=1.0):
    """The model's energy of `counts` per clock domain; the DRAM time events' part times `grow`."""
    parts = dict.fromkeys(CLOCK_DOMAINS, 0.0)
    for event, count in counts.items():
        parts[clock_domain(event)] += count * pj.get(event, 0.0) * (grow if event in m.TIME_EVENTS else 1.0)
    return parts


def time_growth(counts, reference_ns, new_ns, busy):
    """How much longer the DRAM time events ("DRAM busy ns", "DRAM row walk ns") of one access are at the new clock than
    at the reference: the predictor prices them with the kernel's own time, so the fit must grow them the same way
    (2026-12-05; without it a memory clock with 12x longer DRAM time counted the time twice: 810 MHz +15 %)."""
    if reference_ns is None or new_ns is None or not (reference_ns > 0 and new_ns > 0):
        return 1.0
    at = lambda ns: sum(v for e, v in m.add_busy(dict(counts), ns, busy).items() if e in m.TIME_EVENTS)
    old = at(reference_ns)
    return at(new_ns) / old if old > 0 else 1.0


def fit_scales(model_probes, energies, pj, grow=None, mode="weighted", clock=None, cal_clock=None, other_memory=False,
               power_w=None):
    """Fit SM, L2, and DRAM voltage/clock scaling factors against probe energies at the calibration clock. `grow`: per
    probe, how much longer its DRAM time events are at the new clock (time_growth; default 1)."""
    labels = [label for label in model_probes if label in energies and energies[label] > 0 and model_probes[label][1] > 0]
    parts = {}
    for label in labels:
        counts, measured = model_probes[label]
        model = domain_parts(counts, pj)
        total = sum(model.values())
        grown = domain_parts(counts, pj, (grow or {}).get(label, 1.0))
        parts[label] = {d: measured * grown[d] / total if total > 0 else 0.0 for d in CLOCK_DOMAINS}
    missing = []
    for domain in CLOCK_DOMAINS:
        mostly = [l for l in labels if sum(parts[l].values()) > 0 and parts[l][domain] / sum(parts[l].values()) >= MAJORITY]
        if len(mostly) < MIN_PROBES_PER_DOMAIN:
            missing.append(f"{domain} ({len(mostly)} probe{'s' if len(mostly) != 1 else ''})")
    if missing:
        raise SystemExit("too few probes to measure the scale of: " + ", ".join(missing) + f". Probes used: {len(labels)} "
                         "(full-rate rows at the power limit have no energy; check the run with tools/check_run.py, or "
                         "pass --probes all)")
    a = np.array([[parts[l][d] for d in CLOCK_DOMAINS] for l in labels]) / np.array([energies[l] for l in labels])[:, None]
    y = np.ones(len(labels))
    if mode == "ols":
        scales, *_ = np.linalg.lstsq(a, y, rcond=None)
    else:
        from scipy.optimize import least_squares, lsq_linear
        lb = [0.1, 0.1, 0.95 if not other_memory else 0.1]
        ub = [5.0, 5.0, 1.05 if not other_memory else 5.0]
        if clock and cal_clock and clock < cal_clock * 0.99:
            ub[0] = 1.0
            ub[1] = 1.05
        elif clock and cal_clock and clock > cal_clock * 1.01:
            lb[0] = 1.0
            lb[1] = 0.95
        if mode == "bounded":
            scales = lsq_linear(a, y, bounds=(lb, ub)).x
        elif mode == "weighted":
            weights = np.array([math.sqrt(max((power_w or {}).get(l, 10.0), 1.0)) for l in labels])
            weights = weights / np.mean(weights)
            scales = lsq_linear(a * weights[:, None], y * weights, bounds=(lb, ub)).x
        elif mode == "soft_l1":
            x0 = np.clip(lsq_linear(a, y, bounds=(lb, ub)).x, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
            scales = least_squares(lambda s: a @ s - y, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.05).x
        else:
            raise ValueError(f"unknown fit mode: {mode}")
    if not all(s > 0 for s in scales):
        raise SystemExit("a scale came out at or below 0: " + ", ".join(f"{d} {s:.3f}" for d, s in zip(CLOCK_DOMAINS, scales)))
    return dict(zip(CLOCK_DOMAINS, map(float, scales))), labels, a @ scales - 1


def run_memory_clock(prefixes):
    """The median memory clock of the probe rows of these runs (NaN if they do not record it)."""
    clocks = [m.number(row.get("memory_clock_mhz")) for prefix in prefixes for row in ep_core.read_rows(prefix + ".csv")]
    clocks = [c for c in clocks if c > 0]
    return float(np.median(clocks)) if clocks else math.nan


def model_at_clock(data, clock_mhz, memory_mhz=None):
    """Materialize `data` as a standalone single-clock `Model` at `clock_mhz` (and `memory_mhz`) for scoring."""
    model = energy_predictor.Model(data)
    _, pj, baseline = model._at_clock(clock_mhz, memory_mhz)
    plain = copy.deepcopy(data)
    plain.pop("clocks", None)
    for event, entry in plain["events"].items():
        entry["pj"] = pj[event]
    plain["baseline"] = dict(plain["baseline"], **baseline)
    plain["device"] = dict(plain["device"], sm_clock_mhz=clock_mhz)
    if memory_mhz is not None and not math.isnan(memory_mhz):
        plain["device"]["memory_clock_mhz"] = memory_mhz
    return energy_predictor.Model(plain)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the model file (tools/build_model.py)")
    parser.add_argument("--power", required=True, help="probe run(s) at the new clock, comma-separated (prefixes)")
    parser.add_argument("--probes", choices=("all", "short"), default="all", help="all shared probes or the 13 short ones")
    parser.add_argument("--calibration", help="--validate run(s) at the new clock, comma-separated: scores the clock")
    parser.add_argument("--reference", help="probe run(s) at the calibration clock from the same campaign, comma-separated")
    parser.add_argument("--fit", choices=("ols", "bounded", "weighted", "soft_l1"), default="weighted",
                        help="scale fit mode (default weighted; bounded/weighted/soft_l1 constrain SM and DRAM scales "
                             "physically, ols is unconstrained)")
    parser.add_argument("--output", required=True, help="the model file to write (may be --model)")
    args = parser.parse_args()

    with open(args.model) as file:
        data = json.load(file)
    base = energy_predictor.Model(data, args.model)
    power = args.power.split(",")
    with contextlib.redirect_stdout(io.StringIO()) as notes:
        energies, table, new_times = m.probe_energies(power)
    energies = {m.label_of(key): energy for key, energy in energies.items()}
    new_times = {m.label_of(key): float(np.mean(v)) for key, v in new_times.items() if v}
    clock = m.number(table.get("sm_clock_mhz"))
    calibration_clock = float(base.device.get("sm_clock_mhz") or math.nan)
    if not clock > 0:
        raise SystemExit(f"{power[0]}: the run has no SM clock (was the GPU clock-locked, --clock-locked?)")
    if table.get("device") and base.device.get("name") and table["device"] != base.device["name"]:
        raise SystemExit(f"the run is from {table['device']}, the model from {base.device['name']}: one GPU type per model")
    memory = run_memory_clock(power)
    calibration_memory = float(base.device.get("memory_clock_mhz") or math.nan)
    other_memory = not (math.isnan(memory) or math.isnan(calibration_memory)
                        or abs(memory / calibration_memory - 1) <= energy_predictor.EXACT_CLOCK)
    if abs(clock / calibration_clock - 1) <= energy_predictor.CLOCK_TOLERANCE and not other_memory:
        raise SystemExit(f"{clock:.0f} MHz is the model's calibration clock ({calibration_clock:.0f} MHz)")

    busy = float(base.options.get("busy_scale_gbs", 95.0))
    model_probes = {}
    raw_counts, reference_ns = {}, {}
    for p in data.get("probes", []):
        if p.get("counts"):
            counts = dict.fromkeys(m.EVENTS, 0.0)
            counts.update(p["counts"])
            raw_counts[p["label"]] = dict(counts)
            reference_ns[p["label"]] = m.number(p.get("ns_per_access"))
            model_probes[p["label"]] = (m.add_busy(counts, m.number(p.get("ns_per_access")), busy),
                                        m.number(p.get("pj_per_access")))
    if args.probes == "short":
        model_probes = {label: counts for label, counts in model_probes.items() if label in SHORT_PROBES}

    reference = args.reference.split(",") if args.reference else []
    if reference:
        with contextlib.redirect_stdout(io.StringIO()) as reference_notes:
            reference_energies, reference_table, reference_times = m.probe_energies(reference)
        reference_clock = m.number(reference_table.get("sm_clock_mhz"))
        if not abs(reference_clock / calibration_clock - 1) <= energy_predictor.CLOCK_TOLERANCE:
            raise SystemExit(f"{reference[0]}: the reference run is at {reference_clock:.0f} MHz, not at the model's "
                             f"calibration clock ({calibration_clock:.0f} MHz)")
        reference_energies = {m.label_of(key): energy for key, energy in reference_energies.items()}
        model_probes = {label: (counts, reference_energies[label]) for label, (counts, _) in model_probes.items()
                        if label in reference_energies}
        for key, values in reference_times.items():
            if values and m.label_of(key) in reference_ns:
                reference_ns[m.label_of(key)] = float(np.mean(values))

    power_w = {}
    for prefix in power:
        for row in m.probe_rows(prefix):
            pw, bw = m.number(row.get("power_w")), m.number(row.get("baseline_w"))
            if pw > 0 and bw > 0:
                power_w[m.label_of(m.key_of(row))] = max(pw - bw, 1.0)
    grow = {label: time_growth(raw_counts[label], reference_ns.get(label), new_times.get(label), busy)
            for label in model_probes if label in raw_counts}
    scales, labels, errors = fit_scales(model_probes, energies, base.pj, grow, mode=args.fit, clock=clock,
                                        cal_clock=calibration_clock, other_memory=other_memory, power_w=power_w)
    baseline = {k: float(table["baseline"][k]) for k in ("mean_w", "mean_temperature_c", "slope_w_per_c")}
    inherited_slope = not baseline["slope_w_per_c"] > 0
    if inherited_slope:
        baseline["slope_w_per_c"] = float(base.baseline["slope_w_per_c"])

    memory_text = f", memory {memory:.0f} MHz" if other_memory else ""
    print(f"{base.device.get('name')}: {calibration_clock:.0f} MHz model (memory {calibration_memory:.0f} MHz), run "
          f"{', '.join(os.path.basename(p) for p in power)} at {clock:.0f} MHz{memory_text}")
    for line in notes.getvalue().splitlines():
        print("  " + line)
    if reference:
        print(f"  scales against the reference run {', '.join(os.path.basename(p) for p in reference)} at "
              f"{reference_clock:.0f} MHz, not the model file's probe energies")
        for line in reference_notes.getvalue().splitlines():
            print("  " + line)
    fit_note = "" if args.fit == "weighted" else f", fit {args.fit}"
    print(f"  {len(labels)} probes ({args.probes}{fit_note}): " + ", ".join(f"{d} x{scales[d]:.3f}" for d in CLOCK_DOMAINS)
          + f"; median |error| {100 * np.median(np.abs(errors)):.1f} %, largest {100 * np.max(np.abs(errors)):.1f} %")
    if args.fit == "ols" and not other_memory and (
        (clock < calibration_clock * 0.99 and scales["SM"] > 1.02)
        or (clock > calibration_clock * 1.01 and scales["SM"] < 0.98)
        or scales["DRAM"] < 0.93 or scales["DRAM"] > 1.07
    ):
        print(f"  WARNING: unconstrained ols produced unphysical scale(s) at {clock:.0f} MHz vs {calibration_clock:.0f} MHz "
              f"(SM x{scales['SM']:.3f}, DRAM x{scales['DRAM']:.3f}). An SM scale above 1 at a lower clock can be real where the "
              "voltage is already at its floor (RTX 2080 Ti at 900 MHz), but --fit weighted (the default, with physical "
              "bounds) predicted kernels better there too: keep the fit with the lower bias on --calibration")
    for label, error in sorted(zip(labels, errors), key=lambda item: -abs(item[1]))[:5]:
        print(f"    {label:28s} {100 * error:+6.1f} %")
    slope_note = " (the run's sleeps gave no slope: the calibration's)" if inherited_slope else ""
    print(f"  baseline {baseline['mean_w']:.1f} W at {baseline['mean_temperature_c']:.1f} C, slope "
          f"{baseline['slope_w_per_c']:.2f} W/C{slope_note} "
          f"(calibration clock: {base.baseline['mean_w']:.1f} W at {base.baseline['mean_temperature_c']:.1f} C)")
    if args.probes == "short" and len(labels) < len(SHORT_PROBES):
        print(f"  NOTE: {len(SHORT_PROBES) - len(labels)} of the {len(SHORT_PROBES)} probes have no energy in the run: "
              + ", ".join(sorted(set(SHORT_PROBES) - set(labels))))

    key = f"{clock:.0f}@{memory:.0f}" if other_memory else f"{clock:.0f}"

    def same(v, k):
        entry_memory = float(v["memory_clock_mhz"]) if v.get("memory_clock_mhz") is not None else math.nan
        entry_other = not (math.isnan(entry_memory) or math.isnan(calibration_memory)
                           or abs(entry_memory / calibration_memory - 1) <= energy_predictor.EXACT_CLOCK)
        if entry_other != other_memory:
            return False
        tolerance = energy_predictor.EXACT_CLOCK if other_memory else energy_predictor.CLOCK_TOLERANCE
        return abs(float(v.get("sm_clock_mhz", k)) / clock - 1) <= tolerance and (
            not other_memory or abs(entry_memory / memory - 1) <= energy_predictor.EXACT_CLOCK)

    clocks = {k: v for k, v in (data.get("clocks") or {}).items() if not same(v, k)}
    if len(clocks) < len(data.get("clocks") or {}):
        print(f"  replaces the file's entry for {key} MHz")

    entry = {
        "sm_clock_mhz": clock,
        **({"memory_clock_mhz": memory} if other_memory else {}),
        "scales": ep_core.rounded_json(scales),
        "baseline": ep_core.rounded_json(baseline),
        "fit": {"probes": labels, "median_abs_error": ep_core.rounded_json(float(np.median(np.abs(errors))))},
        "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": ([ep_core.source_record(p, ".csv") for p in power]
                    + [ep_core.source_record(p, "_energy_table.json") for p in power]),
    }
    if reference:
        entry["reference"] = ([ep_core.source_record(p, ".csv") for p in reference]
                              + [ep_core.source_record(p, "_energy_table.json") for p in reference])
    clocks[key] = entry
    data["clocks"] = dict(sorted(clocks.items(), key=lambda item: (float(item[1].get("memory_clock_mhz") or 0),
                                                                    float(item[1]["sm_clock_mhz"]))))
    energy_predictor.Model(data)

    if args.calibration:
        with contextlib.redirect_stdout(io.StringIO()):
            uncertainty, lines = build_model.calibrate(model_at_clock(data, clock, memory if other_memory else None),
                                                       args.calibration.split(","), table)
        print("\n".join(lines))
        entry["scores"] = ep_core.rounded_json({
            "dynamic_relative_sd": uncertainty["dynamic_relative_sd"],
            "dynamic_bias": uncertainty["dynamic_bias"],
            "regret_mean": uncertainty["calibration"]["regret_mean"],
            "regret_max": uncertainty["calibration"]["regret_max"],
            "runs": uncertainty["calibration"]["runs"],
        })

    ep_core.write_compact_json(args.output, data)
    print(f"Wrote {args.output} (clocks: {calibration_clock:.0f} calibrated, "
          + ", ".join(data["clocks"]) + " added)")


if __name__ == "__main__":
    main()
