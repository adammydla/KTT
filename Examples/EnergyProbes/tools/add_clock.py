#!/usr/bin/env python3
"""Add another SM operating clock to a model file from a short probe run at that clock."""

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


def domain_parts(counts, pj):
    parts = dict.fromkeys(CLOCK_DOMAINS, 0.0)
    for event, count in counts.items():
        parts[clock_domain(event)] += count * pj.get(event, 0.0)
    return parts


def fit_scales(model_probes, energies, pj):
    """Fit SM, L2, and DRAM voltage/clock scaling factors against probe energies at the calibration clock."""
    labels = [label for label in model_probes if label in energies and energies[label] > 0 and model_probes[label][1] > 0]
    parts = {}
    for label in labels:
        counts, measured = model_probes[label]
        model = domain_parts(counts, pj)
        total = sum(model.values())
        parts[label] = {d: measured * model[d] / total if total > 0 else 0.0 for d in CLOCK_DOMAINS}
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
    scales, *_ = np.linalg.lstsq(a, np.ones(len(labels)), rcond=None)
    if not all(s > 0 for s in scales):
        raise SystemExit("a scale came out at or below 0: " + ", ".join(f"{d} {s:.3f}" for d, s in zip(CLOCK_DOMAINS, scales)))
    return dict(zip(CLOCK_DOMAINS, map(float, scales))), labels, a @ scales - 1


def model_at_clock(data, clock_mhz):
    """Materialize `data` as a standalone single-clock `Model` at `clock_mhz` for scoring."""
    model = energy_predictor.Model(data)
    pj, baseline = model.clocks[clock_mhz]
    plain = copy.deepcopy(data)
    plain.pop("clocks", None)
    for event, entry in plain["events"].items():
        entry["pj"] = pj[event]
    plain["baseline"] = dict(plain["baseline"], **baseline)
    plain["device"] = dict(plain["device"], sm_clock_mhz=clock_mhz)
    return energy_predictor.Model(plain)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the model file (tools/build_model.py)")
    parser.add_argument("--power", required=True, help="probe run(s) at the new clock, comma-separated (prefixes)")
    parser.add_argument("--probes", choices=("all", "short"), default="all", help="all shared probes or the 13 short ones")
    parser.add_argument("--calibration", help="--validate run(s) at the new clock, comma-separated: scores the clock")
    parser.add_argument("--reference", help="probe run(s) at the calibration clock from the same campaign, comma-separated")
    parser.add_argument("--output", required=True, help="the model file to write (may be --model)")
    args = parser.parse_args()

    with open(args.model) as file:
        data = json.load(file)
    base = energy_predictor.Model(data, args.model)
    power = args.power.split(",")
    with contextlib.redirect_stdout(io.StringIO()) as notes:
        energies, table, _ = m.probe_energies(power)
    energies = {m.label_of(key): energy for key, energy in energies.items()}
    clock = m.number(table.get("sm_clock_mhz"))
    calibration_clock = float(base.device.get("sm_clock_mhz") or math.nan)
    if not clock > 0:
        raise SystemExit(f"{power[0]}: the run has no SM clock (was the GPU clock-locked, --clock-locked?)")
    if table.get("device") and base.device.get("name") and table["device"] != base.device["name"]:
        raise SystemExit(f"the run is from {table['device']}, the model from {base.device['name']}: one GPU type per model")
    if abs(clock / calibration_clock - 1) <= energy_predictor.CLOCK_TOLERANCE:
        raise SystemExit(f"{clock:.0f} MHz is the model's calibration clock ({calibration_clock:.0f} MHz)")

    busy = float(base.options.get("busy_scale_gbs", 95.0))
    model_probes = {}
    for p in data.get("probes", []):
        if p.get("counts"):
            counts = dict.fromkeys(m.EVENTS, 0.0)
            counts.update(p["counts"])
            model_probes[p["label"]] = (m.add_busy(counts, m.number(p.get("ns_per_access")), busy),
                                        m.number(p.get("pj_per_access")))
    if args.probes == "short":
        model_probes = {label: counts for label, counts in model_probes.items() if label in SHORT_PROBES}

    reference = args.reference.split(",") if args.reference else []
    if reference:
        with contextlib.redirect_stdout(io.StringIO()) as reference_notes:
            reference_energies, reference_table, _ = m.probe_energies(reference)
        reference_clock = m.number(reference_table.get("sm_clock_mhz"))
        if not abs(reference_clock / calibration_clock - 1) <= energy_predictor.CLOCK_TOLERANCE:
            raise SystemExit(f"{reference[0]}: the reference run is at {reference_clock:.0f} MHz, not at the model's "
                             f"calibration clock ({calibration_clock:.0f} MHz)")
        reference_energies = {m.label_of(key): energy for key, energy in reference_energies.items()}
        model_probes = {label: (counts, reference_energies[label]) for label, (counts, _) in model_probes.items()
                        if label in reference_energies}

    scales, labels, errors = fit_scales(model_probes, energies, base.pj)
    baseline = {k: float(table["baseline"][k]) for k in ("mean_w", "mean_temperature_c", "slope_w_per_c")}
    inherited_slope = not baseline["slope_w_per_c"] > 0
    if inherited_slope:
        baseline["slope_w_per_c"] = float(base.baseline["slope_w_per_c"])

    print(f"{base.device.get('name')}: {calibration_clock:.0f} MHz model, run "
          f"{', '.join(os.path.basename(p) for p in power)} at {clock:.0f} MHz")
    for line in notes.getvalue().splitlines():
        print("  " + line)
    if reference:
        print(f"  scales against the reference run {', '.join(os.path.basename(p) for p in reference)} at "
              f"{reference_clock:.0f} MHz, not the model file's probe energies")
        for line in reference_notes.getvalue().splitlines():
            print("  " + line)
    print(f"  {len(labels)} probes ({args.probes}): " + ", ".join(f"{d} x{scales[d]:.3f}" for d in CLOCK_DOMAINS)
          + f"; median |error| {100 * np.median(np.abs(errors)):.1f} %, largest {100 * np.max(np.abs(errors)):.1f} %")
    for label, error in sorted(zip(labels, errors), key=lambda item: -abs(item[1]))[:5]:
        print(f"    {label:28s} {100 * error:+6.1f} %")
    slope_note = " (the run's sleeps gave no slope: the calibration's)" if inherited_slope else ""
    print(f"  baseline {baseline['mean_w']:.1f} W at {baseline['mean_temperature_c']:.1f} C, slope "
          f"{baseline['slope_w_per_c']:.2f} W/C{slope_note} "
          f"(calibration clock: {base.baseline['mean_w']:.1f} W at {base.baseline['mean_temperature_c']:.1f} C)")
    if args.probes == "short" and len(labels) < len(SHORT_PROBES):
        print(f"  NOTE: {len(SHORT_PROBES) - len(labels)} of the {len(SHORT_PROBES)} probes have no energy in the run: "
              + ", ".join(sorted(set(SHORT_PROBES) - set(labels))))

    key = f"{clock:.0f}"
    clocks = {k: v for k, v in (data.get("clocks") or {}).items()
              if abs(float(v.get("sm_clock_mhz", k)) / clock - 1) > energy_predictor.CLOCK_TOLERANCE}
    if len(clocks) < len(data.get("clocks") or {}):
        print(f"  replaces the file's entry for {key} MHz")

    entry = {
        "sm_clock_mhz": clock,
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
    data["clocks"] = dict(sorted(clocks.items(), key=lambda item: float(item[1]["sm_clock_mhz"])))
    energy_predictor.Model(data)

    if args.calibration:
        with contextlib.redirect_stdout(io.StringIO()):
            uncertainty, lines = build_model.calibrate(model_at_clock(data, clock), args.calibration.split(","), table)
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
          + ", ".join(sorted(data["clocks"], key=float)) + " added)")


if __name__ == "__main__":
    main()
