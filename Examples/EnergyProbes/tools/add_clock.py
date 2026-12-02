#!/usr/bin/env python3
"""Add another SM clock to a model file, from a short probe run at that clock (no counter run, no refit).

    ./EnergyProbesCuda $G --only global,compute,shared --output Clk1350     # GPU locked at 1350 MHz, about 17 min
    python3 tools/add_clock.py --model models/rtx3090.model.json --power Clk1350 --output rtx3090.model.json
    (optional: --calibration Clk1350Val, a --validate run at that clock, to score the clock)

Why this works (RTX 3090, 900-1800 MHz, handoff/clock_sweep_2026-11-19):
  - event counts per access do not change with the clock (median difference <= 0.5 %), so the model's counts serve;
  - the energy per event changes with the voltage, by domain: SM work (instructions, L1, shared memory, constant cache)
    x0.92 at 900 MHz, x1.2 at 1500, x1.8 at 1800; the L2 has a clock of its own and changes less; DRAM sectors cost the
    same at every clock (fixed memory clock);
  - one scale per domain on the calibration's energies, with the baseline from the new clock's sleeps, predicted the
    kernels as well as a full refit there (total MAPE 2.4 % at 900, 3.1 % at 1500, 2.9 % at the held-out 1350 MHz,
    5.0 % at 1800 against 2.5 % at the calibration clock), from 13 probes;
  - interpolating the scales between clocks did not work (the rise is not linear in the clock): measure the clock.

The scales come from the probes of the run that the model file also has, by least squares on relative errors (as the
fit), against each probe's own energy at the calibration clock split by the model's domain shares (so the model's error
on a probe cancels). With the 35 probes of the global, compute and shared groups the bias of the dynamic energy on the
9 calibration kernels was +0.3 % at 900 MHz, +1.5 % at 1350 and +2.1 % at 1500 (+0.7 % at the calibration clock); the 13
simple probes of SHORT_PROBES (--probes short) gave +1.8 to +3.8 %. A fourth domain (SM memory instructions apart from
SM compute) did not help. The entry goes to the file's "clocks"; energy_predictor.py and EnergyModel.cpp then price each
launch at the clock it ran at (the nearest of the calibration clock and the added ones, within 5 %).
"""
import argparse
import copy
import contextlib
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
from energy_predictor import CLOCK_DOMAINS, clock_domain  # noqa: E402

SHORT_PROBES = ("compute ffma3", "compute imad", "compute mufu", "L1 ld w4", "L1 ld w16", "shared ld.shared w16",
                "shared st.shared w16", "L2 ld w4", "L2 ld w16", "L2 st w16", "DRAM ld w4", "DRAM ld w16", "DRAM st w16")
# A domain needs at least this many probes whose model energy is mostly (MAJORITY) in it, or its scale is not measured.
MIN_PROBES_PER_DOMAIN = 2
MAJORITY = 0.5


def domain_parts(counts, pj):
    """The model's energy of a probe (pJ per access) split by clock domain."""
    parts = dict.fromkeys(CLOCK_DOMAINS, 0.0)
    for event, count in counts.items():
        parts[clock_domain(event)] += count * pj.get(event, 0.0)
    return parts


def fit_scales(model_probes, energies, pj):
    """Scales per domain from the probes: model_probes {label: (counts, measured pJ per access at the calibration clock)},
    energies {label: measured pJ per access at the new clock}. A probe's calibration energy is split by the domain shares
    of the model's energy for it, so that the model's own error on a probe (L1 ld w4 is priced 11 % high on the RTX 3090)
    does not enter the scales: E_new = sum over domains of scale x E_calibration x share. Returns the scales, the labels
    used and each one's relative error with the scales."""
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
    errors = a @ scales - 1
    return dict(zip(CLOCK_DOMAINS, map(float, scales))), labels, errors


def model_at_clock(data, clock_mhz):
    """The model file's data as a plain model at one of its added clocks (for scoring with build_model.calibrate)."""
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
    parser.add_argument("--probes", choices=("all", "short"), default="all", help="every probe the run and the model "
                        "share (default; the global, compute and shared groups give 35) or only the 13 simple ones")
    parser.add_argument("--calibration", help="--validate run(s) at the new clock, comma-separated: scores the clock")
    parser.add_argument("--reference", help="probe run(s) at the calibration clock from the same campaign as --power, "
                        "comma-separated: the scales are fitted against their energies instead of the model file's. Use it "
                        "when the model was calibrated on other runs than the clock runs (a re-measured model, changed "
                        "probe code): on the RTX 3090 the 1200 MHz run of the clock sweep gave SM x0.972 against model "
                        "68718ea4, so every added clock's SM scale came out about 3 %% low without it")
    parser.add_argument("--output", required=True, help="the model file to write (may be --model)")
    arguments = parser.parse_args()

    with open(arguments.model) as file:
        data = json.load(file)
    base = energy_predictor.Model(data, arguments.model)
    power = arguments.power.split(",")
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

    # The file's counts leave out the DRAM busy event (build_model.probe_records); it is set again from the probe's time per
    # access at the calibration clock, as the fit had it.
    busy = float(base.options.get("busy_scale_gbs", 95.0))
    model_probes = {}
    for p in data.get("probes", []):
        if p.get("counts"):
            counts = dict.fromkeys(m.EVENTS, 0.0)
            counts.update(p["counts"])
            model_probes[p["label"]] = (m.add_busy(counts, m.number(p.get("ns_per_access")), busy),
                                        m.number(p.get("pj_per_access")))
    if arguments.probes == "short":
        model_probes = {label: counts for label, counts in model_probes.items() if label in SHORT_PROBES}
    reference = arguments.reference.split(",") if arguments.reference else []
    if reference:
        # The probes' energies at the calibration clock from a run of the clock runs' campaign: run-to-run differences
        # and changes of the probe code since then cancel between the two clocks. The counts stay the model's.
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
    # A short run's few sleeps often span less than 2 C, and Analysis.cpp then gives no slope (0): the calibration's slope
    # is taken instead (as energy_model.load_validation does for validation runs), not no temperature correction.
    inherited_slope = not baseline["slope_w_per_c"] > 0
    if inherited_slope:
        baseline["slope_w_per_c"] = float(base.baseline["slope_w_per_c"])

    print(f"{base.device.get('name')}: {calibration_clock:.0f} MHz model, run {', '.join(os.path.basename(p) for p in power)} "
          f"at {clock:.0f} MHz")
    for line in notes.getvalue().splitlines():
        print("  " + line)
    if reference:
        print(f"  scales against the reference run {', '.join(os.path.basename(p) for p in reference)} at "
              f"{reference_clock:.0f} MHz, not the model file's probe energies")
        for line in reference_notes.getvalue().splitlines():
            print("  " + line)
    print(f"  {len(labels)} probes ({arguments.probes}): " + ", ".join(f"{d} x{scales[d]:.3f}" for d in CLOCK_DOMAINS)
          + f"; median |error| {100 * np.median(np.abs(errors)):.1f} %, largest {100 * np.max(np.abs(errors)):.1f} %")
    for label, error in sorted(zip(labels, errors), key=lambda item: -abs(item[1]))[:5]:
        print(f"    {label:28s} {100 * error:+6.1f} %")
    print(f"  baseline {baseline['mean_w']:.1f} W at {baseline['mean_temperature_c']:.1f} C, slope "
          f"{baseline['slope_w_per_c']:.2f} W/C" + (" (the run's sleeps gave no slope: the calibration's)" if inherited_slope
                                                    else "") + f" (calibration clock: {base.baseline['mean_w']:.1f} W at "
          f"{base.baseline['mean_temperature_c']:.1f} C)")
    if arguments.probes == "short" and len(labels) < len(SHORT_PROBES):
        print(f"  NOTE: {len(SHORT_PROBES) - len(labels)} of the {len(SHORT_PROBES)} probes have no energy in the run: "
              + ", ".join(sorted(set(SHORT_PROBES) - set(labels))))

    key = f"{clock:.0f}"
    clocks = {k: v for k, v in (data.get("clocks") or {}).items()
              if abs(float(v.get("sm_clock_mhz", k)) / clock - 1) > energy_predictor.CLOCK_TOLERANCE}
    if len(clocks) < len(data.get("clocks") or {}):
        print(f"  replaces the file's entry for {key} MHz")
    entry = {
        "sm_clock_mhz": clock,
        "scales": {d: build_model.rounded(s) for d, s in scales.items()},
        "baseline": {k: build_model.rounded(v) for k, v in baseline.items()},
        "fit": {"probes": labels, "median_abs_error": build_model.rounded(float(np.median(np.abs(errors))))},
        "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": [build_model.source(p, ".csv") for p in power] + [build_model.source(p, "_energy_table.json") for p in power],
    }
    if reference:
        entry["reference"] = [build_model.source(p, ".csv") for p in reference] \
            + [build_model.source(p, "_energy_table.json") for p in reference]
    clocks[key] = entry
    data["clocks"] = dict(sorted(clocks.items(), key=lambda item: float(item[1]["sm_clock_mhz"])))
    energy_predictor.Model(data)  # the file must load

    if arguments.calibration:
        with contextlib.redirect_stdout(io.StringIO()):
            uncertainty, lines = build_model.calibrate(model_at_clock(data, clock), arguments.calibration.split(","), table)
        print("\n".join(lines))
        entry["scores"] = {"dynamic_relative_sd": build_model.rounded(uncertainty["dynamic_relative_sd"]),
                           "dynamic_bias": build_model.rounded(uncertainty["dynamic_bias"]),
                           "regret_mean": build_model.rounded(uncertainty["calibration"]["regret_mean"]),
                           "regret_max": build_model.rounded(uncertainty["calibration"]["regret_max"]),
                           "runs": uncertainty["calibration"]["runs"]}

    with open(arguments.output, "w") as file:
        file.write(build_model.dump(data) + "\n")
    print(f"Wrote {arguments.output} (clocks: {calibration_clock:.0f} calibrated, "
          + ", ".join(sorted(data["clocks"], key=float)) + " added)")


if __name__ == "__main__":
    main()
