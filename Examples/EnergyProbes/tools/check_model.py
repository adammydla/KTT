#!/usr/bin/env python3
"""Verify or transfer a `.model.json` file against a short probe run on the target GPU."""

import argparse
import copy
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_events  # noqa: E402
import energy_predictor  # noqa: E402
import ep_core  # noqa: E402
from ep_core import launch_s, number, probe_label, read_rows  # noqa: E402

TIME_TOLERANCE = 0.03
MEDIAN_TOLERANCE = 0.05
PROBE_TOLERANCE = 0.10
PROBE_SHARE = 0.80
SCALE_SPREAD = 0.05
MIN_DYNAMIC_W = 10.0
MIN_PROBES = 8
BASELINE_TOLERANCE = 0.03
COUNT_TOLERANCE = 0.05
COUNT_FAIL = 0.10
COUNT_SHARE = 0.10
GROUP_MIN_PROBES = 3
UNKNOWN_TEMPERATURE_C = 5.0  # as in build_model.py
PROBE_GROUPS = {"compute": "compute", "none": "compute", "L1": "L1", "shared": "shared", "L2": "L2", "DRAM": "DRAM"}


def event_group(event):
    """Map a model event to its transfer scaling subsystem (`compute`, `L1`, `shared`, `L2`, `DRAM`, or None)."""
    if event.startswith("DRAM"):
        return "DRAM"
    if event.startswith("L2"):
        return "L2"
    if event.startswith("shared") or event == "inst lsu shared":
        return "shared"
    if event.startswith("L1") or event in ("inst lsu global", "inst lsu other"):
        return "L1"
    if event.startswith("inst"):
        return "compute"
    return None


def compare(model, rows, use_withheld=False):
    """Compare probe access time and full-rate energy ratios against `model.data['probes']`."""
    reference = {p["label"]: p for p in model.data["probes"] if p.get("full_rate_pj_per_access")}
    found, withheld = [], []
    for row in rows:
        if row["payload"] != "random" or row["active_sms"] != "all" or row["duty_pct"] != "100":
            continue
        label = probe_label(row)
        probe = reference.get(label)
        accesses = number(row["accesses_per_launch"])
        if probe is None or not accesses > 0 or probe["dynamic_w"] < MIN_DYNAMIC_W:
            continue
        clock = number(row.get("clock_difference_pct"))
        energy = number(row["pj_per_access"])
        if not math.isnan(clock) and abs(clock) > 2 and not use_withheld:
            withheld.append(label)
            continue
        if math.isnan(energy):
            dynamic = number(row["power_w"]) - number(row["baseline_w"])
            energy = dynamic * launch_s(row) / accesses * 1e12 if use_withheld else math.nan
        if not energy > 0:
            withheld.append(label)
            continue
        ns = launch_s(row) / accesses * 1e9
        found.append((label, ns / probe["ns_per_access"], energy / probe["full_rate_pj_per_access"],
                      probe["dynamic_w"], number(row["sm_clock_mhz"])))
    return found, withheld


def compare_counts(model, rows):
    """Compare per-access hardware event counts against `model.data['probes']`, weighted by event prices."""
    reference = {p["label"]: p["counts"] for p in model.data["probes"] if p.get("counts")}
    if not reference:
        return None
    found = []
    for row in rows:
        if (row["payload"] != "random" or row["active_sms"] != "all" or row["duty_pct"] != "100"
                or not row.get("smsp__inst_executed.sum")):
            continue
        label = probe_label(row)
        accesses = number(row["accesses_per_launch"])
        if label not in reference or not accesses > 0:
            continue
        counts = {name: value / accesses for name, value in energy_events.events(row).items()}
        expected = reference[label]
        energy = sum(expected.get(name, 0.0) * model.pj.get(name, 0.0) for name in expected)
        if not energy > 0:
            continue
        moves = {name: (counts.get(name, 0.0) - expected.get(name, 0.0)) * model.pj.get(name, 0.0) / energy
                 for name in set(counts) | set(expected) if name not in energy_events.TIME_EVENTS}
        found.append((label, sum(moves.values()), max(moves, key=lambda n: abs(moves[n])),
                      sum(abs(v) for v in moves.values())))
    return found


def run_idle(rows):
    def mean(probe):
        values = [number(r["power_w"]) for r in rows if r["level"] == "idle" and r["probe"] == probe]
        return statistics.mean(values) if values else math.nan
    return mean("idle-noctx"), mean("idle-start")


def run_baseline(rows):
    sleeps = [(number(r["power_w"]), number(r["temperature_c"])) for r in rows
              if r["level"] == "baseline" and r["active_sms"] == "all" and r["probe"].startswith("sleep-")]
    if not sleeps:
        return math.nan, math.nan
    return statistics.mean(p for p, _ in sleeps), statistics.mean(t for _, t in sleeps)


def measure_on_kernels(data, runs, run_table):
    """Divide the bias of `data` over the kernels of `--validate` runs on this GPU out of it, and measure its uncertainty on them,
    each kernel with the bias of the others. Returns the lines to print."""
    import build_model  # numpy and scipy, which the rest of this tool does not need
    import energy_model as m
    data["kernel_correction"] = {"divide_by": 1.0}
    model = energy_predictor.Model(data)
    clock = model.device.get("sm_clock_mhz")
    rows = {run: m.at_model_clock(m.load_validation(run, run_table), clock)[0] for run in runs}
    kernels = m.kernel_matrix(rows, float(model.options.get("busy_scale_gbs", energy_events.BUSY_SCALE_GBS)))
    biases = m.kernel_biases(kernels, lambda kernel: model.pj)
    data["kernel_correction"] = correction = m.correction_of(biases)
    per_kernel = {}
    for kernel in kernels:
        variant = copy.deepcopy(data)
        if correction["divide_by"] != 1.0:
            variant["kernel_correction"]["divide_by"] = m.correction_divisor(*m.mean_bias(m.without(biases, kernel)))
        per_kernel[kernel] = energy_predictor.Model(variant)
    uncertainty, lines = build_model.calibrate(energy_predictor.Model(data), runs, dict(run_table, sm_clock_mhz=clock), per_kernel=per_kernel)
    data["uncertainty"].update(uncertainty, assumed=False)
    return ["  " + m.describe_correction(correction).replace("of kernels left out of the fit", "on this GPU's kernels")] + [
        "  " + line for line in lines if any(word in line for word in ("Calibration on", "error of the total", "first choice", "relative sd"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model file (tools/build_model.py)")
    parser.add_argument("--run", required=True, help="prefix of the short probe run on this GPU (its .csv)")
    parser.add_argument("--write", help="write an adjusted or transferred model file")
    parser.add_argument("--counters", help="prefix of a short profiled run (--quick --profile)")
    parser.add_argument("--other-gpu", metavar="NAME", help="transfer the model to another GPU type named NAME")
    parser.add_argument("--kernels", metavar="RUNS", help="with --write: --validate runs on this GPU, comma-separated (prefixes). "
                        "The written model's bias over their kernels is divided out and its uncertainty measured on them. 9 kernels "
                        "with 8 configurations each are enough (--validate all,heldout,heldout2 --validate-configs 8)")
    parser.add_argument("--use-withheld", action="store_true", help="include clock-mismatched rows (no verdict)")
    parser.add_argument("--verbose", action="store_true", help="print every probe")
    args = parser.parse_args()
    if args.kernels and not args.write:
        parser.error("--kernels goes with --write")

    model = energy_predictor.Model.load(args.model)
    rows = read_rows(args.run + ".csv")
    found, withheld = compare(model, rows, args.use_withheld)
    print(f"Model {os.path.basename(args.model)}: {model.device.get('name')} at {model.device.get('sm_clock_mhz')} MHz")
    if args.other_gpu and args.other_gpu.strip().lower() == str(model.device.get("name") or "").strip().lower():
        print(f"  --other-gpu {args.other_gpu} is the GPU type of the model: judged as the same type, not transferred")
        args.other_gpu = None
    clocks = [f[4] for f in found if not math.isnan(f[4])]
    if clocks:
        print(f"Run {args.run}: {len(found)} probes compared, SM clock {min(clocks):.0f}-{max(clocks):.0f} MHz"
              + (f", {len(withheld)} left out (clock differs from the run's baseline, or no energy)" if withheld else ""))
    if len(found) < MIN_PROBES:
        print(f"FAIL: only {len(found)} probes can be compared (need {MIN_PROBES})"
              + (": the clock is not constant on this GPU, lock it or calibrate at its own clock" if withheld else ""))
        return 1

    times = [f[1] for f in found]
    energies = [f[2] for f in found]
    median = statistics.median(energies)
    spread = statistics.median(abs(e / median - 1) for e in energies)
    within = sum(abs(e - 1) <= PROBE_TOLERANCE for e in energies) / len(energies)
    slow = [f for f in found if abs(f[1] - 1) > TIME_TOLERANCE]
    base_w, base_t = run_baseline(rows)
    expected = model.baseline_w(base_t)

    if args.verbose:
        print(f"  {'probe':28} {'time':>8} {'energy':>8} {'W above baseline (model)':>25}")
        for label, time_r, energy_r, dynamic, _ in sorted(found, key=lambda f: -abs(f[2] - 1)):
            print(f"  {label:28} {100 * (time_r - 1):+7.1f}% {100 * (energy_r - 1):+7.1f}% {dynamic:25.1f}")
    slow_note = (" (" + ", ".join(f"{f[0]} {100 * (f[1] - 1):+.0f} %" for f in slow[:4])
                 + (", ..." if len(slow) > 4 else "") + ")") if slow else ""
    print(f"  time per access:   median {100 * (statistics.median(times) - 1):+.1f} %, {len(slow)} of {len(found)} probes "
          f"off by more than {100 * TIME_TOLERANCE:.0f} %{slow_note}")
    print(f"  energy per access: median {100 * (median - 1):+.1f} %, spread around it {100 * spread:.1f} %, "
          f"{100 * within:.0f} % of the probes within {100 * PROBE_TOLERANCE:.0f} %")
    if not math.isnan(base_w):
        print(f"  baseline: {base_w:.1f} W at {base_t:.1f} C, the model expects {expected:.1f} W "
              f"({100 * (base_w / expected - 1):+.1f} %)")

    try:
        with open(args.run + "_energy_table.json") as file:
            run_table = json.load(file)
    except (OSError, ValueError):
        run_table = {}
    board = run_table.get("board") or {}
    mismatch = energy_predictor.profile_mismatch(model.device.get("power_profiles"), board.get("power_profiles_enforced"))
    if mismatch:
        print("  WARNING: " + mismatch)

    counts_ok = True
    if args.counters:
        compared = compare_counts(model, read_rows(args.counters + ".csv"))
        if compared is None:
            print("  counts: the model file has no counts per probe (rebuild it with tools/build_model.py)")
        elif not compared:
            print(f"  counts: no probe of {args.counters} is in the model file")
            counts_ok = False
        else:
            off = [c for c in compared if c[3] > COUNT_TOLERANCE]
            bad = [c for c in compared if c[3] > COUNT_FAIL]
            counts_ok = not bad and len(off) <= COUNT_SHARE * len(compared)
            off_note = (" (" + ", ".join(f"{c[0]} {100 * c[3]:.0f} % ({c[2]})"
                                         for c in sorted(off, key=lambda c: -c[3])[:4]) + ")") if off else ""
            print(f"  counts: {len(compared)} probes compared, {len(off)} move their model energy by more than "
                  f"{100 * COUNT_TOLERANCE:.0f} %{off_note}")
    baseline_ok = math.isnan(base_w) or abs(base_w / expected - 1) <= BASELINE_TOLERANCE

    if args.use_withheld:
        print("No verdict with --use-withheld: the energies above include rows at another clock than their baseline.")
        return 0
    if args.other_gpu:
        verdict = "TRANSFER"
        print(f"TRANSFER: another GPU type ({args.other_gpu}). The energies differ from the model's by a median factor "
              f"of {median:.3f} with a spread of {100 * spread:.1f} % around it; the transferred model (--write) ranks the "
              "configurations of a kernel, its absolute energies are rougher than a calibration's. Calibrate this GPU "
              "before comparing different kernels.")
        if not counts_ok:
            print("  WARNING: the event counts differ from the calibration GPU's: the events of those probes are counted "
                  "differently here.")
    elif len(slow) > 0.2 * len(found):
        verdict = "FAIL"
        print("FAIL: the probes run at another speed than in the calibration (another clock or memory configuration).")
    elif not counts_ok:
        verdict = "FAIL"
        print("FAIL: the event counts differ from the calibration's (another GPU or driver counts differently); "
              "calibrate this GPU.")
    elif abs(median - 1) <= MEDIAN_TOLERANCE and within >= PROBE_SHARE and baseline_ok:
        verdict = "PASS"
        print("PASS: the model fits this GPU.")
    elif abs(median - 1) <= MEDIAN_TOLERANCE and within >= PROBE_SHARE:
        verdict = "BASELINE"
        print(f"BASELINE: the energies fit, the baseline differs by {100 * (base_w / expected - 1):+.1f} % "
              f"(more than {100 * BASELINE_TOLERANCE:.0f} %); --write takes this GPU's baseline.")
    elif spread <= SCALE_SPREAD:
        verdict = "SCALED"
        print(f"SCALED: the energies differ by a common factor of {median:.3f}; the model ranks configurations as "
              "before, absolute energies need the factor (--write)."
              + ("" if baseline_ok else f" The baseline differs by {100 * (base_w / expected - 1):+.1f} % too."))
    else:
        verdict = "FAIL"
        print("FAIL: the energies differ probe by probe; calibrate this GPU.")

    if args.write and verdict != "FAIL":
        data = copy.deepcopy(model.data)
        factor = median if verdict in ("SCALED", "TRANSFER") else 1.0
        factors = {}
        if verdict == "TRANSFER":
            parts = {}
            for label, _, energy, _, _ in found:
                parts.setdefault(PROBE_GROUPS.get(label.split()[0]), []).append(energy)
            factors = {part: statistics.median(values) for part, values in parts.items()
                       if part and len(values) >= GROUP_MIN_PROBES}
            print("  factors per part: " + ", ".join(f"{part} {value:.3f} ({len(parts[part])} probes)"
                                                     for part, value in sorted(factors.items()))
                  + f"; other events {factor:.3f}")
        for name, entry in data["events"].items():
            entry["pj"] *= factors.get(event_group(name), factor)
        if not math.isnan(base_w):
            data["baseline"]["mean_w"] = base_w
            data["baseline"]["mean_temperature_c"] = base_t
        if verdict == "TRANSFER":
            data["device"] = {
                "name": args.other_gpu,
                "sm_clock_mhz": statistics.median(clocks) if clocks else data["device"].get("sm_clock_mhz"),
                "calibrated_on": data["device"],
            }
            uncertainty = data["uncertainty"]
            uncertainty["dynamic_relative_sd"] = math.hypot(float(uncertainty["dynamic_relative_sd"]), spread)
            if uncertainty.get("dynamic_bias_sd_between_kernels") is not None:
                uncertainty["dynamic_bias_sd_between_kernels"] = math.hypot(
                    float(uncertainty["dynamic_bias_sd_between_kernels"]), spread
                )
            uncertainty["assumed"] = True
            # this GPU's baseline rises with the temperature as its run shows, else as the other GPU's, in proportion to the power.
            # Until 2026-12-17 the other GPU's slope stayed: an RTX 2080 Ti's 1 W/C put an RTX 5050's 46 W baseline 8 W off.
            share = base_w / expected if base_w > 0 else 1.0
            slope = number((run_table.get("baseline") or {}).get("slope_w_per_c"))
            data["baseline"]["slope_w_per_c"] = slope if slope > 0 else float(data["baseline"]["slope_w_per_c"]) * share
            for key in ("baseline_sd_w", "baseline_between_run_sd_w"):
                if uncertainty.get(key) is not None:
                    uncertainty[key] = float(uncertainty[key]) * share
            uncertainty["baseline_unknown_temperature_sd_w"] = UNKNOWN_TEMPERATURE_C * data["baseline"]["slope_w_per_c"]
            # what belongs to the other GPU alone: its baselines at other clocks, its idle and copy powers, its opcode table, and the bias
            # of its kernels against its probes (kernel_correction; --kernels measures this GPU's)
            left = [name for name in ("clocks", "application", "opcode_table") if data.pop(name, None)]
            if (data.pop("kernel_correction", None) or {}).get("divide_by", 1.0) != 1.0:
                left.append("the known bias of its kernels")
            if left:
                print(f"  not carried over, {model.device.get('name')}'s own: " + ", ".join(left)
                      + " (tools/add_clock.py adds clocks measured on this GPU)")
            idle, context_idle = run_idle(rows)
            if not math.isnan(idle):
                data["baseline"]["idle_w"] = idle
            if not math.isnan(context_idle):
                data["baseline"]["context_idle_w"] = context_idle
        data["adjusted"] = {
            "from": os.path.basename(args.model), "run": os.path.basename(args.run),
            "energy_factor": factor, "probes": len(found), "verdict": verdict, "energy_spread": spread,
        }
        if verdict == "TRANSFER":
            data["adjusted"]["other_gpu"] = args.other_gpu
            data["adjusted"]["factors"] = factors
        if args.kernels:
            if not run_table.get("baseline"):
                raise SystemExit(f"--kernels needs {args.run}_energy_table.json")
            print("\n".join(measure_on_kernels(data, args.kernels.split(","), run_table)))
            data["adjusted"]["kernels"] = [os.path.basename(run) for run in args.kernels.split(",")]
        elif verdict == "TRANSFER":
            print("  its bias on this GPU's kernels is not known: --kernels measures it and divides it out (10 minutes of --validate; on "
                  "an RTX 5050 the error of an RTX 3090 model fell from 10 to 4 %)")
        ep_core.write_compact_json(args.write, data)
        scaled = "the factors per part" if factors else f"{factor:.3f}"
        print(f"Wrote {args.write} (energies x {scaled}, baseline {data['baseline']['mean_w']:.1f} W at "
              f"{data['baseline']['mean_temperature_c']:.1f} C)")
    return 0 if verdict != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
