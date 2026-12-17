#!/usr/bin/env python3
"""Build a unified `.model.json` file from probe, counter, and optional calibration runs."""

import argparse
import contextlib
import copy
import datetime
import io
import itertools
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as m  # noqa: E402
import energy_predictor  # noqa: E402
import ep_core  # noqa: E402
from ep_core import (  # noqa: E402,F401
    dump_compact_json as dump,
    load_json_section,
    rounded_json as rounded,
    sha256_file as sha256,
    source_record as source,
    write_compact_json,
)

ASSUMED_RELATIVE_SD = 0.06
UNKNOWN_TEMPERATURE_C = 5.0
CLOCK_TOLERANCE = m.CLOCK_TOLERANCE
MIN_DYNAMIC_SHARE = m.MIN_DYNAMIC_SHARE


def baseline_scatter(prefixes):
    """RMS residual (W) of sleep rows around each power run's temperature line."""
    residuals = []
    for prefix in prefixes:
        sleeps = [(m.number(r["temperature_c"]), m.number(r["power_w"])) for r in m.read_rows(prefix + ".csv")
                  if r["level"] == "baseline" and r["probe"].startswith("sleep-") and not r["probe"].startswith("sleep-sm")]
        if len(sleeps) >= 3:
            t, p = np.array(sleeps).T
            residuals += list(p - np.polyval(np.polyfit(t, p, 1), t))
    return float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.5


def idle_power(table, context):
    rows = [r for r in table.get("idle") or []
            if (r.get("label") != "idle-noctx") == context and r.get("power_w") is not None]
    return float(np.mean([r["power_w"] for r in rows])) if rows else None


def probe_records(power_prefixes, probes, energies):
    """Per-probe calibration summary records stored in the model file for `check_model.py`."""
    rows = {}
    for prefix in power_prefixes:
        for r in m.probe_rows(prefix):
            rows.setdefault(m.label_of(m.key_of(r)), r)
    records = []
    for probe in probes:
        record = {
            "label": probe.label,
            "pj_per_access": probe.energy,
            "model_pj_per_access": sum(probe.counts[name] * energies[name] for name in m.EVENTS),
            "counts": {name: float(value) for name, value in probe.counts.items()
                       if name not in m.TIME_EVENTS and value and not math.isnan(value)},
        }
        row = rows.get(probe.label)
        if row is not None and m.number(row["accesses_per_launch"]) > 0:
            accesses = m.number(row["accesses_per_launch"])
            record.update({
                "probe": row["probe"], "level": row["level"], "operation": row["operation"],
                "width_bytes": int(row["width_bytes"]), "footprint_bytes": int(row["footprint_bytes"]),
                "full_rate_pj_per_access": m.number(row["pj_per_access"]),
                "ns_per_access": m.launch_s(row) / accesses * 1e9,
                "dynamic_w": m.number(row["power_w"]) - m.number(row["baseline_w"]),
            })
        records.append(rounded(record))
    return records


def tools_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, universal_newlines=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".."], cwd=here, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, universal_newlines=True, check=True).stdout.strip()
        return commit + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def calibrate(model, prefixes, table, z=2.0, per_kernel=None):
    """Measure dynamic scatter, bias, decided-pair accuracy, and regrets on `--calibration` runs."""
    groups = []
    fastest, baseline_shares = [], []
    clock = m.number(table.get("sm_clock_mhz"))
    off_clock = []
    low_share = 0
    run_baselines = []
    cal_temp = float(table["baseline"]["mean_temperature_c"])
    cal_slope = float(table["baseline"]["slope_w_per_c"])
    cal_mem = float(model.memory_clock) if not math.isnan(model.memory_clock) else math.nan
    for prefix in prefixes:
        with contextlib.redirect_stdout(io.StringIO()):
            rows = m.load_validation(prefix, table)
        adjusted = []
        for r in rows:
            bw, tc, clk = m.number(r.get("baseline_w")), m.number(r.get("temperature_c")), m.number(r.get("sm_clock_mhz"))
            mclk = m.number(r.get("memory_clock_mhz"))
            if bw > 0 and not math.isnan(tc) and (math.isnan(clk) or abs(clk / clock - 1) <= CLOCK_TOLERANCE) \
                    and (math.isnan(cal_mem) or math.isnan(mclk) or abs(mclk / cal_mem - 1) <= 0.02):
                adjusted.append(bw + cal_slope * (cal_temp - tc))
        if adjusted:
            run_baselines.append(float(np.mean(adjusted)))
        for kernel in dict.fromkeys(r["kernel"] for r in rows):
            group, off = m.at_model_clock([r for r in rows if r["kernel"] == kernel], clock)
            off_clock += [(os.path.basename(prefix), kernel, m.number(r["sm_clock_mhz"])) for r in off]
            if not group:
                continue
            predictor = (per_kernel or {}).get(kernel, model)
            predictions = [predictor.predict(r, m.number(r["kernel_s"]), strict=False) for r in group]
            errors = np.array([p.dynamic_j / m.number(r["dynamic_energy_j"]) - 1 for p, r in zip(predictions, group)
                               if m.number(r["dynamic_energy_j"]) >= MIN_DYNAMIC_SHARE * m.number(r["energy_j"])])
            low_share += len(group) - len(errors)
            baseline = np.array([m.number(r["baseline_w"]) * m.number(r["kernel_s"]) for r in group])
            measured = np.array([m.number(r["energy_j"]) for r in group])
            groups.append((os.path.basename(prefix), kernel, errors, predictions, measured, baseline))
            fastest.append(m._regret(measured, np.array([m.number(r["kernel_s"]) for r in group])))
            baseline_shares.append(float(np.median(baseline / measured)))

    def pooled(selection):
        variances = [g[2].var(ddof=1) for g in selection if len(g[2]) > 2]
        return float(np.sqrt(np.mean(variances)))

    if not groups:
        raise SystemExit("no calibration rows at the model's clock")
    kernels = sorted({g[1] for g in groups})
    relative = pooled(groups)
    kernel_sd = {k: pooled([g for g in groups if g[1] == k]) for k in kernels}
    bias = float(np.mean([g[2].mean() for g in groups if len(g[2])]))
    kernel_bias = {k: float(np.mean([g[2].mean() for g in groups if g[1] == k and len(g[2])])) for k in kernels}
    between = float(np.std(list(kernel_bias.values()), ddof=1)) if len(kernels) > 1 else None

    decided = right_decided = undecided = right_undecided = picks = confident = worst = 0
    regrets = []
    errors_of_total = []
    for _, _, _, predictions, measured, baseline in groups:
        totals = [p.dynamic_j + b for p, b in zip(predictions, baseline)]
        errors_of_total.append(float(np.mean(np.abs(np.array(totals) / measured - 1))))
        for i, j in itertools.combinations(range(len(totals)), 2):
            sd = relative * math.hypot(predictions[i].dynamic_j, predictions[j].dynamic_j)
            right = (totals[i] < totals[j]) == (measured[i] < measured[j])
            if abs(totals[i] - totals[j]) > z * sd:
                decided += 1
                right_decided += right
            else:
                undecided += 1
                right_undecided += right
        best = int(np.argmin(totals))
        regrets.append(measured[best] / measured.min() - 1)
        contenders = [i for i in range(len(totals)) if i != best and totals[i] - totals[best]
                      <= z * relative * math.hypot(predictions[i].dynamic_j, predictions[best].dynamic_j)]
        picks += 1
        confident += not contenders
        worst = max(worst, measured[[best] + contenders].min() / measured.min() - 1)

    largest = max(kernel_sd, key=kernel_sd.get)
    lines = [
        f"Calibration on {len(groups)} kernel runs ({sum(len(g[4]) for g in groups)} configurations, kernels: "
        f"{', '.join(kernels)}):",
        f"  relative sd of the dynamic energy within a kernel: {100 * relative:.1f} %  (per kernel: "
        + ", ".join(f"{k} {100 * v:.1f}" for k, v in kernel_sd.items()) + ")",
        f"  largest within one kernel: {100 * kernel_sd[largest]:.1f} % ({largest}); the predictors use the pooled "
        f"{100 * relative:.1f} %",
        f"  bias of the dynamic energy: {100 * bias:+.1f} %  (per kernel: "
        + ", ".join(f"{k} {100 * v:+.1f}" for k, v in kernel_bias.items()) + ")",
        f"  pairs told apart at {z:g} sd: {decided} of {decided + undecided} "
        f"({100 * decided / max(decided + undecided, 1):.0f} %), ordered right {100 * right_decided / max(decided, 1):.2f} %; "
        f"the rest ordered right {100 * right_undecided / max(undecided, 1):.0f} %",
        f"  first choice: regret mean {100 * np.mean(regrets):.2f} %, max {100 * max(regrets):.1f} %; confident in "
        f"{confident} of {picks} kernel runs; with the contenders measured, max regret {100 * worst:.1f} %",
        f"  the fastest configuration instead: regret mean {100 * np.mean(fastest):.2f} %, max {100 * max(fastest):.1f} %",
        f"  error of the total energy: {100 * np.mean(errors_of_total):.1f} %; {100 * np.mean(baseline_shares):.0f} % of that "
        "energy is the baseline, which is measured here",
    ]
    if between is not None:
        lines.append(f"  bias between kernels: sd {100 * between:.1f} % (pairs of configurations of different kernels are "
                     f"compared with {100 * math.hypot(relative, between):.1f} % per prediction)")
    if low_share:
        lines.append(f"  {low_share} configurations with a dynamic energy below {100 * MIN_DYNAMIC_SHARE:.0f} % of their "
                     "total are left out of the sd and the bias (kept in the pairs and regrets)")
    if off_clock:
        lines.append(f"  left out: {len(off_clock)} configurations more than {100 * CLOCK_TOLERANCE:.0f} % off the model's "
                     "clock (" + ", ".join(f"{run} {kernel} {c:.0f} MHz" for run, kernel, c in off_clock[:6])
                     + (", ..." if len(off_clock) > 6 else "") + ")")
    uncertainty = {
        "dynamic_relative_sd": relative,
        "dynamic_bias": bias,
        "dynamic_relative_sd_largest_kernel": {"kernel": largest, "sd": kernel_sd[largest]},
        "dynamic_bias_sd_between_kernels": between,
        **({"baseline_between_run_sd_w": float(np.std(run_baselines, ddof=1))} if len(run_baselines) >= 2 else {}),
        "calibration": {
            "runs": [os.path.basename(p) for p in prefixes],
            "kernels": kernels,
            "configurations": int(sum(len(g[4]) for g in groups)),
            "relative_sd_per_kernel": kernel_sd,
            "bias_per_kernel": kernel_bias,
            "pairs_decided_share": decided / max(decided + undecided, 1),
            "pairs_decided_right": right_decided / max(decided, 1),
            "pairs_undecided_right": right_undecided / max(undecided, 1),
            "regret_mean": float(np.mean(regrets)),
            "regret_max": float(max(regrets)),
            "regret_fastest_mean": float(np.mean(fastest)),
            "regret_fastest_max": float(max(fastest)),
            "total_error": float(np.mean(errors_of_total)),
            "baseline_share": float(np.mean(baseline_shares)),
            "z": z,
            "left_out_off_clock": len(off_clock),
            "clock_tolerance": CLOCK_TOLERANCE,
        },
    }
    return uncertainty, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power", required=True, help="probe runs, comma-separated")
    parser.add_argument("--counters", required=True, help="--profile runs of the probes, comma-separated")
    parser.add_argument("--add-power", help="power runs that only add probes, comma-separated")
    parser.add_argument("--calibration", help="--validate runs for the uncertainty, comma-separated")
    parser.add_argument("--fit-kernels", help="--validate runs included in the joint fit, comma-separated")
    parser.add_argument("--kernel-weight", type=float, default=m.KERNEL_WEIGHT, help="joint-fit kernel weight")
    parser.add_argument("--output", required=True, help="model file to write (e.g. rtx3090.model.json)")
    parser.add_argument("--application", help="application model file or model file carrying section `application`")
    parser.add_argument("--busy-scale", type=float, help="DRAM busy scale in GB/s")
    args = parser.parse_args()

    power, counters = args.power.split(","), args.counters.split(",")
    calibration = args.calibration.split(",") if args.calibration else []
    added = args.add_power.split(",") if args.add_power else []

    scan = m.busy_scale_scan(power, counters, added)
    if args.busy_scale is None:
        args.busy_scale, busy_source, _ = m.busy_scale_choice(power, counters, added=added)
    else:
        busy_source = "given (--busy-scale)"
    if not (math.isfinite(args.busy_scale) and args.busy_scale > 0):
        raise SystemExit("--busy-scale must be a positive number of GB/s")

    with contextlib.redirect_stdout(io.StringIO()) as notes:
        probes, table = m.probe_table(power, counters, args.busy_scale, added=added)
    if not probes:
        raise SystemExit("no probe has both an energy and counters; check the prefixes")

    fit_runs = args.fit_kernels.split(",") if args.fit_kernels else []
    kernels = {}
    if fit_runs:
        with contextlib.redirect_stdout(io.StringIO()):
            fit_rows = {run: m.at_model_clock(m.load_validation(run, table), table.get("sm_clock_mhz"))[0]
                        for run in fit_runs}
        m.check_same_counters({"the probes": [r for prefix in counters for r in m.probe_rows(prefix)], **fit_rows})
        kernels = m.kernel_matrix(fit_rows, args.busy_scale)

    energies, fitted, unused = m.fit(probes, kernels, args.kernel_weight)
    present = m.counters_present([r for prefix in counters for r in m.probe_rows(prefix)])
    groups = sorted(g for g, column in m.counter_table.GROUPS.items() if column in present)
    provenance = table.get("provenance") or {}
    clocks = [m.number(r["memory_clock_mhz"]) for prefix in power for r in m.read_rows(prefix + ".csv")
              if r["level"] == "baseline"]
    errors = np.array([f / p.energy - 1 for f, p in zip(fitted, probes)])

    data = {
        "format": energy_predictor.FORMAT,
        "version": energy_predictor.VERSION,
        "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": {
            "name": table.get("device"),
            "compute_capability": table.get("compute_capability")
            or m.counter_table.device_compute_capability(table.get("device") or ""),
            "sm_clock_mhz": table.get("sm_clock_mhz"),
            "memory_clock_mhz": float(np.nanmedian(clocks)) if clocks and not np.all(np.isnan(clocks)) else None,
            "driver_version": provenance.get("driver_version"),
            "cuda_driver_version": provenance.get("cuda_driver_version"),
            "uuid": provenance.get("uuid"),
            "serial": provenance.get("serial"),
            "power_limit_w": provenance.get("power_limit_w"),
            "power_profiles": (table.get("board") or {}).get("power_profiles_enforced"),
        },
        "tools": {
            "commit": tools_commit(),
            "events_sha256": sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), "energy_events.py")),
        },
        "options": {
            "busy_scale_gbs": args.busy_scale,
            "busy_scale_source": busy_source,
            "busy_scale_scan": {"best_gbs": scan["best"], "interval_gbs": list(scan["interval"]),
                                "event_needed": scan["needed"]},
        },
        "events": {
            name: {"pj": float(energies[name]),
                   "status": "no probe" if name in unused else ("fitted" if energies[name] > 0 else "zero")}
            for name in m.EVENTS
        },
        "baseline": {
            "mean_w": float(table["baseline"]["mean_w"]),
            "mean_temperature_c": float(table["baseline"]["mean_temperature_c"]),
            "slope_w_per_c": float(table["baseline"]["slope_w_per_c"]),
            "idle_w": idle_power(table, context=False),
            "context_idle_w": idle_power(table, context=True),
        },
        "counters": {
            "required": sorted(name for name in present if "group" not in m.counter_table.ENTRIES[name]),
            "groups": groups,
            "group_columns": {g: m.counter_table.GROUPS[g] for g in groups},
            "aliases": dict(m.counter_table.CANONICAL),
            "lsu_shared": list(m.energy_events.SHARED_INSTRUCTIONS),
            "lsu_global": list(m.energy_events.GLOBAL_INSTRUCTIONS),
            "optional": list(energy_predictor.OPTIONAL_COUNTERS),
        },
        "fit": {
            "probes": len(probes),
            "median_abs_error": float(np.median(np.abs(errors))),
            "within_10_pct": int((np.abs(errors) <= 0.10).sum()),
            "kernels": {
                "runs": [os.path.basename(r) for r in fit_runs],
                "weight": args.kernel_weight,
                "names": sorted(kernels),
                "configurations": int(sum(len(v[1]) for v in kernels.values())),
            } if kernels else None,
        },
        "probes": probe_records(power + added, probes, energies),
        "sources": {
            "power": [source(p, ".csv") for p in power] + [source(p, "_energy_table.json") for p in power],
            "added_power": [source(p, ".csv") for p in added] + [source(p, "_energy_table.json") for p in added],
            "counters": [source(p, ".csv") for p in counters],
            "calibration": [source(p, "_validation.csv") for p in calibration],
            "fit_kernels": [source(p, "_validation.csv") for p in fit_runs],
        },
    }

    left_out, own_correction = {}, {}
    if kernels:
        left_out = m.leave_kernels_out(probes, kernels, args.kernel_weight)
        data["kernel_correction"], own_correction = m.kernel_correction(probes, kernels, left_out, args.kernel_weight)

    imma, tensor = data["events"]["inst tensor imma"], data["events"]["inst tensor"]
    if imma["status"] == "no probe" and tensor["status"] == "fitted":
        data["events"]["inst tensor imma"] = {"pj": tensor["pj"], "status": "as inst tensor"}
        unused = set(unused) - {"inst tensor imma"}
        notes.write("inst tensor imma: no IMMA probe in these runs, priced as inst tensor\n")
    data["uncertainty"] = {
        "dynamic_relative_sd": ASSUMED_RELATIVE_SD,
        "dynamic_bias": None,
        "calibration": None,
        "assumed": True,
        "baseline_sd_w": baseline_scatter(power),
        "baseline_unknown_temperature_sd_w": UNKNOWN_TEMPERATURE_C * data["baseline"]["slope_w_per_c"],
    }

    print(f"{data['device']['name']} (compute capability {data['device']['compute_capability']}) at "
          f"{data['device']['sm_clock_mhz']} MHz: {len(probes)} probes, "
          f"{sum(1 for e in data['events'].values() if e['status'] == 'fitted')} events priced, fit median error "
          f"{100 * data['fit']['median_abs_error']:.1f} %, {data['fit']['within_10_pct']} probes within 10 %")
    for line in notes.getvalue().splitlines():
        print("  " + line)
    print(f"  {m.describe_busy_scan(scan)}; the model uses {args.busy_scale:g} GB/s: {busy_source}")
    if unused:
        print("  no probe prices: " + ", ".join(sorted(unused)))
    if kernels:
        print(f"  joint fit with {data['fit']['kernels']['configurations']} configurations of {len(kernels)} kernels "
              f"(weight {args.kernel_weight:g}); probe median error {100 * data['fit']['median_abs_error']:.1f} %")
    if left_out:
        print("  " + m.describe_correction(data["kernel_correction"]))

    if calibration:
        per_kernel = {}
        for kernel, prices in left_out.items():
            variant = copy.deepcopy(data)
            variant["kernel_correction"]["divide_by"] = own_correction[kernel]
            for name, entry in variant["events"].items():
                if entry["status"] in ("fitted", "zero"):
                    entry["pj"] = float(prices[name])
            if variant["events"]["inst tensor imma"]["status"] == "as inst tensor":
                variant["events"]["inst tensor imma"]["pj"] = variant["events"]["inst tensor"]["pj"]
            per_kernel[kernel] = energy_predictor.Model(variant)
        uncertainty, lines = calibrate(energy_predictor.Model(data), calibration, table, per_kernel=per_kernel)
        if per_kernel:
            lines.insert(0, "Uncertainty from kernels predicted by a fit without them (leave one kernel out)"
                         + (", corrected by the bias of the others:" if data["kernel_correction"]["divide_by"] != 1.0 else ":"))
        data["uncertainty"].update(uncertainty, assumed=False)
        print("\n".join(lines))
    else:
        print(f"No --calibration: the relative sd is assumed ({100 * ASSUMED_RELATIVE_SD:.0f} %, from an RTX 3090).")

    if args.application:
        application = load_json_section(args.application, "application", "energyprobes-app-model")
        if not application:
            raise SystemExit(f"--application: {args.application} holds no application model")
        if application.get("device") != data["device"]["name"]:
            raise SystemExit(f"--application: made on {application.get('device')}, the model on {data['device']['name']}")
        data["application"] = application
        print(f"Application model of {application.get('created')} stored (section application)")

    write_compact_json(args.output, data)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
