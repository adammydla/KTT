#!/usr/bin/env python3
"""Turn calibration runs into one model file for energy_predictor.py (and EnergyModel.h).

    python3 tools/build_model.py --power Probes --counters Profile --calibration Validation \
        --output rtx3090.model.json

The file holds everything a prediction needs and where it came from:
  - the GPU, its compute capability and the SM clock of the calibration (a model is valid for that clock);
  - the energy per event (the fit of energy_model.py) and which events no probe priced;
  - the baseline: power of the GPU awake without work, its slope with the temperature, and the idle power;
  - the uncertainty: the standard deviation of the model's relative error of the dynamic energy between the
    configurations of one kernel, measured on the --calibration runs (--validate runs: power and counters of real
    kernels), its mean per kernel (the bias) and the spread of that bias between kernels;
  - the counters the events need;
  - every probe's energy per access at full rate, its time per access and its counts, so that tools/check_model.py
    can test the model on another GPU from a few probes;
  - the runs it was built from, with the SHA-256 of their files.

Without --calibration the uncertainty is the RTX 3090 value (6 %), marked as assumed.
"""

import argparse
import contextlib
import datetime
import hashlib
import io
import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as m  # noqa: E402
import energy_predictor  # noqa: E402

ASSUMED_RELATIVE_SD = 0.06  # RTX 3090
# Baseline uncertainty when the temperature of a prediction is unknown: the slope times this many degrees.
UNKNOWN_TEMPERATURE_C = 5.0
# Calibration rows whose SM clock is further than this from the model's are left out (throttled launches: a few gemm
# configurations ran at 1105-1170 MHz under the power cap).
CLOCK_TOLERANCE = m.CLOCK_TOLERANCE
# Configurations whose measured dynamic energy is below this share of their total energy are left out of the relative
# sd and the bias (the relative error of a near-zero dynamic energy is noise: sortreduce runs at 0-36 %, and its 66 %
# sd alone raised the pooled sd from 5 to 9 % on 2026-12-01); they stay in the regrets and pairs.
MIN_DYNAMIC_SHARE = 0.05


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source(prefix, suffix):
    path = prefix + suffix
    return {"run": os.path.basename(prefix), "file": os.path.basename(path), "sha256": sha256(path)}


def baseline_scatter(prefixes):
    """Rms of the sleep rows around each power run's own temperature line (W): how well the baseline is known at a
    known temperature."""
    residuals = []
    for prefix in prefixes:
        sleeps = [(m.number(r["temperature_c"]), m.number(r["power_w"])) for r in m.read_rows(prefix + ".csv")
                  if r["level"] == "baseline" and r["probe"].startswith("sleep-") and not r["probe"].startswith("sleep-sm")]
        if len(sleeps) >= 3:
            t, p = np.array(sleeps).T
            residuals += list(p - np.polyval(np.polyfit(t, p, 1), t))
    return float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.5


def idle_power(table, context):
    """The idle power of the first power run's energy table (W), without or with a CUDA context; None if absent."""
    rows = [r for r in table.get("idle") or [] if (r.get("label") != "idle-noctx") == context
            and r.get("power_w") is not None]
    return float(np.mean([r["power_w"] for r in rows])) if rows else None


def probe_records(power_prefixes, probes, energies):
    """Per fitted probe: label, the energy the fit used, the model's energy, and its full-rate row (first power run that
    has it): energy per access at duty 100, time per access, power above the baseline."""
    rows = {}
    for prefix in power_prefixes:
        for r in m.probe_rows(prefix):
            rows.setdefault(m.label_of(m.key_of(r)), r)
    records = []
    for probe in probes:
        record = {"label": probe.label, "pj_per_access": probe.energy,
                  "model_pj_per_access": sum(probe.counts[name] * energies[name] for name in m.EVENTS),
                  # Events per access of the counter run, for tools/check_model.py --counters.
                  "counts": {name: float(value) for name, value in probe.counts.items()
                             if name != "DRAM busy ns" and value and not math.isnan(value)}}
        row = rows.get(probe.label)
        if row is not None and m.number(row["accesses_per_launch"]) > 0:
            record.update({
                "probe": row["probe"], "level": row["level"], "operation": row["operation"],
                "width_bytes": int(row["width_bytes"]), "footprint_bytes": int(row["footprint_bytes"]),
                "full_rate_pj_per_access": m.number(row["pj_per_access"]),
                "ns_per_access": m.launch_s(row) / m.number(row["accesses_per_launch"]) * 1e9,
                "dynamic_w": m.number(row["power_w"]) - m.number(row["baseline_w"]),
            })
        records.append(rounded(record))
    return records


def rounded(value):
    """Floats to six significant digits (the check compares within percents), NaN to null."""
    if isinstance(value, dict):
        return {key: rounded(entry) for key, entry in value.items()}
    if isinstance(value, float):
        return None if math.isnan(value) else float(f"{value:.6g}")
    return value


def tools_commit():
    """The git commit of the tools (with "+changes" when the checkout has uncommitted changes), or None outside one."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                universal_newlines=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".."], cwd=here, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, universal_newlines=True, check=True).stdout.strip()
        return commit + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def calibrate(model, prefixes, table, z=2.0, per_kernel=None):
    """The model's errors on validation runs, through the predictor itself. Returns the uncertainty entries and the lines
    of a report. `per_kernel`: {kernel: model} that predicts that kernel instead of `model` (with a joint fit, the fit
    without the kernel, so that the uncertainty is that of a kernel the model has not seen)."""
    groups = []  # (run, kernel, relative dynamic errors, predictions, measured total energies)
    clock = m.number(table.get("sm_clock_mhz"))
    off_clock = []
    low_share = 0
    for prefix in prefixes:
        with contextlib.redirect_stdout(io.StringIO()):
            rows = m.load_validation(prefix, table)
        for kernel in dict.fromkeys(r["kernel"] for r in rows):
            group = [r for r in rows if r["kernel"] == kernel]
            # Launches at another clock than the model's (throttled) are not what the model describes; energy_model.py
            # scores with the same filter.
            group, off = m.at_model_clock(group, clock)
            off_clock += [(os.path.basename(prefix), kernel, m.number(r["sm_clock_mhz"])) for r in off]
            if not group:  # every configuration of the kernel off the clock (at the power cap)
                continue
            predictor = (per_kernel or {}).get(kernel, model)
            predictions = [predictor.predict(r, m.number(r["kernel_s"]), strict=False) for r in group]
            # The measured energies use the validation run's own baseline, so the comparison is on the dynamic part.
            errors = np.array([p.dynamic_j / m.number(r["dynamic_energy_j"]) - 1 for p, r in zip(predictions, group)
                               if m.number(r["dynamic_energy_j"]) >= MIN_DYNAMIC_SHARE * m.number(r["energy_j"])])
            low_share += len(group) - len(errors)
            baseline = np.array([m.number(r["baseline_w"]) * m.number(r["kernel_s"]) for r in group])
            groups.append((os.path.basename(prefix), kernel, errors, predictions,
                           np.array([m.number(r["energy_j"]) for r in group]), baseline))

    def pooled(selection):
        variances = [g[2].var(ddof=1) for g in selection if len(g[2]) > 2]
        return float(np.sqrt(np.mean(variances)))

    if not groups:
        raise SystemExit("no calibration rows at the model's clock")
    kernels = sorted(set(g[1] for g in groups))
    relative = pooled(groups)
    per_kernel = {k: pooled([g for g in groups if g[1] == k]) for k in kernels}
    bias = float(np.mean([g[2].mean() for g in groups if len(g[2])]))
    # The bias changes from kernel to kernel: its spread is the uncertainty of an absolute prediction.
    kernel_bias = {k: float(np.mean([g[2].mean() for g in groups if g[1] == k and len(g[2])])) for k in kernels}
    between = float(np.std(list(kernel_bias.values()), ddof=1)) if len(kernels) > 1 else None

    # How the two-sd rule would have decided: pairs of configurations of one kernel, totals with the measured baseline.
    decided = right_decided = undecided = right_undecided = picks = confident = worst = 0
    regrets = []
    for _, _, _, predictions, measured, baseline in groups:
        totals = [p.dynamic_j + b for p, b in zip(predictions, baseline)]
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
        # With the contenders measured, the choice is the measured best among them and the first pick.
        candidates = [best] + contenders
        worst = max(worst, measured[candidates].min() / measured.min() - 1)

    lines = [f"Calibration on {len(groups)} kernel runs ({sum(len(g[4]) for g in groups)} configurations, kernels: "
             f"{', '.join(kernels)}):",
             f"  relative sd of the dynamic energy within a kernel: {100 * relative:.1f} %  (per kernel: "
             + ", ".join(f"{k} {100 * v:.1f}" for k, v in per_kernel.items()) + ")"]
    # The pooled sd is what the predictors use; the largest kernel's is stored next to it as the cautious value for a
    # kernel unlike the calibration's.
    largest = max(per_kernel, key=per_kernel.get)
    lines.append(f"  largest within one kernel: {100 * per_kernel[largest]:.1f} % ({largest}); the predictors use the pooled "
                 f"{100 * relative:.1f} %")
    lines += [f"  bias of the dynamic energy: {100 * bias:+.1f} %  (per kernel: "
              + ", ".join(f"{k} {100 * v:+.1f}" for k, v in kernel_bias.items()) + ")",
              f"  pairs told apart at {z:g} sd: {decided} of {decided + undecided} "
              f"({100 * decided / max(decided + undecided, 1):.0f} %), ordered right {100 * right_decided / max(decided, 1):.2f} %; "
              f"the rest ordered right {100 * right_undecided / max(undecided, 1):.0f} %",
              f"  first choice: regret mean {100 * np.mean(regrets):.2f} %, max {100 * max(regrets):.1f} %; confident in "
              f"{confident} of {picks} kernel runs; with the contenders measured, max regret {100 * worst:.1f} %"]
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
        "dynamic_relative_sd": relative, "dynamic_bias": bias,
        "dynamic_relative_sd_largest_kernel": {"kernel": largest, "sd": per_kernel[largest]},
        "dynamic_bias_sd_between_kernels": between,
        "calibration": {
            "runs": [os.path.basename(p) for p in prefixes], "kernels": kernels,
            "configurations": int(sum(len(g[4]) for g in groups)),
            "relative_sd_per_kernel": per_kernel,
            "bias_per_kernel": kernel_bias,
            "pairs_decided_share": decided / max(decided + undecided, 1),
            "pairs_decided_right": right_decided / max(decided, 1),
            "pairs_undecided_right": right_undecided / max(undecided, 1),
            "regret_mean": float(np.mean(regrets)), "regret_max": float(max(regrets)), "z": z,
            "left_out_off_clock": len(off_clock), "clock_tolerance": CLOCK_TOLERANCE,
        },
    }
    return uncertainty, lines


def dump(value, indent=0, width=150):
    """JSON with one line per entry: objects are spread over lines when they do not fit, lists hold one element per
    line (a probe, a source file)."""
    text = json.dumps(value)
    if len(text) + indent <= width or not isinstance(value, (dict, list)) or not value:
        return text
    pad = " " * (indent + 1)
    if isinstance(value, dict):
        return "{\n" + ",\n".join(pad + json.dumps(k) + ": " + dump(v, indent + 1, width) for k, v in value.items()) \
            + "\n" + " " * indent + "}"
    return "[\n" + ",\n".join(pad + json.dumps(v) for v in value) + "\n" + " " * indent + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power", required=True, help="probe runs, comma-separated (as for energy_model.py)")
    parser.add_argument("--counters", required=True, help="--profile runs of the probes, comma-separated (a probe's "
                        "counts come from the first that has it)")
    parser.add_argument("--add-power", help="power runs that only add probes, comma-separated: a probe enters from them "
                        "only if the --power runs lack it, and their baselines are not used (a short run of optional "
                        "groups, which repeats some probes, should change neither those nor the baseline slope)")
    parser.add_argument("--calibration", help="--validate runs for the uncertainty, comma-separated")
    parser.add_argument("--fit-kernels", help="--validate runs whose measured configurations join the fit (a joint fit "
                        "of probes and kernels, energy_model.fit), comma-separated; the uncertainty of their kernels then "
                        "comes from fits without each kernel")
    parser.add_argument("--kernel-weight", type=float, default=m.KERNEL_WEIGHT, help="the kernels' weight against the "
                        "probes in the joint fit (default %(default)g)")
    parser.add_argument("--output", required=True, help="the model file to write (e.g. rtx3090.model.json)")
    parser.add_argument("--application", help="the application model (tools/app_energy.py probes), or a model file "
                        "that carries one: stored as the section `application`, so that one file holds everything "
                        "app_energy.py score needs (the opcode table goes in with opcode_energy.py --into)")
    parser.add_argument("--busy-scale", type=float, help="the DRAM busy event's scale in GB/s (default: the RTX 3090's "
                        f"{m.energy_events.BUSY_SCALE_GBS:g} if this GPU's probes allow it, else their best scale; "
                        "tools/fit_busy.py shows the scan)")
    arguments = parser.parse_args()
    power, counters = arguments.power.split(","), arguments.counters.split(",")
    calibration = arguments.calibration.split(",") if arguments.calibration else []
    added = arguments.add_power.split(",") if arguments.add_power else []

    # The busy event's shape, and where its scale comes from (stored in the model file).
    scan = m.busy_scale_scan(power, counters, added)
    if arguments.busy_scale is None:
        arguments.busy_scale, busy_source, _ = m.busy_scale_choice(power, counters, added=added)
    else:
        busy_source = "given (--busy-scale)"
    if not (math.isfinite(arguments.busy_scale) and arguments.busy_scale > 0):
        raise SystemExit("--busy-scale must be a positive number of GB/s")

    with contextlib.redirect_stdout(io.StringIO()) as notes:
        probes, table = m.probe_table(power, counters, arguments.busy_scale, added=added)
    if not probes:
        raise SystemExit("no probe has both an energy and counters; check the prefixes")
    fit_runs = arguments.fit_kernels.split(",") if arguments.fit_kernels else []
    kernels = {}
    if fit_runs:
        with contextlib.redirect_stdout(io.StringIO()):
            fit_rows = {run: m.at_model_clock(m.load_validation(run, table), table.get("sm_clock_mhz"))[0]
                        for run in fit_runs}
        m.check_same_counters({"the probes": [r for prefix in counters for r in m.probe_rows(prefix)], **fit_rows})
        kernels = m.kernel_matrix(fit_rows, arguments.busy_scale)
    energies, fitted, unused = m.fit(probes, kernels, arguments.kernel_weight)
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
            "driver_version": provenance.get("driver_version"), "cuda_driver_version": provenance.get("cuda_driver_version"),
            "uuid": provenance.get("uuid"), "serial": provenance.get("serial"),
            "power_limit_w": provenance.get("power_limit_w"),
            # The workload power profiles the board enforced (Blackwell data-centre GPUs; null where not reported):
            # a model is valid for the profile it was calibrated under (NEWER_ARCHITECTURES_UPDATE §3.5).
            "power_profiles": (table.get("board") or {}).get("power_profiles_enforced"),
        },
        "tools": {"commit": tools_commit(), "events_sha256": sha256(os.path.join(os.path.dirname(os.path.abspath(
            __file__)), "energy_events.py"))},
        "options": {"busy_scale_gbs": arguments.busy_scale, "busy_scale_source": busy_source,
                    "busy_scale_scan": {"best_gbs": scan["best"], "interval_gbs": list(scan["interval"]),
                                        "event_needed": scan["needed"]}},
        "events": {name: {"pj": float(energies[name]),
                          "status": "no probe" if name in unused else ("fitted" if energies[name] > 0 else "zero")}
                   for name in m.EVENTS},
        "baseline": {"mean_w": float(table["baseline"]["mean_w"]),
                     "mean_temperature_c": float(table["baseline"]["mean_temperature_c"]),
                     "slope_w_per_c": float(table["baseline"]["slope_w_per_c"]),
                     # The idle GPU (for the accountings of energy_predictor.py): without a CUDA context (memory clock
                     # down), and with a context but no kernel (the mean of the run's idle rows with a context).
                     "idle_w": idle_power(table, context=False), "context_idle_w": idle_power(table, context=True)},
        # The names EnergyModel.h needs without the counter table: aliases (the same counter under another chip's name)
        # and the lsu pipe's instruction counters by memory space.
        "counters": {"required": sorted(name for name in present if "group" not in m.counter_table.ENTRIES[name]),
                     "groups": groups, "group_columns": {g: m.counter_table.GROUPS[g] for g in groups},
                     "aliases": dict(m.counter_table.CANONICAL),
                     "lsu_shared": list(m.energy_events.SHARED_INSTRUCTIONS),
                     "lsu_global": list(m.energy_events.GLOBAL_INSTRUCTIONS),
                     "optional": list(energy_predictor.OPTIONAL_COUNTERS)},
        "fit": {"probes": len(probes), "median_abs_error": float(np.median(np.abs(errors))),
                "within_10_pct": int((np.abs(errors) <= 0.10).sum()),
                # The joint fit: the kernels whose measured configurations refined the prices (none: probes only).
                "kernels": {"runs": [os.path.basename(r) for r in fit_runs], "weight": arguments.kernel_weight,
                            "names": sorted(kernels), "configurations": int(sum(len(v[1]) for v in kernels.values()))}
                if kernels else None},
        "probes": probe_records(power + added, probes, energies),
        "sources": {"power": [source(p, ".csv") for p in power] + [source(p, "_energy_table.json") for p in power],
                    # Runs that only added probes (--add-power).
                    "added_power": [source(p, ".csv") for p in added] + [source(p, "_energy_table.json") for p in added],
                    "counters": [source(p, ".csv") for p in counters],
                    "calibration": [source(p, "_validation.csv") for p in calibration],
                    "fit_kernels": [source(p, "_validation.csv") for p in fit_runs]},
    }
    # IMMA without a probe of its own (a GPU before sm_80, such as Turing with its m8n8k16 IMMA, or a counter run without
    # the IMMA count): priced as an HMMA warp instruction, as before IMMA had an event of its own, rather than as free.
    imma, tensor = data["events"]["inst tensor imma"], data["events"]["inst tensor"]
    if imma["status"] == "no probe" and tensor["status"] == "fitted":
        data["events"]["inst tensor imma"] = {"pj": tensor["pj"], "status": "as inst tensor"}
        unused = set(unused) - {"inst tensor imma"}
        notes.write("inst tensor imma: no IMMA probe in these runs, priced as inst tensor\n")
    data["uncertainty"] = {"dynamic_relative_sd": ASSUMED_RELATIVE_SD, "dynamic_bias": None, "calibration": None,
                           "assumed": True, "baseline_sd_w": baseline_scatter(power),
                           "baseline_unknown_temperature_sd_w": UNKNOWN_TEMPERATURE_C * data["baseline"]["slope_w_per_c"]}

    print(f"{data['device']['name']} (compute capability {data['device']['compute_capability']}) at "
          f"{data['device']['sm_clock_mhz']} MHz: {len(probes)} probes, "
          f"{sum(1 for e in data['events'].values() if e['status'] == 'fitted')} events priced, fit median error "
          f"{100 * data['fit']['median_abs_error']:.1f} %, {data['fit']['within_10_pct']} probes within 10 %")
    for line in notes.getvalue().splitlines():
        print("  " + line)
    print(f"  {m.describe_busy_scan(scan)}; the model uses {arguments.busy_scale:g} GB/s: {busy_source}")
    if unused:
        print("  no probe prices: " + ", ".join(sorted(unused)))
    if kernels:
        print(f"  joint fit with {data['fit']['kernels']['configurations']} configurations of {len(kernels)} kernels "
              f"(weight {arguments.kernel_weight:g}); probe median error {100 * data['fit']['median_abs_error']:.1f} %")
    if calibration:
        # A kernel of the joint fit is scored by the fit without it.
        per_kernel = {}
        for kernel, prices in (m.leave_kernels_out(probes, kernels, arguments.kernel_weight) if kernels else {}).items():
            copy = json.loads(json.dumps(data))
            for name, entry in copy["events"].items():
                if entry["status"] in ("fitted", "zero"):
                    entry["pj"] = float(prices[name])
            if copy["events"]["inst tensor imma"]["status"] == "as inst tensor":
                copy["events"]["inst tensor imma"]["pj"] = copy["events"]["inst tensor"]["pj"]
            per_kernel[kernel] = energy_predictor.Model(copy)
        uncertainty, lines = calibrate(energy_predictor.Model(data), calibration, table, per_kernel=per_kernel)
        if per_kernel:
            lines.insert(0, "Uncertainty from kernels predicted by a fit without them (leave one kernel out):")
        data["uncertainty"].update(uncertainty, assumed=False)
        print("\n".join(lines))
    else:
        print(f"No --calibration: the relative sd is assumed ({100 * ASSUMED_RELATIVE_SD:.0f} %, from an RTX 3090).")

    if arguments.application:
        with open(arguments.application) as file:
            application = json.load(file)
        application = application if application.get("format") == "energyprobes-app-model" \
            else application.get("application")
        if not application:
            raise SystemExit(f"--application: {arguments.application} holds no application model")
        if application.get("device") != data["device"]["name"]:
            raise SystemExit(f"--application: made on {application.get('device')}, the model on {data['device']['name']}")
        data["application"] = application
        print(f"Application model of {application.get('created')} stored (section application)")
    with open(arguments.output, "w") as file:
        file.write(dump(data) + "\n")
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
