#!/usr/bin/env python3
"""Fit per-event NNLS energy prices from probe runs and score rankings on validation kernels."""

import argparse
import collections
import contextlib
import io
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import energy_events  # noqa: E402
from energy_events import EVENTS, TIME_EVENTS, add_busy, counter, events, number, read_rows, value_of  # noqa: E402,F401
from ep_core import launch_s, probe_key as key_of, probe_label as label_of  # noqa: E402,F401
from ep_fit import (  # noqa: E402,F401
    CLOCK_TOLERANCE,
    PAIR_BINS as BINS,
    accumulate_pair_bins,
    at_model_clock,
    load_validation,
    regret as _regret,
)

# floor: the least energy (pJ per access) the fit divides this probe's error by (WEAK_SHARE)
Probe = collections.namedtuple("Probe", "label energy counts floor", defaults=(0.0,))

TWO_REGISTER_FFMA = "compute ffma"
LANES_PROBES = {f"compute {op}-lanes{n}" for op in ("ffma", "imad") for n in (1, 8)}
CHECK_PROBES = {"compute dmma", "compute hmma-sparse", "compute qmma-fp8"}
OPCODE_PREFIX = "compute opcode-"
REUSE_PROBES = {f"{OPCODE_PREFIX}ffma-{variant}" for variant in ("rr", "same", "reuse1", "reuse2")}
BROADCAST_TAG = "-bcast"
L1_BROADCAST_PREFIX = "L1 ld-bcast"
IMMA_PROBE = "compute imma"

MIN_EVENTS_PER_ACCESS = 0.1 / 32
MIN_PER_ACCESS = {"L2 sector miss request": 0.05, "DRAM row walk ns": 0.005}
MULTI_WAVE_RATIO = 1.10
FIXED_POWER_LIMIT = 0.5
KERNEL_WEIGHT = 1.0
# Probes with little power, as shares of the GPU's sleep baseline. Below UNMEASURABLE_SHARE a probe's energy cannot be told from the
# baseline: left out of the fit. Below WEAK_SHARE its error is divided by that share x its time instead of by its energy. Until
# 2026-12-17 neither existed, and one probe of the RTX 5050 (0.04 W of 46 W) set the L2 prices to 0.
UNMEASURABLE_SHARE = 0.01
WEAK_SHARE = 0.05
MIN_DYNAMIC_SHARE = 0.05  # configurations with less energy above the baseline do not count in a bias
# The kernels' own correction: the bias of kernels left out of the fit is divided out when it is more than CORRECTION_Z standard errors
# and comes from at least CORRECTION_KERNELS kernels
CORRECTION_Z = 2.0
CORRECTION_KERNELS = 5
THREAD_COUNTER = "smsp__thread_inst_executed.sum"

COUNTER_EVENTS = {
    name: entry["feeds"] for name, entry in counter_table.ENTRIES.items()
    if "feeds" in entry and not {"alias_of", "alternative", "optional"} & set(entry)
}

BUSY_SCALE_SOURCE = "RTX 3090 (dependent-load runs Instr and LowRate, 2026-11-05)"
BUSY_SCAN_GBS = tuple(float(f"{10 * 2 ** (k / 3):.3g}") for k in range(25))


def exercised(counts):
    """Boolean mask of events executed often enough across `counts` (`probes x EVENTS`) to enter NNLS."""
    return counts.max(axis=0) >= np.array([MIN_PER_ACCESS.get(name, MIN_EVENTS_PER_ACCESS) for name in EVENTS])


def multi_wave(row):
    duration, active = number(row.get("duration_s")), number(row.get("active_s"))
    return duration > 0 and active > 0 and duration / active > MULTI_WAVE_RATIO


def probe_rows(prefix):
    """Full-rate random-payload all-SM probe rows of `prefix.csv`."""
    return [r for r in read_rows(prefix + ".csv")
            if r["duty_pct"] == "100" and r.get("payload", "random") == "random" and r.get("active_sms", "all") == "all"]


def share_pj(table, times_ns, share):
    """`share` of the sleep baseline's power as energy (pJ) over a probe's time per access (0 if the time is unknown)."""
    return 1000 * share * float(table["baseline"]["mean_w"]) * float(np.mean(times_ns)) if times_ns else 0.0


def probe_energies(power_prefixes, added=()):
    """Extract probe energies (pJ/access), reference baseline table, and access durations (ns) from power runs."""
    tables, collected, times = [], collections.defaultdict(list), collections.defaultdict(list)
    main_keys = set()
    for index, prefix in enumerate(list(power_prefixes) + list(added)):
        adds = index >= len(power_prefixes)
        if adds and not main_keys:
            main_keys = set(collected) | set(times)
        with open(prefix + "_energy_table.json") as file:
            run_table = json.load(file)
        if not adds:
            tables.append(run_table)
        duties = collections.Counter(
            key_of(r) for r in read_rows(prefix + ".csv")
            if r["duty_pct"] not in ("-", "") and r.get("payload", "random") == "random"
            and r.get("active_sms", "all") == "all"
        )
        full_rate = {key_of(r): r for r in probe_rows(prefix)}
        waves = sorted(label_of(key) for key, row in full_rate.items() if multi_wave(row))
        if waves:
            print(f"WARNING: {prefix}: {len(waves)} probe rows ran in more than one wave (duration_s / active_s > "
                  f"{MULTI_WAVE_RATIO:.2f}; fewer blocks per SM fit than the probe launches), their power is not one "
                  "steady state: " + ", ".join(waves))
        run = {}
        for key, row in full_rate.items():
            if adds and key in main_keys:
                continue
            if number(row["accesses_per_launch"]) > 0 and launch_s(row) > 0:
                times[key].append(launch_s(row) / number(row["accesses_per_launch"]) * 1e9)
            if duties[key] == 1 and number(row["pj_per_access"]) > 0 and row.get("valid", "1") == "1":
                run[key] = number(row["pj_per_access"])
        for fit_entry in run_table["fits"]:
            if fit_entry.get("payload", "random") != "random" or fit_entry["pj_per_access"] is None:
                continue
            key = key_of(fit_entry)
            if adds and key in main_keys:
                continue
            run[key] = float(fit_entry["pj_per_access"])
            row = full_rate.get(key)
            if (row is not None and number(row["pj_per_access"]) > 0 and fit_entry["fixed_w"] is not None
                    and abs(fit_entry["fixed_w"]) > FIXED_POWER_LIMIT * (number(row["power_w"]) - number(row["baseline_w"]))):
                run[key] = number(row["pj_per_access"])
                print(f"{prefix}: {label_of(key)}: fit not linear (fixed {fit_entry['fixed_w']:.1f} W), using duty 100: "
                      f"{run[key]:.2f} instead of {float(fit_entry['pj_per_access']):.2f} pJ per access")
        loop, two, three = (("compute", name, 0) for name in ("ffma-loop", "ffma", "ffma3"))
        if loop in run and two in run and three in run:
            run[loop] += run[three] - run[two]
        for key, energy in run.items():
            collected[key].append(energy)
    energies = {key: float(np.mean(values)) for key, values in collected.items()}
    table = dict(max(tables, key=lambda t: t["baseline"].get("runs", 0)))
    for key in sorted(energies):
        if not energies[key] > 0:
            print(f"{label_of(key)}: energy {energies.pop(key):.2f} pJ per access is not above 0, left out of the fit")
        elif energies[key] < share_pj(table, times[key], UNMEASURABLE_SHARE):
            watts = energies[key] / float(np.mean(times[key])) / 1000
            print(f"{label_of(key)}: {watts:.2f} W cannot be told from the baseline of {table['baseline']['mean_w']:.0f} W (less than "
                  f"{100 * UNMEASURABLE_SHARE:.0f} %), left out of the fit")
            del energies[key]
    sloped = ([t["baseline"]["slope_w_per_c"] for t in tables if t["baseline"].get("runs", 3) >= 3]
              or [t["baseline"]["slope_w_per_c"] for t in tables])
    table["baseline"] = dict(table["baseline"], slope_w_per_c=float(np.mean(sloped)))
    return energies, table, times


def _is_check_probe(probe):
    return (
        probe.label in CHECK_PROBES
        or (probe.label == IMMA_PROBE and not probe.counts["inst tensor imma"] > 0)
        or (probe.label in LANES_PROBES and not probe.counts["inst inactive lanes"] > 0)
        or probe.label.startswith(OPCODE_PREFIX)
        or (BROADCAST_TAG in probe.label
            and not (probe.label.startswith(L1_BROADCAST_PREFIX) and probe.counts["L1 read wavefront"] > 0))
    )


def probe_table(power_prefixes, counters_prefixes, busy_scale=None, checks=False, added=(), without=(), weak_share=WEAK_SHARE):
    """Build `Probe` tuples (fitted probes by default, or check probes when `checks=True`) and the reference table."""
    energies, table, times = probe_energies(power_prefixes, added)
    probes = {}
    for row in (r for prefix in counters_prefixes for r in probe_rows(prefix)):
        key = key_of(row)
        accesses = number(row["accesses_per_launch"])
        if key in energies and key not in probes and accesses > 0 and row.get("smsp__inst_executed.sum"):
            counts = add_busy({name: value / accesses for name, value in events(row).items()},
                              float(np.mean(times[key])) if times[key] else math.nan, busy_scale)
            counts.update({name: 0.0 for name in without})
            probes[key] = Probe(label_of(key), energies[key], counts, share_pj(table, times[key], weak_share))
    kept = [p for p in probes.values() if p.label != TWO_REGISTER_FFMA or ("compute", "ffma3", 0) not in probes]
    if checks:
        return [p for p in kept if _is_check_probe(p)], table
    reuse = REUSE_PROBES <= {p.label for p in kept}
    kept = [p for p in kept if not _is_check_probe(p) or (reuse and p.label in REUSE_PROBES)]
    weak = [p.label for p in kept if p.energy < p.floor]
    if weak:
        print(f"{len(weak)} probes below {100 * weak_share:.0f} % of the baseline's power, weighted in the fit as if they were at it: "
              + ", ".join(weak))
    return kept, table


def fit_divisors(probes):
    """What the fit divides each probe's error by: its energy, or its floor where the probe is weak."""
    return np.array([max(p.energy, p.floor) for p in probes])


def kernel_matrix(validations, busy_scale=None):
    """Per-kernel `(event_matrix, measured_dynamic_j, measured_total_j)` arrays for joint fitting."""
    collected = collections.defaultdict(lambda: ([], [], []))
    for rows in validations.values():
        for row in rows:
            counts = add_busy(events(row), number(row["kernel_s"]) * 1e9, busy_scale)
            a, dynamic, total = collected[row["kernel"]]
            a.append([counts[name] for name in EVENTS])
            dynamic.append(number(row["dynamic_energy_j"]))
            total.append(number(row["energy_j"]))
    return {kernel: (np.array(a), np.array(d), np.array(t)) for kernel, (a, d, t) in collected.items()}


def fit(probes, kernels=None, weight=KERNEL_WEIGHT):
    """Fit per-event energies (pJ) by relative-error NNLS (optionally jointly with `kernels`)."""
    a = np.array([[p.counts[name] for name in EVENTS] for p in probes])
    b = np.array([p.energy for p in probes])
    divisors = fit_divisors(probes)
    used = exercised(a)
    blocks, targets = [a[:, used] / divisors[:, None]], [b / divisors]
    if kernels and weight > 0:
        blocks[0], targets[0] = blocks[0] / np.sqrt(len(probes)), targets[0] / np.sqrt(len(probes))
        for counts, dynamic, total in kernels.values():
            share = np.sqrt(weight / len(kernels) / len(dynamic))
            blocks.append(counts[:, used] * 1e-12 / total[:, None] * share)
            targets.append(dynamic / total * share)
    scaled = np.vstack(blocks)
    norms = scaled.max(axis=0)
    norms[norms == 0] = 1.0
    solution, _ = nnls(scaled / norms, np.concatenate(targets))
    coefficients = np.zeros(len(EVENTS))
    coefficients[used] = solution / norms
    return dict(zip(EVENTS, coefficients)), a @ coefficients, {name for name, flag in zip(EVENTS, used) if not flag}


def leave_kernels_out(probes, kernels, weight=KERNEL_WEIGHT):
    """Leave-one-kernel-out joint fits `{kernel: energies}`."""
    return {kernel: fit(probes, {k: v for k, v in kernels.items() if k != kernel}, weight)[0] for kernel in kernels}


def kernel_biases(kernels, price_of):
    """Bias of each kernel's predicted energy above the baseline (`kernels`: kernel_matrix, `price_of(kernel)`: its prices)."""
    biases = {}
    for kernel, (counts, dynamic, total) in kernels.items():
        prices = np.array([price_of(kernel)[name] for name in EVENTS])
        enough = dynamic >= MIN_DYNAMIC_SHARE * total
        if enough.any():
            biases[kernel] = float(np.mean((counts[enough] @ prices) * 1e-12 / dynamic[enough]) - 1)
    return biases


def mean_bias(biases):
    """The mean over the kernels (each counts once) and its standard error (NaN below two kernels)."""
    values = list(biases.values())
    if len(values) < 2:
        return (values or [0.0])[0], math.nan
    return float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(len(values)))


def correction_divisor(bias, standard_error):
    """What to divide a predicted energy above the baseline by: 1 + bias where the bias is clear (CORRECTION_Z), else 1."""
    return 1.0 + bias if abs(bias) > CORRECTION_Z * standard_error else 1.0


def correction_of(biases):
    """The model file's record: what to divide the kernels' energy above the baseline by, and where that comes from."""
    bias, error = mean_bias(biases)
    divisor = correction_divisor(bias, error) if len(biases) >= CORRECTION_KERNELS else 1.0
    return {"divide_by": divisor, "bias": bias, "standard_error": None if math.isnan(error) else error, "kernels": len(biases)}


def without(values, kernel):
    return {name: value for name, value in values.items() if name != kernel}


def kernel_correction(probes, kernels, left_out, weight=KERNEL_WEIGHT):
    """The correction of the model's kernels, from kernels left out of the fit (`left_out`: leave_kernels_out), and for every kernel
    the same without any part of it: from the others, each predicted by a fit without itself and without that kernel."""
    correction = correction_of(kernel_biases(kernels, left_out.get))
    own = dict.fromkeys(kernels, 1.0)
    if correction["divide_by"] != 1.0:
        pairs = {}
        for kernel in kernels:
            for other in kernels:
                key = frozenset((kernel, other))
                if kernel != other and key not in pairs:
                    pairs[key] = fit(probes, {k: v for k, v in kernels.items() if k not in key}, weight)[0]
            biases = kernel_biases(without(kernels, kernel), lambda other, k=kernel: pairs[frozenset((k, other))])
            own[kernel] = correction_divisor(*mean_bias(biases))
    return correction, own


def corrected(energies, divisor):
    return {name: energy / divisor for name, energy in energies.items()}


def describe_correction(correction):
    error = correction["standard_error"]
    text = (f"Bias above the baseline of kernels left out of the fit: {100 * correction['bias']:+.1f} +- "
            f"{100 * (math.nan if error is None else error):.1f} % (standard error over {correction['kernels']} kernels): ")
    if correction["kernels"] < CORRECTION_KERNELS:
        return text + f"fewer than {CORRECTION_KERNELS} kernels, no correction"
    if correction["divide_by"] == 1.0:
        return text + f"not more than {CORRECTION_Z:g} standard errors, no correction"
    return text + f"the model divides the energy above the baseline of kernels by {correction['divide_by']:.3f}"


def busy_scale_scan(power_prefixes, counters_prefixes, added=()):
    """Profile-likelihood scan of `BUSY_SCAN_GBS` on the probe NNLS residuals."""
    def sse(scale):
        with contextlib.redirect_stdout(io.StringIO()):
            probes, _ = probe_table(power_prefixes, counters_prefixes, scale, added=added)
        _, fitted, unused = fit(probes)
        energies = np.array([p.energy for p in probes])
        return float(np.sum(((fitted - energies) / fit_divisors(probes)) ** 2)), len(probes), len(EVENTS) - len(unused)

    scan = [(scale, sse(scale)[0]) for scale in BUSY_SCAN_GBS]
    none, n, events_used = sse(1e12)
    best, smallest = min(scan, key=lambda s: s[1])
    bound = smallest + 3.84 * smallest / max(n - events_used, 1)
    inside = [scale for scale, value in scan if value <= bound]
    interval = (None if inside[0] == scan[0][0] else inside[0], None if inside[-1] == scan[-1][0] else inside[-1])
    return {"scan": scan, "none": none, "best": best, "interval": interval, "bound": bound, "needed": none > bound}


def busy_scale_choice(power_prefixes, counters_prefixes, inherited=None, added=()):
    """Choose `inherited` (`BUSY_SCALE_GBS`) if within the 95 % probe interval, else the scan's best scale."""
    inherited = inherited or energy_events.BUSY_SCALE_GBS
    result = busy_scale_scan(power_prefixes, counters_prefixes, added)
    low, high = result["interval"]
    if (low is None or inherited >= low) and (high is None or inherited <= high):
        return inherited, f"the value fitted on the {BUSY_SCALE_SOURCE}, inside this GPU's interval", result
    return result["best"], "fitted on these probes (the inherited value is outside this GPU's interval)", result


def describe_busy_scan(result):
    low, high = result["interval"]
    text = (f"DRAM busy scale: best fit of the probes at {result['best']:g} GB/s; 95 % interval "
            f"{'<' + format(BUSY_SCAN_GBS[0], 'g') if low is None else format(low, 'g')} to "
            f"{'>' + format(BUSY_SCAN_GBS[-1], 'g') if high is None else format(high, 'g')} GB/s")
    text += ("; without the event the fit is worse (sum of squared errors " if result["needed"]
             else "; the probes do not need the event (sum of squared errors ")
    return text + f"{result['none']:.3f} against {min(v for _, v in result['scan']):.3f})"


def counters_present(rows):
    return {name for name in COUNTER_EVENTS if any(not math.isnan(value_of(row, name)) for row in rows)}


def check_same_counters(sources):
    """Ensure every required event-feeding counter is collected in all `sources` or in none."""
    present = {name: counters_present(rows) for name, rows in sources.items() if rows}
    partial = sorted(set.union(*present.values()) - set.intersection(*present.values())) if present else []
    if partial:
        raise SystemExit(
            "counters the model needs are in some runs and not in others (they would count as 0 there):\n"
            + "\n".join(f"  {name} ({COUNTER_EVENTS[name]}): not in "
                        + ", ".join(s for s, names in present.items() if name not in names) for name in partial)
            + "\nprofile the runs with the same counters (tools/counters.json)"
        )
    threads = {name: any(not math.isnan(value_of(r, THREAD_COUNTER)) for r in rows) for name, rows in sources.items() if rows}
    if len(set(threads.values())) > 1:
        print(f"WARNING: {THREAD_COUNTER} is in " + ", ".join(n for n, has in threads.items() if has) + " and not in "
              + ", ".join(n for n, has in threads.items() if not has) + ": \"inst inactive lanes\" counts as 0 where it is "
              "missing (recount those runs: --recount)")


def predict(rows, energies, busy_scale=None, per_kernel=None):
    """Predict `(kernel, measured_dyn, pred_dyn, measured_total, pred_total, time_only_total)` per row."""
    mean_power = np.mean([number(r["energy_j"]) / number(r["kernel_s"]) for r in rows])
    results = []
    for row in rows:
        counts = add_busy(events(row), number(row["kernel_s"]) * 1e9, busy_scale)
        prices = (per_kernel or {}).get(row["kernel"], energies)
        dynamic = sum(counts[name] * prices[name] for name in EVENTS) * 1e-12
        kernel_s = number(row["kernel_s"])
        results.append((row["kernel"], number(row["dynamic_energy_j"]), dynamic, number(row["energy_j"]),
                        number(row["baseline_w"]) * kernel_s + dynamic, mean_power * kernel_s))
    return results


def score(validations, energies, busy_scale=None, clock_mhz=None, per_kernel=None):
    """Print per-kernel error, regret, and pairwise ordering accuracy; return summary rows."""
    lines = []
    pairs = {b: [0, 0, 0] for b in BINS}
    if clock_mhz is not None:
        filtered, left_out = {}, []
        for run, rows in validations.items():
            filtered[run], off = at_model_clock(rows, clock_mhz)
            left_out += [(os.path.basename(run), r["kernel"]) for r in off]
        total = sum(len(rows) for rows in validations.values())
        suffix = ("; left out off the clock: " + ", ".join(
            f"{run} {kernel} {n}" for (run, kernel), n in collections.Counter(left_out).items()
        )) if left_out else ""
        print(f"\nScope: fixed clock, {number(clock_mhz):.0f} MHz +- {100 * CLOCK_TOLERANCE:.0f} %: "
              f"{total - len(left_out)} of {total} configurations{suffix}")
        validations = {run: rows for run, rows in filtered.items() if rows}
    else:
        print("\nScope: all clocks (off-clock and power-capped launches included; not the fixed-clock model's scope)")

    for run, rows in validations.items():
        results = predict(rows, energies, busy_scale, per_kernel)
        for kernel in dict.fromkeys(r[0] for r in results):
            _, measured_dyn, dyn, measured, predicted, constant = map(
                np.array, zip(*[r for r in results if r[0] == kernel])
            )
            error = dyn / measured_dyn - 1
            lines.append((os.path.basename(run), kernel, len(error), error.std(), error.mean(),
                          np.abs(predicted / measured - 1).mean(), _regret(measured, predicted),
                          _regret(measured, constant), float(np.median(1 - measured_dyn / measured))))
            accumulate_pair_bins(pairs, measured, predicted, constant)

    print(f"\n  {'run':16} {'kernel':14} {'n':>3} {'scatter':>8} {'bias':>7} {'total MAPE':>11} {'regret':>7} "
          f"{'regret, time only':>18} {'baseline share':>15}")
    for run, kernel, n, sd, bias, mape, reg, reg_time, share in lines:
        print(f"  {run:16} {kernel:14} {n:3d} {100 * sd:7.1f}% {100 * bias:+6.1f}% {100 * mape:10.1f}% "
              f"{100 * reg:6.1f}% {100 * reg_time:17.1f}% {100 * share:14.0f}%")
    print(f"  mean over the kernel runs: scatter {100 * np.mean([l[3] for l in lines]):.1f} %, bias "
          f"{100 * np.mean([l[4] for l in lines]):+.1f} %, total MAPE {100 * np.mean([l[5] for l in lines]):.1f} %, "
          f"max regret {100 * max(l[6] for l in lines):.1f} % (time only {100 * max(l[7] for l in lines):.1f} %), "
          f"mean regret {100 * np.mean([l[6] for l in lines]):.2f} % (time only {100 * np.mean([l[7] for l in lines]):.2f} %)")
    print(f"  the baseline is {100 * np.mean([l[8] for l in lines]):.0f} % of the energy: its share of every error is 0, so read the "
          "bias and the scatter (energy above the baseline) too")
    print("  pairs of configurations of one kernel ordered correctly, model / time only, by measured difference:")
    for (low, high), (model_ok, time_ok, n) in pairs.items():
        if n:
            label = f"{100 * low:.0f}-{100 * high:.0f} %" if high != float("inf") else f">{100 * low:.0f} %"
            print(f"    {label:9} {100 * model_ok / n:5.1f} % / {100 * time_ok / n:5.1f} %   ({n} pairs)")
    return lines


def identifiability(probes, top=6):
    """Condition number and top correlated event pairs of the scaled probe matrix."""
    raw = np.array([[p.counts[name] for name in EVENTS] for p in probes])
    energies = fit_divisors(probes)
    a = raw / energies[:, None]
    often = exercised(raw)
    used = [i for i in range(len(EVENTS)) if a[:, i].max() * energies.max() > 0 and often[i]]
    scaled = a[:, used] / a[:, used].max(axis=0)
    singular = np.linalg.svd(scaled, compute_uv=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(scaled.T)
    pairs = sorted(((abs(correlation[i, j]), EVENTS[used[i]], EVENTS[used[j]])
                    for i in range(len(used)) for j in range(i + 1, len(used))
                    if np.isfinite(correlation[i, j])), reverse=True)[:top]
    return float(singular[0] / singular[-1]), pairs


def bootstrap(probes, validations, samples, seed=1, busy_scale=None):
    """Bootstrap probe resamplings preserving exercised events; report price percentiles and ranking stability."""
    rng = np.random.default_rng(seed)
    configurations = [(run, r) for run, rows in validations.items() for r in rows]
    counts = np.array([[add_busy(events(r), number(r["kernel_s"]) * 1e9, busy_scale)[name] for name in EVENTS]
                       for _, r in configurations]) * 1e-12
    baseline = np.array([number(r["baseline_w"]) * number(r["kernel_s"]) for _, r in configurations])
    measured = np.array([number(r["energy_j"]) for _, r in configurations])
    groups = collections.defaultdict(list)
    for index, (run, r) in enumerate(configurations):
        groups[(run, r["kernel"])].append(index)

    prices, predictions, regrets = [], [], []
    _, _, unused_full = fit(probes)
    counts_all = np.array([[p.counts[name] for name in EVENTS] for p in probes])
    exercised_full = exercised(counts_all)
    while len(prices) < samples:
        draw = rng.integers(0, len(probes), len(probes))
        if not np.array_equal(exercised(counts_all[draw]), exercised_full):
            continue
        energies, _, unused = fit([probes[i] for i in draw])
        if unused != unused_full:
            continue
        coefficients = np.array([energies[name] for name in EVENTS])
        prices.append(coefficients)
        dynamic = counts @ coefficients
        predictions.append(dynamic)
        total = baseline + dynamic
        regrets.append(max(_regret(measured[g], total[g]) for g in groups.values()))

    prices, predictions = np.array(prices), np.array(predictions)
    totals = predictions + baseline
    flips = pairs = 0
    for indices in groups.values():
        for i, j in itertools.combinations(indices, 2):
            order = totals[:, i] < totals[:, j]
            flips += min(order.mean(), 1 - order.mean()) > 0.10
            pairs += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = np.nanmedian(predictions.std(axis=0) / predictions.mean(axis=0))
    percentiles = {name: tuple(np.percentile(prices[:, k], [5, 50, 95])) for k, name in enumerate(EVENTS)}
    return percentiles, float(spread), flips / pairs if pairs else math.nan, float(np.percentile(regrets, 95))


def unpriced_events(rows, unused):
    lines = []
    for name in sorted(unused):
        kernels = sorted({row["kernel"] for row in rows if events(row)[name] > 0})
        if kernels:
            lines.append(f"WARNING: no probe exercises '{name}', so it costs 0 in the model, but these kernels count it: "
                         + ", ".join(kernels))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power", required=True, help="probe run prefix(es), comma-separated")
    parser.add_argument("--counters", required=True, help="--profile run prefix(es), comma-separated")
    parser.add_argument("--add-power", default="", help="power runs that only add probes, comma-separated")
    parser.add_argument("--without-events", default="", help="events forced to 0, comma-separated")
    parser.add_argument("--validation", help="--validate run prefixes, comma-separated")
    parser.add_argument("--fit-kernels", default="", help="--validate runs included in a joint fit, comma-separated")
    parser.add_argument("--kernel-weight", type=float, default=KERNEL_WEIGHT, help="joint-fit weight of kernels (default %(default)g)")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N", help="refit on N probe bootstrap resamplings")
    parser.add_argument("--leave-out", default="", help="kernels excluded from scoring, comma-separated")
    parser.add_argument("--all-clocks", action="store_true", help="score off-clock configurations too")
    parser.add_argument("--busy-scale", type=float, default=energy_events.BUSY_SCALE_GBS, help="DRAM busy scale in GB/s")
    parser.add_argument("--weak-share", type=float, default=WEAK_SHARE, help="probes below this share of the baseline's power weigh "
                        "as if they were at it (default %(default)g; 0: every probe by its own energy, as before 2026-12-17)")
    args = parser.parse_args()

    added = list(filter(None, args.add_power.split(",")))
    without = list(filter(None, args.without_events.split(",")))
    if set(without) - set(EVENTS):
        raise SystemExit("--without-events: unknown events: " + ", ".join(sorted(set(without) - set(EVENTS))))
    probes, table = probe_table(args.power.split(","), args.counters.split(","), args.busy_scale, added=added, without=without,
                                weak_share=args.weak_share)
    if not probes:
        raise SystemExit("no probe has both an energy and counters; check the prefixes")

    fit_runs = list(filter(None, args.fit_kernels.split(",")))
    kernels = {}
    if fit_runs:
        fit_rows = {run: at_model_clock(load_validation(run, table), table.get("sm_clock_mhz"))[0] for run in fit_runs}
        kernels = kernel_matrix(fit_rows, args.busy_scale)
        print(f"Joint fit: the probes and {sum(len(v[1]) for v in kernels.values())} configurations of {len(kernels)} "
              f"kernels ({', '.join(sorted(kernels))}), kernel weight {args.kernel_weight:g}")

    energies, fitted, unused = fit(probes, kernels, args.kernel_weight)
    print(f"Fit over {len(probes)} probes (pJ per access: measured, model, error):")
    for probe, model_e in zip(probes, fitted):
        print(f"  {probe.label:34} {probe.energy:9.2f} {model_e:9.2f} {100 * (model_e / probe.energy - 1):+6.1f} %")
    errors = np.abs(fitted / np.array([p.energy for p in probes]) - 1)
    print(f"  median error {100 * np.median(errors):.1f} %, {int((errors <= 0.10).sum())} of {len(probes)} within 10 %")

    with contextlib.redirect_stdout(io.StringIO()):  # its notes are the ones above
        checks, _ = probe_table(args.power.split(","), args.counters.split(","), args.busy_scale, checks=True,
                                added=added, without=without)
    if checks:
        print("Checks, not in the fit (the optional tensor, lanes, opcode and broadcast probes; pJ per access: measured, "
              "model, error):")
        for probe in checks:
            model_e = sum(probe.counts[name] * energies[name] for name in EVENTS)
            print(f"  {probe.label:34} {probe.energy:9.2f} {model_e:9.2f} {100 * (model_e / probe.energy - 1):+6.1f} %")

    print("\nEnergy per event (pJ; 'no probe': no probe exercises it, so it counts as 0; DRAM busy: pJ per ns = mW):")
    for name in EVENTS:
        print(f"  {name:32} {energies[name]:9.1f}" + ("  no probe" if name in unused else ""))

    if args.validation:
        left_out = set(filter(None, args.leave_out.split(",")))
        validations = {run: [r for r in load_validation(run, table) if r["kernel"] not in left_out]
                       for run in args.validation.split(",")}
        check_same_counters({"the probes": [r for prefix in args.counters.split(",") for r in probe_rows(prefix)], **validations})
        for line in unpriced_events([row for rows in validations.values() for row in rows], set(unused) - set(without)):
            print(line)
        target_clock = None if args.all_clocks else table.get("sm_clock_mhz")
        score(validations, energies, args.busy_scale, target_clock)
        if kernels:
            left_out = leave_kernels_out(probes, kernels, args.kernel_weight)
            print("\nThe same, each kernel predicted by a joint fit without it (how the model does on a kernel it has not seen):")
            score(validations, energies, args.busy_scale, target_clock, per_kernel=left_out)
            correction, own = kernel_correction(probes, kernels, left_out, args.kernel_weight)
            print("\n" + describe_correction(correction))
            if correction["divide_by"] != 1.0:
                print("With it, each kernel's correction estimated from the other kernels:")
                score(validations, energies, args.busy_scale, target_clock,
                      per_kernel={k: corrected(prices, own[k]) for k, prices in left_out.items()})

    condition, pairs = identifiability(probes)
    print(f"\nIdentifiability: condition number of the fit's scaled matrix {condition:.0f}; most correlated events over the "
          "probes (their prices trade off, compare sums): " + "; ".join(f"{a} / {b} {r:.2f}" for r, a, b in pairs))
    if args.bootstrap:
        scored = {}
        if args.validation:
            for run, rows in validations.items():
                scored[run] = rows if args.all_clocks else at_model_clock(rows, table.get("sm_clock_mhz"))[0]
        percentiles, spread, flips, reg = bootstrap(probes, scored, args.bootstrap, busy_scale=args.busy_scale)
        print(f"Bootstrap over the probes ({args.bootstrap} resamplings): prices as statistical proxies, 5th / 50th / "
              "95th percentile (pJ):")
        for name in EVENTS:
            low, middle, high = percentiles[name]
            if high > 0:
                print(f"  {name:32} {low:9.1f} {middle:9.1f} {high:9.1f}")
        if scored:
            print(f"  predicted dynamic energy of the validation configurations: median relative sd {100 * spread:.1f} %; "
                  f"pairs of one kernel whose order flips in more than 10 % of the resamplings: {100 * flips:.1f} %; "
                  f"largest regret, 95th percentile: {100 * reg:.1f} %")


if __name__ == "__main__":
    main()
