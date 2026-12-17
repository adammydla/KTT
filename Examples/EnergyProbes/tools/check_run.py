#!/usr/bin/env python3
"""Diagnostic checks of a probe power run (and optional `--profile` counter run)."""

import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import energy_events  # noqa: E402
from ep_core import fit_sleep_line, number, probe_key, read_rows as read  # noqa: E402,F401

CLOCK_TOLERANCE_PCT = 2.0
SAME_PATH_TOLERANCE = 0.10
ORDER_TOLERANCE = 0.05
NOISE_FACTOR = 3.0
NOISE_LIMIT = 0.25
DUTY_OVERSHOOT = 1.5
SYSMEM_PER_ACCESS = 0.01
DRAM_SHARE = 0.85    # a load at DRAM gets at least this share of its L2 sectors from DRAM
FAR_FROM_LIMIT = 0.9  # sw-power-cap means nothing while the power stays below this share of the limit and the clock does not move


class Report:
    def __init__(self):
        self.counts = {"PASS": 0, "WARN": 0, "FAIL": 0}

    def add(self, status, name, detail):
        self.counts[status] += 1
        print(f"{status:4}  {name:34} {detail}")

    def check(self, passed, name, detail, failure="FAIL"):
        self.add("PASS" if passed else failure, name, detail)


def r_blocks(row):
    note = row["note"].split("registers:", 1)[1]
    return note.split(" of ", 1)[1].split()[0] if " of " in note else "?"


def is_probe(row):
    return row["level"] not in ("idle", "baseline", "reference")


def full_rate(rows):
    return {probe_key(r): r for r in rows if is_probe(r) and r["duty_pct"] == "100"}


def read_fits(prefix):
    with open(prefix + "_energy_table.json") as file:
        fits = json.load(file)["fits"]
    return [{k: "" if v is None else str(v) for k, v in f.items()} for f in fits if f.get("payload", "random") == "random"]


def compute_capability(prefix):
    with open(prefix + "_energy_table.json") as file:
        table = json.load(file)
    value = number(table.get("compute_capability"))
    return counter_table.device_compute_capability(table.get("device") or "") if math.isnan(value) else value


def power_limit(prefix):
    """The board power limit (W) the run recorded, NaN if it did not."""
    with open(prefix + "_energy_table.json") as file:
        return number((json.load(file).get("provenance") or {}).get("power_limit_w"))


def fit_table(fits):
    return {probe_key(f): f for f in fits}


def energy(fits, level, operation, width):
    fit = fits.get((level, operation, width))
    return number(fit["pj_per_access"]) if fit else math.nan


def sleep_points(rows):
    sleeps = [r for r in rows if r["probe"].startswith("sleep-") and not r["probe"].startswith("sleep-sm")]
    return [(number(r["temperature_c"]), number(r["power_w"])) for r in sleeps
            if not (math.isnan(number(r["temperature_c"])) or math.isnan(number(r["power_w"])))]


def baseline_noise(rows):
    """Residual SD (W) of sleep rows around their temperature line (mean when span < 2 C)."""
    points = sleep_points(rows)
    if len(points) < 3:
        return math.nan
    _, _, _, _, line_residual, _, _ = fit_sleep_line(points)
    return math.sqrt(line_residual / (len(points) - 2))


def fit_rows(rows, fit):
    duties = fit["duties"].split("/")
    return [r for r in rows if r["operation"] == fit["operation"] and r["level"] == fit["level"]
            and r["width_bytes"] == fit["width_bytes"] and r["footprint_bytes"] == fit["footprint_bytes"]
            and r["duty_pct"] in duties and not math.isnan(number(r["pj_per_access"]))]


def fit_residual(rows, fit):
    y = [number(r["power_w"]) - number(r["baseline_w"]) for r in fit_rows(rows, fit)]
    r2 = number(fit["r2"])
    if len(y) < 3 or math.isnan(r2):
        return math.nan
    mean = sum(y) / len(y)
    return math.sqrt(max(1 - r2, 0.0) * sum((v - mean) ** 2 for v in y) / (len(y) - 2))


def slope_error(rows, fit, noise):
    x = [number(r["accesses_per_launch"]) / number(r["duration_s"]) for r in fit_rows(rows, fit)]
    e_j = number(fit["pj_per_access"]) * 1e-12
    if len(x) < 2 or math.isnan(noise) or not e_j > 0:
        return math.nan
    mean = sum(x) / len(x)
    sxx = sum((v - mean) ** 2 for v in x)
    return noise / math.sqrt(sxx) / e_j if sxx > 0 else math.nan


def check_baseline_temperature(probes, powers, temperatures, report):
    hottest = max((number(r["temperature_c"]) for r in probes if not math.isnan(number(r["temperature_c"]))),
                  default=math.nan)
    n = len(temperatures)
    mean_t, _, slope, residual, _, sxx, span = fit_sleep_line(list(zip(temperatures, powers)))
    if n < 3 or sxx == 0:
        report.add("WARN", "baseline follows temperature", f"{n} sleeps at one temperature, no slope")
        return
    error = math.sqrt(residual / (n - 2) / sxx)
    detail = (f"sleeps {min(temperatures):.1f}-{max(temperatures):.1f} C, slope {slope:.2f} +- {error:.2f} W/C; "
              f"hottest row {hottest:.1f} C")
    row_temperatures = [number(r["temperature_c"]) for r in probes if not math.isnan(number(r["temperature_c"]))]
    if row_temperatures and span >= 2.0:
        beyond = [t for t in row_temperatures if t > max(temperatures) + 2.0 or t < min(temperatures) - 2.0]
        distance = max(max(row_temperatures) - max(temperatures), min(temperatures) - min(row_temperatures), 0.0)
        report.check(error * distance <= 0.5, "sleeps cover the probes' temperatures",
                     f"rows {min(row_temperatures):.1f}-{max(row_temperatures):.1f} C, sleeps "
                     f"{min(temperatures):.1f}-{max(temperatures):.1f} C ({len(beyond)} of {len(row_temperatures)} rows more "
                     f"than 2 C outside); baseline at the farthest row +- {error * distance:.2f} W (limit 0.5 W)",
                     failure="WARN")
    if span >= 2.0:
        report.add("PASS", "baseline follows temperature", detail)
    elif error > 0 and abs(slope) / error >= 3:
        report.add("WARN", "baseline follows temperature", f"flat (sleeps span {span:.1f} C < 2 C) although {detail}, "
                   f"{slope * (hottest - mean_t):+.1f} W at that slope")
    else:
        report.add("PASS", "baseline follows temperature", f"flat, no clear slope: {detail}")


def check_measurement(rows, report, noise, limit_w=math.nan):
    probes = [r for r in rows if is_probe(r)]
    invalid = [r for r in probes if r["valid"] != "1" or "run failed" in r["note"]]
    report.check(not invalid, "every configuration ran", f"{len(probes) - len(invalid)} of {len(probes)} probe rows valid")

    withheld = [r for r in probes if math.isnan(number(r["pj_per_access"]))]
    report.check(not withheld, "every row has an energy", f"{len(withheld)} withheld"
                 + (": " + ", ".join(sorted({f"{r['operation']} {r['level']}" for r in withheld}))[:120] if withheld else ""),
                 failure="WARN")

    clocks = [abs(number(r["clock_difference_pct"])) for r in probes if not math.isnan(number(r["clock_difference_pct"]))]
    worst = max(clocks) if clocks else math.nan
    report.check(clocks and worst <= CLOCK_TOLERANCE_PCT, "SM clock of every row = baseline's",
                 f"{len(clocks)} rows, largest difference {worst:.2f} % (limit {CLOCK_TOLERANCE_PCT} %)")
    # Blackwell (RTX 5050) raises sw-power-cap above about 54 W of its 130 W without touching the clock: that is no limit
    flagged = [r for r in probes if r["clock_limiters"] not in ("", "none")]
    highest = max((number(r["power_w"]) for r in flagged), default=math.nan)
    harmless = [r for r in flagged if r["clock_limiters"] == "sw-power-cap" and highest < FAR_FROM_LIMIT * limit_w
                and abs(number(r["clock_difference_pct"])) <= CLOCK_TOLERANCE_PCT]
    limited = [r for r in flagged if r not in harmless]
    report.check(not limited, "no clock limiter active", f"{len(limited)} rows with limiters"
                 + (f" ({limited[0]['clock_limiters']})" if limited else "")
                 + (f"; {len(harmless)} rows have the flag sw-power-cap without effect: the clock held, at most {highest:.0f} W of "
                    f"{limit_w:.0f} W" if harmless else ""), failure="WARN")

    rates = {}
    for r in probes:
        if r["probe"] == "compute" and number(r["active_s"]) > 0 and number(r["accesses_per_launch"]) > 0:
            rates.setdefault(r["operation"], {})[number(r["duty_pct"])] = (
                number(r["accesses_per_launch"]) / number(r["active_s"])
            )
    overshoot = [(rate / by_duty[100] / (duty / 100), op, duty, 100 * rate / by_duty[100])
                 for op, by_duty in rates.items() if 100 in by_duty
                 for duty, rate in by_duty.items() if duty < 100]
    if overshoot:
        w = max(overshoot)
        report.check(w[0] <= DUTY_OVERSHOOT, "duty windows met (compute probes)",
                     f"{len(overshoot)} rows; largest overshoot {w[1]} at duty {w[2]:.0f}: ran at {w[3]:.0f} %",
                     failure="WARN")

    sleeps = [r for r in rows if r["probe"].startswith("sleep-") and not r["probe"].startswith("sleep-sm")]
    powers, temperatures = [number(r["power_w"]) for r in sleeps], [number(r["temperature_c"]) for r in sleeps]
    if powers:
        spread = (max(powers) - min(powers)) / (sum(powers) / len(powers))
        explained = not math.isnan(noise) and 3 * noise / (sum(powers) / len(powers)) <= 0.03
        report.check(spread <= 0.03 or explained, "sleep baselines agree",
                     f"{len(powers)} baselines {min(powers):.1f}-{max(powers):.1f} W ({100 * spread:.1f} %), "
                     f"{min(temperatures):.0f}-{max(temperatures):.0f} C; sd around the temperature line {noise:.2f} W",
                     failure="WARN")
        check_baseline_temperature(probes, powers, temperatures, report)

    placements = [r for r in probes if "placement:" in r["note"] and "placement: ok" not in r["note"]]
    registers = [r for r in placements if "registers:" in r["note"]]
    reg_note = (f", {len(registers)} of them with more registers than {r_blocks(registers[0])} blocks per SM allow ("
                + ", ".join(sorted({f"{r['operation']} w{r['width_bytes']}: {r.get('registers', '?')}" for r in registers}))
                + " registers per thread)") if registers else ""
    report.check(not placements, "blocks placed one stripe each", f"{len(placements)} rows with a placement problem{reg_note}")

    short = sorted({(r["probe"], r["operation"], r["width_bytes"], r.get("registers"), r.get("blocks_per_sm_fit"))
                    for r in probes if "registers:" in r.get("note", "")})
    if "blocks_per_sm_fit" in rows[0]:
        report.check(not short, "kernels fit their blocks per SM", f"{len(short)} kernels with fewer"
                     + (": " + ", ".join(f"{p} {o} w{w}: {g} registers, {b} blocks" for p, o, w, g, b in short[:5])
                        if short else ""), failure="WARN")

    ratios = [(number(r.get("duration_s")) / number(r.get("active_s")), r) for r in probes
              if number(r.get("duration_s")) > 0 and number(r.get("active_s")) > 0]
    if ratios:
        worst_r = max(ratio for ratio, _ in ratios)
        late = {}
        for ratio, r in ratios:
            if ratio > 1.10:
                label = f"{r['operation']} {r['level']} w{r['width_bytes']}"
                late[label] = max(ratio, late.get(label, 0.0))
        report.check(worst_r <= 1.10, "single-wave launches (duration_s / active_s)",
                     f"largest {worst_r:.3f}" + (f"; {len(late)} probes above 1.10: " + ", ".join(
                         f"{label} ({ratio:.2f})" for label, ratio in sorted(late.items())[:6]) if late else ""),
                     failure="FAIL" if worst_r > 1.25 else "WARN")

    judged = [r for r in rows if r.get("power_settled") in ("0", "1")]
    if judged:
        unsettled = [r for r in judged if r["power_settled"] == "0"]
        by_duty = {}
        for r in unsettled:
            by_duty[r["duty_pct"] or "-"] = by_duty.get(r["duty_pct"] or "-", 0) + 1
        spreads = [number(r["power_spread_pct"]) for r in unsettled if not math.isnan(number(r["power_spread_pct"]))]
        note = ("; not settled: " + ", ".join(f"duty {d}: {n}" for d, n in sorted(by_duty.items()))
                + (f", spread up to {max(spreads):.1f} %" if spreads else "")) if unsettled else ""
        report.check(len(unsettled) <= 0.02 * len(judged), "power readings settled",
                     f"{len(judged) - len(unsettled)} of {len(judged)} configurations{note}", failure="WARN")

    c_ratios = [number(r["counter_power_w"]) / number(r["power_w"]) for r in probes
                if number(r["power_w"]) > 0 and number(r["counter_power_w"]) > 0]
    if c_ratios:
        mean = sum(c_ratios) / len(c_ratios)
        cv = math.sqrt(sum((x - mean) ** 2 for x in c_ratios) / len(c_ratios)) / mean
        report.check(cv <= 0.05, "NVML counter / sampled power steady",
                     f"ratio {mean:.3f}, CV {100 * cv:.1f} % over {len(c_ratios)} rows", failure="WARN")


def check_fits(rows, fits, report, noise):
    r2 = [(number(f["r2"]), f, fit_residual(rows, f)) for f in fits if not math.isnan(number(f["r2"]))]
    within = [(v, f, e) for v, f, e in r2 if v < 0.99 and not math.isnan(noise) and e <= NOISE_FACTOR * noise]
    low = [(v, f, e) for v, f, e in r2 if v < 0.99 and (v, f, e) not in within]
    report.check(not [1 for v, _, _ in low if v < 0.95], "power linear in access rate",
                 f"{len(r2)} fits, R2 >= 0.99 in {len(r2) - len(low) - len(within)}"
                 + (f", {len(within)} more within {NOISE_FACTOR:.0f}x the noise ({noise:.2f} W)" if within else "")
                 + (", lower: " + ", ".join(f"{f['operation']} {f['level']} w{f['width_bytes']} {v:.4f} ({e:.1f} W)"
                                            for v, f, e in sorted(low, key=lambda x: x[0])[:6]) if low else ""),
                 failure="FAIL")
    if low and not [1 for v, _, _ in low if v < 0.95]:
        report.add("WARN", "fits with 0.95 <= R2 < 0.99", f"{len(low)}")

    full = full_rate(rows)
    nonlinear = [f"{f['operation']} {f['level']} w{f['width_bytes']}" for f in fits
                 if full.get(probe_key(f)) and abs(number(f["fixed_w"])) > 0.5 * (
                     number(full[probe_key(f)]["power_w"]) - number(full[probe_key(f)]["baseline_w"]))]
    report.check(len(nonlinear) <= 2, "fixed power below half the dynamic",
                 f"{len(nonlinear)} fits above (the summary uses their duty-100 row): {', '.join(nonlinear)}"
                 if nonlinear else "all fits", failure="WARN")

    negative = [f for f in fits if number(f["pj_per_access"]) <= 0]
    report.check(not negative, "every energy above the baseline", f"{len(negative)} fits at or below 0"
                 + (": " + ", ".join(f"{f['operation']} {f['level']}" for f in negative[:5]) if negative else ""))


def check_relations(rows, fits_list, report, noise):
    fits = fit_table(fits_list)
    full = full_rate(rows)

    for operation in ("ld", "st", "red", "atom"):
        for width in (4, 8, 16):
            levels = [(lv, energy(fits, lv, operation, width), full.get((lv, operation, width)))
                      for lv in ("L1", "L2", "DRAM")]
            levels = [(lv, e, r) for lv, e, r in levels if not math.isnan(e)]
            if len(levels) < 2:
                continue
            ordered = all(a[1] < b[1] for a, b in zip(levels, levels[1:]))
            bandwidths = [number(r["bandwidth_gbs"]) if r else math.nan for _, _, r in levels]
            slower = all(a > b for a, b in zip(bandwidths, bandwidths[1:]) if not (math.isnan(a) or math.isnan(b)))
            report.check(ordered and slower, f"{operation} w{width}: L1 < L2 < DRAM",
                         " < ".join(f"{lv} {e:.0f} pJ" for lv, e, _ in levels) + "; GB/s "
                         + " > ".join(f"{b:.0f}" for b in bandwidths))

    for a, b, label in ((("DRAM", "ld-stream", 16), ("DRAM", "ld", 16), "locality stream = global ld at DRAM"),
                        (("DRAM", "st-stream", 16), ("DRAM", "st", 16), "locality stream = global st at DRAM"),
                        (("L2", "ld-stream", 16), ("L2", "ld", 16), "locality stream = global ld at L2")):
        ea, eb = energy(fits, *a), energy(fits, *b)
        if not (math.isnan(ea) or math.isnan(eb)):
            diff = ea / eb - 1
            report.check(abs(diff) <= SAME_PATH_TOLERANCE, label, f"{ea:.1f} vs {eb:.1f} pJ ({100 * diff:+.1f} %)",
                         failure="WARN")

    for operation, width in (("ld.shared", 16), ("ld.shared-1way", 4), ("ld.shared-1way", 8), ("ld.shared-1way", 16)):
        shared, hit = energy(fits, "shared", operation, width), energy(fits, "L1", "ld", width)
        if not (math.isnan(shared) or math.isnan(hit)):
            report.check(shared <= hit * (1 + ORDER_TOLERANCE), f"{operation} w{width} <= L1 hit (no tag lookup)",
                         f"{shared:.1f} vs {hit:.1f} pJ", failure="WARN")

    for level in ("L1", "L2", "DRAM"):
        per_byte = [(w, energy(fits, level, "ld", w) / w) for w in (4, 8, 16) if not math.isnan(energy(fits, level, "ld", w))]
        if len(per_byte) > 1:
            report.check(all(a[1] >= b[1] * (1 - ORDER_TOLERANCE) for a, b in zip(per_byte, per_byte[1:])),
                         f"ld {level}: pJ/B falls with width", ", ".join(f"w{w} {e:.2f}" for w, e in per_byte),
                         failure="WARN")

    for operation in ("ld.shared", "st.shared"):
        for width in (4, 8, 16):
            series = [(w, energy(fits, *k), fits.get(k))
                      for w, k in ((ways, ("shared", f"{operation}-{ways}way", width)) for ways in (1, 2, 4, 8, 16, 32))]
            series = [(w, e, f) for w, e, f in series if not math.isnan(e)]
            if len(series) <= 1:
                continue

            def tolerance(a, b):
                errors = [e for e in (slope_error(rows, f, noise) for f in (a[2], b[2])) if not math.isnan(e)]
                return max(ORDER_TOLERANCE, 2 * math.sqrt(sum(e * e for e in errors))) if errors else ORDER_TOLERANCE

            pairs = list(zip(series, series[1:]))
            strict = all(b[1] >= a[1] * (1 - ORDER_TOLERANCE) for a, b in pairs)
            misses = [(a, b) for a, b in pairs if b[1] < a[1] * (1 - ORDER_TOLERANCE)]
            needed = max((tolerance(a, b) for a, b in misses), default=ORDER_TOLERANCE)
            explained = not strict and all(b[1] >= a[1] * (1 - tolerance(a, b)) for a, b in misses)
            suffix = ("" if strict else f" (within the noise, {100 * needed:.0f} %)" if explained and needed <= NOISE_LIMIT
                      else f" (too noisy to check: the noise allows {100 * needed:.0f} %)" if explained
                      else f" (the noise allows {100 * needed:.0f} %)")
            report.check(strict or (explained and needed <= NOISE_LIMIT), f"{operation} w{width}: rises with conflicts",
                         ", ".join(f"{w}x {e:.0f}" for w, e, _ in series) + suffix, failure="WARN")

    for level, operation in (("DRAM", "ld"), ("DRAM", "st")):
        for width in (4, 8):
            adj = energy(fits, level, f"{operation}-sub-adjacent", width)
            scat = energy(fits, level, f"{operation}-sub-scattered", width)
            if not (math.isnan(adj) or math.isnan(scat)):
                report.check(scat >= adj, f"{operation}-sub w{width}: scattered >= adjacent",
                             f"{scat:.0f} vs {adj:.0f} pJ", failure="WARN")


def check_counters(counter_rows, report, compute_capability=None):
    get = lambda r, name: counter_table.value_of(r, name) if name in counter_table.ENTRIES else math.nan  # noqa: E731
    rows = full_rate(counter_rows)
    present = {name for name in counter_table.NAMES if any(not math.isnan(number(r.get(name))) for r in rows.values())}
    _, _, missing = counter_table.coverage(present, compute_capability)
    # a group that is absent as a whole is an older run's: its events are then counted with their pipe
    groups = {counter_table.ENTRIES[name].get("group") for name in present} | {None}
    missing = [name for name in missing if counter_table.ENTRIES[name].get("group") in groups]
    if rows:
        report.check(not missing, "every event has its counters",
                     f"{len(present)} counters collected" + ("; not available in this run: " + ", ".join(
                         f"{name} (\"{counter_table.ENTRIES[name]['feeds']}\" counts 0)" for name in missing)
                         + "; a newer CUDA toolkit may have them (tools/check_chip_metrics.py)" if missing else ""),
                     failure="WARN")
    l1_rows = l2_rows = dram_rows = 0
    bad, instructions = [], {}

    for (level, operation, width), r in rows.items():
        if r["probe"] != "global" or width == 0:
            continue
        requested = number(r["accesses_per_launch"]) * width / 32
        l2 = sum(get(r, n) for n in ("lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
                                     "lts__t_sectors_srcunit_tex_op_atom.sum", "lts__t_sectors_srcunit_tex_op_red.sum")
                 if not math.isnan(get(r, n))) / requested
        dram = (get(r, "dram__sectors_read.sum") + get(r, "dram__sectors_write.sum")) / requested
        if level == "L1":
            l1_rows += 1
            if get(r, "l1tex__t_sector_hit_rate.pct") < 90 or l2 > 0.1:
                bad.append(f"{operation} L1 w{width}: L1 hit {get(r, 'l1tex__t_sector_hit_rate.pct'):.0f} %, L2 {l2:.2f}")
        elif level == "L2":
            l2_rows += 1
            if not 0.9 <= l2 <= 1.2 or dram > 0.05:
                bad.append(f"{operation} L2 w{width}: L2 {l2:.2f}, DRAM {dram:.2f}")
        elif level == "DRAM":
            dram_rows += 1
            expected = 2.0 if operation in ("red", "atom") else 1.0
            if not 0.9 * expected <= dram <= 1.2 * expected:
                bad.append(f"{operation} DRAM w{width}: DRAM {dram:.2f} (expected {expected:.0f})")
        if operation == "ld":
            instructions.setdefault(width, []).append(
                (level, get(r, "smsp__inst_executed.sum") / (number(r["accesses_per_launch"]) / 32))
            )
    report.check(not bad, "probes hit their level (counters)", f"{l1_rows} L1, {l2_rows} L2, {dram_rows} DRAM rows"
                 + ("; off: " + "; ".join(bad[:4]) if bad else ""))

    off, checked = [], 0
    for (level, operation, width), r in rows.items():
        if r["probe"] not in ("locality", "write") or width == 0 or operation == "local":
            continue
        l2 = sum(get(r, n) for n in ("lts__t_sectors_srcunit_tex_op_read.sum", "lts__t_sectors_srcunit_tex_op_write.sum")
                 if not math.isnan(get(r, n)))
        dram = sum(get(r, n) for n in ("dram__sectors_read.sum", "dram__sectors_write.sum") if not math.isnan(get(r, n)))
        l1_hits = get(r, "l1tex__t_sector_hit_rate.pct")
        requested = number(r["accesses_per_launch"]) * width / 32
        checked += 1
        wrong = (l2 > 0.1 * requested if level == "L1"
                 else (l2 < 0.7 * requested or dram > 0.05 * l2 or (r["probe"] != "write" and l1_hits > 30)) if level == "L2"
                 else (l2 < 0.7 * requested or dram < 0.85 * l2))
        if wrong:
            off.append(f"{operation} {level} w{width}: L1 hit {l1_hits:.0f} %, {l2 / requested:.2f} L2 sectors per requested "
                       f"sector, {dram / l2 if l2 else math.nan:.2f} of them from DRAM")
    if checked:
        report.check(not off, "locality, write hit their level",
                     f"{checked} rows" + ("; off: " + "; ".join(off[:4]) if off else ""))

    # Loads only: a store of part of a sector writes it to L2 several times. A share between 0 and DRAM_SHARE can also come from sectors
    # that L1 dropped before all their words were read (rows with many warps).
    shares = []
    for (level, operation, width), r in rows.items():
        if r["probe"] not in ("rows", "sub-sector", "write path") or level not in ("L2", "DRAM") or operation.startswith("st"):
            continue
        sectors = get(r, "lts__t_sectors_srcunit_tex_op_read.sum")
        if sectors > 0:
            shares.append((get(r, "dram__sectors_read.sum") / sectors, level, f"{operation} w{width}"))
    if shares:
        off = sorted((share, name) for share, level, name in shares
                     if (share < DRAM_SHARE if level == "DRAM" else share > 0.05))
        report.check(not off, "rows, sub-sector, write path: level",
                     f"{len(shares)} loads" + (f"; {len(off)} off (share of the L2 sectors that came from DRAM): " + ", ".join(
                         f"{name} {share:.2f}" for share, name in off[:8]) + ("; the fit uses the counters, so they count as what they "
                         "read, but they do not measure the level they are named after") if off else ""), failure="WARN")

    for width, values in sorted(instructions.items()):
        low, high = min(v for _, v in values), max(v for _, v in values)
        report.check(high <= low * 1.03, f"ld w{width}: same instructions per level",
                     ", ".join(f"{lv} {v:.2f}" for lv, v in values))

    off, checked = [], 0
    for (level, operation, width), r in rows.items():
        if level != "shared" or "-bcast" in operation:
            continue
        kind = "atom" if operation.startswith("red") else ("st" if operation.startswith("st") else "ld")
        inst_per_launch = number(r["accesses_per_launch"]) / 32
        wavefronts = get(r, f"l1tex__data_pipe_lsu_wavefronts_mem_shared_op_{kind}.sum") / inst_per_launch
        match = re.search(r"-(\d+)way", operation)
        expected = (int(match.group(1)) if match else 1) * width / 4
        conflicts = get(r, f"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{kind}.sum") / inst_per_launch
        checked += 1
        if abs(wavefronts / expected - 1) > 0.05 or (not math.isnan(conflicts) and abs(conflicts - (expected - width / 4)) > 0.1):
            off.append(f"{operation} w{width}: {wavefronts:.2f} wavefronts (expected {expected:.0f}), {conflicts:.2f} conflicts")
    if checked:
        report.check(not off, "shared wavefronts as designed",
                     f"{checked} shared rows" + ("; off: " + "; ".join(off[:4]) if off else ""))

    for (level, operation, _), r in rows.items():
        if operation == "ld.const":
            requests = get(r, "idc__requests.sum")
            per_access = requests / (number(r["accesses_per_launch"]) / 32)
            to_l15 = get(r, "idc__requests_lookup_miss_tag_miss.sum") / requests
            if math.isnan(to_l15):
                report.add("WARN", f"constant probe {level}", f"{per_access:.3f} requests per warp access; its level cannot be "
                           "checked without idc__requests_lookup_miss_tag_miss (a miss may be asked for again, which the "
                           "requests then count)")
                continue
            report.check(abs(per_access - 1) <= 0.05 and (to_l15 <= 0.05 if level == "const-L1" else to_l15 >= 0.8),
                         f"constant probe {level}", f"{per_access:.3f} requests per warp access, {100 * to_l15:.1f} % to L1.5")

    off, checked = [], 0
    for (level, operation, _), r in rows.items():
        if not operation.startswith("chase"):
            continue
        warp_accesses = number(r["accesses_per_launch"]) / 32
        requests = get(r, "lts__t_requests_srcunit_tex_op_read.sum") / warp_accesses
        sectors = get(r, "lts__t_sectors_srcunit_tex_op_read.sum") / warp_accesses
        dram = get(r, "dram__sectors_read.sum") / warp_accesses
        checked += 1
        at_level = dram >= 0.85 * sectors if level == "DRAM" else dram <= 0.05 * sectors
        if not 0.85 <= requests <= 1.02 or not 0.85 * 4 <= sectors <= 1.02 * 4 or not at_level:
            off.append(f"{level} {operation}: {requests:.2f} requests, {sectors:.2f} L2 and {dram:.2f} DRAM sectors per warp access")
    if checked:
        report.check(not off, "latency probes: one line per step, at their level",
                     f"{checked} rows" + ("; off: " + "; ".join(off[:4]) if off else ""))

    ratios = [(f"{r['probe']} {operation} w{width}", get(r, "dram__sectors_read.sum") / get(r, "lts__t_sectors_srcunit_tex_op_read.sum"))
              for (level, operation, width), r in rows.items()
              if level == "DRAM" and (operation == "ld" or operation.startswith(("ld-", "chase")))
              and get(r, "lts__t_sectors_srcunit_tex_op_read.sum") > 0]
    if ratios:
        off = [f"{name}: {ratio:.2f}" for name, ratio in ratios if ratio > 1.1]
        report.check(not off, "DRAM sectors per L2 read sector <= 1",
                     f"{len(ratios)} loads at DRAM, {min(r for _, r in ratios):.2f}-{max(r for _, r in ratios):.2f}"
                     + ("; over-fetch (the model counts it): " + "; ".join(off[:4]) if off else ""), failure="WARN")

    for label, stand_in, ref_name in (
        ("L2 fills / DRAM read sectors", "lts__d_sectors_fill_device.sum", "dram__sectors_read.sum"),
        ("L2 read misses / DRAM read sectors", "lts__t_sectors_aperture_device_op_read_lookup_miss.sum", "dram__sectors_read.sum"),
        ("L2 write misses / DRAM write sectors", "lts__t_sectors_aperture_device_op_write_lookup_miss.sum", "dram__sectors_write.sum"),
    ):
        s_ratios = sorted(
            [(f"{r['probe']} {op} w{w}", get(r, stand_in) / get(r, ref_name))
             for (lv, op, w), r in rows.items()
             if lv == "DRAM" and get(r, ref_name) > 0 and not math.isnan(get(r, stand_in))],
            key=lambda item: item[1],
        )
        if len(s_ratios) >= 3:
            med = s_ratios[len(s_ratios) // 2][1]
            report.check(abs(med - 1) <= 0.03, label,
                         f"{len(s_ratios)} probes at DRAM, median {med:.3f}, "
                         f"{s_ratios[0][1]:.2f} ({s_ratios[0][0]}) to {s_ratios[-1][1]:.2f} ({s_ratios[-1][0]})",
                         failure="WARN")

    per_access = [(f"{level} {operation} w{width}", get(r, "lts__t_sectors_aperture_sysmem.sum") / (number(r["accesses_per_launch"]) / 32),
                   get(r, "lts__t_sectors_aperture_sysmem.sum"))
                  for (level, operation, width), r in rows.items()
                  if not math.isnan(get(r, "lts__t_sectors_aperture_sysmem.sum")) and number(r["accesses_per_launch"]) > 0]
    if per_access:
        w = max(per_access, key=lambda item: item[1])
        report.check(w[1] <= SYSMEM_PER_ACCESS, "no system-memory traffic",
                     f"{len(per_access)} rows, at most {w[1]:.1e} sectors per warp access ({w[0]}); "
                     f"{min(p[2] for p in per_access):.0f}-{max(p[2] for p in per_access):.0f} sectors per launch",
                     failure="WARN")

    compressed = [v for v in (get(r, "lrc__ilc_output_sectors.sum") for r in rows.values()) if not math.isnan(v)]
    if compressed:
        report.check(max(compressed) == 0, "inline compression unused",
                     f"lrc__ilc_output_sectors {max(compressed):.0f} at most over {len(compressed)} rows")

    off, checked = [], 0
    for (level, operation, _), r in rows.items():
        if level != "compute" or operation not in ("imma", "dmma", "hmma-sparse", "qmma-fp8"):
            continue
        counts = energy_events.events(r)
        warp_accesses = number(r["accesses_per_launch"]) / 32
        tensor = (counts["inst tensor"] + counts["inst tensor imma"]) / warp_accesses
        fp64 = counts["inst fp64"] / warp_accesses
        expected = (0.0, 1.0) if operation == "dmma" else (1.0, 0.0)
        checked += 1
        if abs(tensor - expected[0]) > 0.05 or abs(fp64 - expected[1]) > 0.05:
            off.append(f"{operation}: {tensor:.2f} tensor, {fp64:.2f} fp64 instructions per warp step")
    if checked:
        report.check(not off, "tensor probes: one instruction per step",
                     f"{checked} rows" + ("; off: " + "; ".join(off) if off else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="--output prefix of a probe run")
    parser.add_argument("--counters", help="--output prefix of a run with --profile")
    args = parser.parse_args()

    rows = read(args.run + ".csv")
    fits = read_fits(args.run)
    report = Report()
    noise = baseline_noise(rows)
    print(f"== {args.run}: measurement (power noise {noise:.2f} W: the sleeps' sd around their temperature line)")
    check_measurement(rows, report, noise, power_limit(args.run))
    check_fits(rows, fits, report, noise)
    print(f"== {args.run}: relations")
    check_relations(rows, fits, report, noise)
    if args.counters:
        print(f"== {args.counters}: counters")
        check_counters(read(args.counters + ".csv"), report, compute_capability(args.run))
    print(f"{report.counts['PASS']} passed, {report.counts['WARN']} warnings, {report.counts['FAIL']} failed")
    sys.exit(1 if report.counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
