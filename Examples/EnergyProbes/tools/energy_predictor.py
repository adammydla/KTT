#!/usr/bin/env python3
"""Predict per-launch GPU energy, uncertainty, Pareto steps, and tuning choices from CUPTI counters (stdlib-only)."""

import argparse
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import energy_events  # noqa: E402

FORMAT = "energyprobes-model"
VERSION = 1

CLOCK_TOLERANCE = 0.05
# A clock within 1 % of a model entry is priced with that entry; between two entries (a power-capped or unlocked run)
# the entries' scales and baselines are interpolated linearly (2026-12-04). A memory clock needs an entry of its own.
EXACT_CLOCK = 0.01
UNIT_SCALES = {"SM": 1.0, "L2": 1.0, "DRAM": 1.0}
BASELINE_KEYS = ("mean_w", "mean_temperature_c", "slope_w_per_c")
CLOCK_DOMAINS = ("SM", "L2", "DRAM")
UNPRICED_SHARE = 0.01
SYSMEM_SHARE = 0.02
SYSMEM_SECTORS = 1e5
SYSMEM_RATE = 5e7

OBJECTIVES = ("energy", "edp", "ed2p", "time")
ACCOUNTINGS = ("awake", "above-idle", "dynamic")
LIMIT_RELATIVE_SD = 0.021
SCALE_RUN_SD = 0.024
INTER_CLOCK_SD = 0.03
INTER_CLOCK_SPAN_MHZ = 150.0
EXTRAPOLATION_SD_PER_FRAC = 0.5
WANDER_THRESHOLD = 0.02
WANDER_SD_PER_FRAC = 0.25
KERNEL_SCALE_MIN_DYNAMIC_SHARE = 0.15
SUBSYSTEM_CORR_MAX = 0.60

SUBSYSTEM_EVENTS = (
    ("inst alu", "inst fma (fp32, imad)", "inst fp16", "inst fp64", "inst tensor", "inst tensor imma", "inst xu (mufu)"),
    ("inst lsu shared", "inst lsu global", "inst lsu other", "inst other", "inst tex", "inst inactive lanes"),
    ("L1 sector", "L1 read wavefront", "L1 tex sector", "shared ld wavefront", "shared st wavefront",
     "shared ld conflict", "shared st conflict", "shared atom wavefront"),
    ("const request", "const L1 miss"),
    ("L2 read sector", "L2 write sector", "L2 read request", "L2 write request", "L2 atom sector", "L2 red sector"),
    ("L2 read miss request", "L2 sector miss request", "L2 partial write miss request",
     "DRAM read sector", "DRAM write sector", "DRAM busy ns", "DRAM row walk ns"),
)
EVENT_SUBSYSTEM = {event: idx for idx, names in enumerate(SUBSYSTEM_EVENTS) for event in names}

PRUNE_TIME_FACTOR = 0.85
PRUNE_LAUNCH_OVERHEAD_S = 1.5e-3

REQUIRED_KEYS = (
    ("device",), ("options",), ("events",), ("baseline", "mean_w"), ("baseline", "mean_temperature_c"),
    ("baseline", "slope_w_per_c"), ("uncertainty", "dynamic_relative_sd"), ("counters", "required"),
    ("counters", "lsu_shared"), ("counters", "lsu_global"), ("counters", "aliases"),
)

OPTIONAL_COUNTERS = (
    "sm__thread_inst_executed_pipe_alu_pred_on.sum",
    "sm__thread_inst_executed_pipe_fma_pred_on.sum",
    "sm__thread_inst_executed_pipe_fp16_pred_on.sum",
    "sm__thread_inst_executed_pipe_fma_type_fp16_pred_on.sum",
    "smsp__inst_executed_pipe_fp16.sum",
    "smsp__inst_executed_pipe_fma_type_fp16.sum",
    "smsp__inst_executed_pipe_tensor_op_hmma_type_hfma2.sum",
    "smsp__inst_executed_pipe_tensor_op_dmma.sum",
    "smsp__inst_executed_pipe_tensor_subpipe_dmma.sum",
    "smsp__inst_executed_pipe_tensor_op_imma.sum",
    "smsp__thread_inst_executed.sum",
    "gpu__time_duration.sum",
)


def clock_domain(event):
    return "DRAM" if event.startswith("DRAM") else "L2" if event.startswith("L2") else "SM"


class ModelError(Exception):
    """Invalid model file, missing/non-finite counters, or infeasible tuning request."""


Prediction = collections.namedtuple(
    "Prediction",
    "energy_j sd_j dynamic_j baseline_j kernel_s power_w events shares warnings label "
    "dynamic_sd_j baseline_weight clamped group unscaled_dynamic_j priced_clock_mhz temperature_known "
    "priced_memory_clock_mhz effective_clock_mhz relative_sd subsystem_j clock_priced",
    defaults=(None, 1.0, False, None, None, None, False, None, None, None, None, True),
)
Recommendation = collections.namedtuple(
    "Recommendation", "index contenders confident objective values sds front"
)


class Model:
    def __init__(self, data, path=None):
        name = path or "model"
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ModelError(f"{name}: not an EnergyProbes model file (format "
                             f"{data.get('format') if isinstance(data, dict) else None!r})")
        if int(data.get("version", 0)) > VERSION:
            raise ModelError(f"{name}: file version {data['version']} is newer than this tool ({VERSION})")
        for key in REQUIRED_KEYS:
            entry = data
            for part in key:
                if not isinstance(entry, dict) or part not in entry:
                    raise ModelError(f"{name}: missing {'/'.join(key)}")
                entry = entry[part]

        self.data = data
        self.path = path
        self.device = data["device"]
        self.options = data["options"]
        busy_scale = self.options.get("busy_scale_gbs", energy_events.BUSY_SCALE_GBS)
        if isinstance(busy_scale, bool) or not isinstance(busy_scale, (int, float)) or not 0 < busy_scale < math.inf:
            raise ModelError(f"{name}: options/busy_scale_gbs must be a positive number of GB/s, not {busy_scale!r}")

        self.pj = {event: float(entry["pj"]) for event, entry in data["events"].items()}
        if "inst tensor imma" not in self.pj and "inst tensor" in self.pj:
            self.pj["inst tensor imma"] = self.pj["inst tensor"]
        unknown = sorted(set(self.pj) - set(energy_events.EVENTS))
        if unknown:
            raise ModelError(f"{name}: events this tool does not know: {', '.join(unknown)}")
        self.unpriced = {event for event, entry in data["events"].items() if entry.get("status") == "no probe"}
        self.baseline = data["baseline"]
        # kernels can use less (or more) than the probes' prices say: what their energy above the baseline is divided by
        # (tools/build_model.py, from kernels left out of the fit; 2026-12-17). self.pj stay the probes' prices.
        divisor = (data.get("kernel_correction") or {}).get("divide_by", 1.0)
        if isinstance(divisor, bool) or not isinstance(divisor, (int, float)) or not 0 < divisor < math.inf:
            raise ModelError(f"{name}: kernel_correction/divide_by must be a positive number, not {divisor!r}")
        self.kernel_correction = float(divisor)

        # entries at the calibration memory clock (self.clocks, by SM clock) and at other memory clocks
        self.memory_clock = float(self.device.get("memory_clock_mhz") or math.nan)
        self.clocks = {}
        self.clock_scales = {}
        self.clock_sd = {}
        self.memory_clocks = []
        for key, entry in (data.get("clocks") or {}).items():
            try:
                mhz = float(entry.get("sm_clock_mhz", key))
                scales = {domain: float(entry["scales"][domain]) for domain in CLOCK_DOMAINS}
                baseline = {k: float(entry["baseline"][k]) for k in BASELINE_KEYS}
                memory = float(entry["memory_clock_mhz"]) if entry.get("memory_clock_mhz") is not None else math.nan
            except (KeyError, TypeError, ValueError, AttributeError):
                raise ModelError(f"{name}: clocks/{key} needs sm_clock_mhz, scales ({', '.join(CLOCK_DOMAINS)}) and a "
                                 "baseline (mean_w, mean_temperature_c, slope_w_per_c)")
            if not all(0 < v < math.inf for v in scales.values()) or not 0 < mhz < math.inf \
                    or not (math.isnan(memory) or 0 < memory < math.inf):
                raise ModelError(f"{name}: clocks/{key}: the clocks and the scales must be positive numbers")
            scores = entry.get("scores") if isinstance(entry.get("scores"), dict) else {}
            raw_sd = scores.get("dynamic_relative_sd")
            rel_sd = float(raw_sd) if isinstance(raw_sd, (int, float)) and not isinstance(raw_sd, bool) and 0 < raw_sd < math.inf else math.nan
            if math.isnan(memory) or math.isnan(self.memory_clock) or abs(memory / self.memory_clock - 1) <= EXACT_CLOCK:
                self.clocks[mhz] = ({event: pj * scales[clock_domain(event)] for event, pj in self.pj.items()}, baseline)
                self.clock_scales[mhz] = scales
                self.clock_sd[mhz] = rel_sd
            else:
                self.memory_clocks.append((mhz, memory, scales, baseline, rel_sd))

        self.uncertainty = data["uncertainty"]
        counters = data["counters"]
        self.required = list(counters["required"])
        self.groups = list(counters.get("groups", []))
        self.aliases = dict(counters["aliases"])
        self.group_columns = dict(counters.get("group_columns")
                                  or {g: counter_table.GROUPS.get(g) for g in self.groups})
        self.optional = list(dict.fromkeys(list(counters.get("optional") or []) + list(OPTIONAL_COUNTERS)))
        self.lsu = list(counters["lsu_shared"]) + list(counters["lsu_global"])
        self.power_limit_w = None
        self.accounting = "awake"
        self.idle_w = None
        self.kernel_scales = {}

    @classmethod
    def load(cls, path):
        try:
            with open(path) as file:
                data = json.load(file)
        except ValueError as error:
            raise ModelError(f"{path}: not JSON ({error})")
        return cls(data, path)

    def clock_mhz(self, sm_clock_mhz=None):
        calibration = float(self.device.get("sm_clock_mhz") or math.nan)
        if not sm_clock_mhz or math.isnan(sm_clock_mhz) or not self.clocks:
            return calibration
        nearest = min([c for c in [calibration] + list(self.clocks) if not math.isnan(c)],
                      key=lambda c: abs(c - sm_clock_mhz))
        return nearest if abs(sm_clock_mhz / nearest - 1) <= CLOCK_TOLERANCE else calibration

    def _sm_point_info(self, sm_clock_mhz):
        """(scales, baseline, priced, effective_clock_mhz, relative_sd, extrapolation) at an SM clock and the calibration
        memory clock: an entry within 1 %; between two entries, linear interpolation; outside them, the nearest end entry
        (priced False beyond 5 % of it)."""
        calibration = float(self.device.get("sm_clock_mhz") or math.nan)
        cal_sd = float(self.uncertainty["dynamic_relative_sd"])
        own = (UNIT_SCALES, {k: float(self.baseline[k]) for k in BASELINE_KEYS}, cal_sd)
        if not sm_clock_mhz or math.isnan(sm_clock_mhz) or sm_clock_mhz <= 0 or not self.clocks:
            if (sm_clock_mhz and not math.isnan(sm_clock_mhz) and sm_clock_mhz > 0
                    and not math.isnan(calibration) and calibration > 0
                    and abs(sm_clock_mhz / calibration - 1) > CLOCK_TOLERANCE):
                return own[0], own[1], False, float(sm_clock_mhz), cal_sd, abs(sm_clock_mhz - calibration) / calibration
            return own[0], own[1], True, calibration, cal_sd, 0.0
        points = sorted([(c, self.clock_scales[c], self.clocks[c][1],
                          cal_sd if math.isnan(self.clock_sd.get(c, math.nan)) else self.clock_sd[c])
                         for c in self.clocks]
                        + ([] if math.isnan(calibration) else [(calibration,) + own]), key=lambda p: p[0])
        nearest = min(points, key=lambda p: abs(p[0] - sm_clock_mhz))
        if abs(sm_clock_mhz / nearest[0] - 1) <= EXACT_CLOCK:
            return nearest[1], nearest[2], True, nearest[0], nearest[3], 0.0
        below = [p for p in points if p[0] < sm_clock_mhz]
        above = [p for p in points if p[0] > sm_clock_mhz]
        if below and above:
            low, high = below[-1], above[0]
            w = (sm_clock_mhz - low[0]) / (high[0] - low[0])
            return ({d: low[1][d] + w * (high[1][d] - low[1][d]) for d in CLOCK_DOMAINS},
                    {k: low[2][k] + w * (high[2][k] - low[2][k]) for k in BASELINE_KEYS},
                    True, float(sm_clock_mhz), low[3] + w * (high[3] - low[3]), 0.0)
        if abs(sm_clock_mhz / nearest[0] - 1) <= CLOCK_TOLERANCE:
            return (nearest[1], nearest[2], True, float(sm_clock_mhz), nearest[3],
                    abs(sm_clock_mhz - nearest[0]) / nearest[0])
        # outside the entries (a power-capped run far below the lowest, a boost above the highest): the nearest end entry,
        # not priced (a warning); below the lowest the GPU is at its lowest voltage, so its prices are the closer guess
        return nearest[1], nearest[2], False, float(sm_clock_mhz), nearest[3], abs(sm_clock_mhz - nearest[0]) / nearest[0]

    def _sm_point(self, sm_clock_mhz):
        """(scales, baseline, priced) at an SM clock and the calibration memory clock."""
        return self._sm_point_info(sm_clock_mhz)[:3]

    def _pricing_info(self, sm_clock_mhz=None, memory_clock_mhz=None):
        """(scales, baseline, SM clock priced, priced memory clock or None, effective_clock_mhz, relative_sd,
        extrapolation): at another memory clock, its entry at that SM clock if the file has one, else the SM clock's
        prices times that memory clock's change at its own SM clock."""
        scales, baseline, priced, eff_clk, rel_sd, extrap = self._sm_point_info(sm_clock_mhz)
        memory = math.nan if memory_clock_mhz is None else memory_clock_mhz
        if math.isnan(memory) or math.isnan(self.memory_clock) or abs(memory / self.memory_clock - 1) <= EXACT_CLOCK:
            return (scales, baseline, priced, (None if math.isnan(self.memory_clock) else self.memory_clock),
                    eff_clk, rel_sd, extrap)
        entries = [e for e in self.memory_clocks if abs(memory / e[1] - 1) <= EXACT_CLOCK]
        if not entries:
            return scales, baseline, priced, None, eff_clk, rel_sd, extrap
        sm = sm_clock_mhz if sm_clock_mhz and not math.isnan(sm_clock_mhz) else float(self.device.get("sm_clock_mhz"))
        entry = min(entries, key=lambda e: abs(e[0] - sm))
        entry_sd = entry[4] if len(entry) > 4 and not math.isnan(entry[4]) else math.nan
        if abs(sm / entry[0] - 1) <= EXACT_CLOCK:
            return (entry[2], entry[3], priced, entry[1], float(entry[0]),
                    rel_sd if math.isnan(entry_sd) else entry_sd, 0.0)
        at_scales, at_baseline, _ = self._sm_point(entry[0])
        at_w = at_baseline["mean_w"] + at_baseline["slope_w_per_c"] * (entry[3]["mean_temperature_c"]
                                                                       - at_baseline["mean_temperature_c"])
        combined_sd = rel_sd if math.isnan(entry_sd) else max(rel_sd, entry_sd)
        return ({d: scales[d] * entry[2][d] / at_scales[d] for d in CLOCK_DOMAINS},
                dict(baseline, mean_w=baseline["mean_w"] + entry[3]["mean_w"] - at_w),
                priced, entry[1], eff_clk, combined_sd, extrap)

    def _pricing(self, sm_clock_mhz=None, memory_clock_mhz=None):
        """(scales, baseline, SM clock priced, priced memory clock or None)."""
        return self._pricing_info(sm_clock_mhz, memory_clock_mhz)[:4]

    def _at_clock(self, sm_clock_mhz, memory_clock_mhz=None):
        """(the clock the price is filed under, pJ per event, baseline) at these clocks."""
        clock = self.clock_mhz(sm_clock_mhz)
        scales, baseline, _, _ = self._pricing(sm_clock_mhz, memory_clock_mhz)
        if scales is UNIT_SCALES:
            return clock, self.pj, self.baseline
        return clock, {event: pj * scales[clock_domain(event)] for event, pj in self.pj.items()}, baseline

    def baseline_w(self, temperature_c=None, sm_clock_mhz=None, memory_clock_mhz=None):
        baseline = self._at_clock(sm_clock_mhz, memory_clock_mhz)[2]
        base = float(baseline["mean_w"])
        if temperature_c is not None and not math.isnan(temperature_c):
            base += float(baseline["slope_w_per_c"]) * (temperature_c - float(baseline["mean_temperature_c"]))
        return base

    def idle_power_w(self):
        if self.idle_w is not None:
            return float(self.idle_w)
        value = self.baseline.get("context_idle_w")
        if value is None:
            raise ModelError(f"{self.path or 'model'}: no idle power in the file (rebuild it with tools/build_model.py, "
                             "or give the idle power: idle_w / --idle-w)")
        return float(value)

    def counter_names(self):
        names = set(self.required) | {c for c in self.group_columns.values() if c} | set(self.lsu) | set(self.optional)
        names |= {alias for alias, canonical in self.aliases.items() if canonical in names}
        return sorted(names)

    def missing_counters(self, counters):
        return [name for name in self.required if math.isnan(self._value(counters, name))]

    def _value(self, counters, name):
        for candidate in [name] + [alias for alias, canonical in self.aliases.items() if canonical == name]:
            value = counter_table.number(counters.get(candidate))
            if not math.isnan(value):
                return value
        return math.nan

    def _canonical(self, counters):
        result = dict(counters)
        for alias, canonical in self.aliases.items():
            if math.isnan(counter_table.number(result.get(canonical))) and not math.isnan(
                counter_table.number(result.get(alias))
            ):
                result[canonical] = result[alias]
        return result

    def events(self, counters, kernel_s):
        return energy_events.add_busy(
            energy_events.events(self._canonical(counters)),
            kernel_s * 1e9,
            float(self.options.get("busy_scale_gbs", energy_events.BUSY_SCALE_GBS)),
        )

    def predict(self, counters, kernel_s, temperature_c=None, sm_clock_mhz=None, label=None, strict=True, group=None,
                device_name=None, memory_clock_mhz=None, power_limit_w=None):
        if not kernel_s > 0 or math.isinf(kernel_s):
            raise ModelError("kernel_s must be positive and finite")
        if self.accounting not in ACCOUNTINGS:
            raise ModelError(f"accounting must be one of {', '.join(ACCOUNTINGS)}")

        warnings = []
        values = {name: counter_table.number(counters[name]) for name in self.counter_names() if name in counters}
        negative = sorted(name for name, value in values.items() if value < 0 and not math.isinf(value))
        infinite = sorted(name for name, value in values.items() if math.isinf(value))
        if infinite and strict:
            raise ModelError("counter values that are not finite: " + ", ".join(f"{n} = {counters[n]}" for n in infinite))
        if negative or infinite:
            warnings.append("counter values that are negative or not finite count as 0: "
                            + ", ".join(f"{n} = {counters[n]}" for n in negative + infinite))
            counters = dict(counters)
            for name in negative + infinite:
                counters[name] = 0.0

        missing = self.missing_counters(counters)
        if missing:
            text = "counters the model needs are missing: " + ", ".join(missing)
            if strict:
                raise ModelError(text + " (collect the counters of tools/counters.json, or predict with strict=False)")
            warnings.append(text + "; their events count as 0")
        for group_name in self.groups:
            column = self.group_columns.get(group_name)
            if column and math.isnan(self._value(counters, column)):
                text = f"the model was fitted with the {group_name}, which these counters do not have"
                if strict:
                    raise ModelError(text)
                warnings.append(text)

        counts = self.events(counters, kernel_s)
        scale = float(self.kernel_scales[group][0]) if group in self.kernel_scales else 1.0
        # the memory clock: the argument, else the row's column (a --validate CSV row), else the calibration's
        memory = memory_clock_mhz if memory_clock_mhz is not None else counter_table.number(counters.get("memory_clock_mhz"))
        clock, pj, _ = self._at_clock(sm_clock_mhz, memory)
        _, _, sm_priced, priced_memory, eff_clk, base_rel_sd, extrap = self._pricing_info(sm_clock_mhz, memory)
        parts = {name: counts[name] * pj.get(name, 0.0) * 1e-12 * scale / self.kernel_correction
                 for name in energy_events.EVENTS}
        dynamic = sum(parts.values())
        unscaled = dynamic / scale
        awake = self.baseline_w(temperature_c, sm_clock_mhz, memory) * kernel_s

        canonical = self._canonical(counters)
        instructions = energy_events.counter(canonical, "smsp__inst_executed.sum")
        for name in sorted(self.unpriced):
            if counts.get(name, 0.0) > 0 and name.startswith("inst") and instructions > 0 \
                    and counts[name] / instructions >= UNPRICED_SHARE:
                warnings.append(f"{name}: {100 * counts[name] / instructions:.1f} % of the warp instructions, "
                                "but no probe priced it (counts as free)")
            elif counts.get(name, 0.0) > 0 and not name.startswith("inst"):
                warnings.append(f"{name}: {counts[name]:.3g} per launch, but no probe priced it (counts as free)")

        sysmem = energy_events.counter(canonical, "lts__t_sectors_aperture_sysmem.sum")
        l2_sectors = (energy_events.counter(canonical, "lts__t_sectors_op_read.sum")
                      + energy_events.counter(canonical, "lts__t_sectors_op_write.sum"))
        if (l2_sectors > 0 and sysmem > SYSMEM_SHARE * l2_sectors and sysmem > SYSMEM_SECTORS
                and not sysmem <= SYSMEM_RATE * kernel_s):
            warnings.append(f"{100 * sysmem / l2_sectors:.1f} % of the L2 sectors are system memory "
                            "(managed memory on the host, zero-copy, C2C): no event prices that traffic")
        if device_name and self.device.get("name") and device_name != self.device["name"]:
            warnings.append(f"the model was calibrated on {self.device['name']}, this GPU is {device_name}: "
                            "check it with tools/check_model.py")
        if not math.isnan(memory) and not math.isnan(self.memory_clock) and priced_memory is None:
            known = ", ".join(sorted({f"{e[1]:.0f}" for e in self.memory_clocks})) or "none"
            warnings.append(f"memory clock {memory:.0f} MHz has no entry in the model (calibrated at "
                            f"{self.memory_clock:.0f} MHz; added: {known}): priced at the calibration memory clock "
                            "(tools/add_clock.py prices another memory clock)")
        calibration_clock = float(self.device.get("sm_clock_mhz") or math.nan)
        if sm_clock_mhz and not math.isnan(calibration_clock) and not sm_priced:
            added = f" (added clocks: {', '.join(f'{c:.0f}' for c in sorted(self.clocks))} MHz)" if self.clocks else ""
            warnings.append(f"SM clock {sm_clock_mhz:.0f} MHz, model calibrated at {calibration_clock:.0f} MHz{added}: "
                            "energies per event change with the clock, the prediction is only good for ranking "
                            "(tools/add_clock.py prices another clock)")

        temp_known = temperature_c is not None and not (isinstance(temperature_c, float) and math.isnan(temperature_c))
        cmin = counter_table.number(counters.get("sm_clock_min_mhz"))
        if math.isnan(cmin):
            cmin = counter_table.number(counters.get("trace_sm_clock_min_mhz"))
        cmax = counter_table.number(counters.get("sm_clock_max_mhz"))
        if math.isnan(cmax):
            cmax = counter_table.number(counters.get("trace_sm_clock_max_mhz"))
        wander = 0.0
        if not (math.isnan(cmin) or math.isnan(cmax)) and cmin > 0 and cmax > cmin:
            cmean = float(sm_clock_mhz) if (sm_clock_mhz and not math.isnan(sm_clock_mhz) and sm_clock_mhz > 0) else 0.5 * (cmin + cmax)
            if cmean > 0:
                wander = (cmax - cmin) / cmean
        relative = base_rel_sd
        if extrap > 0:
            relative = math.hypot(relative, EXTRAPOLATION_SD_PER_FRAC * extrap)
        if wander > WANDER_THRESHOLD:
            relative = math.hypot(relative, WANDER_SD_PER_FRAC * wander)
        baseline_sd = float(self.uncertainty.get("baseline_sd_w", 0.0)) * kernel_s
        if not temp_known:
            baseline_sd = math.hypot(baseline_sd,
                                     float(self.uncertainty.get("baseline_unknown_temperature_sd_w", 0.0)) * kernel_s)
        between_base_sd = float(self.uncertainty.get("baseline_between_run_sd_w") or 0.0) * kernel_s
        single_baseline_sd = math.hypot(baseline_sd, between_base_sd)
        shares = {name: part / dynamic if dynamic > 0 else 0.0 for name, part in parts.items()}
        subsys = [0.0] * len(SUBSYSTEM_EVENTS)
        for name, part in parts.items():
            idx = EVENT_SUBSYSTEM.get(name)
            if idx is not None:
                subsys[idx] += part
        dynamic_sd = relative * dynamic
        # the row's own power limit (a --tune-power-limits point, 2026-12-05) clamps too: the lower of the two
        limit = self.power_limit_w
        if power_limit_w is not None and power_limit_w > 0:
            limit = min(limit, power_limit_w) if limit else power_limit_w
        clamped = bool(limit) and awake + dynamic > limit * kernel_s
        if clamped:
            warnings.append(f"predicted power {(awake + dynamic) / kernel_s:.0f} W is above the GPU's limit of "
                            f"{limit:.0f} W: the GPU will lower its clock; energy taken as the limit times "
                            "the time")
            dynamic = max(limit * kernel_s - awake, 0.0)
            wander_sd = WANDER_SD_PER_FRAC * wander if wander > WANDER_THRESHOLD else 0.0
            clamped_rel = math.hypot(LIMIT_RELATIVE_SD, EXTRAPOLATION_SD_PER_FRAC * extrap, wander_sd)
            dynamic_sd = clamped_rel * limit * kernel_s

        subtract = (self.idle_power_w() * kernel_s if self.accounting == "above-idle"
                    else awake if self.accounting == "dynamic" else 0.0)
        weight = (0.0 if clamped else 1.0) - (1.0 if self.accounting == "dynamic" else 0.0)
        baseline = awake - subtract
        return Prediction(
            energy_j=baseline + dynamic, sd_j=math.hypot(dynamic_sd, weight * single_baseline_sd), dynamic_j=dynamic,
            baseline_j=baseline, kernel_s=kernel_s, power_w=(awake + dynamic) / kernel_s, events=counts,
            shares=shares, warnings=warnings, label=label, dynamic_sd_j=dynamic_sd, baseline_weight=weight,
            clamped=clamped, group=group, unscaled_dynamic_j=unscaled, priced_clock_mhz=clock,
            temperature_known=temp_known, priced_memory_clock_mhz=priced_memory,
            effective_clock_mhz=eff_clk, relative_sd=relative, subsystem_j=tuple(subsys), clock_priced=sm_priced,
        )

    def kernel_scale(self, group, predictions, measured_dynamic_j, minimum=3):
        pairs = []
        high = []
        for p, m in zip(predictions, measured_dynamic_j):
            if isinstance(p, Prediction):
                p_dyn = p.unscaled_dynamic_j
                total_e = p.baseline_j + p_dyn
                is_high = p_dyn >= KERNEL_SCALE_MIN_DYNAMIC_SHARE * total_e if total_e > 0 else True
            else:
                p_dyn = p
                is_high = True
            if p_dyn and p_dyn > 0 and m > 0:
                ratio = m / p_dyn
                pairs.append(ratio)
                if is_high:
                    high.append(ratio)
        use = high if len(high) >= minimum else pairs
        if len(use) < minimum or not use:
            return None
        self.kernel_scales[group] = (math.exp(sum(math.log(r) for r in use) / len(use)), len(use))
        return self.kernel_scales[group][0]

    def between_kernels_sd(self):
        value = self.uncertainty.get("dynamic_bias_sd_between_kernels")
        return float(value) if value is not None else float(self.uncertainty["dynamic_relative_sd"])

    @staticmethod
    def _effective_clock(prediction):
        clk = getattr(prediction, "effective_clock_mhz", None)
        if clk is None or (isinstance(clk, float) and math.isnan(clk)):
            clk = getattr(prediction, "priced_clock_mhz", None)
        return clk

    @classmethod
    def _operating_point_diff(cls, a, b):
        clock_a, clock_b = cls._effective_clock(a), cls._effective_clock(b)
        memory_a, memory_b = getattr(a, "priced_memory_clock_mhz", None), getattr(b, "priced_memory_clock_mhz", None)
        mem_diff = (memory_a is not None and memory_b is not None
                    and not (math.isnan(memory_a) or math.isnan(memory_b))
                    and abs(memory_a - memory_b) > 1e-6 * max(abs(memory_a), abs(memory_b), 1.0))
        clk_diff = (clock_a is not None and clock_b is not None
                    and not (math.isnan(clock_a) or math.isnan(clock_b))
                    and abs(clock_a - clock_b) > 1e-6 * max(abs(clock_a), abs(clock_b), 1.0))
        return clk_diff, mem_diff, clock_a, clock_b

    def independent_sd(self, prediction, other=None):
        pred_rel = getattr(prediction, "relative_sd", None)
        relative = (float(pred_rel) if pred_rel is not None and not math.isnan(pred_rel) and pred_rel > 0
                    else float(self.uncertainty["dynamic_relative_sd"]))
        if prediction.clamped:
            return prediction.dynamic_sd_j
        if other is not None and prediction.group != other.group:
            bias = (math.hypot(relative / math.sqrt(self.kernel_scales[prediction.group][1]), SCALE_RUN_SD)
                    if prediction.group in self.kernel_scales else self.between_kernels_sd())
            relative = math.hypot(relative, bias)
        if other is not None:
            clk_diff, mem_diff, clk_a, clk_b = self._operating_point_diff(prediction, other)
            sep = 1.0 if mem_diff else (min(abs(clk_a - clk_b) / INTER_CLOCK_SPAN_MHZ, 1.0) if clk_diff else 0.0)
            if sep > 0:
                relative = math.hypot(relative, (INTER_CLOCK_SD / math.sqrt(2.0)) * sep)
        return relative * prediction.dynamic_j

    def pair_sd(self, a, b, scale_a=1.0, scale_b=1.0):
        unknown = not (getattr(a, "temperature_known", False) and getattr(b, "temperature_known", False))
        baseline = math.hypot(float(self.uncertainty.get("baseline_sd_w", 0.0)),
                              float(self.uncertainty.get("baseline_unknown_temperature_sd_w", 0.0)) if unknown else 0.0)
        ta = a.baseline_weight * a.kernel_s * scale_a
        tb = b.baseline_weight * b.kernel_s * scale_b
        clk_diff, mem_diff, _, _ = self._operating_point_diff(a, b)
        apart = clk_diff or mem_diff
        if apart:
            between_base = float(self.uncertainty.get("baseline_between_run_sd_w") or 0.0)
            apart_base = math.hypot(baseline, between_base)
            baseline_term = (apart_base * ta) ** 2 + (apart_base * tb) ** 2
        else:
            baseline_term = (baseline * (ta - tb)) ** 2
        ia = self.independent_sd(a, b) * scale_a
        ib = self.independent_sd(b, a) * scale_b
        rho = 0.0
        subsys_a, subsys_b = getattr(a, "subsystem_j", None), getattr(b, "subsystem_j", None)
        if (not apart and a.group == b.group and not a.clamped and not b.clamped
                and subsys_a is not None and subsys_b is not None):
            na = math.sqrt(sum(x * x for x in subsys_a))
            nb = math.sqrt(sum(x * x for x in subsys_b))
            if na > 0 and nb > 0:
                cos_sim = max(0.0, min(1.0, sum(x * y for x, y in zip(subsys_a, subsys_b)) / (na * nb)))
                rho = SUBSYSTEM_CORR_MAX * cos_sim
        dyn_term = max(ia ** 2 + ib ** 2 - 2.0 * rho * ia * ib, 0.0)
        return math.sqrt(dyn_term + baseline_term)


def objective_scale(prediction, objective):
    return {"energy": 1.0, "edp": prediction.kernel_s, "ed2p": prediction.kernel_s ** 2, "time": 0.0}[objective]


def objective_value(prediction, objective):
    if objective == "energy":
        return prediction.energy_j
    if objective == "edp":
        return prediction.energy_j * prediction.kernel_s
    if objective == "ed2p":
        return prediction.energy_j * prediction.kernel_s ** 2
    if objective == "time":
        return prediction.kernel_s
    raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}")


def file_power_limit(model):
    value = model.device.get("power_limit_w")
    return float(value) if value else None


def pareto_front(predictions):
    order = sorted(range(len(predictions)), key=lambda i: (predictions[i].kernel_s, predictions[i].energy_j))
    front, best = [], math.inf
    for i in order:
        if predictions[i].energy_j < best:
            front.append(i)
            best = predictions[i].energy_j
    return front


def pareto_steps(model, predictions, front, z=2.0):
    steps = []
    for i in front:
        if not steps or predictions[steps[-1]].energy_j - predictions[i].energy_j > (
            z * model.pair_sd(predictions[i], predictions[steps[-1]])
        ):
            steps.append(i)
    return steps


def pareto_contenders(model, predictions, front, z=2.0):
    """Indices off the point-estimate Pareto front whose energy at their time cannot be told apart from the front."""
    front_set = set(front)
    contenders = []
    for i, p in enumerate(predictions):
        if i in front_set:
            continue
        ref = None
        for f in front:
            if predictions[f].kernel_s <= p.kernel_s:
                ref = f
            else:
                break
        if ref is None:
            continue
        if p.energy_j - predictions[ref].energy_j <= z * model.pair_sd(p, predictions[ref]):
            contenders.append(i)
    contenders.sort(key=lambda i: (predictions[i].kernel_s, predictions[i].energy_j))
    return contenders


def contender_margin(model, z=2.0, sm_clock_mhz=None, memory_clock_mhz=None, include_memory_clocks=False):
    specific = (sm_clock_mhz is not None and not (isinstance(sm_clock_mhz, float) and math.isnan(sm_clock_mhz))) \
        or (memory_clock_mhz is not None and not (isinstance(memory_clock_mhz, float) and math.isnan(memory_clock_mhz))) \
        or include_memory_clocks
    sm_list = ([sm_clock_mhz] if sm_clock_mhz is not None and not (isinstance(sm_clock_mhz, float) and math.isnan(sm_clock_mhz))
               else [None] + sorted(model.clocks))
    if memory_clock_mhz is not None and not (isinstance(memory_clock_mhz, float) and math.isnan(memory_clock_mhz)):
        mem_list = [memory_clock_mhz]
    elif include_memory_clocks:
        mem_list = [None] + sorted({e[1] for e in model.memory_clocks})
    else:
        mem_list = [None]
    point_predictions = [
        model.predict({}, 1.0, sm_clock_mhz=c, memory_clock_mhz=m, strict=False)
        for c in sm_list for m in mem_list
    ]
    baseline_w = min(p.energy_j for p in point_predictions)
    if not baseline_w > 0:
        return None
    baseline_sd = math.hypot(float(model.uncertainty.get("baseline_sd_w", 0.0)),
                             float(model.uncertainty.get("baseline_unknown_temperature_sd_w", 0.0)))
    rel_sd = float(model.uncertainty["dynamic_relative_sd"])
    if specific:
        rel_sd = max([rel_sd] + [p.relative_sd for p in point_predictions if getattr(p, "relative_sd", None)])
    c = z * (rel_sd + baseline_sd / baseline_w)
    if c >= 1:
        return None
    a = 1 - c * c
    return (1 + math.sqrt(1 - a * a)) / a - 1


def pruned_indices(model, ktt_s, temperatures, value_of, objective="energy", z=2.0, max_slowdown=None,
                   sm_clock_mhz=None, memory_clock_mhz=None):
    margin = contender_margin(model, z, sm_clock_mhz=sm_clock_mhz, memory_clock_mhz=memory_clock_mhz)
    if objective == "time" or margin is None:
        return set()
    skipped, values = set(), []
    known = [t for t in temperatures if t is not None and not math.isnan(t)]
    coolest = min(known) if known else None
    for i in sorted(range(len(ktt_s)), key=lambda i: ktt_s[i]):
        if values:
            fastest = min(t for t, _ in values)
            low_s = PRUNE_TIME_FACTOR * ktt_s[i] - PRUNE_LAUNCH_OVERHEAD_S
            guaranteed = min(fastest, low_s) if low_s > 0 else 0.0
            best = min((v for t, v in values if max_slowdown is None or t <= guaranteed * (1 + max_slowdown)),
                       default=math.inf)
            if low_s > 0 and math.isfinite(best):
                temperature = temperatures[i]
                if temperature is not None and not math.isnan(temperature) and coolest is not None:
                    temperature = min(temperature, coolest)
                bound = model.predict({}, low_s, temperature, sm_clock_mhz=sm_clock_mhz,
                                      memory_clock_mhz=memory_clock_mhz, strict=False)
                if objective_value(bound, objective) > best * (1 + margin):
                    skipped.add(i)
                    continue
        values.append(value_of(i))
    return skipped


def admissible_indices(predictions, max_slowdown=None, max_energy_increase=None, model=None, slack_z=0.0):
    if not predictions:
        raise ValueError("no predictions")
    fastest = min(p.kernel_s for p in predictions)
    cheapest_idx = min(range(len(predictions)), key=lambda i: predictions[i].energy_j)
    cheapest_pred = predictions[cheapest_idx]
    cheapest = cheapest_pred.energy_j
    by_time = {i for i, p in enumerate(predictions)
               if max_slowdown is None or p.kernel_s <= fastest * (1 + max_slowdown)}
    if max_energy_increase is None:
        by_energy = set(range(len(predictions)))
    elif model is not None and slack_z > 0.0:
        by_energy = {i for i, p in enumerate(predictions)
                     if p.energy_j <= cheapest * (1 + max_energy_increase) + slack_z * model.pair_sd(p, cheapest_pred)}
    else:
        by_energy = {i for i, p in enumerate(predictions) if p.energy_j <= cheapest * (1 + max_energy_increase)}
    admissible = sorted(by_time & by_energy)
    if not admissible:
        raise ModelError(
            f"no configuration is admissible: max_slowdown {100 * max_slowdown:g} % admits {len(by_time)} of "
            f"{len(predictions)}, max_energy_increase {100 * max_energy_increase:g} % admits {len(by_energy)}, "
            "and none is in both"
        )
    return admissible


def profile_text(profiles):
    return "+".join(profiles) or "none" if isinstance(profiles, list) else "not reported"


def profile_mismatch(model_profiles, running_profiles):
    if not isinstance(model_profiles, list) or not isinstance(running_profiles, list) or model_profiles == running_profiles:
        return ""
    return (f"the model was calibrated under the power profile {profile_text(model_profiles)}, the GPU runs "
            f"{profile_text(running_profiles)}: a profile changes the power limit, the memory clock and the L2 clock, "
            "so the energies per event are not this profile's (calibrate under it, or request the model's profile)")


def recommend(model, predictions, objective="energy", z=2.0, max_slowdown=None, max_energy_increase=None, slack_z=0.0):
    admissible = admissible_indices(predictions, max_slowdown, max_energy_increase, model=model, slack_z=slack_z)
    values = [math.nan] * len(predictions)
    sds = [math.nan] * len(predictions)
    for i in admissible:
        p = predictions[i]
        values[i] = objective_value(p, objective)
        sds[i] = p.sd_j * objective_scale(p, objective)
    best = min(admissible, key=lambda i: values[i])
    contenders = []
    if objective != "time":
        b = predictions[best]
        for i in admissible:
            if i != best:
                a = predictions[i]
                sd = model.pair_sd(a, b, objective_scale(a, objective), objective_scale(b, objective))
                if values[i] - values[best] <= z * sd:
                    contenders.append(i)
        contenders.sort(key=lambda i: values[i])
    return Recommendation(index=best, contenders=contenders, confident=not contenders, objective=objective,
                          values=values, sds=sds, front=pareto_front(predictions))


CLOCK_BEYOND_MODEL = -2.0  # as in Tune.cpp: the SM clock of rows that ran beyond the model's clocks


def clock_key(prediction):
    """The operating point of a prediction: (SM clock, memory clock) it is priced at."""
    clock = getattr(prediction, "priced_clock_mhz", None) if prediction.clock_priced else CLOCK_BEYOND_MODEL
    memory = getattr(prediction, "priced_memory_clock_mhz", None)
    return (0.0 if clock is None or math.isnan(clock) else clock, 0.0 if memory is None else memory)


def point_text(key):
    return ("clocks beyond the model" if key[0] == CLOCK_BEYOND_MODEL else f"{key[0]:.0f} MHz") + (
        f", memory {key[1]:.0f} MHz" if key[1] else "")


def parse_weights(text):
    weights = {}
    for item in filter(None, text.split(",")):
        name, _, count = item.partition("=")
        try:
            weights[name] = float(count)
        except ValueError:
            raise ModelError(f"--program-weights needs NAME=COUNT items, not '{item}'")
        if not name or not weights[name] > 0:
            raise ModelError(f"--program-weights needs NAME=COUNT items with a count above 0, not '{item}'")
    return weights


def choose_program_clock(predicted, scope, weights):
    """--clock-scope program: the clock with the lowest sum over the kernels of each kernel's lowest predicted energy
    there (times its weight), as the C++ --predict and --tune choose it; None when there is one clock or scope kernel."""
    clocks = sorted({clock_key(p) for ps in predicted.values() for p in ps})
    if scope != "program" or len(clocks) < 2:
        return None
    sums = {}
    for clock in clocks:
        lowest = [min((p.energy_j for p in ps if clock_key(p) == clock), default=None) for ps in predicted.values()]
        if None not in lowest:
            sums[clock] = sum(weights.get(k, 1.0) * e for k, e in zip(predicted, lowest))
    if not sums:
        print("\nProgram clock: no clock has a configuration of every kernel; each kernel takes its own clock")
        return None
    chosen = min(sums, key=sums.get)
    fastest = min(sums, key=lambda c: sum(weights.get(k, 1.0) * min(p.kernel_s for p in ps if clock_key(p) == c)
                                          for k, ps in predicted.items()))
    print(f"\nProgram clock (--clock-scope program): one clock for the {len(predicted)} kernel(s), each at its "
          "lowest-energy configuration there:")
    for clock in clocks:
        if clock in sums:
            print(f"    {point_text(clock):26} {sums[clock]:12.4g} J {100 * (sums[clock] / sums[fastest] - 1):+7.1f} %"
                  f"{'  [use]' if clock == chosen else ''}")
        else:
            print(f"    {point_text(clock):26}  (a kernel has no configuration at this point)")
    return chosen


def lower_hull(predictions, indices):
    """The lower convex hull of (time, energy) of these predictions, fastest first (as the C++ LowerHull)."""
    order = sorted(indices, key=lambda i: (predictions[i].kernel_s, predictions[i].energy_j))
    hull = []
    for i in order:
        if hull and not predictions[i].energy_j < predictions[hull[-1]].energy_j:
            continue
        while len(hull) >= 2:
            o, a = predictions[hull[-2]], predictions[hull[-1]]
            b = predictions[i]
            if (a.kernel_s - o.kernel_s) * (b.energy_j - o.energy_j) - (a.energy_j - o.energy_j) * (b.kernel_s - o.kernel_s) > 0:
                break
            hull.pop()
        hull.append(i)
    return hull


def within_the_models_clocks(model, predicted):
    """The predictions at clocks the model prices, if there are others beyond them (as the C++ --predict and --tune): the energy of
    those is far off, and they would win against right ones. A model has no way to compare them; a measurement has."""
    beyond = [p for ps in predicted.values() for p in ps if not p.clock_priced]
    total = sum(len(ps) for ps in predicted.values())
    if not beyond or len(beyond) == total:
        return predicted
    low, high = (f(p.effective_clock_mhz for p in beyond) for f in (min, max))
    known = sorted([model.clock_mhz()] + list(model.clocks))
    print(f"NOTICE: {len(beyond)} of {total} configurations ran at {low:.0f}" + (f"-{high:.0f}" if high > low + 0.5 else "")
          + f" MHz, but the model has prices for {known[0]:.0f}-{known[-1]:.0f} MHz only. Their predicted energy is far off, so it takes "
          "no part in the choice; --tune-measure (EnergyProbes) compares them by measurement, tools/add_clock.py adds a clock "
          "(--lenient: compare the predictions anyway)")
    kept = collections.OrderedDict((kernel, [p for p in ps if p.clock_priced]) for kernel, ps in predicted.items())
    for kernel in [k for k, ps in kept.items() if not ps]:
        print(f"{kernel}: every configuration ran at a clock the model has no prices for; left out")
        del kept[kernel]
    return kept


def program_front(predicted, weights, per_clock=True):
    """The whole program's energy-time front (2026-12-05, as the C++ ProgramFront): per point (one clock for all kernels
    with per_clock, else each kernel at any point), each kernel's lower hull, merged by giving time to the kernel that
    saves the most energy per second. A list of dicts {clock, picks (kernel -> index), energy_j, time_s}, fastest first."""
    clocks = sorted({clock_key(p) for ps in predicted.values() for p in ps}) if per_clock else [None]
    points = []
    for clock in clocks:
        hulls = {}
        for kernel, ps in predicted.items():
            indices = [i for i, p in enumerate(ps) if clock is None or clock_key(p) == clock]
            hulls[kernel] = lower_hull(ps, indices)
        if not all(hulls.values()):
            continue
        position = dict.fromkeys(predicted, 0)
        picks = {k: hulls[k][0] for k in predicted}
        w = lambda k: weights.get(k, 1.0)
        energy = sum(w(k) * predicted[k][picks[k]].energy_j for k in predicted)
        time = sum(w(k) * predicted[k][picks[k]].kernel_s for k in predicted)
        points.append({"clock": clock, "picks": dict(picks), "energy_j": energy, "time_s": time})
        while True:
            move, rate = None, 0.0
            for k in predicted:
                if position[k] + 1 >= len(hulls[k]):
                    continue
                a, b = predicted[k][hulls[k][position[k]]], predicted[k][hulls[k][position[k] + 1]]
                saved = (a.energy_j - b.energy_j) / (b.kernel_s - a.kernel_s)
                if move is None or saved > rate:
                    move, rate = k, saved
            if move is None:
                break
            a = predicted[move][hulls[move][position[move]]]
            position[move] += 1
            b = predicted[move][hulls[move][position[move]]]
            picks[move] = hulls[move][position[move]]
            energy += w(move) * (b.energy_j - a.energy_j)
            time += w(move) * (b.kernel_s - a.kernel_s)
            points.append({"clock": clock, "picks": dict(picks), "energy_j": energy, "time_s": time})
    points.sort(key=lambda p: (p["time_s"], p["energy_j"]))
    front = []
    for p in points:
        if not front or p["energy_j"] < front[-1]["energy_j"]:
            front.append(p)
    return front


def select_point(front, objective, max_slowdown=None):
    """The front point with the lowest objective (energy, time, edp) within max_slowdown of the fastest (as SelectPoint)."""
    fastest = min(p["time_s"] for p in front)
    value = {"time": lambda p: p["time_s"], "edp": lambda p: p["energy_j"] * p["time_s"]}.get(objective, lambda p: p["energy_j"])
    allowed = [i for i, p in enumerate(front) if max_slowdown is None or p["time_s"] <= fastest * (1 + max_slowdown)]
    return min(allowed, key=lambda i: value(front[i]))


def trade_rows(front):
    """The trade-off table's rows: fastest, at most 2/5/10/20 % slower, balanced (lowest E x t), lowest energy."""
    rows = [("fastest", select_point(front, "time"))]
    rows += [(f"at most {pct} % slower", select_point(front, "energy", pct / 100)) for pct in (2, 5, 10, 20)]
    rows += [("balanced (lowest E x t)", select_point(front, "edp")), ("lowest energy", select_point(front, "energy"))]
    return rows


def print_tradeoff(model, predicted, weights, per_clock, z=2.0):
    front = program_front(predicted, weights, per_clock)
    if not front:
        return None
    rows = trade_rows(front)
    fastest = front[rows[0][1]]
    print(f"\nTrade-off for the whole program (predicted; each row the lowest energy within its limit, "
          f"{'one clock for all kernels' if per_clock else 'each kernel at its own clock'}; told apart above {z:g} sd):")
    print(f"    {'':26}{'point':26}{'t [ms]':>11}{'E [J]':>12}{'time':>9}{'energy':>9}  saving")
    for label, index in rows:
        p = front[index]
        variance = sum((weights.get(k, 1.0) * model.pair_sd(predicted[k][p["picks"][k]], predicted[k][fastest["picks"][k]])) ** 2
                       for k in predicted if p["picks"][k] != fastest["picks"][k])
        apart = p["energy_j"] < fastest["energy_j"] and fastest["energy_j"] - p["energy_j"] > z * math.sqrt(variance)
        saving = "" if label == "fastest" else ("none" if p["energy_j"] >= fastest["energy_j"]
                                                 else "told apart" if apart else "not told apart")
        point = "own" if p["clock"] is None else point_text(p["clock"])
        print(f"    {label:26}{point:26}{1e3 * p['time_s']:11.4g}{p['energy_j']:12.4g}"
              f"{100 * (p['time_s'] / fastest['time_s'] - 1):8.1f}%{100 * (p['energy_j'] / fastest['energy_j'] - 1):8.1f}%  {saving}")
    return front


def from_ktt_json(path):
    """Load `(label, counters, kernel_s, temperature_c, sm_clock_mhz)` per kernel from a KTT JSON export."""
    with open(path) as file:
        data = json.load(file)
    unit = {"Nanoseconds": 1e-9, "Microseconds": 1e-6, "Milliseconds": 1e-3, "Seconds": 1.0}[
        data.get("Metadata", {}).get("TimeUnit", "Microseconds")
    ]
    kernels = collections.OrderedDict()
    for result in data.get("Results", []):
        if result.get("Status") != "Ok":
            continue
        counters, seconds, temperatures, clocks = {}, 0.0, [], []
        for computation in result.get("ComputationResults", []):
            seconds += float(computation.get("Duration", 0.0)) * unit
            for entry in (computation.get("ProfilingData") or {}).get("Counters", []):
                counters[entry["Name"]] = counters.get(entry["Name"], 0.0) + float(entry["Value"])
            if computation.get("Temperature"):
                temperatures.append(float(computation["Temperature"]))
            if computation.get("SMFrequency"):
                clocks.append(float(computation["SMFrequency"]))
        if counters.get("gpu__time_duration.sum", 0.0) > 0.0:
            seconds = counters["gpu__time_duration.sum"] * 1e-9
        if not counters or not seconds > 0:
            continue
        label = " ".join(f"{p['Name']}={p['Value']}" for p in result.get("Configuration", []))
        kernels.setdefault(result.get("KernelName", "kernel"), []).append(
            (label, counters, seconds, sum(temperatures) / len(temperatures) if temperatures else None,
             sum(clocks) / len(clocks) if clocks else None)
        )
    return kernels


def ktt_device(path):
    with open(path) as file:
        return json.load(file).get("Metadata", {}).get("Device")


def from_validation_csv(path):
    """Load `(label, row_counters, kernel_s, temperature_c, sm_clock_mhz)` per kernel from `PREFIX_validation.csv`."""
    kernels = collections.OrderedDict()
    for row in counter_table.read_rows(path):
        seconds = counter_table.number(row.get("kernel_s"))
        if (row.get("valid") != "1" or not seconds > 0 or not row.get("smsp__inst_executed.sum")
                or row.get("repeat") not in (None, "", "0")):
            continue
        temperature = counter_table.number(row.get("temperature_c"))
        clock = counter_table.number(row.get("sm_clock_mhz"))
        kernels.setdefault(row["kernel"], []).append(
            (row["configuration"], row, seconds, None if math.isnan(temperature) else temperature,
             None if math.isnan(clock) else clock)
        )
    return kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model file (tools/build_model.py)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ktt", help="KTT JSON output file(s), comma-separated")
    source.add_argument("--csv", help="PREFIX_validation.csv file(s), comma-separated")
    parser.add_argument("--objective", choices=OBJECTIVES, default="energy", help="what to minimise (default energy)")
    parser.add_argument("--max-slowdown", type=float, help="max %% slower than the fastest configuration")
    parser.add_argument("--max-energy-increase", type=float, help="max %% above the lowest predicted energy")
    parser.add_argument("--z", type=float, default=2.0, help="contender threshold in sd (default 2)")
    parser.add_argument("--power-limit", type=float, help="GPU power limit in W (default: model file's, 0 = none)")
    parser.add_argument("--accounting", choices=ACCOUNTINGS, default="awake", help="baseline accounting mode")
    parser.add_argument("--idle-w", type=float, help="idle power in W for --accounting above-idle")
    parser.add_argument("--lenient", action="store_true", help="treat missing/non-finite counters as warnings")
    parser.add_argument("--all", action="store_true", help="print every configuration")
    parser.add_argument("--allow-uncalibrated-device", action="store_true", help="allow mismatched GPU name")
    parser.add_argument("--clock-scope", choices=("program", "kernel"), default="program",
                        help="input at several clocks: one clock for all kernels (program, default: the lowest sum of "
                             "each kernel's lowest energy at a clock, times --program-weights) or each kernel its own")
    parser.add_argument("--program-weights", default="",
                        help="--clock-scope program: NAME=COUNT,... launches of each kernel per run (default 1)")
    args = parser.parse_args()

    try:
        model = Model.load(args.model)
        model.power_limit_w = file_power_limit(model) if args.power_limit is None else (args.power_limit or None)
        model.accounting = args.accounting
        model.idle_w = args.idle_w
        paths = (args.ktt or args.csv).split(",")
        kernels = collections.OrderedDict()
        devices = set()
        for path in paths:
            for kernel, configs in (from_ktt_json(path) if args.ktt else from_validation_csv(path)).items():
                kernels.setdefault(kernel, []).extend(configs)
            if args.ktt:
                devices.add(ktt_device(path))
        devices.discard(None)
        if len(devices) > 1:
            raise ModelError("the KTT outputs come from different GPUs: " + ", ".join(sorted(devices)))
        device = devices.pop() if devices else None

        def clock_label(clock):
            priced = model.clock_mhz(clock)
            return priced if not math.isnan(priced) and abs(clock / priced - 1) <= CLOCK_TOLERANCE else round(clock)

        memories = {round(counter_table.number(c[1].get("memory_clock_mhz"))) for configs in kernels.values()
                    for c in configs if counter_table.number(c[1].get("memory_clock_mhz")) > 0}
        for kernel, configs in kernels.items():
            clocks = [c[4] for c in configs if c[4] and not math.isnan(c[4])]
            if (clocks and max(clocks) / min(clocks) - 1 > CLOCK_TOLERANCE) or len(memories) > 1:
                def labelled(label, counters, clock):
                    memory = counter_table.number(counters.get("memory_clock_mhz"))
                    text = f"{label} @ {clock_label(clock):.0f} MHz" if clock else label
                    return text + (f", memory {memory:.0f} MHz" if len(memories) > 1 and memory > 0 else "")
                kernels[kernel] = [(labelled(label, counters, clock), counters, seconds, temperature, clock)
                                   for label, counters, seconds, temperature, clock in configs]
        if device and model.device.get("name") and device != model.device["name"] and not args.allow_uncalibrated_device:
            raise ModelError(f"the model was calibrated on {model.device['name']}, the KTT output is from {device}: "
                             "calibrate that GPU, or pass --allow-uncalibrated-device to use the model anyway")
        if not kernels:
            raise ModelError("no configuration with counters and a duration in the input")

        added = f" (added clocks: {', '.join(f'{c:.0f}' for c in sorted(model.clocks))} MHz)" if model.clocks else ""
        idle_note = f" (idle {model.idle_power_w():.1f} W)" if model.accounting == "above-idle" else ""
        limit_note = f"{model.power_limit_w:.0f} W" if model.power_limit_w else "none"
        print(f"Model: {model.device.get('name')} at {model.device.get('sm_clock_mhz')} MHz{added}, "
              f"{sum(1 for v in model.pj.values() if v > 0)} priced events, "
              + (f"dynamic energy divided by {model.kernel_correction:.3f} (known bias), " if model.kernel_correction != 1.0 else "")
              + f"relative sd of the dynamic energy {100 * float(model.uncertainty['dynamic_relative_sd']):.1f} %, power limit {limit_note}, "
              f"accounting {model.accounting}{idle_note}")

        predicted = collections.OrderedDict(
            (kernel, [model.predict(counters, seconds, temperature, clock, label, strict=not args.lenient, group=kernel,
                                    device_name=device) for label, counters, seconds, temperature, clock in configs])
            for kernel, configs in kernels.items())
        if not args.lenient and args.objective != "time":
            predicted = within_the_models_clocks(model, predicted)
        program_clock = choose_program_clock(predicted, args.clock_scope, parse_weights(args.program_weights))
        if len(predicted) > 1 or len({clock_key(p) for ps in predicted.values() for p in ps}) > 1:
            print_tradeoff(model, predicted, parse_weights(args.program_weights), args.clock_scope == "program", args.z)

        for kernel, all_predictions in predicted.items():
            predictions = [p for p in all_predictions
                           if program_clock is None or clock_key(p) == program_clock]
            choice = recommend(
                model, predictions, args.objective, args.z,
                None if args.max_slowdown is None else args.max_slowdown / 100,
                None if args.max_energy_increase is None else args.max_energy_increase / 100,
            )
            best = predictions[choice.index]
            print(f"\n{kernel}: {len(predictions)} configurations, objective {args.objective}")
            print(f"  use: {best.label}")
            print(f"       {best.energy_j:.4g} J +- {best.sd_j:.2g} per launch ({best.dynamic_j:.4g} dynamic), "
                  f"{1e3 * best.kernel_s:.4g} ms, {best.power_w:.0f} W")
            top = sorted(best.shares.items(), key=lambda item: -item[1])[:4]
            print("       dynamic energy by event: " + ", ".join(f"{name} {100 * share:.0f} %" for name, share in top))
            if choice.confident:
                print(f"  confident: every other admissible configuration is predicted worse by more than {args.z:g} sd")
            else:
                print(f"  {len(choice.contenders)} contender(s) within {args.z:g} sd "
                      "(measure them if the difference matters):")
                for i in choice.contenders[:8]:
                    p = predictions[i]
                    print(f"    {100 * (choice.values[i] / choice.values[choice.index] - 1):+5.1f} %  {p.label}  "
                          f"({p.energy_j:.4g} J, {1e3 * p.kernel_s:.4g} ms)")
                if len(choice.contenders) > 8:
                    print(f"    ... and {len(choice.contenders) - 8} more")
            fastest = min(predictions, key=lambda p: p.kernel_s)
            if fastest is not best:
                print(f"  against the fastest configuration: {100 * (best.energy_j / fastest.energy_j - 1):+.1f} % energy, "
                      f"{100 * (best.kernel_s / fastest.kernel_s - 1):+.1f} % time")
            steps = pareto_steps(model, predictions, choice.front, args.z)
            print(f"  energy-time trade-off: {len(choice.front)} configuration(s) on the Pareto front, {len(steps)} told "
                  f"apart (each saves more than {args.z:g} sd of energy\n  against the next faster one):")
            print(f"    {'t [ms]':>10}{'E [J]':>12}{'+- sd':>10}{'time':>9}{'energy':>9}  configuration")
            first = predictions[choice.front[0]]
            for i in choice.front:
                if i not in steps and i != choice.index:
                    continue
                p = predictions[i]
                use_tag = "  [use]" if i == choice.index else ""
                apart_tag = "" if i in steps else "  [not told apart from a faster one]"
                print(f"    {1e3 * p.kernel_s:10.4g}{p.energy_j:12.4g}{p.sd_j:10.2g}"
                      f"{100 * (p.kernel_s / first.kernel_s - 1):8.1f}%{100 * (p.energy_j / first.energy_j - 1):8.1f}%  "
                      f"{p.label}{use_tag}{apart_tag}")
            off_clock = sum(any("SM clock" in w for w in p.warnings) for p in predictions)
            if 2 * off_clock > len(predictions):
                print(f"  NOTICE: {off_clock} of {len(predictions)} configurations ran at another SM clock than the model's. "
                      "On a GPU that is not\n  clock-locked and runs at its power limit, energy is close to the limit times "
                      "the time: rank by time there\n  (--objective time). On an unlocked RTX 3090 the model ordered 94 % of "
                      "the pairs right, time alone 97 %.")
            for text in sorted({w for p in predictions for w in p.warnings if "SM clock" not in w or off_clock < 4}):
                print(f"  WARNING: {text}")
            if args.all:
                for i in sorted(range(len(predictions)), key=lambda i: predictions[i].energy_j):
                    p = predictions[i]
                    mark = "*" if i == choice.index else ("~" if i in choice.contenders else " ")
                    print(f"   {mark} {p.energy_j:10.4g} J +- {p.sd_j:8.2g}  {1e3 * p.kernel_s:9.4g} ms  {p.label}")
    except (ModelError, OSError, KeyError) as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
