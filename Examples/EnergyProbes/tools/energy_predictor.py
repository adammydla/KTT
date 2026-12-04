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
CLOCK_DOMAINS = ("SM", "L2", "DRAM")
UNPRICED_SHARE = 0.01
SYSMEM_SHARE = 0.02
SYSMEM_SECTORS = 1e5
SYSMEM_RATE = 5e7

OBJECTIVES = ("energy", "edp", "ed2p", "time")
ACCOUNTINGS = ("awake", "above-idle", "dynamic")
LIMIT_RELATIVE_SD = 0.021
SCALE_RUN_SD = 0.024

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
    "dynamic_sd_j baseline_weight clamped group unscaled_dynamic_j priced_clock_mhz temperature_known",
    defaults=(None, 1.0, False, None, None, None, False),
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

        self.clocks = {}
        for key, entry in (data.get("clocks") or {}).items():
            try:
                mhz = float(entry.get("sm_clock_mhz", key))
                scales = {domain: float(entry["scales"][domain]) for domain in CLOCK_DOMAINS}
                baseline = {k: float(entry["baseline"][k]) for k in ("mean_w", "mean_temperature_c", "slope_w_per_c")}
            except (KeyError, TypeError, ValueError, AttributeError):
                raise ModelError(f"{name}: clocks/{key} needs sm_clock_mhz, scales ({', '.join(CLOCK_DOMAINS)}) and a "
                                 "baseline (mean_w, mean_temperature_c, slope_w_per_c)")
            if not all(0 < v < math.inf for v in scales.values()) or not 0 < mhz < math.inf:
                raise ModelError(f"{name}: clocks/{key}: the clock and the scales must be positive numbers")
            self.clocks[mhz] = ({event: pj * scales[clock_domain(event)] for event, pj in self.pj.items()}, baseline)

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

    def _at_clock(self, sm_clock_mhz):
        clock = self.clock_mhz(sm_clock_mhz)
        if clock in self.clocks:
            return (clock,) + self.clocks[clock]
        return clock, self.pj, self.baseline

    def baseline_w(self, temperature_c=None, sm_clock_mhz=None):
        baseline = self._at_clock(sm_clock_mhz)[2]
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
                device_name=None):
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
        clock, pj, _ = self._at_clock(sm_clock_mhz)
        parts = {name: counts[name] * pj.get(name, 0.0) * 1e-12 * scale for name in energy_events.EVENTS}
        dynamic = sum(parts.values())
        unscaled = dynamic / scale
        awake = self.baseline_w(temperature_c, sm_clock_mhz) * kernel_s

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
        if sm_clock_mhz and not math.isnan(clock) and abs(sm_clock_mhz / clock - 1) > CLOCK_TOLERANCE:
            added = f" (added clocks: {', '.join(f'{c:.0f}' for c in sorted(self.clocks))} MHz)" if self.clocks else ""
            warnings.append(f"SM clock {sm_clock_mhz:.0f} MHz, model calibrated at {clock:.0f} MHz{added}: "
                            "energies per event change with the clock, the prediction is only good for ranking "
                            "(tools/add_clock.py prices another clock)")

        temp_known = temperature_c is not None and not (isinstance(temperature_c, float) and math.isnan(temperature_c))
        relative = float(self.uncertainty["dynamic_relative_sd"])
        baseline_sd = float(self.uncertainty.get("baseline_sd_w", 0.0)) * kernel_s
        if not temp_known:
            baseline_sd = math.hypot(baseline_sd,
                                     float(self.uncertainty.get("baseline_unknown_temperature_sd_w", 0.0)) * kernel_s)
        shares = {name: part / dynamic if dynamic > 0 else 0.0 for name, part in parts.items()}
        dynamic_sd = relative * dynamic
        clamped = bool(self.power_limit_w) and awake + dynamic > self.power_limit_w * kernel_s
        if clamped:
            warnings.append(f"predicted power {(awake + dynamic) / kernel_s:.0f} W is above the GPU's limit of "
                            f"{self.power_limit_w:.0f} W: the GPU will lower its clock; energy taken as the limit times "
                            "the time")
            dynamic = max(self.power_limit_w * kernel_s - awake, 0.0)
            dynamic_sd = LIMIT_RELATIVE_SD * self.power_limit_w * kernel_s

        subtract = (self.idle_power_w() * kernel_s if self.accounting == "above-idle"
                    else awake if self.accounting == "dynamic" else 0.0)
        weight = (0.0 if clamped else 1.0) - (1.0 if self.accounting == "dynamic" else 0.0)
        baseline = awake - subtract
        return Prediction(
            energy_j=baseline + dynamic, sd_j=math.hypot(dynamic_sd, weight * baseline_sd), dynamic_j=dynamic,
            baseline_j=baseline, kernel_s=kernel_s, power_w=(awake + dynamic) / kernel_s, events=counts,
            shares=shares, warnings=warnings, label=label, dynamic_sd_j=dynamic_sd, baseline_weight=weight,
            clamped=clamped, group=group, unscaled_dynamic_j=unscaled, priced_clock_mhz=clock,
            temperature_known=temp_known,
        )

    def kernel_scale(self, group, predictions, measured_dynamic_j, minimum=3):
        predicted = [p.unscaled_dynamic_j if isinstance(p, Prediction) else p for p in predictions]
        ratios = [m / p for p, m in zip(predicted, measured_dynamic_j) if p and p > 0 and m > 0]
        if len(ratios) < minimum:
            return None
        self.kernel_scales[group] = (sum(ratios) / len(ratios), len(ratios))
        return self.kernel_scales[group][0]

    def between_kernels_sd(self):
        value = self.uncertainty.get("dynamic_bias_sd_between_kernels")
        return float(value) if value is not None else float(self.uncertainty["dynamic_relative_sd"])

    def independent_sd(self, prediction, other=None):
        relative = float(self.uncertainty["dynamic_relative_sd"])
        if prediction.clamped:
            return prediction.dynamic_sd_j
        if other is not None and prediction.group != other.group:
            bias = (math.hypot(relative / math.sqrt(self.kernel_scales[prediction.group][1]), SCALE_RUN_SD)
                    if prediction.group in self.kernel_scales else self.between_kernels_sd())
            relative = math.hypot(relative, bias)
        return relative * prediction.dynamic_j

    def pair_sd(self, a, b, scale_a=1.0, scale_b=1.0):
        unknown = not (getattr(a, "temperature_known", False) and getattr(b, "temperature_known", False))
        baseline = math.hypot(float(self.uncertainty.get("baseline_sd_w", 0.0)),
                              float(self.uncertainty.get("baseline_unknown_temperature_sd_w", 0.0)) if unknown else 0.0)
        ta = a.baseline_weight * a.kernel_s * scale_a
        tb = b.baseline_weight * b.kernel_s * scale_b
        clock_a, clock_b = getattr(a, "priced_clock_mhz", None), getattr(b, "priced_clock_mhz", None)
        apart = (clock_a is not None and clock_b is not None
                 and not (math.isnan(clock_a) or math.isnan(clock_b)) and clock_a != clock_b)
        baseline_term = (baseline * ta) ** 2 + (baseline * tb) ** 2 if apart else (baseline * (ta - tb)) ** 2
        return math.sqrt((self.independent_sd(a, b) * scale_a) ** 2
                         + (self.independent_sd(b, a) * scale_b) ** 2 + baseline_term)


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


def contender_margin(model, z=2.0):
    clocks = [None] + sorted(model.clocks)
    baseline_w = min(model.predict({}, 1.0, sm_clock_mhz=clock, strict=False).energy_j for clock in clocks)
    if not baseline_w > 0:
        return None
    baseline_sd = math.hypot(float(model.uncertainty.get("baseline_sd_w", 0.0)),
                             float(model.uncertainty.get("baseline_unknown_temperature_sd_w", 0.0)))
    c = z * (float(model.uncertainty["dynamic_relative_sd"]) + baseline_sd / baseline_w)
    if c >= 1:
        return None
    a = 1 - c * c
    return (1 + math.sqrt(1 - a * a)) / a - 1


def pruned_indices(model, ktt_s, temperatures, value_of, objective="energy", z=2.0, max_slowdown=None):
    margin = contender_margin(model, z)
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
                bound = model.predict({}, low_s, temperature, strict=False)
                if objective_value(bound, objective) > best * (1 + margin):
                    skipped.add(i)
                    continue
        values.append(value_of(i))
    return skipped


def admissible_indices(predictions, max_slowdown=None, max_energy_increase=None):
    if not predictions:
        raise ValueError("no predictions")
    fastest = min(p.kernel_s for p in predictions)
    cheapest = min(p.energy_j for p in predictions)
    by_time = {i for i, p in enumerate(predictions)
               if max_slowdown is None or p.kernel_s <= fastest * (1 + max_slowdown)}
    by_energy = {i for i, p in enumerate(predictions)
                 if max_energy_increase is None or p.energy_j <= cheapest * (1 + max_energy_increase)}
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


def recommend(model, predictions, objective="energy", z=2.0, max_slowdown=None, max_energy_increase=None):
    admissible = admissible_indices(predictions, max_slowdown, max_energy_increase)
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

        for kernel, configs in kernels.items():
            clocks = [c[4] for c in configs if c[4] and not math.isnan(c[4])]
            if clocks and max(clocks) / min(clocks) - 1 > CLOCK_TOLERANCE:
                kernels[kernel] = [(f"{label} @ {clock_label(clock):.0f} MHz" if clock else label,
                                    counters, seconds, temperature, clock)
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
              f"{sum(1 for v in model.pj.values() if v > 0)} priced events, relative sd of the dynamic energy "
              f"{100 * float(model.uncertainty['dynamic_relative_sd']):.1f} %, power limit {limit_note}, "
              f"accounting {model.accounting}{idle_note}")

        for kernel, configs in kernels.items():
            predictions = [model.predict(counters, seconds, temperature, clock, label, strict=not args.lenient,
                                         group=kernel, device_name=device)
                           for label, counters, seconds, temperature, clock in configs]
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
