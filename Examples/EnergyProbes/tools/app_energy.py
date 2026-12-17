#!/usr/bin/env python3
"""Measure, profile, and score whole CUDA applications with the kernel energy model plus idle/copy probes."""

import argparse
import bisect
import csv
import ctypes
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import energy_predictor  # noqa: E402
import ep_core  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = "energyprobes-app-model"
OPCODES_FORMAT = "energyprobes-opcodes"
SAMPLE_S = 0.01
BUFFER_EVERY = 50  # read NVML's sample buffer every 50 polls (0.5 s; it holds about 2 s)
BUFFER_GAP_S = 1.2
BUFFER_EDGE_S = 2.0  # the idle edges of the window: flat power, the nearest sample stands in
TAIL_S = 9.0
TAIL_MAX_S = 60.0
IDLE_TOLERANCE_W = 1.0
POST_S = 2.0
PRE_S = 3.0
AVERAGING_DELAY_S = 0.5
NVML_WINDOW_S = 1.0
NVML_UPDATE_S = 0.5
DEFAULT_NVML = {"window_s": NVML_WINDOW_S, "update_s": NVML_UPDATE_S, "averaging_delay_s": AVERAGING_DELAY_S}

GAP_KERNEL_US = 2000
GAPS_US = [0, 20, 100, 500, 2000, 10000, 50000, 200000, 1000000, 1500000, 2000000, 2500000, 3000000, 3500000,
           4500000, 6000000]
COPIES = [("h2d", "pageable"), ("h2d", "pinned"), ("d2h", "pageable"), ("d2h", "pinned"), ("d2d", "pinned")]
COPY_MB = 256
PROBE_S = 8.0
CONTEXT_SETTLE_S = 25.0
CONTEXT_WAIT_S = 30.0
CONTEXT_AFTER_S = 6.0
CONTEXT_TAIL_S = 12.0
INITIAL_WAIT_S = 22.0

OPCODE_METRICS = [
    "sass__inst_executed_per_opcode",
    "sass__inst_executed_per_opcode_with_modifier_all",
    "sass__thread_inst_executed_true_per_opcode",
]
EXTRA_METRICS = [
    "gpu__time_duration.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
    "sm__sass_data_bytes_mem_shared_op_ld.sum",
    "l1tex__data_bank_reads.sum",
]
CALIBRATION_OPCODES = {"FFMA", "IMAD", "DFMA", "MUFU.RSQ", "HFMA2", "HMMA", "IMMA"}
LANE_PIPES = {"inst alu", "inst fma (fp32, imad)", "inst fp16"}
PROBED_OPCODES = {
    "FFMA", "IMAD", "DFMA", "HFMA2", "HMMA", "IMMA", "MUFU.RSQ", "SHFL", "BAR", "LDG", "STG",
    "LDS", "STS", "LDL", "STL", "LDC", "ATOMG", "ATOMS", "RED",
}
UNPROBED_OPCODES = {
    "TEX", "TLD", "TLD4", "TXD", "TXQ", "TMML", "SULD", "SUST", "SUATOM", "SURED",
    "HGMMA", "IGMMA", "QGMMA", "BGMMA", "UBLKCP", "UBLKRED", "UBLKPF",
}
UNPROBED_PREFIXES = ("UTC", "UTMA")

load_part = ep_core.load_json_section


def nvml_settings(app_model=None):
    settings = dict(DEFAULT_NVML)
    settings.update((app_model or {}).get("nvml") or {})
    return settings


def tool(name):
    return ep_core.find_cuda_tool(name, check_opt_ncu=False)


def app_environment(device, scratch):
    return {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "APP_CUDA_DEVICE": str(device),
            "LC_ALL": "C", "TMPDIR": scratch}


class HeldContext:
    """Retain the primary CUDA context of PCI-ordered `ordinal` and expose its PCI bus ID."""

    def __init__(self, ordinal):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self._check(self.cuda.cuInit(0), "cuInit")
        self.device = ctypes.c_int()
        self._check(self.cuda.cuDeviceGet(ctypes.byref(self.device), ordinal), "cuDeviceGet")
        self.context = ctypes.c_void_p()
        self._check(self.cuda.cuDevicePrimaryCtxRetain(ctypes.byref(self.context), self.device),
                    "cuDevicePrimaryCtxRetain")
        self._check(self.cuda.cuCtxSetCurrent(self.context), "cuCtxSetCurrent")
        bus = ctypes.create_string_buffer(64)
        self._check(self.cuda.cuDeviceGetPCIBusId(bus, 64, self.device), "cuDeviceGetPCIBusId")
        self.pci_bus_id = bus.value.decode()

    @staticmethod
    def _check(status, what):
        if status != 0:
            raise SystemExit(f"{what} failed with CUDA error {status}")


class Sampler:
    """Background NVML sampler recording `(monotonic_s, power_w, temp_c, sm_clock_mhz, energy_j)`."""

    def __init__(self, pci_bus_id):
        import pynvml
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByPciBusId(pci_bus_id.encode())
        name = pynvml.nvmlDeviceGetName(self.handle)
        self.name = name.decode() if isinstance(name, bytes) else name
        self._energy = None
        try:
            fn = pynvml._nvmlGetFunctionPointer("nvmlDeviceGetTotalEnergyConsumption")
            value = ctypes.c_ulonglong()
            if fn(self.handle, ctypes.byref(value)) == 0:
                self._energy = fn
        except Exception:
            pass
        self.samples = []
        # 2026-12-05: NVML's own 20 ms power samples (nvmlDeviceGetSamples), on this monotonic clock
        self.buffer = []
        self._last_seen = 0
        self._offset = time.time() - time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample(self):
        nvml = self.nvml
        t = time.monotonic()
        power = nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
        temperature = float(nvml.nvmlDeviceGetTemperature(self.handle, nvml.NVML_TEMPERATURE_GPU))
        clock = float(nvml.nvmlDeviceGetClockInfo(self.handle, nvml.NVML_CLOCK_SM))
        energy = math.nan
        if self._energy is not None:
            value = ctypes.c_ulonglong()
            if self._energy(self.handle, ctypes.byref(value)) == 0:
                energy = value.value / 1000.0
        return (t, power, temperature, clock, energy)

    def _fetch_buffer(self):
        try:
            _, samples = self.nvml.nvmlDeviceGetSamples(self.handle, self.nvml.NVML_TOTAL_POWER_SAMPLES, self._last_seen)
        except Exception:
            return []
        new = []
        for s in samples:
            if s.timeStamp > self._last_seen:
                self._last_seen = s.timeStamp
                new.append((s.timeStamp * 1e-6 - self._offset, s.sampleValue.uiVal / 1000.0))
        return new

    def _run(self):
        count = 0
        while not self._stop.is_set():
            sample = self._sample()
            new = self._fetch_buffer() if count % BUFFER_EVERY == 0 else []
            count += 1
            with self._lock:
                self.samples.append(sample)
                self.buffer.extend(new)
            self._stop.wait(SAMPLE_S)

    def buffer_snapshot(self):
        new = self._fetch_buffer() if hasattr(self, "_last_seen") else []
        with self._lock:
            self.buffer = getattr(self, "buffer", []) + new
            return sorted(self.buffer)

    def between(self, a, b):
        with self._lock:
            return [s for s in self.samples if a <= s[0] <= b]

    def snapshot(self):
        with self._lock:
            return list(self.samples)

    def trim(self, before):
        with self._lock:
            self.samples = [s for s in self.samples if s[0] >= before]
            self.buffer = [s for s in getattr(self, "buffer", []) if s[0] >= before]

    def stop(self):
        self._stop.set()
        self._thread.join()


def integrate(samples, a, b):
    points = [(t, p) for t, p, *_ in samples if a <= t <= b]
    if len(points) < 2:
        return math.nan
    total = (points[0][0] - a) * points[0][1] + (b - points[-1][0]) * points[-1][1]
    return total + sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(points, points[1:]))


def mean_power(samples, a, b):
    values = [p for t, p, *_ in samples if a <= t <= b]
    return statistics.fmean(values) if values else math.nan


def buffer_energy(buffer, a, b, tail_s=TAIL_S, delay_s=AVERAGING_DELAY_S):
    """The application's energy from NVML's 20 ms sample buffer (2026-12-05), with the same idle subtraction as
    application_energy; NaN when the buffer does not cover the window (a gap above BUFFER_GAP_S: at idle the driver
    samples about once a second, under load every 20 ms)."""
    points = [(t, p, 0.0, 0.0, math.nan) for t, p in buffer]
    inside = [t for t, *_ in points if a - PRE_S <= t <= b + tail_s]
    if len(inside) < 2 or inside[0] > a - PRE_S + BUFFER_EDGE_S or inside[-1] < b + tail_s - BUFFER_EDGE_S \
            or max(t1 - t0 for t0, t1 in zip(inside, inside[1:])) > BUFFER_GAP_S:
        return math.nan
    pre = mean_power(points, a - PRE_S, a)
    post = mean_power(points, b + tail_s - POST_S, b + tail_s)
    return integrate(points, a, b + tail_s) - pre * delay_s - post * (tail_s - delay_s)


def application_energy(samples, a, b, tail_s=TAIL_S, delay_s=AVERAGING_DELAY_S, buffer=None):
    pre = mean_power(samples, a - PRE_S, a)
    post = mean_power(samples, b + tail_s - POST_S, b + tail_s)
    window = integrate(samples, a, b + tail_s)
    energy = window - pre * delay_s - post * (tail_s - delay_s)
    process = integrate(samples, a, b + delay_s) - pre * delay_s
    inside = [s for s in samples if a <= s[0] <= b]
    counter = [s[4] for s in samples if a - 0.05 <= s[0] <= b + tail_s and not math.isnan(s[4])]
    return {
        "wall_s": b - a, "energy_j": energy, "process_j": process, "after_exit_j": energy - process,
        "tail_s": tail_s, "pre_idle_w": pre, "post_idle_w": post,
        "mean_power_w": energy / (b - a) if b > a else math.nan,
        "temperature_c": statistics.fmean(s[2] for s in inside) if inside else math.nan,
        "min_clock_mhz": min((s[3] for s in inside), default=math.nan),
        "mean_clock_mhz": statistics.fmean(s[3] for s in inside) if inside else math.nan,
        "max_clock_mhz": max((s[3] for s in inside), default=math.nan),
        "counter_energy_j": (counter[-1] - counter[0]) - pre * delay_s - post * (tail_s - delay_s)
        if len(counter) >= 2 else math.nan,
        "samples": len(inside),
        "buffer_energy_j": buffer_energy(buffer, a, b, tail_s, delay_s) if buffer else math.nan,
    }


def run_command(command, cwd, env, log):
    with open(log, "w") as out:
        a = time.monotonic()
        status = subprocess.run(command, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
        b = time.monotonic()
    return a, b, status


def wait_for_idle(sampler, a, b):
    pre = mean_power(sampler.between(a - PRE_S, a), a - PRE_S, a)
    while True:
        now = time.monotonic()
        if now - b >= TAIL_MAX_S or (now - b >= TAIL_S and mean_power(
            sampler.between(now - POST_S, now), now - POST_S, now
        ) <= pre + IDLE_TOLERANCE_W):
            return now - b
        time.sleep(0.25)


def load_apps(path, build, only=None):
    with open(path) as file:
        apps = json.load(file)["apps"]
    result = []
    for app in apps:
        if only and app["name"] not in only:
            continue
        command = [part.replace("{build}", build).replace("{inputs}", os.path.join(build, "inputs"))
                   for part in app["command"]]
        command[0] = os.path.join(build, command[0])
        result.append(dict(app, command=command))
    if only:
        missing = set(only) - {app["name"] for app in result}
        if missing:
            raise SystemExit(f"not in {path}: {', '.join(sorted(missing))}")
    return result


def output_command(command, work):
    return [part.replace("{work}", work) for part in command]


def measure(args):
    apps = load_apps(args.apps, os.path.abspath(args.build), args.only)
    os.makedirs(args.out, exist_ok=True)
    work = os.path.abspath(os.path.join(args.out, "work"))
    os.makedirs(work, exist_ok=True)
    context = HeldContext(args.device)
    sampler = Sampler(context.pci_bus_id)
    env = app_environment(args.device, work)
    results = {}
    delay = (nvml_settings(load_part(args.app_model, "application", FORMAT))["averaging_delay_s"]
             if getattr(args, "app_model", None) else AVERAGING_DELAY_S)
    path = os.path.join(args.out, "measure.json")
    if os.path.exists(path):
        with open(path) as file:
            results = json.load(file)["apps"]
    try:
        time.sleep(max(args.idle, INITIAL_WAIT_S))
        for app in apps:
            runs = []
            for repeat in range(args.repeats):
                time.sleep(args.idle)
                sampler.trim(time.monotonic() - PRE_S - 10.0)
                log = os.path.join(args.out, f"{app['name']}.{repeat}.log")
                a, b, status = run_command(output_command(app["command"], work), work, env, log)
                tail = wait_for_idle(sampler, a, b)
                if status != 0:
                    raise SystemExit(f"{app['name']} exited with {status} (see {log})")
                result = application_energy(sampler.snapshot(), a, b, tail, delay, sampler.buffer_snapshot())
                runs.append(result)
                print(f"{app['name']} run {repeat + 1}: {result['wall_s']:.2f} s, {result['energy_j']:.1f} J "
                      f"(NVML buffer {result['buffer_energy_j']:.1f} J) "
                      f"(process {result['process_j']:.1f}, after exit {result['after_exit_j']:.1f} over {tail:.1f} s) "
                      f"(idle {result['pre_idle_w']:.1f} / {result['post_idle_w']:.1f} W, "
                      f"{result['temperature_c']:.0f} C, clock {result['min_clock_mhz']:.0f}-{result['max_clock_mhz']:.0f})",
                      flush=True)
                with open(os.path.join(args.out, f"{app['name']}.{repeat}.buffer.csv"), "w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["t_s", "power_w"])
                    writer.writerows((t - a, w) for t, w in sampler.buffer_snapshot() if a - PRE_S - 1.0 <= t <= b + tail + 1.0)
                with open(os.path.join(args.out, f"{app['name']}.{repeat}.samples.csv"), "w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["t_s", "power_w", "temperature_c", "sm_clock_mhz", "energy_counter_j"])
                    for s in sampler.between(a - PRE_S, b + tail):
                        writer.writerow([f"{s[0] - a:.4f}", s[1], s[2], s[3], s[4]])
            results[app["name"]] = {"command": app["command"], "runs": runs}
            with open(path, "w") as file:
                json.dump({"device": sampler.name, "pci_bus_id": context.pci_bus_id, "apps": results}, file, indent=1)
    finally:
        sampler.stop()
    print(f"wrote {path}")


def idle_power(model, temperature_c, slope_w_per_c):
    shift = slope_w_per_c * (temperature_c - model["temperature_c"])
    return model["awake_idle_w"] + shift, model["sleep_kernels_w"] + shift, model["deep_idle_w"]


def gap_energy(gap_s, model, temperature_c, slope_w_per_c, awake_s=None):
    awake_idle, sleep, deep = idle_power(model, temperature_c, slope_w_per_c)
    fall = model["gap"]["fall_s"]
    awake_part = min(gap_s, model["gap"]["idle_timer_s"] if awake_s is None else awake_s)
    energy = awake_idle * awake_part + (sleep - awake_idle) * fall * -math.expm1(-awake_part / fall)
    return energy + deep * max(gap_s - awake_part, 0.0)


def nvml_filter(samples, ends, after_s=3.0):
    stamps = [b[0] for a, b in zip(samples, samples[1:]) if b[1] != a[1]]
    if len(stamps) >= 3:
        update = statistics.median([b - a for a, b in zip(stamps, stamps[1:])])
    elif len(samples) >= 2:
        update = statistics.median([b[0] - a[0] for a, b in zip(samples, samples[1:])])
    else:
        return None
    windows = []
    for end, steady in ends:
        after = [(t, p) for t, p, *_ in samples if end <= t <= end + after_s]
        if len(after) < 5:
            continue
        low = statistics.fmean(p for t, p in after if t >= end + after_s - 0.5)
        step = steady - low
        if step > 5.0:
            area = sum((t1 - t0) * (p0 - low) for (t0, p0), (t1, _) in zip(after, after[1:]))
            windows.append(max(2.0 * area / step - update, 0.0))
    if not windows:
        return None
    window = max(statistics.median(windows), 1e-3)
    return {"window_s": window, "update_s": update, "averaging_delay_s": window / 2, "probes": len(windows)}


def fit_app_model(rows, device):
    gaps = [r for r in rows if r["probe"] == "gap"]
    back_to_back = next(r for r in gaps if float(r["gap_us"]) == 0)
    sleep_w = back_to_back["power_w"]
    temperature = statistics.fmean(r["temperature_c"] for r in gaps)
    deep_w = statistics.median(r["deep_idle_w"] for r in rows)
    points = []
    for r in gaps:
        launches, kernel_s, wall_s = int(r["launches"]), float(r["kernel_s"]), float(r["wall_s"])
        if float(r["gap_us"]) > 0:
            points.append(((wall_s - kernel_s) / launches, (r["power_w"] * wall_s - sleep_w * kernel_s) / launches))
    awake_w = statistics.median(e / g for g, e in points if 1e-2 <= g <= 1.0)

    short = [(g, e) for g, e in points if g < 2e-3]
    best, x = None, 1e-6
    while x <= 2e-3:
        err = sum(((awake_w * g + (sleep_w - awake_w) * x * -math.expm1(-g / x)) - e) ** 2 for g, e in short)
        best = (err, x) if best is None or err < best[0] else best
        x *= 1.02
    fall = best[1]

    context = [r for r in rows if r["probe"] == "context"]
    timer = statistics.fmean(r["idle_timer_s"] for r in context) if context else math.inf
    exit_delay = statistics.fmean(r["exit_delay_s"] for r in context) if context else 0.0
    wake = (statistics.fmean(r["wake_s"] for r in context if "wake_s" in r)
            if any("wake_s" in r for r in context) else 0.0)
    model = {
        "awake_idle_w": awake_w, "sleep_kernels_w": sleep_w, "deep_idle_w": deep_w, "temperature_c": temperature,
        "gap": {"fall_s": fall, "idle_timer_s": timer, "exit_delay_s": exit_delay, "wake_s": wake},
    }
    model["gap"]["points"] = [{"gap_s": g, "energy_j": e, "model_j": gap_energy(g, model, temperature, 0.0)}
                              for g, e in points]
    copies = {
        f"{r['kind']} {r['memory']}": {
            "power_w": r["power_w"],
            "gb_per_s": int(r["bytes"]) * int(r["copies"]) / float(r["copy_s"]) / 1e9,
            "temperature_c": r["temperature_c"],
        }
        for r in rows if r["probe"] == "copy"
    }
    return {
        "format": FORMAT, "version": 2, "device": device,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **model, "copies": copies, "probes": rows,
    }


def probes(args):
    build = os.path.abspath(args.build)
    program = os.path.join(build, "app_probes")
    scratch = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(args.out)), "app_probes_work"))
    os.makedirs(scratch, exist_ok=True)
    context = HeldContext(args.device)
    sampler = Sampler(context.pci_bus_id)
    env = app_environment(args.device, scratch)
    rows = []
    ends = []
    if args.reuse:
        with open(args.reuse) as file:
            rows = [r for r in json.load(file)["probes"] if r["probe"] in ("gap", "copy")]

    def steady(command):
        time.sleep(args.idle)
        idle = mean_power(sampler.snapshot(), time.monotonic() - 2.0, time.monotonic())
        log = os.path.join(scratch, "probe.log")
        a, b, status = run_command(command, scratch, env, log)
        if status != 0:
            raise SystemExit(f"{' '.join(command)} exited with {status}")
        with open(log) as file:
            line = next(l for l in file if l.startswith("result "))
        values = dict(part.split("=", 1) for part in line.split()[1:])
        power = mean_power(sampler.snapshot(), a + (b - a) / 2, b)
        temperature = statistics.fmean(s[2] for s in sampler.between(a + (b - a) / 2, b))
        ends.append((b, power))
        return dict(values, power_w=power, deep_idle_w=idle, temperature_c=temperature)

    def context_probe():
        time.sleep(CONTEXT_SETTLE_S)
        deep = mean_power(sampler.snapshot(), time.monotonic() - 3.0, time.monotonic())
        log = os.path.join(scratch, "probe.log")
        a, b, status = run_command([program, "context", str(CONTEXT_WAIT_S), str(CONTEXT_AFTER_S)], scratch, env, log)
        if status != 0:
            raise SystemExit("app_probes context failed")
        time.sleep(CONTEXT_TAIL_S)
        with open(log) as file:
            line = next(l for l in file if l.startswith("result "))
        values = {k: float(v) for k, v in (part.split("=", 1) for part in line.split()[2:])}
        samples = sampler.snapshot()
        awake = mean_power(samples, a + values["finished_s"] + 1.5, b)
        launched = a + values["launched_s"]
        early = integrate(samples, a + AVERAGING_DELAY_S, a + AVERAGING_DELAY_S + 5.0)
        wake = 5.0 - (early - deep * 5.0) / (awake - deep)
        timer = (integrate(samples, a, launched - 0.5) - deep * (launched - 0.5 - a)) / (awake - deep)
        after = (integrate(samples, b, b + CONTEXT_TAIL_S) - deep * CONTEXT_TAIL_S) / (awake - deep)
        temperature = statistics.fmean(s[2] for s in sampler.between(a, b))
        return {"probe": "context", "deep_idle_w": deep, "awake_idle_w": awake, "idle_timer_s": timer, "wake_s": wake,
                "exit_delay_s": after, "temperature_c": temperature, **values, "wall_s": b - a}

    try:
        row = context_probe()
        print(f"context: awake {row['awake_idle_w']:.1f} W, deep {row['deep_idle_w']:.1f} W, wakes {row['wake_s']:.2f} s "
              f"after the start, idle timer {row['idle_timer_s']:.2f} s, awake after exit {row['exit_delay_s']:.2f} s",
              flush=True)
        rows.append(row)
        for gap in ([] if args.reuse else GAPS_US):
            seconds = max(PROBE_S, 12 * (gap + GAP_KERNEL_US) * 1e-6)
            row = steady([program, "gap", str(GAP_KERNEL_US), str(gap), str(seconds)])
            rows.append(row)
            print(f"gap {gap:>8} us: {row['power_w']:.2f} W, {int(row['launches'])} launches, kernel "
                  f"{float(row['kernel_s']):.3f} of {float(row['wall_s']):.3f} s, deep idle before {row['deep_idle_w']:.1f} W",
                  flush=True)
        for kind, memory in ([] if args.reuse else COPIES):
            row = steady([program, "copy", kind, memory, str(COPY_MB), str(PROBE_S)])
            rows.append(row)
            print(f"copy {kind} {memory}: {row['power_w']:.2f} W, "
                  f"{int(row['bytes']) * int(row['copies']) / float(row['copy_s']) / 1e9:.1f} GB/s", flush=True)
        time.sleep(3.0)
        filter_ = nvml_filter(sampler.snapshot(), ends) if ends else None
    finally:
        sampler.stop()

    result = fit_app_model(rows, sampler.name)
    if filter_:
        result["nvml"] = filter_
        print(f"NVML filter: window {filter_['window_s']:.2f} s, update every {filter_['update_s']:.3f} s "
              f"(from {filter_['probes']} probe ends)")
    with open(args.out, "w") as file:
        json.dump(result, file, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "probes"}, indent=1))
    print(f"wrote {args.out}")


def launch_windows(launches, windows, window):
    if not windows or windows * window >= launches:
        return [(0, launches)]
    starts = sorted({round(i * (launches - window) / (windows - 1)) for i in range(windows)})
    return [(start, window) for start in starts]


def available_metrics(names, chip=None, device=0):
    known = ep_core.query_ncu_metrics(tool("ncu"), chip=chip, device=device, require_dunder=False, runner=subprocess.run)
    result = []
    for name in sorted(set(names)):
        base = name.rsplit(".", 1)[0] if name.endswith((".sum", ".avg", ".max", ".min")) else name
        if base in known:
            result.append(name)
    return result


def profile(args):
    apps = load_apps(args.apps, os.path.abspath(args.build), args.only)
    model = energy_predictor.Model.load(args.model)
    metrics = available_metrics(model.counter_names() + EXTRA_METRICS, args.chip, args.device)
    for app in apps:
        folder = os.path.abspath(os.path.join(args.out, app["name"]))
        work = os.path.join(folder, "work")
        os.makedirs(work, exist_ok=True)
        env = app_environment(args.device, work)
        command = output_command(app["command"], work)
        trace = os.path.join(folder, "trace")
        if not args.skip_trace:
            print(f"{app['name']}: nsys", flush=True)
            with open(os.path.join(folder, "nsys.log"), "w") as log_file:
                subprocess.run([tool("nsys"), "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                                "--force-overwrite", "true", "-o", trace] + command,
                               cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=log_file, check=True)
            subprocess.run([tool("nsys"), "stats", "--force-export=true", "--report", "cuda_gpu_trace",
                            "--report", "cuda_api_trace", "--format", "csv", "--output", trace, trace + ".nsys-rep"],
                           cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        trace_ops = read_trace(trace + "_cuda_gpu_trace.csv")
        kernels = sum(1 for op in trace_ops if op[3] == "kernel")
        windows = launch_windows(kernels, app.get("windows"), app.get("window", 8))
        started = time.monotonic()
        for index, (skip, count) in enumerate(windows):
            print(f"{app['name']}: ncu, launches {skip + 1}-{skip + count} of {kernels}", flush=True)
            report = os.path.join(folder, f"counters_{index}")
            with open(os.path.join(folder, f"ncu_{index}.log"), "w") as log_file:
                subprocess.run([tool("ncu"), "--clock-control", "none", "--cache-control", args.cache_control,
                                "--metrics", ",".join(metrics + OPCODE_METRICS),
                                "--launch-skip", str(skip), "--launch-count", str(count),
                                "--export", report, "--force-overwrite"] + command,
                               cwd=work, env=env, stdout=log_file, stderr=subprocess.STDOUT, check=True)
            with open(report + ".csv", "w") as out:
                subprocess.run([tool("ncu"), "--import", report + ".ncu-rep", "--csv", "--page", "raw",
                                "--print-units", "base", "--print-metric-instances", "details"],
                               env=env, stdout=out, check=True)
        with open(os.path.join(folder, "windows.json"), "w") as file:
            json.dump({"launches": kernels, "windows": windows}, file)
        print(f"{app['name']}: done in {time.monotonic() - started:.0f} s", flush=True)


def read_trace(path):
    operations = []
    with open(path) as file:
        for row in csv.DictReader(file):
            name = row["Name"]
            start, duration = float(row["Start (ns)"]) * 1e-9, float(row["Duration (ns)"]) * 1e-9
            if name.startswith("[CUDA memcpy"):
                kind = {"Host-to-Device": "h2d", "Device-to-Host": "d2h", "Device-to-Device": "d2d"}.get(
                    name[len("[CUDA memcpy "):-1], "d2d"
                )
                host = row["SrcMemKd"] if kind == "h2d" else row["DstMemKd"]
                memory = "pinned" if host.lower().startswith("pinned") else "pageable"
                operations.append((start, duration, name, f"{kind} {memory}" if kind != "d2d" else "d2d pinned",
                                   float(row["Bytes (MB)"] or 0) * 1e6))
            elif name.startswith("[CUDA memset"):
                operations.append((start, duration, name, "memset", float(row["Bytes (MB)"] or 0) * 1e6))
            elif name.startswith("["):
                operations.append((start, duration, name, "other", 0.0))
            else:
                grid = "({}, {}, {})".format(*(row[k] for k in ("GrdX", "GrdY", "GrdZ")))
                operations.append((start, duration, name, "kernel", 0.0, grid))
    operations.sort()
    return operations


def parse_instances(text):
    text = text.strip()
    if "(" not in text:
        return {}
    inner = text[text.index("(") + 1:text.rindex(")")]
    result = {}
    for part in inner.split(";"):
        if ":" in part:
            key, value = part.rsplit(":", 1)
            result[key.strip()] = float(value)
    return result


def read_counters(path):
    with open(path) as file:
        lines = [line for line in file if line.startswith('"')]
    rows = list(csv.reader(lines))
    header, data = rows[0], rows[2:]
    launches = []
    for row in data:
        record = dict(zip(header, row))
        counters = {k: v for k, raw in record.items() if not k.startswith("sass__")
                    for v in [counter_table.number(raw)] if not math.isnan(v)}
        launches.append({
            "name": record["Kernel Name"], "grid": record.get("Grid Size"), "block": record.get("Block Size"),
            "counters": counters,
            "opcodes": parse_instances(record.get("sass__inst_executed_per_opcode", "")),
            "opcode_modifiers": parse_instances(record.get("sass__inst_executed_per_opcode_with_modifier_all", "")),
            "opcode_threads": parse_instances(record.get("sass__thread_inst_executed_true_per_opcode", "")),
        })
    return launches


def read_profiled(folder):
    with open(os.path.join(folder, "windows.json")) as file:
        windows = json.load(file)["windows"]
    return [dict(launch, index=skip + j)
            for index, (skip, _) in enumerate(windows)
            for j, launch in enumerate(read_counters(os.path.join(folder, f"counters_{index}.csv")))]


def short_name(name):
    return name.split("(")[0].strip()


def kernel_counters(trace, launches):
    order, seen = [], {}
    for op in trace:
        if op[3] == "kernel":
            name = short_name(op[2])
            seen[name] = seen.get(name, 0) + 1
            order.append((name, seen[name], op[5] if len(op) > 5 else None))
    by_name = {}
    mismatched = 0
    for launch in launches:
        if launch["index"] >= len(order):
            raise SystemExit(f"profiled launch {launch['index'] + 1}, but the trace has {len(order)} kernel launches")
        name, num, grid = order[launch["index"]]
        if name != short_name(launch["name"]):
            raise SystemExit(f"launch {launch['index'] + 1}: {launch['name']} profiled, {name} in the trace")
        if grid is not None and launch["grid"] and grid != launch["grid"]:
            mismatched += 1
        by_name.setdefault(name, []).append((num, launch))
    if mismatched:
        print(f"warning: {mismatched} profiled launches do not have the grid of the traced launch")

    result, position = [], 0
    for op in trace:
        if op[3] != "kernel":
            result.append(None)
            continue
        name, num, _ = order[position]
        position += 1
        profiled = by_name.get(name)
        if not profiled:
            raise SystemExit(f"kernel {name} has no profiled launch")
        numbers = [n for n, _ in profiled]
        k = bisect.bisect_left(numbers, num)
        if k < len(numbers) and numbers[k] == num:
            result.append((profiled[k][1]["counters"], profiled[k][1]))
        elif k == 0 or k == len(numbers):
            nearest = profiled[0 if k == 0 else -1][1]
            result.append((nearest["counters"], nearest))
        else:
            (n0, a), (n1, b) = profiled[k - 1], profiled[k]
            weight = (num - n0) / (n1 - n0)
            counters = {key: (1 - weight) * value + weight * b["counters"].get(key, value)
                        for key, value in a["counters"].items()}
            result.append((counters, a if weight < 0.5 else b))
    return result


def first_api_call(path):
    if not os.path.exists(path):
        return None
    with open(path) as file:
        starts = [float(row["Start (ns)"]) * 1e-9 for row in csv.DictReader(file)]
    return min(starts) if starts else None


def busy_intervals(trace):
    intervals = []
    for start, duration, *_ in trace:
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], start + duration)
        else:
            intervals.append([start, start + duration])
    return [tuple(i) for i in intervals]


def busy_union(trace):
    busy, gaps, end = 0.0, [], None
    for start, duration, *_ in trace:
        if end is None or start >= end:
            if end is not None:
                gaps.append(start - end)
            busy += duration
            end = start + duration
        elif start + duration > end:
            busy += start + duration - end
            end = start + duration
    return busy, gaps


def opcode_family(opcode):
    parts = opcode.split(".")
    return ".".join(parts[:2]) if parts[0] == "MUFU" else parts[0]


def opcode_correction_j(opcodes, table, threads=None):
    by_family = {opcode_family(op): entry for op, entry in table.items() if opcode_family(op) not in CALIBRATION_OPCODES}
    lanes = {}
    for opcode, count in (threads or {}).items():
        lanes[opcode_family(opcode)] = lanes.get(opcode_family(opcode), 0.0) + count
    warps = {}
    for opcode, count in opcodes.items():
        warps[opcode_family(opcode)] = warps.get(opcode_family(opcode), 0.0) + count
    total = 0.0
    for family, count in warps.items():
        entry = by_family.get(family)
        if entry:
            if entry.get("pipe") in LANE_PIPES and family in lanes:
                count = lanes[family] / 32.0
            total += count * (entry["pj"] - entry["pipe_pj"]) * 1e-12
    return total


def instruction_coverage(opcodes, table=None):
    own_families = PROBED_OPCODES | {opcode_family(op) for op in (table or {})}
    shares = {"own": 0.0, "pipe": 0.0, "none": 0.0}
    by_family = {}
    for opcode, count in opcodes.items():
        family = opcode_family(opcode)
        by_family[family] = by_family.get(family, 0.0) + count
    total = sum(by_family.values())
    if total <= 0:
        return {}
    largest = {"pipe": [], "none": []}
    for family, count in by_family.items():
        kind = ("own" if family in own_families
                else "none" if family in UNPROBED_OPCODES or family.startswith(UNPROBED_PREFIXES)
                else "pipe")
        shares[kind] += count / total
        if kind in largest:
            largest[kind].append((count / total, family))
    return {**shares, **{f"largest_{k}": [(f, s) for s, f in sorted(entries, reverse=True)[:3]]
                         for k, entries in largest.items()}}


def nvml_view(segments, wall_s, deep_w, end_s, step_s=1e-3, phases=10, nvml=None):
    import numpy
    settings = nvml or DEFAULT_NVML
    window_s, update_s, delay_s = settings["window_s"], settings["update_s"], settings["averaging_delay_s"]
    start = -2.0 * max(window_s, update_s, step_s)
    times = numpy.arange(start, end_s, step_s)
    level = [(s[2] if len(s) > 3 and s[3] else s[2] - deep_w) for s in segments]
    positions = numpy.array([s[0] for s in segments] + [s[0] + s[1] for s in segments], dtype=float)
    weights = numpy.array(level + [-x for x in level], dtype=float)
    order = numpy.argsort(positions)
    positions, weights = positions[order], weights[order]
    cumulative_w = numpy.concatenate([[0.0], numpy.cumsum(weights)])
    cumulative_wx = numpy.concatenate([[0.0], numpy.cumsum(weights * positions)])
    edges = numpy.concatenate([times, [times[-1] + step_s]])
    index = numpy.searchsorted(positions, edges, side="right")
    energy = (edges - start) * deep_w + (edges * cumulative_w[index] - cumulative_wx[index])
    width = max(int(round(window_s / step_s)), 1)
    mean = (energy[width:] - energy[:-width]) / (width * step_s)
    mean = numpy.concatenate([numpy.full(width - 1, float(deep_w)), mean[:times.size - width + 1]])
    hold = max(int(round(update_s / step_s)), 1)
    first, last = int(round(-start / step_s)), int(round((wall_s + delay_s - start) / step_s))
    results = []
    for k in range(phases):
        offset = k * hold // phases
        shown = mean[numpy.maximum((numpy.arange(times.size) - offset) // hold * hold + offset, 0)]
        results.append(shown[first:last].sum() * step_s - deep_w * delay_s)
    return float(numpy.mean(results))


def antepara_energies(model, idle_w):
    probes_by_label = {p["label"]: p for p in model.data["probes"]}
    awake = model.baseline_w()

    def above_idle(label, per):
        p = probes_by_label[label]
        return ((awake - idle_w) * p["ns_per_access"] * 1e-9 + p["full_rate_pj_per_access"] * 1e-12) / per

    l1, l2, dram = (above_idle(f"{level} ld w16", 16.0) for level in ("L1", "L2", "DRAM"))
    return {"L1": l1, "L2": l2 - l1, "DRAM": dram - l2, "FP32": above_idle("compute ffma3", 2.0),
            "FP64": above_idle("compute dfma", 2.0)}


def antepara_kernel_j(counters, energies):
    c = lambda name: max(counters.get(name, 0.0), 0.0)  # noqa: E731
    l1 = 32 * (c("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
               + c("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum")
               + c("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum")
               + c("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"))
    l2 = 32 * (c("lts__t_sectors_srcunit_tex_op_read.sum") + c("lts__t_sectors_srcunit_tex_op_write.sum"))
    dram = 32 * (c("dram__sectors_read.sum") + c("dram__sectors_write.sum"))
    fp32 = (2 * c("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum")
            + c("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum")
            + c("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"))
    fp64 = (2 * c("smsp__sass_thread_inst_executed_op_dfma_pred_on.sum")
            + c("smsp__sass_thread_inst_executed_op_dadd_pred_on.sum")
            + c("smsp__sass_thread_inst_executed_op_dmul_pred_on.sum"))
    return (energies["L1"] * l1 + energies["L2"] * l2 + energies["DRAM"] * dram
            + energies["FP32"] * fp32 + energies["FP64"] * fp64)


def score_app(name, run, model, app_model, opcode_table=None, model_baseline=False):
    folder = os.path.join(run, name)
    trace = read_trace(os.path.join(folder, "trace_cuda_gpu_trace.csv"))
    launches = read_profiled(folder)
    with open(os.path.join(run, "measure.json")) as file:
        measured = json.load(file)["apps"][name]["runs"]
    wall = statistics.fmean(r["wall_s"] for r in measured)
    energy = statistics.fmean(r["process_j"] for r in measured)
    after_measured = statistics.fmean(r["after_exit_j"] for r in measured)
    temperature = statistics.fmean(r["temperature_c"] for r in measured)
    clocks = [r["mean_clock_mhz"] for r in measured if not math.isnan(r.get("mean_clock_mhz", math.nan))]
    clock = statistics.fmean(clocks) if clocks else None
    deep_measured = statistics.fmean(r["pre_idle_w"] for r in measured)
    slope = float(model.baseline["slope_w_per_c"])
    awake_idle_w, sleep_w, deep_w = idle_power(app_model, temperature, slope)
    busy_w = model.baseline_w(temperature, clock) if model_baseline else sleep_w
    context_s = first_api_call(os.path.join(folder, "trace_cuda_api_trace.csv"))

    counters = kernel_counters(trace, launches)
    antepara = antepara_energies(model, deep_w)
    antepara_j = deep_w * wall
    opcode_j = 0.0
    parts = {"busy baseline": 0.0, "kernel dynamic": 0.0, "copies above baseline": 0.0}
    per_kernel, opcodes, executed, op_j = {}, {}, {}, []
    for op, entry in zip(trace, counters):
        start, duration, op_name, kind, _ = op[:5]
        before = sum(parts.values())
        if kind == "kernel":
            prediction = model.predict(entry[0], max(duration, 1e-9), temperature_c=temperature, sm_clock_mhz=clock,
                                       strict=False)
            baseline_j = busy_w * duration
            parts["kernel dynamic"] += prediction.dynamic_j
            antepara_j += antepara_kernel_j(entry[0], antepara)
            profiled = entry[1]
            scale = entry[0].get("smsp__inst_executed.sum", 0.0) / max(
                profiled["counters"].get("smsp__inst_executed.sum", 0.0), 1.0
            )
            for opcode, count in profiled["opcode_modifiers"].items():
                executed[opcode] = executed.get(opcode, 0.0) + scale * count
            if opcode_table:
                opcode_j += scale * opcode_correction_j(profiled["opcode_modifiers"], opcode_table,
                                                        profiled.get("opcode_threads")) / model.kernel_correction
            k = per_kernel.setdefault(short_name(op_name),
                                      {"launches": 0, "time_s": 0.0, "energy_j": 0.0, "dynamic_j": 0.0})
            k["launches"] += 1
            k["time_s"] += duration
            k["energy_j"] += baseline_j + prediction.dynamic_j
            k["dynamic_j"] += prediction.dynamic_j
        elif kind not in ("memset", "other"):
            copy = app_model["copies"].get(kind)
            if copy:
                power = copy["power_w"] + slope * (temperature - copy.get("temperature_c", temperature))
                parts["copies above baseline"] += (power - busy_w) * duration
        op_j.append(sum(parts.values()) - before)
    for launch in launches:
        for opcode, count in launch["opcodes"].items():
            opcodes[opcode] = opcodes.get(opcode, 0.0) + count

    busy, gaps = busy_union(trace)
    parts["busy baseline"] = busy_w * busy
    first, last = trace[0][0], max(op[0] + op[1] for op in trace)
    wake = app_model["gap"].get("wake_s", 0.0)
    span = last - (context_s if context_s is not None else first)
    host_tail = max(wall - wake - span, 0.0)
    timer, exit_delay = app_model["gap"]["idle_timer_s"], app_model["gap"]["exit_delay_s"]
    idle_gaps = ([first - context_s] if context_s is not None and first > context_s else []) + gaps
    traced_idle = sum(idle_gaps)
    fits = max(wall - wake - busy, 0.0)
    if traced_idle > fits:
        idle_gaps = [g * fits / traced_idle for g in idle_gaps]
    awake_end = min(timer, host_tail + exit_delay)
    parts["idle (awake, deep)"] = (
        sum(gap_energy(g, app_model, temperature, slope) for g in idle_gaps)
        + gap_energy(host_tail, app_model, temperature, slope, awake_s=awake_end)
        + deep_w * min(wake, wall)
    )
    deep_s = sum(max(g - timer, 0.0) for g in idle_gaps) + max(host_tail - awake_end, 0.0)
    after_predicted = (awake_idle_w - deep_w) * max(awake_end - host_tail, 0.0)
    predicted = sum(parts.values())

    shrink = min(fits / traced_idle, 1.0) if traced_idle > 0 else 1.0
    segments = []
    cursor = min(wake, wall)
    if context_s is not None and first > context_s:
        gap = (first - context_s) * shrink
        segments.append((cursor, gap, gap_energy(gap, app_model, temperature, slope) / gap if gap > 0 else 0.0))
        cursor += gap
    origin, end, opened = cursor - first, None, None
    for op, energy_j in zip(trace, op_j):
        start, duration = op[0], op[1]
        if end is not None and start > end:
            segments.append((opened + origin, end - opened, busy_w))
            gap = (start - end) * shrink
            if gap > 0:
                segments.append((end + origin, gap, gap_energy(gap, app_model, temperature, slope) / gap))
            origin -= (start - end) - gap
            opened = None
        if opened is None:
            opened = start
        segments.append((start + origin, duration, energy_j / duration if duration > 0 else 0.0, True))
        end = start + duration if end is None else max(end, start + duration)
    segments.append((opened + origin, end - opened, busy_w))
    tail_start = end + origin
    if host_tail > 0:
        segments.append((tail_start, host_tail,
                         gap_energy(host_tail, app_model, temperature, slope, awake_s=awake_end) / host_tail))
    if awake_end > host_tail:
        segments.append((wall, awake_end - host_tail, awake_idle_w))
    nvml_process = nvml_view(segments, wall, deep_w, wall + max(awake_end - host_tail, 0.0) + 4.0,
                             nvml=nvml_settings(app_model))
    above_measured = energy - deep_measured * wall
    above_predicted = predicted - deep_w * wall
    return {
        "app": name, "wall_s": wall, "busy_s": busy, "kernel_s": sum(k["time_s"] for k in per_kernel.values()),
        "launches": sum(k["launches"] for k in per_kernel.values()), "profiled": len(launches),
        "measured_j": energy,
        "measured_sd_j": statistics.stdev(r["process_j"] for r in measured) if len(measured) > 1 else 0.0,
        "after_exit_measured_j": after_measured, "after_exit_predicted_j": after_predicted,
        "after_exit_sd_j": statistics.stdev(r["after_exit_j"] for r in measured) if len(measured) > 1 else 0.0,
        "total_error": (predicted + after_predicted) / (energy + after_measured) - 1,
        "predicted_j": predicted, "error": predicted / energy - 1,
        "nvml_predicted_j": nvml_process, "nvml_error": nvml_process / energy - 1,
        "nvml_after_exit_predicted_j": predicted + after_predicted - nvml_process,
        "above_idle_measured_j": above_measured, "above_idle_predicted_j": above_predicted,
        "above_idle_error": above_predicted / above_measured - 1 if above_measured > 0 else math.nan,
        "temperature_c": temperature, "deep_idle_w": deep_w, "deep_idle_measured_w": deep_measured,
        "traced_span_s": span, "host_tail_s": host_tail, "deep_s": deep_s, "parts": parts,
        "opcode_correction_j": opcode_j, "opcode_error": (predicted + opcode_j) / energy - 1,
        "opcode_above_idle_error": (above_predicted + opcode_j) / above_measured - 1 if above_measured > 0 else math.nan,
        "antepara_j": antepara_j, "antepara_error": antepara_j / energy - 1,
        "antepara_above_idle_error": (antepara_j - deep_w * wall) / above_measured - 1 if above_measured > 0 else math.nan,
        "kernels": per_kernel, "opcodes": opcodes, "coverage": instruction_coverage(executed, opcode_table),
    }


def score(args):
    model = energy_predictor.Model.load(args.model)
    app_model = load_part(args.app_model or args.model, "application", FORMAT)
    if app_model is None:
        raise SystemExit(f"{args.model} has no application model: pass --app-model (app_energy.py probes) or build the "
                         "model with build_model.py --application")
    with open(os.path.join(args.run, "measure.json")) as file:
        measured = json.load(file)["apps"]
    opcode_table = None
    if not args.no_opcodes:
        table = load_part(args.opcodes or args.model, "opcode_table", OPCODES_FORMAT)
        if table is None and args.opcodes:
            raise SystemExit(f"{args.opcodes}: no opcode table")
        opcode_table = table["opcodes"] if table else None
    listed = None
    if args.apps:
        with open(args.apps) as file:
            listed = {app["name"] for app in json.load(file)["apps"]}
    results = []
    for name in measured:
        if listed is not None and name not in listed:
            continue
        if not os.path.exists(os.path.join(args.run, name, "windows.json")):
            print(f"{name}: not profiled, skipped")
            continue
        results.append(score_app(name, args.run, model, app_model, opcode_table, args.model_baseline))

    print(f"{'application':<16}{'wall s':>8}{'GPU busy':>10}{'process J':>12}{'sd':>6}{'predicted J':>13}{'error':>8}"
          f"{'above deep idle: meas.':>24}{'pred.':>9}{'error':>8}")
    for r in results:
        print(f"{r['app']:<16}{r['wall_s']:>8.2f}{100 * r['busy_s'] / r['wall_s']:>9.0f}%{r['measured_j']:>12.1f}"
              f"{r['measured_sd_j']:>6.1f}{r['predicted_j']:>13.1f}{100 * r['error']:>+7.1f}%"
              f"{r['above_idle_measured_j']:>24.1f}{r['above_idle_predicted_j']:>9.1f}{100 * r['above_idle_error']:>+7.1f}%")
    if results:
        print("after the exit (J; the GPU stays awake for a few seconds): measured (sd over runs) / predicted; whole run with it")
        for r in results:
            print(f"  {r['app']:<16}{r['after_exit_measured_j']:>8.1f} ({r['after_exit_sd_j']:.0f}) / "
                  f"{r['after_exit_predicted_j']:.1f}   whole run error {100 * r['total_error']:+.1f} %")
        print(f"mean |error|: process {100 * statistics.fmean(abs(r['error']) for r in results):.1f} %, above deep idle "
              f"{100 * statistics.fmean(abs(r['above_idle_error']) for r in results):.1f} %")
        print("as NVML shows it (the predicted timeline through NVML's averaging, which smears energy across the exit as in "
              "the measurement): process J, error; after the exit, measured / predicted")
        for r in results:
            print(f"  {r['app']:<16}{r['nvml_predicted_j']:>9.1f}{100 * r['nvml_error']:>+7.1f} %   "
                  f"{r['after_exit_measured_j']:>7.1f} / {r['nvml_after_exit_predicted_j']:.1f}")
        print(f"  mean |error|: process {100 * statistics.fmean(abs(r['nvml_error']) for r in results):.1f} %")
        if opcode_table:
            print("with the opcode table (opcodes priced apart from their pipe):")
            for r in results:
                print(f"  {r['app']:<16}{r['opcode_correction_j']:>+9.1f} J  error {100 * r['opcode_error']:+6.1f} %, "
                      f"above deep idle {100 * r['opcode_above_idle_error']:+6.1f} %")
            print(f"  mean |error|: whole {100 * statistics.fmean(abs(r['opcode_error']) for r in results):.1f} %, above "
                  f"deep idle {100 * statistics.fmean(abs(r['opcode_above_idle_error']) for r in results):.1f} %")
        if any(r["coverage"] for r in results):
            print("instruction coverage (share of executed warp instructions priced by a probe of their own"
                  + (" or the opcode table" if opcode_table else "") + ", only through their pipe, in no probed pipe):")
            for r in results:
                c = r["coverage"]
                if c:
                    print(f"  {r['app']:<16}own {100 * c['own']:5.1f} %  pipe {100 * c['pipe']:5.1f} %  none "
                          f"{100 * c['none']:4.1f} %   largest pipe-only: "
                          + ", ".join(f"{f} {100 * v:.1f} %" for f, v in c["largest_pipe"]))
        print("Antepara et al.'s form with this GPU's energies (idle power x wall time + bytes and FLOPs):")
        for r in results:
            print(f"  {r['app']:<16}{r['antepara_j']:>10.1f} J  error {100 * r['antepara_error']:+6.1f} %, above deep idle "
                  f"{100 * r['antepara_above_idle_error']:+6.1f} %")
        print(f"  mean |error|: whole {100 * statistics.fmean(abs(r['antepara_error']) for r in results):.1f} %, above "
              f"deep idle {100 * statistics.fmean(abs(r['antepara_above_idle_error']) for r in results):.1f} %")
        print("\nparts of the prediction (J):")
        names = list(results[0]["parts"])
        print(f"{'application':<16}" + "".join(f"{n:>20}" for n in names))
        for r in results:
            print(f"{r['app']:<16}" + "".join(f"{r['parts'][n]:>20.1f}" for n in names))
    if args.json:
        with open(args.json, "w") as file:
            json.dump(results, file, indent=1)
        print(f"wrote {args.json}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("probes", "measure", "profile"):
        p = sub.add_parser(name)
        p.add_argument("--device", type=int, required=True, help="CUDA device (PCI bus order)")
        p.add_argument("--build", required=True, help="folder of apps/build_rodinia.sh")
        p.add_argument("--out", required=True)
        p.add_argument("--idle", type=float, default=7.0, help="idle seconds before each run (default 7)")
        if name == "probes":
            p.add_argument("--reuse", help="reuse gap/copy probes from this file; run context probe only")
        else:
            p.add_argument("--apps", required=True, help="application list (apps/rodinia.json)")
            p.add_argument("--only", type=lambda s: s.split(","), help="comma-separated application names")
        if name == "measure":
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--app-model", help="app model of `probes` (its NVML filter)")
        if name == "profile":
            p.add_argument("--model", required=True, help="model file (its counters are collected)")
            p.add_argument("--skip-trace", action="store_true", help="keep an earlier Nsight Systems trace")
            p.add_argument("--chip", help="chip whose metrics ncu lists")
            p.add_argument("--cache-control", choices=["none", "all"], default="none", help="ncu cache control")
    p = sub.add_parser("score")
    p.add_argument("--model", required=True)
    p.add_argument("--app-model", help="app model file or model file carrying one")
    p.add_argument("--run", required=True)
    p.add_argument("--apps", help="application list filter")
    p.add_argument("--opcodes", help="opcode table file or model file carrying one")
    p.add_argument("--no-opcodes", action="store_true", help="do not score with an opcode table")
    p.add_argument("--model-baseline", action="store_true", help="use the kernel model's awake baseline")
    p.add_argument("--json", help="write JSON results here")
    args = parser.parse_args()
    {"probes": probes, "measure": measure, "profile": profile, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
