"""Tests for whole-application energy measurement, idle/gap/copy fitting, NVML filter, and Rodinia scoring."""

import json
import math
import os
import subprocess
import sys
import threading

import pytest

import app_energy
import energy_predictor
from conftest import (
    APP_MODEL,
    APPS,
    MODEL,
    OPCODE_TABLE,
    PREVIOUS_MODEL,
    PREVIOUS_OPCODES,
    ROOT,
    TURING_MODEL,
    tool,
)


def test_applications_score_from_the_model_file_alone():
    result = tool("app_energy.py", "score", "--model", MODEL, "--run", os.path.join(APPS, "Rodinia1nc"), cwd=ROOT)
    assert "with the opcode table" in result.stdout and "lavaMD" in result.stdout
    plain = tool("app_energy.py", "score", "--model", MODEL, "--run", os.path.join(APPS, "Rodinia1nc"),
                 "--no-opcodes", cwd=ROOT)
    assert "with the opcode table" not in plain.stdout
    missing = tool("app_energy.py", "score", "--model", TURING_MODEL, "--run", os.path.join(APPS, "Rodinia1nc"),
                   cwd=ROOT, check=False)
    assert missing.returncode != 0 and "has no application model" in missing.stdout


def test_application_energy_does_not_depend_on_the_averaging_window():
    def samples(window):
        step, out = 0.01, []
        for i in range(int(20 / step)):
            t = i * step
            overlap = max(0.0, min(t, 7.0) - max(t - window, 5.0))
            out.append((t, 40.0 + 150.0 * overlap / window, 60.0, 1200.0, math.nan))
        return out

    for window in (0.1, 1.0):
        result = app_energy.application_energy(samples(window), 5.0, 7.0)
        assert result["energy_j"] == pytest.approx(380.0, rel=0.01)


def test_gap_energy_and_busy_union():
    app_model = {"awake_idle_w": 100.0, "sleep_kernels_w": 105.0, "deep_idle_w": 40.0, "temperature_c": 60.0,
                 "gap": {"fall_s": 1e-3, "idle_timer_s": 10.0, "exit_delay_s": 3.0}}
    assert app_energy.gap_energy(1.0, app_model, 60.0, 0.0) == pytest.approx(100.0 + 5.0 * 1e-3, rel=1e-3)
    assert app_energy.gap_energy(15.0, app_model, 60.0, 0.0) == pytest.approx(1000.0 + 5e-3 + 200.0, rel=1e-3)
    assert app_energy.gap_energy(1.0, app_model, 70.0, 0.3) == pytest.approx(103.0, rel=1e-3)
    trace = [(0.0, 1.0, "a", "kernel", 0.0), (0.5, 1.0, "b", "kernel", 0.0), (2.0, 0.5, "c", "h2d pageable", 1.0)]
    busy, gaps = app_energy.busy_union(trace)
    assert busy == pytest.approx(2.0) and gaps == [pytest.approx(0.5)]


def test_app_model_fit_recovers_the_fall_time():
    sleep, awake, fall = 106.0, 103.0, 4e-4
    rows = [{"probe": "gap", "gap_us": "0", "launches": "1000", "kernel_s": "2.0", "wall_s": "2.0", "power_w": sleep,
             "deep_idle_w": 42.0, "temperature_c": 60.0}]
    for gap in (2e-5, 1e-4, 5e-4, 2e-3, 1e-2, 0.2):
        launches, kernel = 1000, 2e-3
        energy = awake * gap + (sleep - awake) * fall * -math.expm1(-gap / fall)
        wall = launches * (kernel + gap)
        rows.append({"probe": "gap", "gap_us": str(gap * 1e6), "launches": str(launches),
                     "kernel_s": str(launches * kernel), "wall_s": str(wall),
                     "power_w": (sleep * launches * kernel + energy * launches) / wall,
                     "deep_idle_w": 42.0, "temperature_c": 60.0})
    rows.append({"probe": "context", "deep_idle_w": 42.0, "awake_idle_w": 103.0, "idle_timer_s": 17.5,
                 "exit_delay_s": 3.0, "temperature_c": 60.0})
    fitted = app_energy.fit_app_model(rows, "test")
    assert fitted["awake_idle_w"] == pytest.approx(awake, abs=0.1)
    assert fitted["gap"]["fall_s"] == pytest.approx(fall, rel=0.05)
    assert fitted["gap"]["idle_timer_s"] == 17.5 and fitted["deep_idle_w"] == 42.0


def test_ncu_instances_and_opcode_correction():
    text = "15204352 (FFMA: 13107200; MUFU.SIN: 131072; FADD: 131072; IADD3: 2)"
    assert app_energy.parse_instances(text) == {"FFMA": 13107200.0, "MUFU.SIN": 131072.0, "FADD": 131072.0, "IADD3": 2.0}
    assert app_energy.opcode_family("MUFU.EX2") == "MUFU.EX2" and app_energy.opcode_family("FADD.FTZ") == "FADD"
    table = {"FADD": {"pj": 300.0, "pipe_pj": 280.0}, "FFMA": {"pj": 330.0, "pipe_pj": 280.0},
             "MUFU.SIN": {"pj": 400.0, "pipe_pj": 325.0}}
    correction = app_energy.opcode_correction_j({"FFMA": 1e9, "FADD.FTZ": 1e9, "MUFU.SIN": 1e6, "MUFU.EX2": 1e9}, table)
    assert correction == pytest.approx(1e9 * 20e-12 + 1e6 * 75e-12)


def test_opcode_correction_counts_active_lanes_for_lane_priced_pipes():
    table = {"FADD": {"pj": 300.0, "pipe_pj": 280.0, "pipe": "inst fma (fp32, imad)"},
             "MUFU.SIN": {"pj": 400.0, "pipe_pj": 325.0, "pipe": "inst xu (mufu)"}}
    warps = {"FADD.FTZ": 1e9, "MUFU.SIN": 1e6}
    threads = {"FADD": 16e9, "MUFU": 1e6 * 8}
    assert app_energy.opcode_correction_j(warps, table, threads) == pytest.approx(0.5e9 * 20e-12 + 1e6 * 75e-12)
    assert app_energy.opcode_correction_j(warps, table) == pytest.approx(1e9 * 20e-12 + 1e6 * 75e-12)


def test_sampled_launches_interpolate_by_launch_number():
    trace = [(float(i), 0.5, "k(int)", "kernel", 0.0, "(1, 1, 1)") for i in range(30)]
    launches = [{"name": "k(int)", "grid": "(1, 1, 1)", "counters": {"x": float(i + 1)}, "opcodes": {},
                 "opcode_modifiers": {}, "index": i} for i in (0, 1, 20, 21)]
    priced = app_energy.kernel_counters(trace, launches)
    assert [p[0]["x"] for p in priced[:22]] == [pytest.approx(float(n)) for n in range(1, 23)]
    assert priced[29][0]["x"] == 22.0
    assert app_energy.launch_windows(8190, 12, 8)[0] == (0, 8) and app_energy.launch_windows(8190, 12, 8)[-1] == (8182, 8)
    assert app_energy.launch_windows(76, None, 8) == [(0, 76)]


def test_antepara_energies_match_the_documented_values(model):
    energies = app_energy.antepara_energies(model, 41.5)
    assert energies["L1"] * 1e12 / 8 == pytest.approx(1.7, abs=0.1)
    assert energies["L2"] * 1e12 / 8 == pytest.approx(7.3, abs=0.4)
    assert energies["DRAM"] * 1e12 / 8 == pytest.approx(21.4, abs=1.0)


def test_recorded_applications_score_as_documented():
    with open(APP_MODEL) as file:
        app_model = json.load(file)
    with open(PREVIOUS_OPCODES) as file:
        table = json.load(file)["opcodes"]
    prev = energy_predictor.Model.load(PREVIOUS_MODEL)
    run = os.path.join(APPS, "Rodinia1nc")
    expected = {"lavaMD": (549.3, 0.037, -0.254, 0.022, 0.002), "needle": (239.3, 0.022, -0.529, 0.022, -0.049)}
    for name, (measured, error, antepara, opcode, nvml) in expected.items():
        result = app_energy.score_app(name, run, prev, app_model, table)
        assert result["measured_j"] == pytest.approx(measured, abs=0.1)
        assert result["error"] == pytest.approx(error, abs=0.001)
        assert result["nvml_error"] == pytest.approx(nvml, abs=0.001)
        assert result["antepara_error"] == pytest.approx(antepara, abs=0.001)
        assert result["opcode_error"] == pytest.approx(opcode, abs=0.001)
    assert app_energy.score_app("needle", run, prev, app_model)["launches"] == 2047


def test_app_model_file_holds_the_idle_states():
    with open(APP_MODEL) as file:
        app_model = json.load(file)
    gap = app_model["gap"]
    assert 40 < app_model["deep_idle_w"] < 45 and 100 < app_model["awake_idle_w"] < 106
    assert 15 < gap["idle_timer_s"] < 20 and 2 < gap["exit_delay_s"] < 4.5 and 0.3 < gap["wake_s"] < 0.8
    assert gap["fall_s"] < 2e-3
    assert 108 < app_model["copies"]["h2d pageable"]["power_w"] < 115


def test_app_model_refits_from_its_probe_rows():
    with open(APP_MODEL) as file:
        app_model = json.load(file)
    refit = app_energy.fit_app_model(app_model["probes"], app_model["device"])
    for key in ("awake_idle_w", "sleep_kernels_w", "deep_idle_w"):
        assert refit[key] == pytest.approx(app_model[key])
    for key in ("fall_s", "idle_timer_s", "exit_delay_s", "wake_s"):
        assert refit["gap"][key] == pytest.approx(app_model["gap"][key])


def test_lud_input_matrices(tmp_path):
    numpy = pytest.importorskip("numpy")
    subprocess.run([sys.executable, os.path.join(ROOT, "apps", "make_inputs.py"), str(tmp_path), "--lud", "48"],
                   check=True)

    def read(name):
        with open(tmp_path / name) as file:
            size = int(file.readline())
            values = numpy.array(file.read().split(), dtype=numpy.float32)
        return values.reshape(size, size)

    smooth, rand = read("lud_smooth_48"), read("lud_random_48")
    i, j = numpy.indices(smooth.shape)
    expected = (10.0 * numpy.exp((numpy.float32(-0.001) * numpy.abs(i - j).astype(numpy.float32)).astype(numpy.float64))
                ).astype(numpy.float32)
    assert numpy.array_equal(smooth, expected)
    off = numpy.abs(rand).sum(axis=1) - numpy.abs(numpy.diag(rand))
    assert (numpy.abs(numpy.diag(rand)) > off).all()
    assert len(numpy.unique(rand)) == rand.size


def test_nvml_view_keeps_energy_and_smears_it_across_the_exit():
    deep = 40.0
    inside = app_energy.nvml_view([(1.0, 1.0, 200.0)], 5.0, deep, 10.0)
    assert inside == pytest.approx(160.0 + deep * 5.0, rel=1e-3)
    tiny = app_energy.nvml_view([(1.0 + i * 1e-3, 2e-4, 1040.0) for i in range(1000)], 5.0, deep, 10.0)
    assert tiny == pytest.approx(1000 * 2e-4 * 1000.0 + deep * 5.0, rel=1e-3)
    at_exit = app_energy.nvml_view([(0.0, 2.0, 200.0)], 2.0, deep, 10.0)
    assert at_exit - deep * 2.0 == pytest.approx(320.0 - 46.5, abs=1.0)


def test_nvml_view_with_instantaneous_and_averaged_readings():
    deep = 40.0
    instant = {"window_s": 1e-3, "update_s": 1e-3, "averaging_delay_s": 0.0}
    at_exit_instant = app_energy.nvml_view([(0.0, 2.0, 200.0)], 2.0, deep, 10.0, nvml=instant)
    at_exit_averaged = app_energy.nvml_view([(0.0, 2.0, 200.0)], 2.0, deep, 10.0)
    assert at_exit_instant == pytest.approx(400.0, rel=2e-3)
    assert at_exit_averaged < 0.95 * 400.0
    assert app_energy.nvml_settings({}) == app_energy.DEFAULT_NVML
    assert app_energy.nvml_settings({"nvml": instant}) == instant


def test_overlapping_operations_share_one_baseline():
    instant = {"window_s": 1e-3, "update_s": 1e-3, "averaging_delay_s": 0.0}
    segments = [(1.0, 2.0, 100.0), (1.0, 2.0, 50.0, True), (2.0, 1.0, 20.0, True)]
    energy = app_energy.nvml_view(segments, 5.0, 40.0, 10.0, nvml=instant)
    assert energy == pytest.approx(40.0 * 3.0 + 100.0 * 2.0 + 50.0 * 2.0 + 20.0 * 1.0, rel=2e-3)
    assert app_energy.busy_intervals([(1.0, 2.0), (2.0, 1.0), (5.0, 1.0)]) == [(1.0, 3.0), (5.0, 6.0)]


def test_instruction_coverage_shares():
    opcodes = {"FFMA": 40, "LDG.E.128": 20, "MUFU.EX2": 10, "IADD3": 10, "BRA": 10, "HGMMA.64x128x16.F32": 5,
               "UTCHMMA": 3, "TEX.SCR.LL": 2}
    plain = app_energy.instruction_coverage(opcodes)
    assert plain["own"] == pytest.approx(0.6) and plain["pipe"] == pytest.approx(0.3)
    assert plain["none"] == pytest.approx(0.1)
    assert plain["largest_pipe"][0] == ("MUFU.EX2", pytest.approx(0.1))
    table = {"MUFU.EX2": {"pj": 1.0, "pipe_pj": 1.0}, "IADD3": {"pj": 1.0, "pipe_pj": 1.0}}
    with_table = app_energy.instruction_coverage(opcodes, table)
    assert with_table["own"] == pytest.approx(0.8) and with_table["pipe"] == pytest.approx(0.1)
    assert app_energy.instruction_coverage({}) == {}


def test_recorded_applications_instruction_coverage(model):
    with open(APP_MODEL) as file:
        app_model = json.load(file)
    with open(OPCODE_TABLE) as file:
        table = json.load(file)["opcodes"]
    run = os.path.join(APPS, "Rodinia1nc")
    for name, (own, own_table) in {"lavaMD": (0.591, 0.869), "needle": (0.513, 0.648)}.items():
        assert app_energy.score_app(name, run, model, app_model)["coverage"]["own"] == pytest.approx(own, abs=0.001)
        covered = app_energy.score_app(name, run, model, app_model, table)["coverage"]
        assert covered["own"] == pytest.approx(own_table, abs=0.001) and covered["none"] == 0.0


def test_available_metrics_queries_the_device_or_a_chip(monkeypatch):
    calls = []

    class Done:
        def __init__(self, text):
            self.stdout = text

    def fake_run(command, **_):
        calls.append(command)
        return Done("Device TU102\nMetric Name   Description\n-----\nsm__cycles_active  x\ndram__sectors_read  y\n")

    monkeypatch.setattr(app_energy.subprocess, "run", fake_run)
    monkeypatch.setattr(app_energy, "tool", lambda name: name)
    names = ["sm__cycles_active.sum", "dram__sectors_read.sum", "lts__t_sectors_op_read.sum"]
    assert app_energy.available_metrics(names, device=1) == ["dram__sectors_read.sum", "sm__cycles_active.sum"]
    assert calls[-1] == ["ncu", "--query-metrics", "--devices", "1"]
    app_energy.available_metrics(names, chip="tu102")
    assert calls[-1] == ["ncu", "--query-metrics", "--chip", "tu102"]
    monkeypatch.setattr(app_energy.subprocess, "run", lambda command, **_: Done(""))
    with pytest.raises(SystemExit):
        app_energy.available_metrics(names)


def test_nvml_filter_is_measured_from_probe_ends():
    def readings(window, update, step=0.01):
        def true(t):
            return 200.0 if t < 10.0 else 100.0
        samples, shown, last = [], None, -1e9
        for i in range(int(16.0 / step)):
            t = i * step
            if t - last >= update - 1e-9:
                points = [true(t - k * step) for k in range(max(int(window / step), 1))]
                shown, last = sum(points) / len(points), t
            samples.append((t, shown, 60.0, 1200.0, math.nan))
        return samples

    averaged = app_energy.nvml_filter(readings(1.0, 0.5), [(10.0, 200.0)])
    assert averaged["update_s"] == pytest.approx(0.5, abs=0.02)
    assert averaged["window_s"] == pytest.approx(1.0, abs=0.35)
    assert averaged["averaging_delay_s"] == pytest.approx(averaged["window_s"] / 2)
    assert app_energy.nvml_filter(readings(0.01, 0.02), [(10.0, 200.0)])["window_s"] < 0.1


def test_sampler_reads_under_its_lock_and_trims():
    sampler = app_energy.Sampler.__new__(app_energy.Sampler)
    sampler._lock = threading.Lock()
    sampler.samples = [(float(t), 100.0) for t in range(10)]
    copied = sampler.snapshot()
    sampler.trim(5.0)
    assert len(copied) == 10 and [s[0] for s in sampler.samples] == [5.0, 6.0, 7.0, 8.0, 9.0]
    assert [s[0] for s in sampler.between(6.0, 7.0)] == [6.0, 7.0]


def test_buffer_energy_matches_polled_on_a_step():
    """2026-12-05: the app energy from NVML's 20 ms sample buffer equals the polled one on the same trace, and is NaN
    when the buffer does not cover the window."""
    a, b = 10.0, 14.0
    def power(t):
        return 200.0 if a <= t < b else 100.0
    polled = [(t / 100.0, power(t / 100.0), 60.0, 1200.0, math.nan) for t in range(0, 3000)]
    buffer = [(t / 50.0, power(t / 50.0)) for t in range(0, 1500)]
    result = app_energy.application_energy(polled, a, b, 9.0, 0.5, buffer)
    assert result["buffer_energy_j"] == pytest.approx(result["energy_j"], rel=0.01)
    assert result["buffer_energy_j"] == pytest.approx(800.0, rel=0.01)  # 200 W for 4 s (idle counts after the delay only)
    assert math.isnan(app_energy.buffer_energy([s for s in buffer if s[0] < 12.0 or s[0] > 14.0], a, b, 9.0, 0.5))
