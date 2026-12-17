"""Tests for `energy_predictor.py`, `EnergyModel.cpp`, `EnergyTuner.cpp`, `MinimalTuner.cpp`, and C++/Python parity."""

import collections
import contextlib
import copy
import csv
import io
import json
import pathlib
import math
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import counter_table
import energy_events
import energy_model as m
import energy_predictor
from conftest import (
    ADA_MODEL,
    BINARY,
    BLACKWELL,
    BLACKWELL_MODEL,
    BUFFER,
    CURRENT_VALIDATION,
    DATA,
    KTT_JSON,
    MODEL,
    MODEL_6CCD32BB,
    MT4G,
    REFERENCE_ADDED,
    REFERENCE_COUNTERS,
    REFERENCE_POOL,
    REFERENCE_POWER,
    ROOT,
    TENSOR_DMMA,
    TENSOR_HFMA2,
    TENSOR_IMMA,
    TOOLS,
    TURING,
    TURING_MODEL,
    VALIDATION,
    clocked_model,
    edited_rows,
    make_prediction as prediction,
    needs_binary,
    program,
    tool,
    with_tensor_extras,
    write_counters,
)


def test_predictor_equals_energy_model(model, validation):
    with contextlib.redirect_stdout(io.StringIO()):
        probes, table = m.probe_table([os.path.join(DATA, r) for r in REFERENCE_POWER.split(",")],
                                      [os.path.join(DATA, r) for r in REFERENCE_COUNTERS.split(",")],
                                      added=[os.path.join(DATA, r) for r in REFERENCE_ADDED.split(",")])
        rows = m.load_validation(os.path.join(DATA, "P5_Val"), table)
        pool = {run: m.at_model_clock(m.load_validation(os.path.join(DATA, run), table), table.get("sm_clock_mhz"))[0]
                for run in REFERENCE_POOL.split(",")}
    energies, _, _ = m.fit(probes, m.kernel_matrix(pool))
    reference = {(row["kernel"], row["configuration"]): result[2] for row, result in zip(rows, m.predict(rows, energies))}
    compared = 0
    for kernel, configurations in validation.items():
        for label, row, seconds, _, _ in configurations:
            assert model.predict(row, seconds).dynamic_j == pytest.approx(reference[(kernel, label)], rel=1e-6)
            compared += 1
    assert compared == len(reference) > 100


def test_predictor_imports_without_numpy_and_scipy():
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['scipy'] = None; "
            f"sys.path.insert(0, {TOOLS!r}); import energy_predictor; "
            f"m = energy_predictor.Model.load({MODEL!r}); print(len(m.pj))")
    result = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True)
    assert result.returncode == 0, result.stdout


def test_model_file_is_checked(model):
    data = copy.deepcopy(model.data)
    data["version"] = energy_predictor.VERSION + 1
    with pytest.raises(energy_predictor.ModelError):
        energy_predictor.Model(data)
    data = copy.deepcopy(model.data)
    data["format"] = "something else"
    with pytest.raises(energy_predictor.ModelError):
        energy_predictor.Model(data)
    data = copy.deepcopy(model.data)
    data["events"]["an event of the future"] = {"pj": 1.0, "status": "fitted"}
    with pytest.raises(energy_predictor.ModelError):
        energy_predictor.Model(data)


def test_model_file_keys_and_json(tmp_path, model):
    for key in energy_predictor.REQUIRED_KEYS:
        data = copy.deepcopy(model.data)
        entry = data
        for part in key[:-1]:
            entry = entry[part]
        del entry[key[-1]]
        with pytest.raises(energy_predictor.ModelError, match="missing " + "/".join(key)):
            energy_predictor.Model(data, "x.json")
    truncated = tmp_path / "truncated.model.json"
    truncated.write_text(open(MODEL).read()[:500])
    with pytest.raises(energy_predictor.ModelError, match="not JSON"):
        energy_predictor.Model.load(str(truncated))


def test_model_file_provenance(model):
    assert set(model.data["tools"]) == {"commit", "events_sha256"}
    for key in ("driver_version", "cuda_driver_version", "uuid", "power_limit_w"):
        assert model.device[key]
    assert model.data["uncertainty"]["calibration"]["left_out_off_clock"] == 23
    assert set(model.data["options"]) == {"busy_scale_gbs", "busy_scale_source", "busy_scale_scan"}
    assert model.data["options"]["busy_scale_gbs"] == 95.0
    assert "inside this GPU's interval" in model.data["options"]["busy_scale_source"]
    assert model.optional == list(energy_predictor.OPTIONAL_COUNTERS)


@pytest.mark.parametrize("value", [0, -5, "95", True])
def test_predictors_refuse_a_bad_busy_scale(tmp_path, value):
    data = json.loads(open(MODEL).read())
    data["options"]["busy_scale_gbs"] = value
    path = tmp_path / "bad.model.json"
    path.write_text(json.dumps(data))
    with pytest.raises(energy_predictor.ModelError, match="busy_scale_gbs"):
        energy_predictor.Model.load(str(path))
    if os.path.isfile(BINARY):
        result = program("--predict", CURRENT_VALIDATION, "--model-file", str(path), "--output", str(tmp_path / "p"))
        assert result.returncode != 0 and "busy_scale_gbs" in result.stdout


def test_missing_counters_are_an_error_unless_lenient(model, validation):
    _, row, seconds, _, _ = next(iter(validation.values()))[0]
    broken = {k: v for k, v in row.items() if k != "dram__sectors_read.sum"}
    with pytest.raises(energy_predictor.ModelError, match="dram__sectors_read"):
        model.predict(broken, seconds)
    lenient = model.predict(broken, seconds, strict=False)
    assert any("dram__sectors_read" in w for w in lenient.warnings)
    assert lenient.dynamic_j < model.predict(row, seconds).dynamic_j


def test_prediction_parts(model, validation):
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    p = model.predict(row, seconds, temperature)
    assert p.energy_j == pytest.approx(p.baseline_j + p.dynamic_j)
    assert p.baseline_j == pytest.approx(model.baseline_w(temperature) * seconds)
    assert sum(p.shares.values()) == pytest.approx(1.0)
    assert 0 < p.sd_j < 0.1 * p.energy_j
    assert model.predict(row, seconds).sd_j > p.sd_j
    assert model.baseline_w(80.0) > model.baseline_w(60.0)
    with pytest.raises(energy_predictor.ModelError):
        model.predict(row, 0.0)


def test_power_limit(model, validation):
    limited = energy_predictor.Model.load(MODEL)
    _, row, seconds, _, _ = next(iter(validation.values()))[0]
    free = model.predict(row, seconds)
    limited.power_limit_w = free.power_w + 10
    assert limited.predict(row, seconds).energy_j == pytest.approx(free.energy_j)
    limited.power_limit_w = 0.8 * free.power_w
    capped = limited.predict(row, seconds)
    assert capped.energy_j == pytest.approx(0.8 * free.energy_j)
    assert capped.energy_j == pytest.approx(capped.baseline_j + capped.dynamic_j)
    assert any("limit" in w for w in capped.warnings)


def test_power_limit_uncertainty(validation):
    limited = energy_predictor.Model.load(MODEL)
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    free = limited.predict(row, seconds, temperature)
    limited.power_limit_w = 0.8 * free.power_w
    capped = limited.predict(row, seconds, temperature)
    assert capped.clamped and not free.clamped
    assert capped.sd_j == pytest.approx(energy_predictor.LIMIT_RELATIVE_SD * capped.energy_j)
    other = limited.predict(row, 1.5 * seconds, temperature)
    assert limited.pair_sd(capped, other) == pytest.approx(math.hypot(capped.sd_j, other.sd_j))


def test_clock_warning(model, validation):
    _, row, seconds, _, _ = next(iter(validation.values()))[0]
    assert not [w for w in model.predict(row, seconds, sm_clock_mhz=1200).warnings if "clock" in w]
    assert [w for w in model.predict(row, seconds, sm_clock_mhz=1900).warnings if "clock" in w]


def test_device_warning(model, validation):
    _, row, seconds, _, _ = next(iter(validation.values()))[0]
    assert not model.predict(row, seconds, device_name="NVIDIA GeForce RTX 3090").warnings
    assert any("calibrated on" in w for w in model.predict(row, seconds, device_name="NVIDIA A100").warnings)


def test_aliases_come_from_the_model_file(model, validation):
    _, row, seconds, _, _ = next(iter(validation.values()))[0]
    alias = next(a for a, c in model.aliases.items() if c == "dram__sectors_read.sum")
    renamed = {(alias if k == "dram__sectors_read.sum" else k): v for k, v in row.items()}
    assert model.predict(renamed, seconds).dynamic_j == pytest.approx(model.predict(row, seconds).dynamic_j, rel=1e-12)


def test_negative_and_infinite_counters(model, validation):
    _, row, seconds, _, _ = next(iter(validation.values()))[0]
    zero = dict(row, **{"dram__sectors_write.sum": "0"})
    negative = dict(row, **{"dram__sectors_write.sum": "-5000"})
    p = model.predict(negative, seconds)
    assert p.dynamic_j == pytest.approx(model.predict(zero, seconds).dynamic_j, rel=1e-12)
    assert any("negative" in w for w in p.warnings)
    infinite = dict(row, **{"dram__sectors_write.sum": "inf"})
    with pytest.raises(energy_predictor.ModelError, match="not finite"):
        model.predict(infinite, seconds)
    assert model.predict(infinite, seconds, strict=False).dynamic_j == pytest.approx(p.dynamic_j, rel=1e-12)


def test_negative_thread_count_is_reported(tmp_path, validation, cpp_harness):
    m_obj = energy_predictor.Model.load(MODEL)
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    bad = dict(row, **{"smsp__thread_inst_executed.sum": "-5000"})
    p = m_obj.predict(bad, seconds, temperature, strict=False)
    assert any("smsp__thread_inst_executed.sum = -5000" in w for w in p.warnings)
    out = subprocess.run([cpp_harness, "warnings", MODEL, write_counters(tmp_path / "bad.txt", bad), repr(seconds)],
                         stdout=subprocess.PIPE, universal_newlines=True).stdout
    assert "smsp__thread_inst_executed.sum" in out and "negative" in out


def test_predictor_warns_on_system_memory(validation):
    m_obj = energy_predictor.Model.load(MODEL)
    _, configurations = next(iter(validation.items()))
    label, row, seconds, temperature, clock = configurations[0]
    plain = m_obj.predict(row, seconds, temperature, clock, label, strict=False)
    assert not any("system memory" in w for w in plain.warnings)
    l2 = counter_table.number(row["lts__t_sectors_op_read.sum"]) + counter_table.number(row["lts__t_sectors_op_write.sum"])
    heavy = dict(row, **{"lts__t_sectors_aperture_sysmem.sum": str(max(0.1 * l2, 2e5, 1e8 * seconds))})
    warned = m_obj.predict(heavy, seconds, temperature, clock, label, strict=False)
    assert any("system memory" in w for w in warned.warnings)
    assert warned.energy_j == pytest.approx(plain.energy_j)
    small = dict(row, **{"lts__t_sectors_aperture_sysmem.sum": "40000"})
    assert not any("system memory" in w for w in m_obj.predict(small, seconds, temperature, clock, label, strict=False).warnings)
    background = dict(row, **{"lts__t_sectors_aperture_sysmem.sum": str(1.2e7 * seconds),
                              "lts__t_sectors_op_read.sum": str(2e6 * seconds), "lts__t_sectors_op_write.sum": "0"})
    assert not any("system memory" in w for w in m_obj.predict(background, seconds, temperature, clock, label, strict=False).warnings)


def test_no_system_memory_warning_on_the_calibration_kernels():
    m_obj = energy_predictor.Model.load(MODEL)
    rows = energy_predictor.from_validation_csv(os.path.join(BUFFER, "BufA_validation.csv"))
    assert sum(len(c) for c in rows.values()) == 140
    for kernel, configurations in rows.items():
        for label, row, seconds, temperature, clock in configurations:
            assert float(row["lts__t_sectors_aperture_sysmem.sum"]) > 0
            warnings = m_obj.predict(row, seconds, temperature, clock, label, strict=False).warnings
            assert not any("system memory" in w for w in warnings), (kernel, warnings)


def test_power_profile_mismatch():
    assert energy_predictor.profile_mismatch(None, ["max-p"]) == ""
    assert energy_predictor.profile_mismatch(["max-p"], None) == ""
    assert energy_predictor.profile_mismatch(["max-p"], ["max-p"]) == ""
    text = energy_predictor.profile_mismatch(["max-p"], ["max-q", "memory-bound"])
    assert "max-p" in text and "max-q+memory-bound" in text
    assert energy_predictor.profile_text([]) == "none" and energy_predictor.profile_text(None) == "not reported"
    with open(os.path.join(ROOT, "NvmlMonitor.cpp")) as file:
        source = file.read()
    assert "power_profiles_enforced" in source and "#pragma weak nvmlDeviceWorkloadPowerProfileGetCurrentProfiles" in source


def test_recommend(model):
    configurations = [prediction(10.0, 5.0, 1.0), prediction(10.2, 5.0, 0.8),
                      prediction(14.0, 7.0, 0.5), prediction(30.0, 20.0, 2.0)]
    choice = energy_predictor.recommend(model, configurations)
    assert choice.index == 0 and choice.contenders == [1] and not choice.confident
    assert energy_predictor.recommend(model, configurations, z=0).confident
    assert set(energy_predictor.recommend(model, configurations, z=20).contenders) == {1, 2, 3}
    assert energy_predictor.recommend(model, configurations, objective="time").index == 2
    assert energy_predictor.recommend(model, configurations, objective="edp").index == 2
    limited = energy_predictor.recommend(model, configurations, max_slowdown=0.7)
    assert limited.index == 1 and math.isnan(limited.values[0]) and math.isnan(limited.values[3])
    assert energy_predictor.recommend(model, configurations, objective="time", max_energy_increase=0.05).index == 1
    assert choice.front == [2, 1, 0]
    with pytest.raises(ValueError):
        energy_predictor.recommend(model, [])


def test_no_admissible_configuration_is_an_error(model):
    configurations = [prediction(10.0, 5.0, 1.0), prediction(12.0, 6.0, 0.5)]
    with pytest.raises(energy_predictor.ModelError, match="no configuration is admissible"):
        energy_predictor.recommend(model, configurations, max_slowdown=0.0, max_energy_increase=0.0)
    assert energy_predictor.recommend(model, [prediction(10.0, 5.0, 0.5), prediction(12.0, 6.0, 1.0)],
                                      max_slowdown=0.0, max_energy_increase=0.0).index == 0


def test_recommend_handles_zero_energies(validation):
    dynamic = energy_predictor.Model.load(MODEL)
    dynamic.accounting = "dynamic"
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    real = dynamic.predict(row, seconds, temperature, strict=False)
    empty = dynamic.predict({}, seconds, temperature, strict=False)
    assert empty.energy_j == 0.0
    for objective in ("energy", "edp", "ed2p", "time"):
        choice = energy_predictor.recommend(dynamic, [real, empty], objective)
        assert all(not math.isnan(v) for v in choice.values) and all(not math.isnan(s) for s in choice.sds)
    assert energy_predictor.objective_scale(real, "ed2p") == pytest.approx(real.kernel_s ** 2)


def test_the_choice_on_the_validation_run_is_good(model, validation):
    rows = counter_table.read_rows(CURRENT_VALIDATION)
    measured = {(r["kernel"], r["configuration"]): counter_table.number(r["energy_j"]) for r in rows}
    for kernel, configurations in validation.items():
        predictions = [model.predict(row, seconds, temperature, label=label)
                       for label, row, seconds, temperature, _ in configurations]
        choice = energy_predictor.recommend(model, predictions)
        energies = [measured[(kernel, p.label)] for p in predictions]
        assert energies[choice.index] <= 1.05 * min(energies), kernel
        assert energies.index(min(energies)) in [choice.index] + choice.contenders, kernel


def test_kernels_compared_with_the_wider_sd(model):
    within = [prediction(1.0, 0.5, 1.0)._replace(group="a"), prediction(1.10, 0.55, 1.0)._replace(group="a")]
    assert energy_predictor.recommend(model, within).confident
    between = [within[0], within[1]._replace(group="b")]
    choice = energy_predictor.recommend(model, between)
    assert choice.index == 0 and choice.contenders == [1]
    assert model.between_kernels_sd() == pytest.approx(model.uncertainty["dynamic_bias_sd_between_kernels"])
    assert 0.02 < model.between_kernels_sd() < 0.10


def test_kernel_scale(validation):
    scaled = energy_predictor.Model.load(MODEL)
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    plain = scaled.predict(row, seconds, temperature, group="a")
    assert scaled.kernel_scale("a", [1.0, 2.0], [1.1, 2.2]) is None
    assert scaled.kernel_scale("a", [1.0, 2.0, 4.0], [1.1, 2.2, 4.4]) == pytest.approx(1.1)
    p = scaled.predict(row, seconds, temperature, group="a")
    assert p.dynamic_j == pytest.approx(1.1 * plain.dynamic_j) and p.baseline_j == pytest.approx(plain.baseline_j)
    other = scaled.predict(row, seconds, temperature, group="b")
    relative = scaled.uncertainty["dynamic_relative_sd"]
    residual = math.hypot(relative / math.sqrt(3), energy_predictor.SCALE_RUN_SD)
    assert scaled.independent_sd(p, other) == pytest.approx(math.hypot(relative, residual) * p.dynamic_j)
    assert scaled.independent_sd(other, p) == pytest.approx(
        math.hypot(relative, scaled.between_kernels_sd()) * other.dynamic_j
    )
    assert scaled.independent_sd(p, p) == pytest.approx(relative * p.dynamic_j)
    assert p.unscaled_dynamic_j == pytest.approx(plain.dynamic_j)
    assert scaled.kernel_scale("a", [p, p, p], [1.1 * plain.dynamic_j] * 3) == pytest.approx(1.1)


def test_accounting(validation):
    accounted = energy_predictor.Model.load(MODEL)
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    awake = accounted.predict(row, seconds, temperature)
    accounted.accounting = "above-idle"
    idle = accounted.predict(row, seconds, temperature)
    assert idle.baseline_j == pytest.approx(awake.baseline_j - accounted.idle_power_w() * seconds)
    assert accounted.idle_power_w() == pytest.approx(accounted.baseline["context_idle_w"])
    accounted.idle_w = 41.7
    assert accounted.predict(row, seconds, temperature).baseline_j == pytest.approx(awake.baseline_j - 41.7 * seconds)
    accounted.accounting = "dynamic"
    dynamic = accounted.predict(row, seconds, temperature)
    assert dynamic.baseline_j == 0 and dynamic.energy_j == pytest.approx(awake.dynamic_j)
    assert dynamic.sd_j == pytest.approx(dynamic.dynamic_sd_j) and dynamic.power_w == pytest.approx(awake.power_w)
    accounted.accounting = "something"
    with pytest.raises(energy_predictor.ModelError):
        accounted.predict(row, seconds)


def test_ktt_json_input_gives_the_same_choice(tmp_path, model, validation):
    kernel, configurations = next(iter(validation.items()))
    results = []
    for label, row, seconds, temperature, clock in configurations:
        counters = [{"Name": name, "Type": "Double", "Value": float(value)} for name, value in row.items()
                    if name in counter_table.ENTRIES and value not in ("", None)]
        results.append({"Status": "Ok", "KernelName": kernel,
                        "Configuration": [{"Name": part.split("=")[0], "Value": part.split("=")[1]}
                                          for part in label.split()],
                        "ComputationResults": [{"Duration": seconds * 1e6, "Temperature": temperature,
                                                "SMFrequency": clock, "ProfilingData": {"Counters": counters}}]})
    results.append({"Status": "ComputationFailed", "KernelName": kernel, "Configuration": [], "ComputationResults": []})
    path = tmp_path / "ktt.json"
    path.write_text(json.dumps({"Metadata": {"TimeUnit": "Microseconds"}, "Results": results}))
    loaded = energy_predictor.from_ktt_json(str(path))
    assert list(loaded) == [kernel] and len(loaded[kernel]) == len(configurations)
    from_json = [model.predict(c, s, t, label=l) for l, c, s, t, _ in loaded[kernel]]
    from_csv = [model.predict(c, s, t, label=l) for l, c, s, t, _ in configurations]
    for a, b in zip(from_json, from_csv):
        assert a.energy_j == pytest.approx(b.energy_j, rel=1e-9)
    assert energy_predictor.recommend(model, from_json).index == energy_predictor.recommend(model, from_csv).index
    result = tool("energy_predictor.py", "--model", MODEL, "--ktt", str(path))
    assert "use: " + from_csv[energy_predictor.recommend(model, from_csv).index].label in result.stdout


def test_ktt_json_takes_the_kernel_time_from_the_counter(tmp_path):
    def result(duration_counter):
        counters = [{"Name": "smsp__inst_executed.sum", "Value": 1000.0}]
        if duration_counter:
            counters.append({"Name": "gpu__time_duration.sum", "Value": 200000.0})
        return {"Status": "Ok", "KernelName": "k", "Configuration": [{"Name": "X", "Value": int(duration_counter)}],
                "ComputationResults": [{"Duration": 800.0, "ProfilingData": {"Counters": counters}}]}

    path = tmp_path / "ktt.json"
    path.write_text(json.dumps({"Metadata": {"TimeUnit": "Microseconds"}, "Results": [result(True), result(False)]}))
    seconds = {label: s for label, _, s, _, _ in energy_predictor.from_ktt_json(str(path))["k"]}
    assert seconds["X=1"] == pytest.approx(2e-4) and seconds["X=0"] == pytest.approx(8e-4)


def test_real_ktt_output_file(model, validation):
    kernels = energy_predictor.from_ktt_json(KTT_JSON)
    assert list(kernels) == ["Gemm"] and len(kernels["Gemm"]) == 6
    from_csv = {label: model.predict(row, seconds, strict=False) for label, row, seconds, _, _ in validation["gemm"]}
    for label, counters, seconds, temperature, clock in kernels["Gemm"]:
        p = model.predict(counters, seconds, temperature, clock, label)
        assert p.dynamic_j == pytest.approx(from_csv[label].dynamic_j, rel=0.05)
    assert "use: " in tool("energy_predictor.py", "--model", MODEL, "--ktt", KTT_JSON).stdout


def test_python_predictor_refuses_another_gpus_ktt_output(tmp_path):
    data = json.loads(open(KTT_JSON).read())
    text = json.dumps(data).replace("NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 2080 Ti")
    assert text != json.dumps(data)
    other = tmp_path / "other.json"
    other.write_text(text)
    result = tool("energy_predictor.py", "--model", MODEL, "--ktt", str(other), check=False)
    assert result.returncode != 0 and "--allow-uncalibrated-device" in result.stdout
    assert "use:" in tool("energy_predictor.py", "--model", MODEL, "--ktt", str(other), "--allow-uncalibrated-device").stdout
    assert "use:" in tool("energy_predictor.py", "--model", MODEL, "--ktt", KTT_JSON).stdout


def test_pareto_front_and_steps(model, validation):
    for kernel, configurations in validation.items():
        predictions = [model.predict(row, seconds, temperature, clock, label, group=kernel)
                       for label, row, seconds, temperature, clock in configurations]
        front = energy_predictor.pareto_front(predictions)
        dominated = {i for i, p in enumerate(predictions) for q in predictions
                     if q.kernel_s <= p.kernel_s and q.energy_j < p.energy_j
                     or q.kernel_s < p.kernel_s and q.energy_j <= p.energy_j}
        assert set(front) == set(range(len(predictions))) - dominated
        assert [predictions[i].kernel_s for i in front] == sorted(predictions[i].kernel_s for i in front)
        steps = energy_predictor.pareto_steps(model, predictions, front)
        assert steps[0] == front[0] and set(steps) <= set(front)
        for a, b in zip(steps, steps[1:]):
            assert predictions[a].energy_j - predictions[b].energy_j > 2 * model.pair_sd(predictions[b], predictions[a])
        assert energy_predictor.recommend(model, predictions).index in front


def test_contender_margin(model):
    margin = energy_predictor.contender_margin(model)
    baseline_w = min(model.predict({}, 1.0, sm_clock_mhz=clock, strict=False).energy_j
                     for clock in [None] + sorted(model.clocks))
    sd = math.hypot(model.uncertainty["baseline_sd_w"], model.uncertainty["baseline_unknown_temperature_sd_w"])
    c = 2 * (model.uncertainty["dynamic_relative_sd"] + sd / baseline_w)
    assert margin == pytest.approx(c * math.sqrt((1 + margin) ** 2 + 1), rel=1e-9)
    assert 0.15 < margin < 0.3
    dynamic = copy.copy(model)
    dynamic.accounting = "dynamic"
    assert energy_predictor.contender_margin(dynamic) is None


@pytest.mark.parametrize("data, least", [("AllMany2Dev_validation.csv", 0.2),
                                         (os.path.join("heldout5", "KttMany1_validation.csv"), 0.2),
                                         (os.path.join("heldout4", "HeldOut4Frozen1_validation.csv"), 0.0)])
def test_pruning_keeps_the_choice_on_recorded_runs(model, data, least):
    path = os.path.join(DATA, data)
    ktt = {(r["kernel"], r["configuration"]): float(r["ktt_kernel_s"]) for r in counter_table.read_rows(path)
           if r["valid"] == "1" and r.get("repeat", "0") in ("", "0") and r.get("ktt_kernel_s")}
    total = skipped = 0
    for kernel, configurations in energy_predictor.from_validation_csv(path).items():
        predictions = [model.predict(row, seconds, temperature, clock, label, strict=False, group=kernel)
                       for label, row, seconds, temperature, clock in configurations]
        ktt_s = [ktt[(kernel, p.label)] for p in predictions]
        for p, k in zip(predictions, ktt_s):
            assert p.kernel_s >= energy_predictor.PRUNE_TIME_FACTOR * k - energy_predictor.PRUNE_LAUNCH_OVERHEAD_S
        temperatures = [c[3] for c in configurations]
        for objective, slowdown in (("energy", None), ("edp", None), ("energy", 0.05)):
            pruned = energy_predictor.pruned_indices(
                model, ktt_s, temperatures,
                lambda i: (predictions[i].kernel_s, energy_predictor.objective_value(predictions[i], objective)),
                objective, max_slowdown=slowdown,
            )
            choice = energy_predictor.recommend(model, predictions, objective, max_slowdown=slowdown)
            assert not pruned & ({choice.index} | set(choice.contenders)), (kernel, objective, slowdown)
            if slowdown is None and objective == "energy":
                total += len(predictions)
                skipped += len(pruned)
    assert least <= skipped / total < 0.4


@pytest.mark.parametrize("model_file, expected", [(MODEL_6CCD32BB, 81), (MODEL, 85)])
def test_pruning_on_a_tune_run(model_file, expected):
    m_obj = energy_predictor.Model.load(model_file)
    rows = collections.defaultdict(list)
    for r in counter_table.read_rows(os.path.join(DATA, "tune", "NoPrune1_tune.csv")):
        if r["predicted_j"]:
            rows[r["kernel"]].append(r)
    skipped = 0
    for kernel, kernel_rows in rows.items():
        ktt_s = [float(r["ktt_kernel_s"]) for r in kernel_rows]
        seconds = [float(r["kernel_s"]) for r in kernel_rows]
        energy = [float(r["predicted_j"]) for r in kernel_rows]
        temperatures = [float(r["temperature_c"]) for r in kernel_rows]
        pruned = energy_predictor.pruned_indices(m_obj, ktt_s, temperatures, lambda i: (seconds[i], energy[i]))
        assert not pruned & {i for i, r in enumerate(kernel_rows) if r["choice"] in ("best", "contender")}, kernel
        skipped += len(pruned)
    assert skipped == expected
    pruned_run = counter_table.read_rows(os.path.join(DATA, "tune", "Prune1_tune.csv"))
    assert sum("(pruned)" in r["note"] for r in pruned_run) == 78
    assert all(not r["predicted_j"] for r in pruned_run if "(pruned)" in r["note"])


def test_max_slowdown_pruning_waits_for_a_guaranteed_fastest(model):
    temperature = 65.0
    low2 = 1.5 / model.baseline_w(temperature)
    ktt2 = (low2 + energy_predictor.PRUNE_LAUNCH_OVERHEAD_S) / energy_predictor.PRUNE_TIME_FACTOR
    t1 = 1.01 * low2
    ktt = [0.9 * ktt2, ktt2, 1.1 * ktt2]
    values = {0: (1.2 * t1, 1.0), 1: (1.02 * t1, 1.8), 2: (t1, 5.0)}
    assert 1 not in energy_predictor.pruned_indices(model, ktt, [temperature] * 3, values.get, max_slowdown=0.05)
    assert 1 in energy_predictor.pruned_indices(model, ktt, [temperature] * 3, values.get)


def test_added_clock_prices_launches_at_their_clock(tmp_path, validation):
    path, _ = clocked_model(tmp_path)
    plain, clocked = energy_predictor.Model.load(MODEL), energy_predictor.Model.load(path)
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    assert clocked.clock_mhz(1340) == 1350 and clocked.clock_mhz(1210) == 1200 and clocked.clock_mhz(1500) == 1200
    assert clocked.clock_mhz(None) == 1200
    at_cal = clocked.predict(row, seconds, temperature, 1200, strict=False)
    reference = plain.predict(row, seconds, temperature, 1200, strict=False)
    assert at_cal.energy_j == pytest.approx(reference.energy_j, rel=1e-12)
    at_added = clocked.predict(row, seconds, temperature, 1345, strict=False)
    expected = sum(count * plain.pj.get(event, 0.0) * 1e-12 * {"SM": 1.1, "L2": 1.05, "DRAM": 1.0}[
        energy_predictor.clock_domain(event)] for event, count in at_added.events.items())
    assert at_added.dynamic_j == pytest.approx(expected, rel=1e-12)
    assert at_added.baseline_j == pytest.approx((120.0 + 0.5 * (temperature - 66.0)) * seconds, rel=1e-12)
    assert not any("SM clock" in w for w in at_added.warnings)
    far = clocked.predict(row, seconds, temperature, 1500, strict=False)
    assert any("SM clock 1500 MHz" in w and "added clocks: 1350" in w for w in far.warnings)
    with pytest.raises(energy_predictor.ModelError):
        energy_predictor.Model(dict(json.load(open(path)), clocks={"1350": {"sm_clock_mhz": 1350, "scales": {"SM": 1}}}))


def test_predictor_chooses_a_configuration_and_a_clock(tmp_path):
    path, _ = clocked_model(tmp_path)
    result = tool("energy_predictor.py", "--model", path, "--csv",
                  os.path.join(DATA, "clock", "Clk1350_Val_validation.csv") + "," + VALIDATION, "--lenient",
                  "--clock-scope", "kernel")
    assert "added clocks: 1350 MHz" in result.stdout
    assert " @ 1350 MHz" in result.stdout and " @ 1200 MHz" in result.stdout
    assert "Program clock" not in result.stdout


def test_pair_sd_and_margin_across_clocks_in_both_predictors(tmp_path, validation, cpp_harness):
    path, _ = clocked_model(tmp_path, baseline={"mean_w": 100.0, "mean_temperature_c": 66.0, "slope_w_per_c": 0.5})
    clocked = energy_predictor.Model.load(path)
    (_, ra, sa, ta, _), (_, rb, sb, tb, _) = list(validation.values())[0][:2]
    a = clocked.predict(ra, sa, ta, 1200, strict=False)
    b = clocked.predict(rb, sb, tb, 1350, strict=False)
    b_same = clocked.predict(rb, sb, tb, 1200, strict=False)
    baseline = math.hypot(
        float(clocked.uncertainty.get("baseline_sd_w", 0.0)),
        float(clocked.uncertainty.get("baseline_between_run_sd_w") or 0.0),
    )
    independent = math.hypot(clocked.independent_sd(a, b), clocked.independent_sd(b, a))
    expected = math.sqrt(independent ** 2 + (baseline * a.kernel_s) ** 2 + (baseline * b.kernel_s) ** 2)
    assert clocked.pair_sd(a, b) == pytest.approx(expected, rel=1e-12)
    unknown = clocked.predict(ra, sa, None, 1200, strict=False)
    assert clocked.pair_sd(unknown, b_same) > clocked.pair_sd(a, b_same)
    plain = energy_predictor.Model.load(MODEL)
    assert energy_predictor.contender_margin(clocked) > energy_predictor.contender_margin(plain)
    out = subprocess.run([cpp_harness, "pair_sd", path, write_counters(tmp_path / "a.txt", ra),
                          write_counters(tmp_path / "b.txt", rb), repr(sa), repr(ta), repr(sb), repr(tb)],
                         stdout=subprocess.PIPE, universal_newlines=True).stdout
    cross, same, unknown_sd, margin = (float(x) for x in out.split())
    assert cross == pytest.approx(clocked.pair_sd(a, b), rel=1e-9)
    assert same == pytest.approx(clocked.pair_sd(a, b_same), rel=1e-9)
    assert unknown_sd == pytest.approx(clocked.pair_sd(unknown, b_same), rel=1e-9)
    assert margin == pytest.approx(energy_predictor.contender_margin(clocked), rel=1e-9)


def test_cpp_kernel_scale_equals_python(tmp_path, validation, cpp_harness):
    kernels = list(validation)
    (_, ca, sa, ta, _), (_, cb, sb, tb, _) = validation[kernels[0]][0], validation[kernels[1]][0]
    files = [write_counters(tmp_path / f"{name}.txt", c) for name, c in (("a", ca), ("b", cb))]
    result = subprocess.run([cpp_harness, "scale", MODEL] + files + [repr(sa), repr(ta), repr(sb), repr(tb)],
                            stdout=subprocess.PIPE, universal_newlines=True)
    s1, s2, dynamic, pair = (float(x) for x in result.stdout.split())
    python = energy_predictor.Model.load(MODEL)
    plain = python.predict(ca, sa, ta, strict=False, group="a")
    assert python.kernel_scale("a", [plain] * 3, [1.1 * plain.dynamic_j] * 3) == pytest.approx(s1, rel=1e-9)
    scaled = python.predict(ca, sa, ta, strict=False, group="a")
    assert python.kernel_scale("a", [scaled] * 3, [1.1 * plain.dynamic_j] * 3) == pytest.approx(s2, rel=1e-9)
    assert s1 == pytest.approx(1.1, rel=1e-9) and s2 == pytest.approx(1.1, rel=1e-9)
    other = python.predict(cb, sb, tb, strict=False, group="b")
    assert scaled.dynamic_j == pytest.approx(dynamic, rel=1e-9)
    assert python.pair_sd(scaled, other) == pytest.approx(pair, rel=1e-9)


@needs_binary
def test_minimal_tuner_example_builds(tmp_path):
    ktt = os.path.abspath(os.path.join(ROOT, "..", ".."))
    release = os.path.dirname(os.path.abspath(BINARY))
    cuda = os.environ.get("CUDA_PATH", "/usr/local/cuda")
    output = tmp_path / "MinimalTuner"
    command = ["g++", "-std=c++17", "-O1", "-Wall", "-Wextra",
               "-I" + os.path.join(ktt, "Source"), "-I" + os.path.join(ktt, "Libraries", "Json-3.9.1"),
               "-I" + os.path.join(cuda, "include"), os.path.join(ROOT, "example", "MinimalTuner.cpp"),
               os.path.join(ROOT, "EnergyModel.cpp"), os.path.join(ROOT, "EnergyTuner.cpp"),
               "-L" + release, "-lktt", "-o", str(output)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert result.returncode == 0, result.stdout
    assert output.exists()


@pytest.mark.parametrize("cuda_version, missing", [
    ("12.4", r"NVML_FI_DEV_CLOCKS_EVENT_REASON_\w+|NVML_FI_PWR_SMOOTHING_\w+"),
    ("12.0", r"NVML_FI_DEV_CLOCKS_EVENT_REASON_\w+|NVML_FI_PWR_SMOOTHING_\w+|NVML_FI_DEV_POWER_(?:AVERAGE|INSTANT)"
             r"|NVML_POWER_SCOPE_MEMORY|nvmlClocksEventReason\w+|nvmlDeviceGetCurrentClocksEventReasons"
             r"|NVML_VALUE_TYPE_SIGNED_INT"),
])
def test_nvml_monitor_compiles_with_the_headers_of_older_cuda_versions(tmp_path, cuda_version, missing):
    """Names that older nvml.h files lack (checked against NVIDIA's headers of 12.0, 12.4, 12.9 and 13.0 on 2026-12-16)."""
    cuda = os.path.join(os.environ.get("CUDA_PATH", "/usr/local/cuda"), "include")
    if not os.path.isfile(os.path.join(cuda, "nvml.h")):
        pytest.skip("no CUDA toolkit")
    with open(os.path.join(cuda, "nvml.h")) as file:
        header = file.read()
    old = re.sub(r"\b(" + missing + r")\b", r"NotInCuda" + cuda_version.replace(".", "_") + r"_\1", header)
    assert old != header
    (tmp_path / "nvml.h").write_text(old)
    ktt = os.path.abspath(os.path.join(ROOT, "..", ".."))
    result = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-I" + str(tmp_path), "-I" + ROOT,
                             "-I" + os.path.join(ktt, "Source"), "-I" + os.path.join(ktt, "Libraries", "Json-3.9.1"),
                             "-I" + cuda, os.path.join(ROOT, "NvmlMonitor.cpp")],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert result.returncode == 0 and "warning" not in result.stdout, result.stdout


@needs_binary
def test_cpp_predictor_equals_python(tmp_path, model, validation):
    prefix = str(tmp_path / "cpp")
    result = program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--output", prefix)
    assert result.returncode == 0, result.stdout
    rows = counter_table.read_rows(prefix + "_predicted.csv")
    python = {}
    for kernel, configurations in validation.items():
        predictions = [model.predict(row, seconds, temperature, clock, label)
                       for label, row, seconds, temperature, clock in configurations]
        choice = energy_predictor.recommend(model, predictions)
        for i, p in enumerate(predictions):
            python[(kernel, p.label)] = (p, "best" if i == choice.index else "contender" if i in choice.contenders else "")
    assert len(rows) == len(python)
    for row in rows:
        p, mark = python[(row["kernel"], row["configuration"])]
        assert float(row["predicted_j"]) == pytest.approx(p.energy_j, rel=1e-9)
        assert float(row["predicted_dynamic_j"]) == pytest.approx(p.dynamic_j, rel=1e-9)
        assert float(row["predicted_sd_j"]) == pytest.approx(p.sd_j, rel=1e-9)
        assert row["choice"] == mark


@needs_binary
def test_cpp_predictor_equals_python_on_row_walks(tmp_path, model):
    path = os.path.join(DATA, "heldout3", "P5_HeldOut3_validation.csv")
    prefix = str(tmp_path / "cpp")
    result = program("--predict", path, "--model-file", MODEL, "--output", prefix)
    assert result.returncode == 0, result.stdout
    cpp = {(r["kernel"], r["configuration"]): r for r in counter_table.read_rows(prefix + "_predicted.csv")}
    largest = 0.0
    for row in counter_table.read_rows(path):
        p = model.predict(row, float(row["kernel_s"]), float(row["temperature_c"]), float(row["sm_clock_mhz"]),
                          row["configuration"])
        assert float(cpp[(row["kernel"], row["configuration"])]["predicted_dynamic_j"]) == pytest.approx(p.dynamic_j, rel=1e-9)
        counts = energy_events.add_busy(energy_events.events(row), float(row["kernel_s"]) * 1e9)
        largest = max(largest, counts["DRAM row walk ns"] * model.pj["DRAM row walk ns"] * 1e-12 / p.dynamic_j)
    assert largest > 0.2


@needs_binary
def test_cpp_predictor_equals_python_on_the_rtx2080ti(tmp_path):
    turing = energy_predictor.Model.load(TURING_MODEL)
    val = os.path.join(TURING, "Validation_validation.csv")
    prefix = str(tmp_path / "cpp")
    result = program("--predict", val, "--model-file", TURING_MODEL, "--output", prefix)
    assert result.returncode == 0, result.stdout
    python = {(kernel, label): turing.predict(row, seconds, temperature, clock, label)
              for kernel, entries in energy_predictor.from_validation_csv(val).items()
              for label, row, seconds, temperature, clock in entries}
    rows = counter_table.read_rows(prefix + "_predicted.csv")
    assert len(rows) == len(python) == 208
    for row in rows:
        p = python[(row["kernel"], row["configuration"])]
        assert float(row["predicted_j"]) == pytest.approx(p.energy_j, rel=1e-9)
        assert float(row["predicted_sd_j"]) == pytest.approx(p.sd_j, rel=1e-9)


@needs_binary
def test_cpp_predictor_equals_python_with_a_kernel_correction(tmp_path):
    """RTX 5050: its energy above the baseline is divided by the known bias, at the calibration clock and between two entries."""
    with open(BLACKWELL_MODEL) as file:
        data = json.load(file)
    corrected = energy_predictor.Model.load(BLACKWELL_MODEL)
    plain = energy_predictor.Model({k: v for k, v in data.items() if k != "kernel_correction"})
    assert corrected.kernel_correction == data["kernel_correction"]["divide_by"] > 1.1 and plain.kernel_correction == 1.0
    assert corrected.pj == plain.pj    # the probes' prices stay what they are
    source = os.path.join(BLACKWELL, "Unseen_conv3d_validation.csv")
    slower = edited_rows(tmp_path, "rtx5050/Unseen_conv3d_validation", "Slower_validation", lambda r: r.update(sm_clock_mhz="1642"))
    for path in (source, slower + ".csv"):
        result = program("--predict", path, "--model-file", BLACKWELL_MODEL, "--output", str(tmp_path / "cpp"))
        assert result.returncode == 0 and "dynamic energy divided by 1.139 (known bias)" in result.stdout, result.stdout[-2000:]
        rows = {r["configuration"]: r for r in counter_table.read_rows(str(tmp_path / "cpp_predicted.csv"))}
        entries = energy_predictor.from_validation_csv(path)["conv3d"]
        assert len(rows) == len(entries) == 24
        for label, row, seconds, temperature, clock in entries:
            p, q = (x.predict(row, seconds, temperature, clock, label) for x in (corrected, plain))
            assert p.dynamic_j == pytest.approx(q.dynamic_j / corrected.kernel_correction, rel=1e-12)
            assert p.baseline_j == q.baseline_j and p.shares == pytest.approx(q.shares)
            assert float(rows[label]["predicted_j"]) == pytest.approx(p.energy_j, rel=1e-9)
            assert float(rows[label]["predicted_dynamic_j"]) == pytest.approx(p.dynamic_j, rel=1e-9)
            assert float(rows[label]["predicted_sd_j"]) == pytest.approx(p.sd_j, rel=1e-9)


def test_a_kernels_own_scale_comes_on_top_of_the_correction(tmp_path, cpp_harness):
    blackwell = energy_predictor.Model.load(BLACKWELL_MODEL)
    entries = energy_predictor.from_validation_csv(os.path.join(BLACKWELL, "Unseen_conv3d_validation.csv"))["conv3d"][:2]
    (_, ca, sa, ta, _), (_, cb, sb, tb, _) = entries
    p = blackwell.predict(ca, sa, ta, group="a", strict=False)
    scale = blackwell.kernel_scale("a", [p] * 3, [1.1 * p.dynamic_j] * 3)
    scaled = blackwell.predict(ca, sa, ta, group="a", strict=False)
    assert scale == pytest.approx(1.1) and scaled.dynamic_j == pytest.approx(1.1 * p.dynamic_j)
    assert blackwell.kernel_scale("a", [scaled] * 3, [1.1 * p.dynamic_j] * 3) == pytest.approx(1.1)    # not scaled twice
    a, b = (write_counters(tmp_path / n, {k: c[k] for k in blackwell.counter_names() if k in c}) for n, c in (("a", ca), ("b", cb)))
    out = subprocess.run([cpp_harness, "scale", BLACKWELL_MODEL, a, b, repr(sa), repr(ta), repr(sb), repr(tb)],
                         stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split()
    assert [float(v) for v in out[:3]] == pytest.approx([1.1, 1.1, scaled.dynamic_j], rel=1e-9)


@needs_binary
@pytest.mark.parametrize("value", [0.0, -1.0, "1.1", None])
def test_a_wrong_kernel_correction_is_refused(tmp_path, value):
    with open(BLACKWELL_MODEL) as file:
        data = json.load(file)
    data["kernel_correction"]["divide_by"] = value
    path = tmp_path / "wrong.model.json"
    path.write_text(json.dumps(data))
    with pytest.raises(energy_predictor.ModelError, match="kernel_correction/divide_by must be a positive number"):
        energy_predictor.Model.load(str(path))
    result = program("--predict", os.path.join(BLACKWELL, "Unseen_conv3d_validation.csv"), "--model-file", str(path), "--output",
                     str(tmp_path / "x"))
    assert result.returncode != 0 and "kernel_correction/divide_by must be a positive number" in result.stdout


def test_a_clock_beyond_the_model_is_always_reported(tmp_path, cpp_harness):
    """A model without added clocks (RTX 4060 Ti, 1200 MHz) priced 2500 MHz silently until 2026-12-17."""
    for path, priced, beyond in ((ADA_MODEL, (1200, 1150, 1250), (900, 1500, 2500)), (BLACKWELL_MODEL, (899, 1642, 1800, 2000), (800, 2500))):
        loaded = energy_predictor.Model.load(path)
        for clock in priced + beyond:
            p = loaded.predict({}, 1.0, sm_clock_mhz=clock, strict=False)
            assert p.clock_priced == (clock in priced), (path, clock)
            assert any(w.startswith(f"SM clock {clock} MHz") for w in p.warnings) == (clock in beyond), (path, clock)
            counters = write_counters(tmp_path / "none", {"smsp__inst_executed.sum": 1.0})
            out = subprocess.run([cpp_harness, "clock_priced", path, counters, str(clock)], stdout=subprocess.PIPE,
                                 universal_newlines=True, check=True).stdout.split()
            assert out == [str(int(clock in priced)), str(int(clock in beyond))], (path, clock)


@needs_binary
def test_a_clock_without_prices_cannot_win_on_its_prediction(tmp_path):
    """RTX 5050, gemm at 1800 MHz and at the default clock (about 2850 MHz): measured, the default clock needs 26 % more energy;
    priced with the highest entry (1939 MHz), it looked 18 % cheaper."""
    rows = []
    for run in ("Clk1800Gemm", "DefGemm"):
        rows.append(counter_table.read_rows(os.path.join(BLACKWELL, run + "_validation.csv")))
    lowest = [min(float(r["energy_j"]) for r in part if r["valid"] == "1") for part in rows]
    assert lowest[1] > 1.2 * lowest[0]
    merged = tmp_path / "merged.csv"
    with open(merged, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[0] + rows[1])
    python = lambda *extra: tool("energy_predictor.py", "--model", BLACKWELL_MODEL, "--csv", str(merged), *extra).stdout  # noqa: E731
    cpp = lambda *extra: program("--predict", str(merged), "--model-file", BLACKWELL_MODEL, "--output", str(tmp_path / "p"), *extra).stdout  # noqa: E731
    for text in (python(), cpp()):
        assert "NOTICE: 24 of 48 configurations ran at" in text and "the model has prices for 899-1939 MHz only" in text, text[:2000]
        use = next(line for line in text.splitlines() if line.startswith("  use: "))
        assert use.endswith("@ 1792 MHz"), use
    written = counter_table.read_rows(str(tmp_path / "p_predicted.csv"))
    assert sum("beyond the model's clocks" in r["note"] for r in written) == 24
    assert all(float(r["tune_clock_mhz"]) == 1792 for r in written if r["choice"])
    for text in (python("--lenient"), cpp("--lenient")):    # asked for: compared all the same, and the prediction is wrong
        assert "takes no part in the choice" not in text and "clocks beyond the model" in text
        assert not next(line for line in text.splitlines() if line.startswith("  use: ")).endswith("@ 1792 MHz")
    assert "takes no part in the choice" not in cpp("--objective", "time")       # the shortest time needs no prices


@needs_binary
def test_cpp_predictor_equals_python_at_added_clocks(tmp_path):
    path, _ = clocked_model(tmp_path)
    source = os.path.join(DATA, "clock", "Clk1350_Val_validation.csv")
    prefix = str(tmp_path / "cpp")
    result = program("--predict", source, "--model-file", path, "--output", prefix, "--lenient")
    assert result.returncode == 0, result.stdout
    assert "added clocks: 1350 MHz" in result.stdout
    clocked = energy_predictor.Model.load(path)
    clocked.power_limit_w = energy_predictor.file_power_limit(clocked)
    python = {(kernel, label): clocked.predict(row, seconds, temperature, clock, label, strict=False)
              for kernel, configurations in energy_predictor.from_validation_csv(source).items()
              for label, row, seconds, temperature, clock in configurations}
    rows = counter_table.read_rows(prefix + "_predicted.csv")
    assert len(rows) == len(python)
    for row in rows:
        p = python[(row["kernel"], row["configuration"])]
        assert float(row["predicted_j"]) == pytest.approx(p.energy_j, rel=1e-9)
        assert float(row["predicted_dynamic_j"]) == pytest.approx(p.dynamic_j, rel=1e-9)


@needs_binary
def test_cpp_accounting_limits_and_errors(tmp_path, model, validation):
    prefix = str(tmp_path / "cpp")
    for accounting in ("above-idle", "dynamic"):
        result = program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--accounting", accounting,
                         "--output", prefix)
        assert result.returncode == 0, result.stdout
        accounted = energy_predictor.Model.load(MODEL)
        accounted.accounting = accounting
        rows = {(r["kernel"], r["configuration"]): r for r in counter_table.read_rows(prefix + "_predicted.csv")}
        for kernel, configurations in validation.items():
            predictions = [accounted.predict(c, s, t, f, l, group=kernel) for l, c, s, t, f in configurations]
            choice = energy_predictor.recommend(accounted, predictions)
            for i, p in enumerate(predictions):
                r = rows[(kernel, p.label)]
                assert float(r["predicted_j"]) == pytest.approx(p.energy_j, rel=1e-9)
                assert float(r["predicted_sd_j"]) == pytest.approx(p.sd_j, rel=1e-9, abs=1e-15)
                assert r["accounting"] == accounting
                assert r["choice"] == ("best" if i == choice.index else "contender" if i in choice.contenders else "")
    none = program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--max-slowdown", "0",
                   "--max-energy-increase", "0", "--output", prefix)
    assert none.returncode == 1 and "no configuration is admissible" in none.stdout
    truncated = tmp_path / "truncated.model.json"
    truncated.write_text(open(MODEL).read()[:500])
    result = program("--predict", CURRENT_VALIDATION, "--model-file", str(truncated), "--output", prefix)
    assert result.returncode == 1 and "not JSON" in result.stdout
    data = copy.deepcopy(model.data)
    del data["baseline"]["mean_w"]
    keyless = tmp_path / "keyless.model.json"
    keyless.write_text(json.dumps(data))
    result = program("--predict", CURRENT_VALIDATION, "--model-file", str(keyless), "--output", prefix)
    assert result.returncode == 1 and "missing baseline/mean_w" in result.stdout


@needs_binary
def test_cpp_predictor_objectives_and_errors(tmp_path):
    prefix = str(tmp_path / "cpp")
    for objective in ("edp", "ed2p", "time"):
        result = program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--objective", objective, "--output", prefix)
        assert result.returncode == 0 and "objective " + objective in result.stdout
    assert program("--predict", CURRENT_VALIDATION, "--output", prefix).returncode == 1
    assert program("--predict", CURRENT_VALIDATION, "--model-file", MT4G, "--output", prefix).returncode == 1
    assert program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--objective", "speed").returncode == 1
    rows = counter_table.read_rows(CURRENT_VALIDATION)
    broken = tmp_path / "broken_validation.csv"
    with open(broken, "w", newline="") as file:
        names = [name for name in rows[0] if name != "dram__sectors_read.sum"]
        writer = csv.DictWriter(file, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    strict = program("--predict", str(broken), "--model-file", MODEL, "--output", prefix)
    assert strict.returncode == 1 and "dram__sectors_read" in strict.stdout
    lenient = program("--predict", str(broken), "--model-file", MODEL, "--output", prefix, "--lenient")
    assert lenient.returncode == 0 and "WARNING" in lenient.stdout


@needs_binary
def test_predict_applies_the_model_files_power_limit(tmp_path):
    prefix = str(tmp_path / "cpp")
    default = program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--output", prefix)
    assert default.returncode == 0 and "power limit 350 W" in default.stdout
    none = program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--output", prefix, "--power-limit", "0")
    assert none.returncode == 0 and "power limit none" in none.stdout
    low = program("--predict", CURRENT_VALIDATION, "--model-file", MODEL, "--output", prefix, "--power-limit", "200")
    assert low.returncode == 0 and "above the GPU's limit of 200 W" in low.stdout
    assert "power limit 350 W" in tool("energy_predictor.py", "--model", MODEL, "--csv", CURRENT_VALIDATION).stdout


@needs_binary
def test_cpp_pareto_column_equals_python(tmp_path, model):
    for data, objective in ((CURRENT_VALIDATION, "energy"), (os.path.join(DATA, "AllMany2Dev_validation.csv"), "edp")):
        prefix = str(tmp_path / "cpp")
        result = program("--predict", data, "--model-file", MODEL, "--objective", objective, "--output", prefix)
        assert result.returncode == 0, result.stdout
        assert "energy-time trade-off" in result.stdout
        cpp = {(r["kernel"], r["configuration"]): r["pareto"] for r in counter_table.read_rows(prefix + "_predicted.csv")}
        for kernel, configurations in energy_predictor.from_validation_csv(data).items():
            predictions = [model.predict(row, seconds, temperature, clock, label, group=kernel)
                           for label, row, seconds, temperature, clock in configurations]
            front = energy_predictor.pareto_front(predictions)
            steps = energy_predictor.pareto_steps(model, predictions, front)
            for i, p in enumerate(predictions):
                assert cpp[(kernel, p.label)] == ("step" if i in steps else "front" if i in front else "")


@needs_binary
def test_cpp_prices_the_tensor_pipe_extras_like_python(tmp_path, model):
    rows = counter_table.read_rows(CURRENT_VALIDATION)
    edited = tmp_path / "Tensor_validation.csv"
    names = list(rows[0]) + [TENSOR_HFMA2, TENSOR_DMMA]
    with open(edited, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(with_tensor_extras(row) for row in rows)
    prefix = str(tmp_path / "cpp")
    result = program("--predict", str(edited), "--model-file", MODEL, "--output", prefix)
    assert result.returncode == 0, result.stdout
    python = {(kernel, label): model.predict(row, seconds, temperature, clock, label).dynamic_j
              for kernel, configurations in energy_predictor.from_validation_csv(str(edited)).items()
              for label, row, seconds, temperature, clock in configurations}
    cpp = counter_table.read_rows(prefix + "_predicted.csv")
    assert len(cpp) == len(python) > 100
    for row in cpp:
        assert float(row["predicted_dynamic_j"]) == pytest.approx(python[(row["kernel"], row["configuration"])], rel=1e-9)


@needs_binary
def test_model_files_without_the_imma_event_price_imma_as_tensor(tmp_path, model):
    data = json.loads(open(MODEL).read())
    del data["events"]["inst tensor imma"]
    old = tmp_path / "old.model.json"
    old.write_text(json.dumps(data))
    old_model = energy_predictor.Model.load(str(old))
    assert old_model.pj["inst tensor imma"] == old_model.pj["inst tensor"]
    rows = counter_table.read_rows(CURRENT_VALIDATION)
    edited = tmp_path / "Imma_validation.csv"
    with open(edited, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) + [TENSOR_IMMA], extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            changed = dict(row)
            changed[TENSOR_IMMA] = "2000"
            for name in ("smsp__inst_executed_pipe_tensor.sum", "smsp__inst_executed.sum"):
                changed[name] = str(float(row.get(name) or 0) + 2000)
            writer.writerow(changed)
    configurations = energy_predictor.from_validation_csv(str(edited))
    for path, priced in ((MODEL, model), (str(old), old_model)):
        prefix = str(tmp_path / ("cpp_old" if priced is old_model else "cpp_new"))
        result = program("--predict", str(edited), "--model-file", path, "--output", prefix)
        assert result.returncode == 0, result.stdout
        python = {(kernel, label): priced.predict(row, seconds, temperature, clock, label).dynamic_j
                  for kernel, entries in configurations.items()
                  for label, row, seconds, temperature, clock in entries}
        for row in counter_table.read_rows(prefix + "_predicted.csv"):
            assert float(row["predicted_dynamic_j"]) == pytest.approx(
                python[(row["kernel"], row["configuration"])], rel=1e-9
            )


@needs_binary
def test_cpp_predicts_inactive_lanes_like_python(tmp_path, model):
    data = os.path.join(DATA, "recount", "AllMany2b_validation.csv")
    prefix = str(tmp_path / "cpp")
    result = program("--predict", data, "--model-file", MODEL, "--output", prefix)
    assert result.returncode == 0, result.stdout
    cpp = {(r["kernel"], r["configuration"]): float(r["predicted_dynamic_j"])
           for r in counter_table.read_rows(prefix + "_predicted.csv") if r["predicted_dynamic_j"]}
    compared = inactive = 0
    for kernel, configurations in energy_predictor.from_validation_csv(data).items():
        for label, row, seconds, temperature, clock in configurations:
            p = model.predict(row, seconds, temperature, clock, label, group=kernel)
            assert cpp[(kernel, label)] == pytest.approx(p.dynamic_j, rel=1e-9)
            compared += 1
            inactive += p.events["inst inactive lanes"] > 0
    assert compared == 995 and inactive > 30


def test_model_prices_only_its_clocks(tmp_path, cpp_harness):
    path, _ = clocked_model(tmp_path)
    out = subprocess.run([cpp_harness, "prices_clock", path, "1200", "1215", "1350", "1340", "1500", "900", "0"],
                         stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.strip()
    assert out == "1111000"


@needs_binary
@pytest.mark.parametrize("arguments, message", [
    (["--tune-clocks", "900,1200"], "--tune-clocks goes with --tune"),
    (["--tune", "gemm", "--model-file", MODEL, "--tune-clocks", "900", "--clock-command", "echo"], "{mhz}"),
    (["--tune", "gemm", "--model-file", MODEL, "--tune-clocks", "900", "--lock-clock", "900"], "remove --lock-clock"),
    (["--tune", "gemm", "--model-file", MODEL, "--clock-command", "echo {mhz}"], "--clock-command goes with --tune-clocks"),
    (["--tune", "gemm", "--model-file", MODEL, "--tune-clocks", "0"], "above 0 MHz"),
])
def test_tune_clock_options_are_checked(arguments, message):
    result = program(*arguments)
    assert result.returncode != 0 and message in result.stdout, result.stdout


@needs_binary
def test_cpp_predict_chooses_over_clocks(tmp_path, model):
    """Validation rows of the same configurations at two of the model's clocks are (configuration, clock) pairs: each
    priced at its own clock as in Python, labelled with the clock, and the choice runs over all pairs."""
    merged = tmp_path / "Merged_validation.csv"
    with open(CURRENT_VALIDATION) as first, open(os.path.join(DATA, "clock", "Clk1350_Val_validation.csv")) as second:
        lines = first.read().splitlines() + second.read().splitlines()[1:]
    merged.write_text("\n".join(lines) + "\n")

    prefix = str(tmp_path / "cpp")
    result = program("--predict", str(merged), "--model-file", MODEL, "--output", prefix, "--clock-scope", "kernel")
    assert result.returncode == 0, result.stdout
    assert "(configuration, clock) pairs predicted" in result.stdout
    assert "best configuration at each clock" in result.stdout
    assert "Program clock" not in result.stdout

    python = collections.defaultdict(list)
    for kernel, configurations in energy_predictor.from_validation_csv(str(merged)).items():
        for label, row, seconds, temperature, clock in configurations:
            python[kernel].append((model.clock_mhz(clock), model.predict(row, seconds, temperature, clock, label)))

    rows = counter_table.read_rows(prefix + "_predicted.csv")
    assert {float(r["tune_clock_mhz"]) for r in rows} == {1200.0, 1350.0}
    for kernel, priced in python.items():
        cpp = [r for r in rows if r["kernel"] == kernel and r["predicted_j"]]
        assert len(cpp) == len(priced)
        lookup = {(p.label, clock): p for clock, p in priced}
        for r in cpp:
            p = lookup[(r["configuration"], float(r["tune_clock_mhz"]))]
            assert float(r["predicted_j"]) == pytest.approx(p.energy_j, rel=1e-9)
        choice = energy_predictor.recommend(model, [p for _, p in priced])
        clock, best = priced[choice.index]
        picked = [r for r in cpp if r["choice"] == "best"]
        assert len(picked) == 1
        assert (picked[0]["configuration"], float(picked[0]["tune_clock_mhz"])) == (best.label, clock)
        assert [r["kernel_scope_choice"] for r in cpp] == [r["choice"] if r["choice"] == "best" else "" for r in cpp]
    assert len({float(r["tune_clock_mhz"]) for r in rows if r["choice"] == "best"}) == 2


def merged_two_clocks(tmp_path):
    merged = tmp_path / "Merged_validation.csv"
    with open(CURRENT_VALIDATION) as first, open(os.path.join(DATA, "clock", "Clk1350_Val_validation.csv")) as second:
        lines = first.read().splitlines() + second.read().splitlines()[1:]
    merged.write_text("\n".join(lines) + "\n")
    return str(merged)


@needs_binary
def test_cpp_predict_chooses_one_clock_for_the_program(tmp_path, model):
    """--clock-scope program (default): the clock with the lowest sum over the kernels of each kernel's best pair there
    (times --program-weights), then each kernel's choice among its pairs at that clock; kernel_scope_choice keeps the
    kernel's own best pair, and _program.csv the sums."""
    merged = merged_two_clocks(tmp_path)
    python = collections.defaultdict(lambda: collections.defaultdict(list))
    for kernel, configurations in energy_predictor.from_validation_csv(merged).items():
        for label, row, seconds, temperature, clock in configurations:
            python[kernel][model.clock_mhz(clock)].append(model.predict(row, seconds, temperature, clock, label))
    kernels = sorted(python)
    clocks = sorted(set.intersection(*(set(python[k]) for k in kernels)))
    assert clocks == [1200.0, 1350.0]

    for weights in ({}, {kernels[0]: 50.0}):
        prefix = str(tmp_path / f"cpp{len(weights)}")
        extra = ["--program-weights", ",".join(f"{k}={w:g}" for k, w in weights.items())] if weights else []
        result = program("--predict", merged, "--model-file", MODEL, "--output", prefix, *extra)
        assert result.returncode == 0, result.stdout
        assert "Program clock (--clock-scope program)" in result.stdout
        total = {c: sum(weights.get(k, 1.0) * min(p.energy_j for p in python[k][c]) for k in kernels) for c in clocks}
        expected = min(clocks, key=total.get)
        rows = counter_table.read_rows(prefix + "_predicted.csv")
        best = [r for r in rows if r["choice"] == "best"]
        assert len(best) == len(kernels)
        assert {float(r["tune_clock_mhz"]) for r in best} == {expected}
        for r in best:
            at = min(python[r["kernel"]][expected], key=lambda p: p.energy_j)
            assert r["configuration"] == at.label
        own = [r for r in rows if r["kernel_scope_choice"] == "best"]
        assert len(own) == len(kernels)
        program_rows = counter_table.read_rows(prefix + "_predicted_program.csv")
        assert [float(r["clock_mhz"]) for r in program_rows if r["choice"] == "best"] == [expected]
        for r in program_rows:
            assert float(r["predicted_j"]) == pytest.approx(total[float(r["clock_mhz"])], rel=1e-9)
        # the Python predictor chooses the same clock and configurations
        python_run = tool("energy_predictor.py", "--model", MODEL, "--csv", merged, *extra)
        assert python_run.returncode == 0, python_run.stdout
        assert f"{expected:6.0f} MHz" in [line.split(" MHz")[0] + " MHz" for line in python_run.stdout.splitlines()
                                           if "[use]" in line and " MHz " in line][0]
        uses = [line.split("use: ", 1)[1] for line in python_run.stdout.splitlines() if line.strip().startswith("use: ")]
        assert sorted(uses) == sorted(f"{r['configuration']} @ {expected:.0f} MHz" for r in best)


@needs_binary
def test_program_weights_option_checks(tmp_path):
    merged = merged_two_clocks(tmp_path)
    for value, message in (("gemm", "NAME=COUNT"), ("gemm=0", "above 0"), ("=2", "NAME=COUNT")):
        result = program("--predict", merged, "--model-file", MODEL, "--output", str(tmp_path / "x"),
                         "--program-weights", value)
        assert result.returncode != 0 and message in result.stdout, result.stdout
    result = program("--predict", merged, "--model-file", MODEL, "--output", str(tmp_path / "y"),
                     "--program-weights", "nosuchkernel=3")
    assert result.returncode == 0 and "nosuchkernel, which is not among the kernels" in result.stdout


def test_computation_is_its_launches_plus_the_gap(tmp_path, validation, cpp_harness):
    """PredictComputation: every launch priced as by Predict (times its count), plus the time between the launches at the
    baseline less the measured gap power: all of it when the GPU stays awake, the part above idle, or none."""
    kernels = list(validation)
    (_, ca, sa, ta, _), (_, cb, sb, _, _) = validation[kernels[0]][0], validation[kernels[1]][0]
    files = [write_counters(tmp_path / f"{name}.txt", c) for name, c in (("a", ca), ("b", cb))]
    busy = sa + 3 * sb
    wall = busy + 0.004
    out = subprocess.run([cpp_harness, "computation", MODEL] + files + [repr(sa), repr(sb), repr(ta), repr(wall), "5.0"],
                         stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split("\n")
    rows = [[float(x) for x in line.split()] for line in out if line.strip()]
    (awake, idle, dynamic) = rows
    for energy, launches, gap, busy_s, kernel_s, dyn, dyn_sum, gap_w in rows:
        assert busy_s == pytest.approx(busy, rel=1e-12) and kernel_s == pytest.approx(wall, rel=1e-12)
        assert dyn == pytest.approx(dyn_sum, rel=1e-12)
        assert energy == pytest.approx(launches + gap, rel=1e-12)
    assert awake[2] == pytest.approx(awake[7] * 0.004, rel=1e-9)
    assert 0.0 < idle[2] < awake[2] and dynamic[2] == 0.0
    assert dynamic[0] == pytest.approx(dynamic[5], rel=1e-12)


@needs_binary
def test_validate_refuses_computations():
    result = program("--validate", "bicgcomp")
    assert result.returncode != 0 and "computations" in result.stdout, result.stdout


def configuration_model(harness, ranks, observations, length=1.0, cap=1e9, offset=None, truth=None, searches=0):
    """The harness's configuration_model mode: predictions (mean, sd of the logarithm); the next candidate, the next one with the
    offsets, the next one when the first is skipped, the next one for an improvement beyond 0.3; the steps of each search."""
    ones = [1.0] * ranks.shape[1]
    lines = [f"{length} {cap} {len(ranks)} {ranks.shape[1]} {len(observations)} {searches}"]
    lines += [" ".join(f"{v:.9g}" for v in column) for column in ranks]
    lines += [f"{c} {v!r}" for c, v in observations]
    lines += [" ".join(repr(float(v)) for v in (ones if values is None else values)) for values in (offset, truth)]
    out = subprocess.run([harness, "configuration_model"], input="\n".join(lines) + "\n", stdout=subprocess.PIPE,
                         universal_newlines=True, check=True).stdout.split("\n")
    predictions = np.array([[float(v) for v in line.split()] for line in out[:ranks.shape[1]]])
    return predictions, [int(v) for v in out[ranks.shape[1]].split()[:4]], [int(v) for v in out[ranks.shape[1] + 1:] if v]


def grid_ranks(*levels):
    """Every combination of parameters with these numbers of values, as ranks in 0..1 (one row per parameter)."""
    grid = np.array(np.meshgrid(*[np.arange(n) / (n - 1) for n in levels], indexing="ij"))
    return grid.reshape(len(levels), -1)


@pytest.mark.parametrize("length, cap", [(1.0, 1.5), (2.0, 1e9)])
def test_configuration_model_is_the_gaussian_process(cpp_harness, length, cap):
    """ConfigurationModel grows its solution by one observation at a time; solved directly it must give the same mean, sd and
    choices: of the lowest value, of the lowest value + offset (a known time, from which some candidates are left out), and of a
    value lower by more than 0.3 (exploring). Values above the lowest one x cap count as that, a failed configuration as the
    highest."""
    ranks = grid_ranks(4, 5, 3, 2)
    count = ranks.shape[1]
    generator = np.random.default_rng(5)
    observed = generator.permutation(count)[:25]
    values = np.exp(generator.normal(-5.0, 0.6, 25))
    given = [(int(c), float(v)) for c, v in zip(observed, values)]
    given[10] = (given[10][0], float("inf"))
    seen = np.log(np.where(np.arange(25) == 10, np.inf, values))
    logs = np.minimum(seen, min(np.delete(seen, 10).max(), seen.min() + math.log(cap)))
    offset = generator.normal(0.0, 0.8, count)
    offset[[c for c in range(0, count, 7) if c not in observed]] = np.inf
    predictions, chosen, _ = configuration_model(cpp_harness, ranks, given, length, cap, offset)

    difference = np.abs(ranks[:, :, None] - ranks[:, None, :])
    k = np.exp(-np.where(difference > 0, 0.5 + 0.5 * difference, 0.0).sum(axis=0) / length)
    centre, spread = logs.mean(), logs.std()
    solved = np.linalg.solve(k[np.ix_(observed, observed)] + 1e-4 * np.eye(25),
                             np.column_stack([(logs - centre) / spread, k[observed]]))
    mean = centre + spread * k[:, observed] @ solved[:, 0]
    sd = spread * np.sqrt(np.maximum(1.0 - np.einsum("ij,ji->i", k[:, observed], solved[:, 1:]), 1e-12))
    assert predictions[:, 0] == pytest.approx(mean, abs=2e-4)
    assert predictions[:, 1] == pytest.approx(sd, abs=1e-3)

    none = np.zeros(count)
    for choice, shift, skipped, beyond in zip(chosen, (none, offset, none, none), ([], [], chosen[:1], []), (0.0, 0.0, 0.0, 0.3)):
        gain = (seen + shift[observed]).min() - beyond - mean - shift
        expected = np.array([g * 0.5 * math.erfc(-g / s / math.sqrt(2)) + s * math.exp(-0.5 * (g / s) ** 2) / math.sqrt(2 * math.pi)
                             if math.isfinite(g) else -1.0 for g, s in zip(gain, sd)])
        expected[[*observed, *skipped]] = -1.0
        assert expected[choice] == pytest.approx(expected.max(), rel=2e-3)


def test_configuration_model_finds_the_lowest_value(cpp_harness):
    """2,160 configurations whose parameters interact: ten searches find the fastest one within 120 of them (at random: 1,080)."""
    ranks = grid_ranks(6, 6, 5, 4, 3)
    a, b, c, d, e = ranks
    times = 0.003 * np.exp(1.2 * np.abs(a - 0.6) + 1.5 * np.abs(b - a) + 0.8 * (c - 0.25) ** 2 + 0.5 * d * e + 0.3 * (1 - d))
    _, _, steps = configuration_model(cpp_harness, ranks, [], cap=1.5, truth=times, searches=10)
    assert len(steps) == 10 and np.median(steps) <= 80 and max(steps) <= 120, steps


def test_parameter_ranks(cpp_harness):
    """Numbers in their order, text alphabetically, parameters with one value left out."""
    out = subprocess.run([cpp_harness, "parameter_ranks"], stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split("\n")
    assert [line.split() for line in out if line] == [["1", "0", "0.5"], ["0", "1", "0"], ["0.5", "1", "0"]]


@needs_binary
@pytest.mark.parametrize("arguments, message", [
    (["--tune", "gemm", "--model-file", MODEL, "--tune-search", "genetic"], "--tune-search must be one of"),
    (["--tune", "gemm", "--model-file", MODEL, "--prune", "none"], "--prune must be one of"),
])
def test_search_options_are_checked(arguments, message):
    result = program(*arguments)
    assert result.returncode != 0 and message in result.stdout, result.stdout


@needs_binary
def test_tune_defaults_are_the_large_space_recipe():
    """--tune times up to 300 configurations (a smaller space whole) and profiles at most 50 (2026-12-03). Since 2026-12-17 a
    model of the results so far picks both."""
    text = " ".join(program("--help").stdout.split())
    assert "configurations timed per kernel (default 300, or the whole space when it is smaller)" in text
    assert "picks its --validate-configs configurations: model (default;" in text
    assert "which configurations the --counter-budget goes to: guided (default)" in text
    assert "at most N configurations per kernel (default 50; 0: no limit)" in text


@needs_binary
@pytest.mark.parametrize("kernels", ["bicg,bicgcomp", "reduction,sortcomp", "sortreduce,sortcomp"])
def test_tune_refuses_kernels_that_share_a_name(kernels):
    result = program("--tune", kernels, "--model-file", MODEL)
    assert result.returncode != 0 and "one definition per name" in result.stdout, result.stdout


@needs_binary
def test_cpp_program_tradeoff_selects_a_point_of_the_whole_program(tmp_path):
    """--clock-scope program: the trade-off table spans the whole program's front; --max-slowdown limits the program's
    total time against its fastest point, --objective edp takes the lowest sum of energies x sum of times."""
    merged = merged_two_clocks(tmp_path)

    def run(*extra):
        prefix = str(tmp_path / f"t{len(os.listdir(str(tmp_path)))}")
        result = program("--predict", merged, "--model-file", MODEL, "--output", prefix, *extra)
        assert result.returncode == 0, result.stdout
        rows = counter_table.read_rows(prefix + "_predicted.csv")
        best = [r for r in rows if r["choice"] == "best"]
        assert len({float(r["tune_clock_mhz"]) for r in best}) == 1
        return result.stdout, rows, (sum(float(r["predicted_j"]) for r in best), sum(float(r["kernel_s"]) for r in best))

    out, rows, lowest = run()
    assert "Trade-off for the whole program" in out
    assert [line for line in out.splitlines() if "[use]" in line and "lowest energy" in line]
    clocks = sorted({float(r["tune_clock_mhz"]) for r in rows if r["predicted_j"]})
    kernels = sorted({r["kernel"] for r in rows})
    fastest_s = min(sum(min(float(r["kernel_s"]) for r in rows if r["kernel"] == k and float(r["tune_clock_mhz"]) == c
                            and r["predicted_j"]) for k in kernels) for c in clocks)

    _, _, at_zero = run("--max-slowdown", "0")
    assert at_zero[1] == pytest.approx(fastest_s, rel=1e-9)
    _, _, any_slowdown = run("--max-slowdown", "1000")
    assert any_slowdown == pytest.approx(lowest, rel=1e-12)
    _, _, five = run("--max-slowdown", "5")
    assert five[1] <= 1.05 * fastest_s * (1 + 1e-12)
    assert five[0] <= at_zero[0] * (1 + 1e-12) and five[0] >= lowest[0] * (1 - 1e-12)
    _, _, balanced = run("--objective", "edp")
    assert balanced[0] * balanced[1] <= min(lowest[0] * lowest[1], at_zero[0] * at_zero[1]) * (1 + 1e-12)


def memory_clocked_model(tmp_path):
    """The shipped model plus an entry at memory clock 5001 MHz (SM 1200 MHz): DRAM cheaper, a lower baseline."""
    with open(MODEL) as file:
        data = json.load(file)
    data["clocks"]["1200@5001"] = {"sm_clock_mhz": 1200.0, "memory_clock_mhz": 5001.0,
                                   "scales": {"SM": 1.01, "L2": 0.98, "DRAM": 0.8},
                                   "baseline": {"mean_w": 70.0, "mean_temperature_c": 60.0, "slope_w_per_c": 0.3}}
    path = tmp_path / "memory.model.json"
    path.write_text(json.dumps(data))
    return str(path), data


def rows_at(tmp_path, sm_mhz, memory_mhz, name):
    """CURRENT_VALIDATION with every row's SM and memory clock replaced."""
    with open(CURRENT_VALIDATION) as file:
        reader = csv.DictReader(file)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        row["sm_clock_mhz"], row["memory_clock_mhz"] = str(sm_mhz), str(memory_mhz)
    path = tmp_path / f"{name}_validation.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def test_memory_clock_entries_and_interpolation_in_python():
    """A clock between two entries is priced in between; an entry at another memory clock is used at its SM clock and
    combined with the SM clock's prices at another; an unknown memory clock warns."""
    model = energy_predictor.Model.load(MODEL)
    scales_1350, _, _ = model._sm_point(1350.0)
    scales_1500, _, _ = model._sm_point(1500.0)
    middle, _, priced = model._sm_point(1425.0)
    assert priced and middle["SM"] == pytest.approx((scales_1350["SM"] + scales_1500["SM"]) / 2)
    assert model._sm_point(1203.0)[0] is model._sm_point(1200.0)[0]  # within 1 %: the entry itself

    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path, data = memory_clocked_model(pathlib.Path(directory))
        clocked = energy_predictor.Model.load(path)
    entry = data["clocks"]["1200@5001"]
    scales, baseline, _, memory = clocked._pricing(1200.0, 5001.0)
    assert memory == 5001.0 and scales == {k: float(v) for k, v in entry["scales"].items()}
    scales, baseline, _, memory = clocked._pricing(1650.0, 5001.0)
    at_1650, base_1650, _ = clocked._sm_point(1650.0)
    assert scales["DRAM"] == pytest.approx(at_1650["DRAM"] * 0.8) and scales["SM"] == pytest.approx(at_1650["SM"] * 1.01)
    own = clocked.baseline
    shift = 70.0 - (float(own["mean_w"]) + float(own["slope_w_per_c"]) * (60.0 - float(own["mean_temperature_c"])))
    assert baseline["mean_w"] == pytest.approx(base_1650["mean_w"] + shift)
    (_, row, seconds, temperature, _), = list(energy_predictor.from_validation_csv(CURRENT_VALIDATION).values())[0][:1]
    warned = clocked.predict(row, seconds, temperature, 1200.0, strict=False, memory_clock_mhz=9751.0)
    assert any("memory clock 9751 MHz has no entry" in w for w in warned.warnings)
    assert warned.priced_memory_clock_mhz is None
    slow = clocked.predict(row, seconds, temperature, 1200.0, strict=False, memory_clock_mhz=5001.0)
    fast = clocked.predict(row, seconds, temperature, 1200.0, strict=False, memory_clock_mhz=9501.0)
    assert slow.priced_memory_clock_mhz == 5001.0 and fast.priced_memory_clock_mhz == 9501.0
    # at two memory clocks the baselines are independent, as at two SM clocks
    assert clocked.pair_sd(slow, fast) > clocked.pair_sd(slow, fast._replace(priced_memory_clock_mhz=5001.0))


@needs_binary
def test_cpp_prices_memory_clocks_and_interpolates_like_python(tmp_path):
    path, _ = memory_clocked_model(tmp_path)
    python = energy_predictor.Model.load(path)
    for sm, memory in ((1200, 5001), (1650, 5001), (1425, 9501), (1200, 9751)):
        source = rows_at(tmp_path, sm, memory, f"M{sm}_{memory}")
        prefix = str(tmp_path / f"cpp{sm}_{memory}")
        result = program("--predict", source, "--model-file", path, "--output", prefix, "--lenient")
        assert result.returncode == 0, result.stdout
        if memory == 9751:
            assert "memory clock 9751 MHz has no entry" in result.stdout
        cpp = {(r["kernel"], r["configuration"]): float(r["predicted_j"])
               for r in counter_table.read_rows(prefix + "_predicted.csv") if r["predicted_j"]}
        expected = {(kernel, label): python.predict(row, seconds, temperature, clock, label, strict=False, group=kernel).energy_j
                    for kernel, configurations in energy_predictor.from_validation_csv(source).items()
                    for label, row, seconds, temperature, clock in configurations}
        assert cpp and set(cpp) == set(expected)
        for key, value in cpp.items():
            assert value == pytest.approx(expected[key], rel=1e-9), (sm, memory, key)


@needs_binary
def test_predict_chooses_one_memory_clock_for_the_program(tmp_path):
    """Runs merged from two memory clocks are (configuration, point) pairs; the program's point is the lowest sum, the same
    in C++ and Python, and every kernel's choice is at it."""
    path, _ = memory_clocked_model(tmp_path)
    fast = rows_at(tmp_path, 1200, 9501, "Fast")
    slow = rows_at(tmp_path, 1200, 5001, "Slow")
    merged = tmp_path / "Both_validation.csv"
    with open(fast) as first, open(slow) as second:
        merged.write_text(first.read() + "".join(second.read().splitlines(True)[1:]))
    prefix = str(tmp_path / "cpp")
    result = program("--predict", str(merged), "--model-file", path, "--output", prefix, "--lenient")
    assert result.returncode == 0, result.stdout
    assert "1200 MHz, memory 5001 MHz" in result.stdout and "1200 MHz, memory 9501 MHz" in result.stdout
    rows = counter_table.read_rows(prefix + "_predicted.csv")
    best = [r for r in rows if r["choice"] == "best"]
    assert len({r["tune_memory_clock_mhz"] for r in best}) == 1
    python = energy_predictor.Model.load(path)
    sums = collections.defaultdict(float)
    for source, memory in ((fast, 9501.0), (slow, 5001.0)):
        for kernel, configurations in energy_predictor.from_validation_csv(source).items():
            sums[memory] += min(python.predict(c, s, t, f, l, strict=False).energy_j for l, c, s, t, f in configurations)
    assert float(best[0]["tune_memory_clock_mhz"]) == min(sums, key=sums.get)
    python_run = tool("energy_predictor.py", "--model", path, "--csv", str(merged), "--lenient")
    use = [line for line in python_run.stdout.splitlines() if "[use]" in line][0]
    assert f"memory {min(sums, key=sums.get):.0f} MHz" in use


def test_window_kernel_time(cpp_harness):
    """2026-12-05: the kernel's time in a power window (free or capped clock) is KTT's duration there less 25 us; a
    launch that was host-bound in its burst keeps the burst time unless it outlasts the host's part."""
    out = subprocess.run([cpp_harness, "window_time"], stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split("\n")
    long_capped, long_same, short, short_slowed, no_window, no_burst = map(float, out[0].split())
    assert long_capped == pytest.approx(0.074985, abs=1e-6)      # KTT 75.01 ms: the kernel ran 74.99 ms, not 65.7
    assert long_same == pytest.approx(0.044005, abs=1e-6)        # at the same clock: KTT less 25 us = the burst
    assert short == pytest.approx(0.1e-3, abs=1e-9)              # behind KTT's hook: the burst time
    assert short_slowed == pytest.approx(1.175e-3, abs=1e-9)     # past the hook: the window's
    assert no_window == pytest.approx(0.01)
    assert no_burst == pytest.approx(0.575e-3)
    # 2026-12-16: a profiled launch that ran slower than the launches measured does not stretch their time
    assert list(map(float, out[1].split())) == pytest.approx([0.0179, 0.0179, 0.0179])
    assert out[2] == "00100"                                       # 2 % tolerance; NaN never moves


def test_row_power_limit_clamps(model, validation):
    """2026-12-05: a row's own power limit (a --tune-power-limits point) clamps the prediction like the GPU's limit."""
    kernel, configurations = next(iter(validation.items()))
    label, row, seconds, temperature, clock = configurations[0]
    free = model.predict(row, seconds, temperature, clock, label, strict=False, group=kernel)
    watts = free.energy_j / seconds
    low = model.predict(row, seconds, temperature, clock, label, strict=False, group=kernel, power_limit_w=0.8 * watts)
    high = model.predict(row, seconds, temperature, clock, label, strict=False, group=kernel, power_limit_w=1.2 * watts)
    assert low.clamped and low.energy_j == pytest.approx(0.8 * watts * seconds, rel=1e-6)
    assert not high.clamped and high.energy_j == pytest.approx(free.energy_j)


def test_predict_caps_clock_and_time(model, validation):
    """2026-12-05: tools/predict_caps.py: the time fit, and the clock a power limit allows (highest with power <= limit)."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import predict_caps
    a, b = predict_caps.time_fit([900.0, 1200.0, 1800.0], [0.002 + 1.0 / f for f in (900.0, 1200.0, 1800.0)])
    assert a == pytest.approx(0.002, rel=1e-6) and b == pytest.approx(1e-3, rel=1e-6)
    kernel, configurations = next(iter(validation.items()))
    label, row, seconds, temperature, clock = configurations[0]
    a, b = 0.2 * seconds, 0.8 * seconds * clock / 1000.0
    free = predict_caps.predict_cap(model, row, a, b, 1e6, 1935.0, temperature)
    assert free[0] == pytest.approx(1935.0, abs=predict_caps.GRID_STEP_MHZ)
    capped = predict_caps.predict_cap(model, row, a, b, 0.9 * free[3], 1935.0, temperature)
    assert capped[0] < free[0] and capped[3] <= 0.9 * free[3] + 1e-9 and capped[1] > free[1]


@needs_binary
def test_python_tradeoff_equals_cpp(tmp_path):
    """2026-12-05: the Python predictor prints the program's trade-off table as the C++ --predict does."""
    rows, fields = [], []
    for path in (CURRENT_VALIDATION, os.path.join(DATA, "clock", "Clk1350_Val_validation.csv")):
        reader = csv.DictReader(open(path))
        fields += [f for f in reader.fieldnames if f not in fields]
        rows += list(reader)
    fixed = fields[:fields.index("note") + 1]
    merged = tmp_path / "merged_validation.csv"
    with open(merged, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fixed + [f for f in fields if f not in fixed], restval="")
        writer.writeheader()
        writer.writerows(rows)
    cpp = program("--predict", str(merged), "--model-file", MODEL, "--output", str(tmp_path / "cpp")).stdout
    python = subprocess.run([sys.executable, os.path.join(TOOLS, "energy_predictor.py"), "--model", MODEL, "--csv",
                             str(merged)], stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout

    def table(text):
        lines = text[text.index("Trade-off for the whole program"):].splitlines()
        out = []
        for line in lines[1:]:
            numbers = re.findall(r"(-?[\d.]+)%?", line.split("MHz")[-1])
            if line.strip().startswith(("fastest", "at most", "balanced", "lowest")):
                out.append([float(x) for x in numbers[:4]])
        return out

    assert len(table(cpp)) == 7 and table(cpp) == table(python)


def test_per_clock_extrapolation_wander_interclock_and_subsystem_corr_parity(tmp_path, model, validation, cpp_harness):
    kernels = list(validation)
    (_, ca, sa, ta, _), (_, cb, sb, tb, _) = validation[kernels[0]][0], validation[kernels[1]][-1]
    wander = dict(ca, sm_clock_min_mhz="1550", sm_clock_max_mhz="1950")
    p1800 = model.predict(ca, sa, ta, 1800.0, strict=False, group="k")
    p1950 = model.predict(ca, sa, ta, 1950.0, strict=False, group="k")
    pwander = model.predict(wander, sa, ta, 1750.0, strict=False, group="k")
    psame = model.predict(ca, sa, ta, 1200.0, strict=False, group="k")
    pdiff_mix = model.predict(cb, sb, tb, 1200.0, strict=False, group="k")
    pdiff_grp = model.predict(cb, sb, tb, 1200.0, strict=False, group="k2")

    assert p1800.relative_sd == pytest.approx(model.data["clocks"]["1800"]["scores"]["dynamic_relative_sd"], rel=1e-12)
    assert p1950.effective_clock_mhz == pytest.approx(1950.0)
    assert p1950.relative_sd > p1800.relative_sd
    assert pwander.relative_sd > model.predict(ca, sa, ta, 1750.0, strict=False, group="k").relative_sd
    assert model.pair_sd(p1950, psame) > model.pair_sd(p1950._replace(effective_clock_mhz=1200.0), psame)
    # Within same group & clock, subsystem correlation makes same-mix tighter than uncorrelated hypot(ind_a, ind_b)
    uncorr = math.hypot(model.independent_sd(psame, psame), model.independent_sd(psame, psame))
    assert model.pair_sd(psame, psame) < uncorr

    margin810 = energy_predictor.contender_margin(model, 2.0, sm_clock_mhz=1200.0, memory_clock_mhz=810.0)
    margin_all = energy_predictor.contender_margin(model, 2.0, include_memory_clocks=True)
    assert margin810 > energy_predictor.contender_margin(model, 2.0) and margin_all >= margin810
    m_idle = energy_predictor.Model.load(MODEL)
    m_idle.accounting = "above-idle"
    assert energy_predictor.contender_margin(m_idle, 2.0, sm_clock_mhz=1200.0, memory_clock_mhz=810.0) is None
    assert not energy_predictor.pruned_indices(
        m_idle, [sa, 2.0 * sb], [ta, tb], lambda i: (sa, 1.0) if i == 0 else (2.0 * sb, 2.0),
        sm_clock_mhz=1200.0, memory_clock_mhz=810.0,
    )

    files = [write_counters(tmp_path / f"{n}.txt", c) for n, c in (("a", ca), ("b", cb))]
    out = subprocess.run([cpp_harness, "uncertainty_edge", MODEL] + files + [repr(sa), repr(ta), repr(sb), repr(tb)],
                         stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split()
    vals = [float(x) for x in out]
    expected = [
        p1800.relative_sd, p1950.effective_clock_mhz, p1950.relative_sd, pwander.relative_sd,
        model.pair_sd(p1950, psame), model.pair_sd(psame, psame),
        model.pair_sd(psame, pdiff_mix), model.pair_sd(psame, pdiff_grp),
        margin810, margin_all, -1.0, p1800.sd_j, p1950.sd_j,
    ]
    for got, exp in zip(vals, expected):
        assert got == pytest.approx(exp, rel=1e-9)


def test_predict_computation_edge_cases_and_pareto_contenders(tmp_path, model, validation, cpp_harness):
    kernels = list(validation)
    (_, ca, sa, ta, _), (_, cb, sb, _, _) = validation[kernels[0]][0], validation[kernels[1]][0]
    files = [write_counters(tmp_path / f"{n}.txt", c) for n, c in (("a", ca), ("b", cb))]
    out_comp = subprocess.run([cpp_harness, "computation_edge", MODEL] + files + [repr(sa), repr(sb), repr(ta)],
                              stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split()
    full_c, full_w, part_c, part_w, pair_part_other, gap_unm_sd, gap_meas_sd, mixed_e, gap_sd_meas = [float(x) for x in out_comp]
    assert int(full_c) == 1 and full_w == pytest.approx(0.01 / (sa + sb + 0.01), rel=1e-9)
    assert int(part_c) == 0 and full_w < part_w < 1.0
    assert gap_unm_sd > gap_meas_sd
    assert gap_sd_meas == pytest.approx(0.0)
    pa = model.predict(ca, sa, ta, 1200.0, strict=False, group="ga")
    pb_1650 = model.predict(cb, sb, ta, 1650.0, strict=False, group="ga")
    gap_j = (model.baseline_w(ta, 1200.0) - 5.0) * 0.01
    assert mixed_e == pytest.approx(pa.energy_j + pb_1650.energy_j + gap_j, rel=1e-9)
    assert pair_part_other > 0.0

    # KernelScale filters low-dynamic-share outliers and uses geometric mean
    m_scale = energy_predictor.Model.load(MODEL)
    p_base = m_scale.predict(ca, 0.01, ta, 1200.0, strict=False, group="g")
    high = p_base._replace(
        energy_j=11.5, sd_j=0.5, dynamic_j=10.0, baseline_j=1.5, kernel_s=0.01, power_w=1150.0,
        unscaled_dynamic_j=10.0,
    )
    low = p_base._replace(
        energy_j=10.5, sd_j=0.5, dynamic_j=0.5, baseline_j=10.0, kernel_s=0.1, power_w=105.0,
        unscaled_dynamic_j=0.5,
    )
    # 3 high-share points have true ratio 1.21, 1.00, 1.00 (geom=1.0656); low-share point has noisy 5.0 ratio (<15% share)
    sc = m_scale.kernel_scale("g", [high, high, high, low], [12.1, 10.0, 10.0, 2.5])
    assert sc == pytest.approx(1.21 ** (1.0 / 3.0), rel=1e-9)

    # ParetoContenders and slack_z parity between C++ and Python
    p0 = model.predict(ca, sa, ta, 1200.0, strict=False, group="k")
    p1 = p0._replace(kernel_s=0.7 * sa, energy_j=p0.energy_j * 1.06, dynamic_j=p0.dynamic_j * 1.06)
    p2 = p0._replace(kernel_s=0.65 * sa, energy_j=p0.energy_j * 1.04)
    p_off = p2._replace(kernel_s=0.75 * sa, energy_j=p2.energy_j * 1.01)
    plist = [p0, p1, p2, p_off]
    front = energy_predictor.pareto_front(plist)
    pcont = energy_predictor.pareto_contenders(model, plist, front, z=2.0)
    rec_strict = energy_predictor.recommend(model, [p0, p1], objective="time", max_energy_increase=0.05, slack_z=0.0)
    rec_slack = energy_predictor.recommend(model, [p0, p1], objective="time", max_energy_increase=0.05, slack_z=2.0)
    out_rec = subprocess.run([cpp_harness, "recommend_pareto", MODEL, files[0], repr(sa), repr(ta)],
                             stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split()
    assert int(out_rec[0]) == rec_strict.index == 0
    assert int(out_rec[1]) == rec_slack.index == 1
    assert [int(x) for x in out_rec[3:]] == pcont and 3 in pcont
