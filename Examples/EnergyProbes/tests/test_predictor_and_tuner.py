"""Tests for `energy_predictor.py`, `EnergyModel.cpp`, `EnergyTuner.cpp`, `MinimalTuner.cpp`, and C++/Python parity."""

import collections
import contextlib
import copy
import csv
import io
import json
import math
import os
import subprocess
import sys

import pytest

import counter_table
import energy_events
import energy_model as m
import energy_predictor
from conftest import (
    BINARY,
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
                  os.path.join(DATA, "clock", "Clk1350_Val_validation.csv") + "," + VALIDATION, "--lenient")
    assert "added clocks: 1350 MHz" in result.stdout
    assert " @ 1350 MHz" in result.stdout and " @ 1200 MHz" in result.stdout


def test_pair_sd_and_margin_across_clocks_in_both_predictors(tmp_path, validation, cpp_harness):
    path, _ = clocked_model(tmp_path, baseline={"mean_w": 100.0, "mean_temperature_c": 66.0, "slope_w_per_c": 0.5})
    clocked = energy_predictor.Model.load(path)
    (_, ra, sa, ta, _), (_, rb, sb, tb, _) = list(validation.values())[0][:2]
    a = clocked.predict(ra, sa, ta, 1200, strict=False)
    b = clocked.predict(rb, sb, tb, 1350, strict=False)
    b_same = clocked.predict(rb, sb, tb, 1200, strict=False)
    baseline = float(clocked.uncertainty.get("baseline_sd_w", 0.0))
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
    assert len(rows) == len(python) == 212
    for row in rows:
        p = python[(row["kernel"], row["configuration"])]
        assert float(row["predicted_j"]) == pytest.approx(p.energy_j, rel=1e-9)
        assert float(row["predicted_sd_j"]) == pytest.approx(p.sd_j, rel=1e-9)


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
    result = program("--predict", str(merged), "--model-file", MODEL, "--output", prefix)
    assert result.returncode == 0, result.stdout
    assert "(configuration, clock) pairs predicted" in result.stdout
    assert "best configuration at each clock" in result.stdout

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
    assert len({float(r["tune_clock_mhz"]) for r in rows if r["choice"] == "best"}) == 2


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
    """--tune times up to 300 configurations by MCMC (a smaller space whole) and profiles at most 50 (2026-12-03)."""
    text = " ".join(program("--help").stdout.split())
    assert "configurations timed per kernel (default 300, or the whole space when it is smaller)" in text
    assert "picks its --validate-configs configurations: mcmc (default;" in text
    assert "per kernel, fastest first (default 50; 0: no limit)" in text


@needs_binary
@pytest.mark.parametrize("kernels", ["bicg,bicgcomp", "reduction,sortcomp", "sortreduce,sortcomp"])
def test_tune_refuses_kernels_that_share_a_name(kernels):
    result = program("--tune", kernels, "--model-file", MODEL)
    assert result.returncode != 0 and "one definition per name" in result.stdout, result.stdout
