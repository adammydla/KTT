"""Tests for NNLS fitting, model building, `check_model.py`, multi-clock scaling, breakdowns, and opcodes."""

import collections
import contextlib
import copy
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import counter_table
import energy_breakdown
import energy_diagnose
import energy_model as m
import energy_predictor
from conftest import (
    ADA,
    ADA_MODEL,
    ADA_VALIDATION,
    APP_MODEL,
    BLACKWELL,
    BLACKWELL_MODEL,
    BLACKWELL_NINE,
    BLACKWELL_VALIDATION,
    CALIBRATION_RUN,
    DATA,
    MODEL,
    MODEL_68718EA4,
    NEW_GPU_RUNS,
    PREVIOUS_MODEL,
    PREVIOUS_RUNS,
    REFERENCE_ADDED,
    REFERENCE_COUNTERS,
    REFERENCE_POOL,
    REFERENCE_POWER,
    REFERENCE_RUNS,
    TOOLS,
    TURING,
    TURING_MODEL,
    VALIDATION,
    clocked_model,
    edited_rows,
    edited_run,
    quick_rows_of,
    tool,
)


def test_the_model_file_is_what_the_reference_runs_give(tmp_path, model):
    output = tmp_path / "rebuilt.model.json"
    result = tool("build_model.py", *REFERENCE_RUNS, "--calibration", REFERENCE_POOL, "--fit-kernels", REFERENCE_POOL,
                  "--application", APP_MODEL, "--output", str(output))
    rebuilt = energy_predictor.Model.load(str(output))
    for name, energy in model.pj.items():
        assert rebuilt.pj[name] == pytest.approx(energy, rel=1e-6, abs=1e-6), name
    assert rebuilt.baseline == model.baseline
    assert rebuilt.required == model.required
    assert rebuilt.uncertainty["dynamic_relative_sd"] == pytest.approx(model.uncertainty["dynamic_relative_sd"], rel=1e-6)
    assert model.uncertainty["baseline_between_run_sd_w"] > 0
    assert rebuilt.uncertainty["baseline_between_run_sd_w"] == pytest.approx(
        model.uncertainty["baseline_between_run_sd_w"], rel=1e-6
    )
    assert rebuilt.data["fit"]["kernels"]["configurations"] == 6029 and len(rebuilt.data["fit"]["kernels"]["names"]) == 23
    assert "leave one kernel out" in result.stdout
    assert model.uncertainty["dynamic_relative_sd"] == pytest.approx(0.050, abs=0.001)
    assert model.uncertainty["dynamic_bias_sd_between_kernels"] == pytest.approx(0.066, abs=0.001)
    assert sorted(model.clocks) == [900.0, 1350.0, 1500.0, 1650.0, 1800.0]
    with open(APP_MODEL) as file:
        assert model.data["application"] == json.load(file) == rebuilt.data["application"]
    assert len(model.data["opcode_table"]["opcodes"]) == 19
    assert model.data["opcode_table"]["model_pipe_pj"]["inst fma (fp32, imad)"] == pytest.approx(
        model.pj["inst fma (fp32, imad)"]
    )
    assert len(rebuilt.data["probes"]) == len(model.data["probes"]) == 196
    reuse = [p for p in model.data["probes"] if p["label"] in m.REUSE_PROBES]
    assert len(reuse) == 4 and model.pj["inst fma (fp32, imad)"] == pytest.approx(286, abs=1)
    assert model.pj["DRAM row walk ns"] == pytest.approx(6324, abs=100)
    assert model.pj["L2 sector miss request"] == 0.0
    rows = {p["label"]: p["model_pj_per_access"] / p["pj_per_access"] - 1
            for p in model.data["probes"] if "rows-w" in p["label"]}
    assert len(rows) == 6 and max(abs(e) for e in rows.values()) < 0.05
    assert "ordered right" in result.stdout
    previous = energy_predictor.Model.load(MODEL_68718EA4)
    assert rebuilt.baseline == previous.baseline
    before = {p["label"]: p["pj_per_access"] for p in previous.data["probes"]}
    after = {p["label"]: p["pj_per_access"] for p in rebuilt.data["probes"]}
    assert set(before) < set(after) and all(after[label] == pytest.approx(e, rel=1e-12) for label, e in before.items())
    assert rebuilt.pj["L1 read wavefront"] == pytest.approx(121, abs=6)
    assert len(output.read_text().splitlines()) < 700


def test_joint_fit_helps_kernels_it_has_not_seen():
    with contextlib.redirect_stdout(io.StringIO()):
        probes, table = m.probe_table([os.path.join(DATA, r) for r in REFERENCE_POWER.split(",")],
                                      [os.path.join(DATA, r) for r in REFERENCE_COUNTERS.split(",")],
                                      added=[os.path.join(DATA, r) for r in REFERENCE_ADDED.split(",")])
        pool = {run: m.at_model_clock(m.load_validation(os.path.join(DATA, run), table), table.get("sm_clock_mhz"))[0]
                for run in REFERENCE_POOL.split(",")}
    kernels = m.kernel_matrix(pool)
    alone, fitted_alone, _ = m.fit(probes)
    left_out = m.leave_kernels_out(probes, kernels)

    def mean_error(prices_of):
        per_kernel = collections.defaultdict(list)
        for rows in pool.values():
            for row, result in zip(rows, m.predict(rows, alone, per_kernel=prices_of)):
                per_kernel[row["kernel"]].append(abs(result[4] / result[3] - 1))
        return sum(sum(v) / len(v) for v in per_kernel.values()) / len(per_kernel)

    assert mean_error({}) == pytest.approx(0.0341, abs=0.0005)
    assert mean_error(left_out) == pytest.approx(0.0273, abs=0.0005)
    joint, fitted_joint, _ = m.fit(probes, kernels)
    energies = [p.energy for p in probes]
    median = lambda f: sorted(abs(a / b - 1) for a, b in zip(f, energies))[len(energies) // 2]  # noqa: E731
    assert median(fitted_alone) == pytest.approx(0.041, abs=0.002)
    assert median(fitted_joint) == pytest.approx(0.047, abs=0.002)
    assert joint["inst tex"] == alone["inst tex"] == 0


def test_build_model_refuses_an_application_model_of_another_gpu(tmp_path):
    result = tool("build_model.py", "--power", "Probes,Lanes", "--counters", "Profile,LanesProfile", "--application",
                  APP_MODEL, "--output", str(tmp_path / "x.model.json"), cwd=TURING, check=False)
    assert result.returncode != 0 and "made on NVIDIA GeForce RTX 3090" in result.stdout


def rebuilt_equals(output, shipped_path):
    shipped, rebuilt = energy_predictor.Model.load(shipped_path), energy_predictor.Model.load(str(output))
    for name, energy in shipped.pj.items():
        assert rebuilt.pj[name] == pytest.approx(energy, rel=1e-6, abs=1e-6), name
    for key in ("dynamic_relative_sd", "baseline_between_run_sd_w"):
        assert shipped.uncertainty[key] > 0
        assert rebuilt.uncertainty[key] == pytest.approx(shipped.uncertainty[key], rel=1e-6)
    return shipped


def test_rtx2080ti_model_file_is_what_its_runs_give(tmp_path):
    output = tmp_path / "rebuilt.model.json"
    result = tool("build_model.py", *NEW_GPU_RUNS, "--calibration", "Validation,Validation2", "--fit-kernels",
                  "Validation,Validation2", "--output", str(output), cwd=TURING)
    shipped = rebuilt_equals(output, TURING_MODEL)
    assert shipped.device["compute_capability"] == "7.5" and len(shipped.data["probes"]) == 196
    assert shipped.uncertainty["dynamic_relative_sd"] == pytest.approx(0.077, abs=0.002)
    assert sorted(shipped.clocks) == [900.0, 1050.0, 1350.0, 1500.0, 1650.0, 1800.0]
    assert 0.1 <= shipped.data["clocks"]["900"]["scales"]["SM"] <= 1.0 + 1e-9
    for entry in shipped.data["clocks"].values():
        assert 0.95 - 1e-9 <= entry["scales"]["DRAM"] <= 1.05 + 1e-9
    for clock in ("900", "1350", "1500", "1650"):
        assert abs(shipped.data["clocks"][clock]["scores"]["dynamic_bias"]) < 0.021, clock
    assert shipped.data["events"]["inst tensor imma"]["status"] == "as inst tensor"
    assert shipped.pj["inst tensor imma"] == shipped.pj["inst tensor"] > 0
    assert "inst tensor imma" not in shipped.unpriced
    assert "priced as inst tensor" in result.stdout


def test_rtx4060ti_model_file_is_what_its_runs_give(tmp_path):
    output = tmp_path / "rebuilt.model.json"
    tool("build_model.py", *NEW_GPU_RUNS, "--calibration", ADA_VALIDATION, "--fit-kernels", ADA_VALIDATION, "--output",
         str(output), cwd=ADA)
    shipped = rebuilt_equals(output, ADA_MODEL)
    assert shipped.device["compute_capability"] == "8.9" and len(shipped.data["probes"]) == 197
    assert shipped.uncertainty["dynamic_relative_sd"] == pytest.approx(0.064, abs=0.002)
    assert shipped.uncertainty["calibration"]["regret_mean"] < 0.01
    assert shipped.data["events"]["const L1 miss"]["status"] == "no probe" and not shipped.clocks


def test_a_borrowed_models_bias_is_measured_on_a_few_kernels(tmp_path):
    """The RTX 3090's model on the RTX 5050: a quick run, and 8 configurations of each of its 9 validation kernels (72 in all)."""
    for run in ("Validation", "ValidationRed"):
        seen = collections.Counter()
        with open(os.path.join(BLACKWELL, run + "_validation.csv")) as file, open(tmp_path / f"Few{run}_validation.csv", "w", newline="") as out:
            reader = csv.DictReader(file)
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row["valid"] == "1" and seen[row["kernel"]] < 8:
                    seen[row["kernel"]] += 1
                    writer.writerow(row)
    written = {}
    few = ",".join(str(tmp_path / f"Few{run}") for run in ("Validation", "ValidationRed"))
    for name, extra in (("plain", ()), ("kernels", ("--kernels", few))):
        path = str(tmp_path / f"{name}.model.json")
        result = tool("check_model.py", "--model", MODEL, "--run", "Quick", "--other-gpu", "NVIDIA GeForce RTX 5050", *extra, "--write", path,
                      cwd=BLACKWELL)
        written[name] = energy_predictor.Model.load(path), result.stdout
        # the RTX 3090's baselines at other clocks, idle powers and opcode prices say nothing about another GPU
        assert not {"clocks", "application", "opcode_table"} & set(written[name][0].data)
        assert "not carried over, NVIDIA GeForce RTX 3090's own: clocks, application, opcode_table" in result.stdout
    plain, measured = written["plain"][0], written["kernels"][0]
    assert plain.kernel_correction == 1.0 and plain.uncertainty["assumed"] and "--kernels measures it" in written["plain"][1]
    assert measured.kernel_correction == pytest.approx(1.37, abs=0.02) and not measured.uncertainty["assumed"]
    assert measured.pj == plain.pj and "the model divides the energy above the baseline of kernels by 1.37" in written["kernels"][1]

    def error(model):
        errors = []
        for run in BLACKWELL_VALIDATION.split(",")[4:]:    # the 14 kernels neither the probes nor the 72 configurations have seen
            rows = m.load_validation(os.path.join(BLACKWELL, run), {"baseline": {"slope_w_per_c": 0.07}})
            errors.append(sum(abs(model.predict(r, float(r["kernel_s"]), float(r["temperature_c"]), strict=False).energy_j / r["energy_j"] - 1)
                              for r in rows) / len(rows))
        return sum(errors) / len(errors)

    assert error(plain) == pytest.approx(0.102, abs=0.005) and error(measured) == pytest.approx(0.037, abs=0.004)
    # the RTX 3090's baseline rises 0.26 W/C, this GPU's 0.08 (its own quick run)
    assert plain.baseline["slope_w_per_c"] == pytest.approx(0.075, abs=0.002)
    refused = tool("check_model.py", "--model", MODEL, "--run", "Quick", "--kernels", few, cwd=BLACKWELL, check=False)
    assert refused.returncode == 2 and "--kernels goes with --write" in refused.stdout


def test_a_borrowed_model_leaves_its_own_bias_behind(tmp_path):
    """The RTX 5050's kernels use 14 % less than its probes say; that is no property of the GPU that borrows its model."""
    path = str(tmp_path / "borrowed.model.json")
    result = tool("check_model.py", "--model", BLACKWELL_MODEL, "--run", "Quick", "--other-gpu", "NVIDIA GeForce RTX 2080 Ti", "--write", path,
                  cwd=TURING)
    assert energy_predictor.Model.load(BLACKWELL_MODEL).kernel_correction > 1.1
    assert energy_predictor.Model.load(path).kernel_correction == 1.0 and "the known bias of its kernels" in result.stdout


def test_rtx5050_model_file_is_what_its_runs_give(tmp_path):
    """The default build, LowRows included: until 2026-12-17 its probe without measurable energy set both L2 read prices to 0."""
    output = tmp_path / "rebuilt.model.json"
    result = tool("build_model.py", *NEW_GPU_RUNS, "--calibration", BLACKWELL_VALIDATION, "--fit-kernels", BLACKWELL_VALIDATION,
                  "--output", str(output), cwd=BLACKWELL)
    shipped = rebuilt_equals(output, BLACKWELL_MODEL)
    assert "DRAM rows-w1 w4: 0.04 W cannot be told from the baseline of 46 W" in result.stdout
    assert "2 probes below 5 % of the baseline's power" in result.stdout
    assert shipped.device["compute_capability"] == "12.0" and len(shipped.data["probes"]) == 195
    assert len(shipped.data["fit"]["kernels"]["names"]) == 23 and shipped.data["fit"]["median_abs_error"] < 0.12
    assert shipped.pj["L2 read sector"] > 300 and shipped.pj["L2 read request"] > 300
    correction = shipped.data["kernel_correction"]
    assert correction == pytest.approx(json.loads(output.read_text())["kernel_correction"])
    assert correction["divide_by"] == 1 + correction["bias"] == pytest.approx(1.139, abs=0.002) == shipped.kernel_correction
    assert abs(shipped.uncertainty["dynamic_bias"]) < 0.01    # what is left of it, each kernel corrected by the others
    calibration = shipped.uncertainty["calibration"]
    assert calibration["regret_mean"] < 0.001 < 0.005 < calibration["regret_fastest_mean"]
    assert calibration["total_error"] == pytest.approx(0.033, abs=0.001) and 0.70 < calibration["baseline_share"] < 0.76
    assert [round(c) for c in sorted(shipped.clocks)] == [899, 1199, 1492, 1939]


def blackwell_fit_data():
    runs = [os.path.join(BLACKWELL, r) for r in ("Probes", "Lanes")]
    added = [os.path.join(BLACKWELL, r) for r in ("L1", "Reuse1", "Reuse2", "Reuse3", "LowRows")]
    counters = [os.path.join(BLACKWELL, r) for r in ("Profile", "LanesProfile", "L1Profile", "ReuseProfile", "LowRowsProfile")]
    with contextlib.redirect_stdout(io.StringIO()):
        probes, table = m.probe_table(runs, counters, added=added)
        rows = {r: m.at_model_clock(m.load_validation(os.path.join(BLACKWELL, r), table), table["sm_clock_mhz"])[0]
                for r in BLACKWELL_NINE.split(",")}
    return probes, table, m.kernel_matrix(rows)


def test_a_probe_without_measurable_energy_cannot_set_the_prices():
    probes, table, kernels = blackwell_fit_data()
    labels = {p.label for p in probes}
    assert "DRAM rows-w1 w4" not in labels and "DRAM rows-w2 w4" in labels
    weak = [p.label for p in probes if p.energy < p.floor]
    assert weak == ["compute bar", "L2 chase-c1-w4 w4"]
    prices = m.fit(probes, kernels)[0]
    assert prices["L2 read sector"] > 300 and prices["L2 read request"] > 300
    # what that one probe did: 2.4 pJ per access for traffic that other probes priced at thousands, weighted by 1 / 2.4 pJ
    like = next(p for p in probes if p.label == "DRAM rows-w4 w4")
    before = m.fit(probes + [m.Probe("rows-w1", 2.4, like.counts)], kernels)[0]
    assert before["L2 read sector"] < 100
    floored = m.fit(probes + [m.Probe("rows-w1", 2.4, like.counts, like.floor)], kernels)[0]
    assert floored["L2 read sector"] > 300
    # the reference GPU has no such probe, so its model did not move
    with contextlib.redirect_stdout(io.StringIO()):
        reference, _ = m.probe_table([os.path.join(DATA, r) for r in REFERENCE_POWER.split(",")],
                                     [os.path.join(DATA, r) for r in REFERENCE_COUNTERS.split(",")],
                                     added=[os.path.join(DATA, r) for r in REFERENCE_ADDED.split(",")])
    assert all(p.energy > p.floor > 0 for p in reference)


def test_the_bias_is_divided_out_only_where_it_is_clear():
    probes, _, kernels = blackwell_fit_data()
    left_out = m.leave_kernels_out(probes, kernels)
    correction, own = m.kernel_correction(probes, kernels, left_out)
    assert correction["divide_by"] == pytest.approx(1.135, abs=0.002) and correction["kernels"] == 9
    assert correction["bias"] > 2 * correction["standard_error"] > 0
    # each kernel's own correction comes from the other eight: pnpoly and bicg have the largest bias, so without them it is smaller
    assert own["pnpoly"] < correction["divide_by"] < own["nbody"] and own["bicg"] < correction["divide_by"]
    assert "divides the energy above the baseline of kernels by 1.135" in m.describe_correction(correction)
    few, own = m.kernel_correction(probes, {k: kernels[k] for k in list(kernels)[:4]}, left_out)
    assert few["divide_by"] == 1.0 and set(own.values()) == {1.0} and "fewer than 5 kernels" in m.describe_correction(few)
    assert m.correction_divisor(0.03, 0.02) == 1.0 and m.correction_divisor(-0.06, 0.02) == 0.94
    one, _ = m.kernel_correction(probes, {"gemm": kernels["gemm"]}, left_out)
    assert one["standard_error"] is None and json.dumps(one) and "no correction" in m.describe_correction(one)


def test_check_model_does_not_transfer_to_the_models_own_gpu_type():
    plain = tool("check_model.py", "--model", TURING_MODEL, "--run", "Probes", cwd=TURING).stdout
    named = tool("check_model.py", "--model", TURING_MODEL, "--run", "Probes", "--other-gpu", "NVIDIA GeForce RTX 2080 Ti",
                 cwd=TURING).stdout
    assert "PASS: the model fits this GPU" in plain and plain.splitlines()[-1] == named.splitlines()[-1]
    assert "judged as the same type" in named and "TRANSFER" not in named


def test_energy_model_fit_and_scores():
    result = tool("energy_model.py", "--power", "Probes", "--counters", "Profile", "--validation", "Validation")
    assert "Fit over 150 probes" in result.stdout and "no probe" in result.stdout
    line = next(l for l in result.stdout.splitlines() if "mean over the kernel runs" in l)
    scatter, bias, mape, regret = (float(part.split()[-2 if "regret" not in part else 2].rstrip("%"))
                                   for part in line.split(":", 1)[1].split(",")[:4])
    assert scatter == pytest.approx(5.5, abs=0.3)
    assert abs(bias) < 2 and mape < 3.0 and regret <= 1.0
    assert "mean regret" in line and "baseline share" in result.stdout and "the baseline is 5" in result.stdout


def test_probes_at_one_duty_enter_with_their_row(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        probes, _ = m.probe_table([os.path.join(DATA, "Probes")], [os.path.join(DATA, "Profile")])
    rows = {m.label_of(m.key_of(r)): r for r in m.probe_rows(os.path.join(DATA, "Probes"))}
    energies = {p.label: p.energy for p in probes}
    for label in ("DRAM chase-c16-w32 w4", "L2 st-off32 w16", "DRAM ld-sub-pairs-1words w4"):
        assert energies[label] == pytest.approx(float(rows[label]["pj_per_access"]))
    assert energies["L1 ld w16"] != pytest.approx(float(rows["L1 ld w16"]["pj_per_access"]), rel=1e-3)
    assert "compute ffma" not in energies and "compute ffma3" in energies
    for name in ("Probes.csv", "Probes_energy_table.json"):
        shutil.copy(os.path.join(DATA, name), tmp_path / name)
    with open(tmp_path / "Probes_energy_table.json") as file:
        table = json.load(file)
    table["fits"] = [f for f in table["fits"]
                     if not (f["operation"] == "ld" and f["level"] == "L1" and f["width_bytes"] == 16)]
    (tmp_path / "Probes_energy_table.json").write_text(json.dumps(table))
    with contextlib.redirect_stdout(io.StringIO()):
        fewer, _ = m.probe_table([str(tmp_path / "Probes")], [os.path.join(DATA, "Profile")])
    assert "L1 ld w16" not in {p.label for p in fewer} and len(fewer) == len(probes) - 1


def test_runs_must_have_the_same_counters():
    rows = m.probe_rows(os.path.join(DATA, "Profile"))
    m.check_same_counters({"probes": rows, "validation": counter_table.read_rows(VALIDATION)})
    without = [{k: v for k, v in r.items() if k != "dram__sectors_read.sum"} for r in rows]
    with pytest.raises(SystemExit, match="dram__sectors_read"):
        m.check_same_counters({"probes": without, "validation": counter_table.read_rows(VALIDATION)})


def test_imma_has_a_price_of_its_own(model):
    assert model.pj["inst tensor imma"] / model.pj["inst tensor"] == pytest.approx(3.37 / 2.89, rel=0.03)
    labels = [p["label"] for p in model.data["probes"]]
    assert "compute imma" in labels and "compute dmma" not in labels


def test_scores_leave_out_off_clock_rows_everywhere():
    probes, table = m.probe_table([os.path.join(DATA, "Probes"), os.path.join(DATA, "Tensor1")],
                                  [os.path.join(DATA, "Profile"), os.path.join(DATA, "ComputeProfile1")])
    energies, _, _ = m.fit(probes)
    rows = [r for r in m.load_validation(os.path.join(DATA, "Validation"), table) if r["kernel"] == "nbody"]
    on_clock = [r for r in rows if abs(float(r["sm_clock_mhz"]) / 1200 - 1) <= m.CLOCK_TOLERANCE]
    assert len(on_clock) == len(rows) >= 10
    throttled = copy.deepcopy(rows)
    victim = throttled[0]
    victim["sm_clock_mhz"] = "1080"
    victim["energy_j"] = 0.5 * min(r["energy_j"] for r in rows)
    victim["kernel_s"] = str(0.5 * min(float(r["kernel_s"]) for r in rows))
    kept, off = m.at_model_clock(throttled, 1200)
    assert off == [victim] and len(kept) == len(rows) - 1
    with_all = m.score({"V": throttled}, energies)[0]
    fixed = m.score({"V": throttled}, energies, clock_mhz=1200)[0]
    reference = m.score({"V": rows[1:]}, energies)[0]
    assert with_all[2] == len(rows) and fixed[2] == len(rows) - 1
    assert fixed[3:] == pytest.approx(reference[3:])
    assert with_all[7] == 0.0 and with_all[6] > 0.5


def test_energy_model_reports_its_scope():
    result = tool("energy_model.py", "--power", "Probes,Tensor1", "--counters", "Profile,ComputeProfile1",
                  "--validation", "Validation")
    assert "Scope: fixed clock, 1200 MHz +- 2 %: 204 of 206 configurations; left out off the clock: Validation gemm 2" \
        in result.stdout
    everything = tool("energy_model.py", "--power", "Probes,Tensor1", "--counters", "Profile,ComputeProfile1",
                      "--validation", "Validation", "--all-clocks")
    assert "Scope: all clocks" in everything.stdout


def test_busy_scale_scan_on_three_gpus():
    for power, counters, interval, best in (
        (["Probes", "Tensor1"], ["Profile", "ComputeProfile1"], (None, 202.0), (40, 70)),
        (["rtx2080ti/Probes", "rtx2080ti/Lanes"], ["rtx2080ti/Profile", "rtx2080ti/LanesProfile"], (31.7, 254.0), (100, 210)),
        (["rtx4060ti/Probes", "rtx4060ti/Lanes"], ["rtx4060ti/Profile", "rtx4060ti/LanesProfile"], (20.0, 101.0), (30, 50)),
    ):
        scale, source, result = m.busy_scale_choice([os.path.join(DATA, p) for p in power],
                                                    [os.path.join(DATA, c) for c in counters])
        assert result["needed"] and result["interval"] == interval and best[0] <= result["best"] <= best[1]
        assert scale == 95.0 and "inside this GPU's interval" in source
    for path, interval in ((TURING_MODEL, [None, 320.0]), (ADA_MODEL, [15.9, 101.0])):
        with open(path) as file:
            assert json.load(file)["options"]["busy_scale_scan"]["interval_gbs"] == interval, path


def test_busy_scale_outside_the_interval_is_replaced(tmp_path):
    scale, source, result = m.busy_scale_choice([os.path.join(DATA, "Probes")], [os.path.join(DATA, "Profile")],
                                                inherited=2000.0)
    assert scale == result["best"] and "fitted on these probes" in source
    bad = tool("build_model.py", "--power", "Probes", "--counters", "Profile", "--busy-scale", "0",
               "--output", str(tmp_path / "m.json"), check=False)
    assert bad.returncode != 0 and "positive" in bad.stdout


def test_fit_busy_reports_the_scan():
    result = tool("fit_busy.py", "--power", "Probes", "--counters", "Profile")
    assert "95 % interval <10 to 202 GB/s" in result.stdout and "build_model.py uses 95 GB/s" in result.stdout
    assert "Cross-check, dependent loads alone: 4 DRAM chase rows" in result.stdout


def test_bootstrap_and_identifiability_report():
    result = tool("energy_model.py", "--power", "Probes,Tensor1", "--counters", "Profile,ComputeProfile1",
                  "--validation", "Validation", "--bootstrap", "40")
    assert "Identifiability: condition number" in result.stdout and "L2 read miss request / DRAM read sector" in result.stdout
    line = next(l for l in result.stdout.splitlines() if "order flips" in l)
    flips = float(re.search(r"resamplings: ([0-9.]+) %", line).group(1))
    assert flips < 10


def test_validation_energy_charges_the_gap_below_the_baseline(tmp_path):
    with open(VALIDATION) as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)
    table = {"baseline": {"slope_w_per_c": 0.3}}
    before = {(r["kernel"], r["configuration"]): r for r in m.load_validation(os.path.join(DATA, "Validation"), table)}
    for row in rows:
        row["gap_below_baseline_w"] = "5"
        if row["kernel_s"]:
            row["wall_s"] = str(float(row["kernel_s"]) + 0.0006)
    prefix = tmp_path / "Gap"
    with open(f"{prefix}_validation.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields + ["gap_below_baseline_w"])
        writer.writeheader()
        writer.writerows(rows)
    after = m.load_validation(str(prefix), table)
    assert after
    for row in after:
        old = before[(row["kernel"], row["configuration"])]
        expected = (float(row["power_w"]) - row["baseline_w"]) * float(row["wall_s"]) + 5 * 0.0006
        assert row["dynamic_energy_j"] == pytest.approx(expected, rel=1e-9)
        assert row["baseline_w"] == pytest.approx(old["baseline_w"])


def test_check_model_passes_on_its_own_calibration_run():
    assert "PASS" in tool("check_model.py", "--model", MODEL, "--run", CALIBRATION_RUN).stdout


def test_check_model_finds_a_common_factor(tmp_path):
    def more_energy(row):
        row["pj_per_access"] = repr(1.2 * float(row["pj_per_access"]))
    run = edited_run(tmp_path, "Scaled", more_energy)
    written = tmp_path / "scaled.model.json"
    result = tool("check_model.py", "--model", MODEL, "--run", run, "--write", str(written))
    assert "SCALED" in result.stdout
    scaled, original = energy_predictor.Model.load(str(written)), energy_predictor.Model.load(MODEL)
    assert scaled.pj["DRAM read sector"] == pytest.approx(1.2 * original.pj["DRAM read sector"], rel=1e-3)
    assert scaled.data["adjusted"]["energy_factor"] == pytest.approx(1.2, rel=1e-3)


def test_check_model_fails_on_another_speed(tmp_path):
    def slower(row):
        row["active_s"] = repr(1.3 * float(row["active_s"]))
        row["duration_s"] = repr(1.3 * float(row["duration_s"]))
    result = tool("check_model.py", "--model", MODEL, "--run", edited_run(tmp_path, "Slow", slower), check=False)
    assert result.returncode == 1 and "FAIL" in result.stdout


def test_check_model_fails_without_a_constant_clock(tmp_path):
    def other_clock(row):
        row["clock_difference_pct"] = "-12"
    result = tool("check_model.py", "--model", MODEL, "--run", edited_run(tmp_path, "Unlocked", other_clock), check=False)
    assert result.returncode == 1 and "clock is not constant" in result.stdout


def test_check_model_judges_the_baseline(tmp_path):
    def higher_sleep(row):
        if row["level"] == "baseline" and row["probe"].startswith("sleep-"):
            row["power_w"] = repr(1.05 * float(row["power_w"]))
    run = edited_rows(tmp_path, CALIBRATION_RUN, "Warm", higher_sleep)
    written = tmp_path / "baseline.model.json"
    result = tool("check_model.py", "--model", MODEL, "--run", run, "--write", str(written))
    assert "BASELINE" in result.stdout and "PASS" not in result.stdout
    adjusted = energy_predictor.Model.load(str(written))
    assert adjusted.baseline["mean_w"] == pytest.approx(
        1.05 * energy_predictor.Model.load(MODEL).baseline["mean_w"], rel=0.01
    )


def test_check_model_compares_counts(tmp_path):
    result = tool("check_model.py", "--model", MODEL, "--run", CALIBRATION_RUN, "--counters", "P5_Profile")
    assert "PASS" in result.stdout and "0 move" in result.stdout

    def doubled(row):
        if row.get("dram__sectors_read.sum"):
            row["dram__sectors_read.sum"] = repr(2 * float(row["dram__sectors_read.sum"]))
    run = edited_rows(tmp_path, "P5_Profile", "Doubled", doubled)
    bad = tool("check_model.py", "--model", MODEL, "--run", CALIBRATION_RUN, "--counters", run, check=False)
    assert bad.returncode == 1 and "event counts differ" in bad.stdout and "DRAM read sector" in bad.stdout


def test_check_model_tells_the_gpus_apart():
    assert "PASS" in tool("check_model.py", "--model", TURING_MODEL, "--run", "Probes", cwd=TURING).stdout
    result = tool("check_model.py", "--model", MODEL, "--run", "Probes", cwd=TURING, check=False)
    assert result.returncode != 0 and "FAIL" in result.stdout


def test_check_model_transfers_to_another_gpu_type(tmp_path):
    quick = tmp_path / "Quick.csv"
    quick_rows_of(os.path.join(DATA, "rtx2080ti_v2", "Probes.csv"), quick)
    written = tmp_path / "transferred.model.json"
    name = "NVIDIA GeForce RTX 2080 Ti"
    result = tool("check_model.py", "--model", PREVIOUS_MODEL, "--run", str(tmp_path / "Quick"), "--other-gpu", name,
                  "--write", str(written))
    assert "TRANSFER" in result.stdout and "factors per part" in result.stdout
    transferred = energy_predictor.Model.load(str(written))
    assert transferred.device["name"] == name
    assert transferred.device["sm_clock_mhz"] == pytest.approx(1200.0, abs=20.0)
    assert transferred.uncertainty["assumed"] is True
    assert transferred.uncertainty["dynamic_relative_sd"] > (
        energy_predictor.Model.load(PREVIOUS_MODEL).uncertainty["dynamic_relative_sd"]
    )
    assert transferred.data["adjusted"]["factors"]["L2"] == pytest.approx(0.824, abs=0.01)
    assert transferred.baseline["mean_w"] == pytest.approx(74.0, abs=0.5)
    val = os.path.join(DATA, "rtx2080ti_v2", "Validation_validation.csv")
    measured = {(r["kernel"], r["configuration"]): float(r["energy_j"]) for r in counter_table.read_rows(val)
                if r["valid"] == "1" and r.get("repeat", "0") in ("", "0")}
    errors, regrets = [], []
    for kernel, configurations in energy_predictor.from_validation_csv(val).items():
        predictions = [transferred.predict(row, s, t, c, label, strict=False, group=kernel)
                       for label, row, s, t, c in configurations]
        energies = [measured[(kernel, p.label)] for p in predictions]
        errors += [abs(p.energy_j / e - 1) for p, e in zip(predictions, energies)]
        best = min(range(len(predictions)), key=lambda i: predictions[i].energy_j)
        regrets.append(energies[best] / min(energies) - 1)
    assert sum(errors) / len(errors) == pytest.approx(0.047, abs=0.003)
    assert max(regrets) < 0.01


def test_check_model_without_other_gpu_fails_on_another_type(tmp_path):
    quick = tmp_path / "Quick.csv"
    quick_rows_of(os.path.join(DATA, "rtx2080ti", "Probes.csv"), quick)
    result = tool("check_model.py", "--model", MODEL, "--run", str(tmp_path / "Quick"), check=False)
    assert result.returncode == 1 and "FAIL" in result.stdout


def test_energy_breakdown_on_the_calibration_run(tmp_path):
    out = tmp_path / "parts.csv"
    result = tool("energy_breakdown.py", "--model", MODEL, "--validation", "Validation", "--csv", str(out))
    assert "2 configurations more than 2 % off the model's clock left out" in result.stdout
    gemm = result.stdout.split("  gemm ")[2].splitlines()
    assert "44 % / 43 %" in gemm[1]
    rows = counter_table.read_rows(str(out))
    assert len(rows) == 204
    parts = ["baseline", "compute", "issue", "L1/shared", "constant", "L2", "DRAM"]
    for row in rows:
        assert sum(float(row[f"{p}_j"]) for p in parts) == pytest.approx(float(row["predicted_j"]), rel=1e-9)


def test_breakdown_parts_add_up_at_the_power_limit(tmp_path):
    out = tmp_path / "parts.csv"
    result = tool("energy_breakdown.py", "--model", MODEL, "--validation", "AllMany2Dev", "--power-limit", "250",
                  "--csv", str(out))
    assert "predicted above the power limit of 250 W" in result.stdout
    rows = counter_table.read_rows(str(out))
    parts = ("baseline_j", "compute_j", "issue_j", "L1/shared_j", "constant_j", "L2_j", "DRAM_j")
    capped = [r for r in rows if float(r["predicted_power_w"]) == pytest.approx(250.0, rel=1e-6)]
    assert len(capped) > 100
    for row in rows:
        assert sum(float(row[name]) for name in parts) == pytest.approx(float(row["predicted_j"]), rel=1e-9)


def test_breakdown_parts_use_the_added_clocks_energies(tmp_path, validation):
    path, _ = clocked_model(tmp_path, scales={"SM": 1.1, "L2": 1.0, "DRAM": 1.0})
    clocked = energy_predictor.Model.load(path)
    _, row, seconds, temperature, _ = next(iter(validation.values()))[0]
    at_cal = energy_breakdown.parts_of(clocked.predict(row, seconds, temperature, 1200, strict=False), clocked)
    p = clocked.predict(row, seconds, temperature, 1350, strict=False)
    at_added = energy_breakdown.parts_of(p, clocked)
    assert at_added["DRAM"] == pytest.approx(at_cal["DRAM"], rel=1e-9)
    assert at_added["compute"] == pytest.approx(1.1 * at_cal["compute"], rel=1e-9)
    assert sum(v for k, v in at_added.items() if k != "baseline") == pytest.approx(p.dynamic_j, rel=1e-9)


def test_add_clock_recovers_a_known_scale(tmp_path):
    def scaled(row):
        if row.get("pj_per_access") not in (None, "", "-", "nan"):
            row["pj_per_access"] = repr(1.1 * float(row["pj_per_access"]))
    run = edited_rows(tmp_path, CALIBRATION_RUN, "Clk1350", scaled)
    with open(os.path.join(DATA, CALIBRATION_RUN + "_energy_table.json")) as file:
        table = json.load(file)
    table["sm_clock_mhz"] = 1350.0
    for fit in table["fits"]:
        if fit.get("pj_per_access") is not None:
            fit["pj_per_access"] *= 1.1
    with open(run + "_energy_table.json", "w") as file:
        json.dump(table, file)
    output = str(tmp_path / "out.model.json")
    result = tool("add_clock.py", "--model", MODEL, "--power", run, "--fit", "ols", "--output", output)
    entry = json.load(open(output))["clocks"]["1350"]
    for domain in ("SM", "L2", "DRAM"):
        assert entry["scales"][domain] == pytest.approx(1.1, rel=0.01), result.stdout
    assert entry["baseline"]["mean_w"] == pytest.approx(table["baseline"]["mean_w"], abs=0.001)
    assert energy_predictor.Model.load(output).clock_mhz(1350) == 1350
    table["sm_clock_mhz"] = 1200.0
    with open(run + "_energy_table.json", "w") as file:
        json.dump(table, file)
    refused = tool("add_clock.py", "--model", MODEL, "--power", run, "--output", output, check=False)
    assert refused.returncode != 0 and "calibration clock" in refused.stdout


def test_add_clock_fits_against_a_reference_run(tmp_path):
    def scaled_run(name, factor, mhz):
        def scaled(row):
            if row.get("pj_per_access") not in (None, "", "-", "nan"):
                row["pj_per_access"] = repr(factor * float(row["pj_per_access"]))
        run = edited_rows(tmp_path, CALIBRATION_RUN, name, scaled)
        with open(os.path.join(DATA, CALIBRATION_RUN + "_energy_table.json")) as file:
            table = json.load(file)
        table["sm_clock_mhz"] = mhz
        for fit in table["fits"]:
            if fit.get("pj_per_access") is not None:
                fit["pj_per_access"] *= factor
        with open(run + "_energy_table.json", "w") as file:
            json.dump(table, file)
        return run

    reference = scaled_run("Ref1200", 0.9, 1200.0)
    run = scaled_run("Clk1350", 0.9 * 1.1, 1350.0)
    output = str(tmp_path / "out.model.json")
    result = tool("add_clock.py", "--model", MODEL, "--power", run, "--reference", reference, "--fit", "ols",
                  "--output", output)
    entry = json.load(open(output))["clocks"]["1350"]
    for domain in ("SM", "L2", "DRAM"):
        assert entry["scales"][domain] == pytest.approx(1.1, rel=0.01), result.stdout
    assert [s["run"] for s in entry["reference"]] == ["Ref1200", "Ref1200"]
    assert "scales against the reference run Ref1200" in result.stdout
    without = tool("add_clock.py", "--model", MODEL, "--power", run, "--fit", "ols", "--output", output)
    assert json.load(open(output))["clocks"]["1350"]["scales"]["SM"] == pytest.approx(0.99, rel=0.01), without.stdout
    refused = tool("add_clock.py", "--model", MODEL, "--power", run, "--reference", run, "--output", output, check=False)
    assert refused.returncode != 0 and "not at the model's calibration clock" in refused.stdout


def test_add_clock_scores_the_held_out_clock_as_documented(tmp_path):
    clock = os.path.join(DATA, "clock")
    output = str(tmp_path / "out.model.json")
    result = tool("add_clock.py", "--model", PREVIOUS_MODEL, "--power", os.path.join(clock, "Clk1350_Few"),
                  "--calibration", os.path.join(clock, "Clk1350_Val"), "--fit", "ols", "--output", output)
    entry = json.load(open(output))["clocks"]["1350"]
    assert len(entry["fit"]["probes"]) == 35
    assert entry["scales"]["SM"] == pytest.approx(1.031, abs=0.002)
    assert entry["scales"]["L2"] == pytest.approx(1.004, abs=0.002)
    assert entry["scales"]["DRAM"] == pytest.approx(1.030, abs=0.002)
    assert entry["scores"]["dynamic_relative_sd"] == pytest.approx(0.062, abs=0.001), result.stdout
    assert entry["scores"]["dynamic_bias"] == pytest.approx(0.015, abs=0.001), result.stdout
    short = tool("add_clock.py", "--model", PREVIOUS_MODEL, "--power", os.path.join(clock, "Clk1350_Few"),
                 "--probes", "short", "--output", output)
    assert "13 probes (short)" in short.stdout


def test_add_clock_takes_the_calibration_slope_when_the_run_has_none(tmp_path):
    run = edited_rows(tmp_path, CALIBRATION_RUN, "Clk1350", lambda row: None)
    with open(os.path.join(DATA, CALIBRATION_RUN + "_energy_table.json")) as file:
        table = json.load(file)
    table["sm_clock_mhz"] = 1350.0
    table["baseline"]["slope_w_per_c"] = 0.0
    with open(run + "_energy_table.json", "w") as file:
        json.dump(table, file)
    output = str(tmp_path / "out.model.json")
    result = tool("add_clock.py", "--model", MODEL, "--power", run, "--fit", "ols", "--output", output)
    slope = json.load(open(output))["clocks"]["1350"]["baseline"]["slope_w_per_c"]
    assert slope == pytest.approx(energy_predictor.Model.load(MODEL).baseline["slope_w_per_c"], abs=1e-3)
    assert "gave no slope" in result.stdout


def test_heldout3_evaluation_of_the_earlier_model_is_on_record():
    result = tool("energy_model.py", "--power", "Probes,Tensor1", "--counters", "Profile,ComputeProfile1",
                  "--validation", os.path.join("heldout3", "HeldOut3Frozen1"))
    assert "120 of 120 configurations" in result.stdout
    assert "scatter 5.8 %, bias +4.6 %, total MAPE 4.7 %, max regret 0.9 % (time only 9.4 %)" in result.stdout
    biases = [float(x) for x in re.findall(r"HeldOut3Frozen1\s+\w+\s+24\s+[0-9.]+%\s+([+-][0-9.]+)%", result.stdout)]
    assert len(biases) == 5 and min(biases) == -21.3 and max(biases) == 31.6


def test_frozen_heldout4_evaluation_is_on_record():
    result = tool("energy_model.py", "--power", "Probes,Tensor1,LatSweep1,Rows1", "--counters",
                  "Profile,ComputeProfile1,LatSweepProfile1,RowsProfile1",
                  "--without-events", "L1 read wavefront,L2 sector miss request,DRAM row walk ns", "--weak-share", "0",
                  "--validation", os.path.join("heldout4", "HeldOut4Frozen1"))
    assert "217 of 217 configurations" in result.stdout
    assert "scatter 2.5 %, bias +3.3 %, total MAPE 3.5 %, max regret 1.2 % (time only 4.8 %)" in result.stdout
    biases = [float(x) for x in re.findall(r"HeldOut4Frozen1\s+\w+\s+\d+\s+[0-9.]+%\s+([+-][0-9.]+)%", result.stdout)]
    assert len(biases) == 5 and min(biases) == -14.9 and max(biases) == 8.8


def test_frozen_heldout5_evaluation_is_on_record():
    result = tool("energy_model.py", "--power", "Probes,Tensor1,LatSweep1,Rows1", "--counters",
                  "Profile,ComputeProfile1,LatSweepProfile1,RowsProfile1",
                  "--without-events", "L1 read wavefront,L2 sector miss request,DRAM row walk ns", "--weak-share", "0",
                  "--validation", os.path.join("heldout5", "KttMany1"))
    assert "140 of 140 configurations" in result.stdout
    assert "scatter 20.0 %, bias +20.7 %, total MAPE 5.2 %, max regret 0.9 % (time only 5.6 %)" in result.stdout
    biases = [float(x) for x in re.findall(r"KttMany1\s+\w+\s+\d+\s+[0-9.]+%\s+([+-][0-9.]+)%", result.stdout)]
    assert biases == [13.3, 41.7, 12.0, 15.7]


def test_data_values_record():
    def biases(mode):
        result = tool("energy_model.py", "--power", "Probes,Tensor1,LatSweep1,Rows1", "--counters",
                      "Profile,ComputeProfile1,LatSweepProfile1,RowsProfile1",
                      "--without-events", "L1 read wavefront,L2 sector miss request,DRAM row walk ns", "--weak-share", "0",
                      "--validation", os.path.join("datavalues", "Data_" + mode))
        found = re.findall(r"Data_" + mode + r"\s+(\w+)\s+\d+\s+[0-9.]+%\s+([+-][0-9.]+)%", result.stdout)
        return {k: float(b) for k, b in found}, result.stdout

    own, _ = biases("example")
    zeros, zeros_text = biases("zeros")
    rand, _ = biases("random")
    assert own == {"transpose": -2.5, "reduction": 6.7, "atfconv": 15.7, "radixblocks": 10.6, "radixoffsets": 15.4}
    assert rand == {"transpose": -2.1, "reduction": 6.2, "atfconv": 2.9, "radixblocks": 9.2, "radixoffsets": 14.6}
    assert all(zeros[k] - own[k] >= 5 for k in own) and min(zeros[k] - own[k] for k in own if k != "atfconv") >= 15
    assert "max regret 3.5 %" in zeros_text


def test_recounted_runs_score_as_before():
    for run, expected in (
        ("AllMany2b", "scatter 5.0 %, bias +0.6 %, total MAPE 3.0 %, max regret 2.7 % (time only 19.7 %)"),
        ("KttMany1b", "scatter 19.9 %, bias +20.5 %, total MAPE 5.1 %, max regret 0.9 % (time only 5.6 %)"),
    ):
        result = tool("energy_model.py", *PREVIOUS_RUNS, "--without-events",
                      "L2 sector miss request,DRAM row walk ns", "--validation", os.path.join("recount", run))
        assert expected in result.stdout, run


def test_lanes_probes_price_inactive_lanes(model):
    rows = {r["operation"]: r for r in counter_table.read_rows(os.path.join(DATA, "Lanes1.csv"))
            if r["level"] == "compute" and r["duty_pct"] == "100"}
    assert float(rows["ffma-lanes1"]["pj_per_access"]) == pytest.approx(100.5, abs=1)
    assert 8 * float(rows["ffma-lanes8"]["pj_per_access"]) == pytest.approx(145.6, abs=2)
    assert model.pj["inst inactive lanes"] == pytest.approx(60.2, abs=0.5)
    fitted = {p["label"]: p["model_pj_per_access"] / p["pj_per_access"] - 1 for p in model.data["probes"]}
    for op in ("ffma", "imad"):
        for lanes in (1, 8):
            assert abs(fitted[f"compute {op}-lanes{lanes}"]) < 0.10
    assert abs(fitted["compute ffma-indexed"]) < 0.08
    old = tool("energy_model.py", "--power", "Probes,Tensor1,LatSweep1,Rows1,Lanes1", "--counters",
               "Profile,ComputeProfile1,LatSweepProfile1,RowsProfile1,LanesProfile1").stdout
    line = next(l for l in old.splitlines() if "compute ffma-lanes1" in l)
    assert float(line.split()[-2]) == pytest.approx(-59.0, abs=1)


def test_opcode_probes_are_checks_not_fit():
    assert m.OPCODE_PREFIX == "compute opcode-"


@pytest.mark.skipif(not os.path.exists(os.path.join(os.environ.get("CUDA_PATH", "/usr/local/cuda"), "bin", "ptxas")),
                    reason="needs a CUDA toolkit for the probes' SASS")
def test_opcode_table_reproduces_from_the_recorded_runs(tmp_path):
    out = tmp_path / "opcodes.json"
    subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "opcode_energy.py"), "--power",
                    os.path.join(DATA, "Opcodes1") + "," + os.path.join(DATA, "Opcodes2"), "--counters",
                    os.path.join(DATA, "OpcodesProfile2") + "," + os.path.join(DATA, "OpcodesProfile1"),
                    "--model", MODEL, "--out", str(out)], check=True, capture_output=True, text=True)
    with open(out) as file:
        table = json.load(file)["opcodes"]
    with open(MODEL) as file:
        shipped = json.load(file)["opcode_table"]["opcodes"]
    assert set(table) == set(shipped)
    for opcode, entry in shipped.items():
        assert table[opcode]["pj"] == pytest.approx(entry["pj"], rel=1e-6)
    assert table["DADD"]["pj"] / table["DADD"]["pipe_pj"] == pytest.approx(0.47, abs=0.01)
    assert table["FFMA"]["constant_operands_pj"] / table["FFMA"]["pj"] == pytest.approx(0.43, abs=0.01)
    assert table["MUFU.EX2"]["pj"] == pytest.approx(413, abs=2)


@pytest.mark.skipif(not os.path.exists(os.path.join(os.environ.get("CUDA_PATH", "/usr/local/cuda"), "bin", "ptxas")),
                    reason="needs a CUDA toolkit for the probes' SASS")
def test_operand_reuse_probes_price_as_documented(tmp_path):
    reuse = os.path.join(DATA, "reuse")
    out = tmp_path / "reuse.json"
    subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "opcode_energy.py"), "--power",
                    ",".join(os.path.join(reuse, f"Reuse{i}") for i in (1, 2, 3)), "--counters",
                    os.path.join(reuse, "ReuseProfile1"), "--model", PREVIOUS_MODEL, "--out", str(out)],
                   check=True, capture_output=True, text=True)
    with open(out) as file:
        data = json.load(file)
    summary = data["operand_reuse"]
    assert summary["ffma-same"]["pj_per_ffma"] == pytest.approx(334.0, abs=1.0)
    assert summary["ffma-reuse1"]["pj_per_ffma"] == pytest.approx(283.9, abs=1.5)
    assert summary["ffma-reuse2"]["pj_per_ffma"] == pytest.approx(279.9, abs=1.5)
    assert summary["ffma-rr"]["pj_per_ffma"] == pytest.approx(349.1, abs=1.5)
    assert summary["ffma-reuse1"]["reused_per_ffma"] == pytest.approx(0.75)
    assert summary["ffma-reuse2"]["reused_per_ffma"] == pytest.approx(1.5)
    assert summary["ffma-same"]["same_bank_pairs_per_ffma"] == pytest.approx(1.0)
    assert summary["ffma-reuse2"]["same_bank_pairs_per_ffma"] == pytest.approx(0.25)
    assert summary["ffma-reuse1"]["pj_per_ffma"] - summary["ffma-reuse2"]["pj_per_ffma"] < 6.0
    assert list(data["opcodes"]) == ["FFMA"] and data["opcodes"]["FFMA"]["probe"] == "compute opcode-ffma-rr"
    per_run = subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "opcode_energy.py"), "--power",
                              ",".join(os.path.join(reuse, f"Reuse{i}") for i in (1, 2, 3)), "--counters",
                              os.path.join(reuse, "ReuseProfile1"), "--model", PREVIOUS_MODEL, "--per-run"],
                             check=True, capture_output=True, text=True).stdout
    assert "ffma-reuse1: saving per reused operand" in per_run and "mean 66.8 pJ" in per_run


def test_broadcast_probes_are_checks_and_price_as_documented():
    power, counters = os.path.join(DATA, "Broadcast1"), os.path.join(DATA, "BroadcastProfile1")
    with contextlib.redirect_stdout(io.StringIO()):
        fitted, _ = m.probe_table([power], [counters], busy_scale=95.0)
        checks, _ = m.probe_table([power], [counters], busy_scale=95.0, checks=True)
    assert not any("-bcast" in p.label for p in fitted)
    prev = energy_predictor.Model.load(PREVIOUS_MODEL)
    error = {p.label: sum(p.counts[e] * prev.pj.get(e, 0.0) for e in p.counts) / p.energy - 1
             for p in checks if "-bcast" in p.label}
    expected = {"shared ld.shared-1way-bcast2 w4": 0.010, "shared ld.shared-1way-bcast16 w4": 0.175,
                "shared ld.shared-1way-bcast32 w4": 0.172, "shared ld.shared-1way-bcast2 w16": -0.148,
                "shared ld.shared-1way-bcast16 w16": 0.006, "shared ld.shared-1way-bcast32 w16": 0.188}
    assert set(error) == set(expected)
    for label, value in expected.items():
        assert error[label] == pytest.approx(value, abs=0.002), label
    with open(counters + ".csv") as file:
        rows = [r for r in csv.DictReader(file) if r["operation"].startswith("ld.shared-1way") and r["width_bytes"] == "4"]
    reads = {r["operation"]: float(r["l1tex__data_bank_reads.sum"]) / float(r["smsp__inst_executed_op_shared_ld.sum"])
             for r in rows}
    assert reads == pytest.approx({"ld.shared-1way": 32, "ld.shared-1way-bcast2": 16, "ld.shared-1way-bcast16": 2,
                                   "ld.shared-1way-bcast32": 1}, abs=0.05)


def test_lud_internal_diagnosis_scores_as_documented(tmp_path):
    out = tmp_path / "parts.csv"
    subprocess.run([sys.executable, os.path.join(TOOLS, "energy_breakdown.py"), "--model", PREVIOUS_MODEL,
                    "--validation", os.path.join(DATA, "diagnose", "LudParts1"), "--csv", str(out)],
                   check=True, capture_output=True)
    with open(out) as file:
        rows = {r["configuration"]: r for r in csv.DictReader(file)}
    for part, (energy, dynamic) in {0: (0.047, 0.093), 1: (0.047, 0.144), 2: (0.048, 0.088)}.items():
        r = rows[f"LUD_OFFSET=0 LUD_PART={part}"]
        measured, predicted, baseline = (float(r[k]) for k in ("measured_j", "predicted_j", "baseline_j"))
        assert predicted / measured - 1 == pytest.approx(energy, abs=0.002)
        assert (predicted - baseline) / (measured - baseline) - 1 == pytest.approx(dynamic, abs=0.002)


def test_l1_lane_stride_probes_separate_lines_wavefronts_and_sectors():
    folder = os.path.join(DATA, "l1stride")
    rows = {(r["level"], r["operation"], r["width_bytes"]): r
            for r in csv.DictReader(open(os.path.join(folder, "I3_Profile.csv")))}
    per_warp_load = lambda r, name: float(r[name]) / float(r["smsp__inst_executed_op_global_ld.sum"])  # noqa: E731
    sets = "l1tex__t_set_accesses_pipe_lsu_mem_global_op_ld.sum"
    waves = "l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read.sum"
    sectors = "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"
    for operation, (want_sets, want_waves) in {"ld-lane132": (32, 1), "ld-lane128": (32, 32), "ld-lane32": (8.75, 8)}.items():
        r = rows[("L1", operation, "4")]
        assert per_warp_load(r, sectors) == pytest.approx(32, rel=0.01), operation
        assert per_warp_load(r, sets) == pytest.approx(want_sets, rel=0.02), operation
        assert per_warp_load(r, waves) == pytest.approx(want_waves, rel=0.02), operation
    with contextlib.redirect_stdout(io.StringIO()):
        fitted, _ = m.probe_table([os.path.join(folder, "I3_Probes")], [os.path.join(folder, "I3_Profile")], 95.0)
        checks, _ = m.probe_table([os.path.join(folder, "I3_Probes")], [os.path.join(folder, "I3_Profile")], 95.0, checks=True)
    energy = {p.label: p.energy for p in fitted}
    assert {"L1 ld-bcast32 w4", "L1 ld-bcast2 w16"} <= set(energy) and not checks
    with contextlib.redirect_stdout(io.StringIO()):
        unseen, _ = m.probe_table([os.path.join(folder, "I3_Probes")], [os.path.join(folder, "I3_Profile")],
                                  95.0, checks=True, without=["L1 read wavefront"])
    assert {p.label for p in unseen} >= {"L1 ld-bcast32 w4", "L1 ld-bcast2 w16"}
    assert {"L1 ld-lane128 w4", "L1 ld-lane132 w4", "L2 ld.cg w16"} <= set(energy)
    assert 110.0 < (energy["L1 ld-lane128 w4"] - energy["L1 ld-lane132 w4"]) * 32 / 31 < 145.0


def test_mixed_work_probes_price_as_documented():
    mix = os.path.join(DATA, "mix")
    with contextlib.redirect_stdout(io.StringIO()):
        probes, _ = m.probe_table([os.path.join(mix, "Mix1")], [os.path.join(mix, "MixProfile1")], 95.0)
    energy = {p.label: p.energy for p in probes}
    assert energy["compute ffma3"] * 32 == pytest.approx(330.1, abs=1.0)
    prev = energy_predictor.Model.load(PREVIOUS_MODEL)
    assert prev.pj["inst fma (fp32, imad)"] == pytest.approx(280.0, abs=0.5)
    for level in ("L1", "L2"):
        for width in (4, 16):
            added = (energy[f"{level} ld+ffma16 w{width}"] - energy[f"{level} ld w{width}"]) / 16 * 32
            assert 315.0 < added < 345.0, (level, width, added)
    for label in ("DRAM ld+ffma16 w4", "DRAM ld+shx2 w4", "DRAM ld+l1x8 w16"):
        assert label not in energy
    rows = {(r["level"], r["operation"], r["width_bytes"]): r
            for r in csv.DictReader(open(os.path.join(mix, "MixProfile1.csv")))}
    plain, extra = rows[("L2", "ld", "16")], rows[("L2", "ld+shx8", "16")]
    per_access = lambda r, name: float(r[name]) / float(r["accesses_per_launch"])  # noqa: E731
    assert per_access(extra, "smsp__inst_executed_op_shared_ld.sum") * 32 == pytest.approx(8.0, rel=0.02)
    assert per_access(plain, "smsp__inst_executed_op_global_ld.sum") == pytest.approx(
        per_access(extra, "smsp__inst_executed_op_global_ld.sum"), rel=0.02
    )


def test_diagnose_names_scattered_loads_and_prices_them():
    """energy_diagnose.py: a thread-per-row kernel (gesummv) shows scattered loads (1 sector per L2 read request) and
    row walks, priced at the model's event prices; a tuned transpose shows no problem above 1 %."""
    model = energy_predictor.Model.load(MODEL)
    kernels = energy_diagnose.load(model, [os.path.join(DATA, "heldout3", "P5_HeldOut3"), os.path.join(DATA, "P5_Val")])
    row, p = kernels["gesummv"][energy_diagnose.pick(kernels["gesummv"], "best")[0]]
    found = {name: (extra, joules, share) for name, extra, joules, share, _ in energy_diagnose.problems(model, row, p)}
    assert "scattered loads" in found and "row walks" in found and "slow for its work" in found
    requests = m.number(row["lts__t_requests_srcunit_tex_op_read.sum"])
    sectors = m.number(row["lts__t_sectors_srcunit_tex_op_read.sum"])
    extra, joules, share = found["scattered loads"]
    assert extra == pytest.approx(requests - sectors / 4)
    assert joules == pytest.approx(extra * model.pj["L2 read request"] * 1e-12, rel=0.2)
    assert share == pytest.approx(joules / p.energy_j)
    row, p = kernels["transpose"][energy_diagnose.pick(kernels["transpose"], "best")[0]]
    assert [name for name, *_ in energy_diagnose.problems(model, row, p)] in ([], ["slow for its work"])
    result = tool("energy_diagnose.py", "--model", MODEL, "--validation", os.path.join(DATA, "heldout3", "P5_HeldOut3"),
                  "--kernels", "gesummv", "--config", "all")
    assert result.returncode == 0 and "scattered loads" in result.stdout and "coalesce" in result.stdout


def test_add_clock_adds_a_memory_clock_at_the_calibration_sm_clock(tmp_path):
    """A probe run at the calibration SM clock but another memory clock (its rows' memory_clock_mhz) becomes an entry
    "1200@5001" with memory_clock_mhz; rows at that memory clock are then priced with it."""
    def slower_memory(row):
        row["memory_clock_mhz"] = "5001"
        if row.get("pj_per_access") not in (None, "", "-", "nan"):
            row["pj_per_access"] = repr(0.9 * float(row["pj_per_access"]))
    run = edited_rows(tmp_path, CALIBRATION_RUN, "Mem5001", slower_memory)
    with open(os.path.join(DATA, CALIBRATION_RUN + "_energy_table.json")) as file:
        table = json.load(file)
    table["sm_clock_mhz"] = 1200.0
    table["baseline"]["mean_w"] = 70.0
    for fit in table["fits"]:
        if fit.get("pj_per_access") is not None:
            fit["pj_per_access"] *= 0.9
    with open(run + "_energy_table.json", "w") as file:
        json.dump(table, file)
    output = str(tmp_path / "out.model.json")
    result = tool("add_clock.py", "--model", MODEL, "--power", run, "--fit", "ols", "--output", output)
    assert "memory 5001 MHz" in result.stdout, result.stdout
    data = json.load(open(output))
    entry = data["clocks"]["1200@5001"]
    assert entry["memory_clock_mhz"] == 5001.0 and entry["baseline"]["mean_w"] == pytest.approx(70.0, abs=0.001)
    for domain in ("SM", "L2", "DRAM"):
        assert entry["scales"][domain] == pytest.approx(0.9, rel=0.01), result.stdout
    assert set(data["clocks"]) >= set(json.load(open(MODEL))["clocks"])  # the SM clocks stay
    model = energy_predictor.Model.load(output)
    assert model.baseline_w(None, 1200.0, 5001.0) == pytest.approx(70.0, abs=0.001)
    again = tool("add_clock.py", "--model", output, "--power", run, "--output", output)
    assert "replaces the file's entry for 1200@5001" in again.stdout


def test_add_clock_weighted_prevents_unphysical_scale_at_900mhz(tmp_path):
    """Under noisy low-power probes below calibration clock, unconstrained ols fits SM > 1 and warns, while
    --fit weighted keeps SM <= 1.0 and DRAM within [0.95, 1.05]."""
    def downclock_with_low_power_spike(row):
        row["sm_clock_mhz"] = "900"
        if row["level"] != "baseline" and row.get("pj_per_access"):
            pw = counter_table.number(row.get("power_w"))
            bw = counter_table.number(row.get("baseline_w"))
            # Low-power probes get an inflated reading while high-power compute stays <= 0.90x
            scale = 1.28 if (pw - bw) < 12.0 else 0.88
            row["pj_per_access"] = repr(scale * float(row["pj_per_access"]))

    run = edited_rows(tmp_path, CALIBRATION_RUN, "Clk900Noisy", downclock_with_low_power_spike)
    with open(os.path.join(DATA, CALIBRATION_RUN + "_energy_table.json")) as file:
        table = json.load(file)
    table["sm_clock_mhz"] = 900.0
    for fit in table["fits"]:
        if fit.get("pj_per_access") is not None:
            pw = fit.get("fixed_w")
            fit["pj_per_access"] *= 1.12
    with open(run + "_energy_table.json", "w") as file:
        json.dump(table, file)

    ols_out = str(tmp_path / "ols.model.json")
    ols = tool("add_clock.py", "--model", MODEL, "--power", run, "--fit", "ols", "--output", ols_out)
    assert "unphysical scale" in ols.stdout

    wt_out = str(tmp_path / "wt.model.json")
    tool("add_clock.py", "--model", MODEL, "--power", run, "--output", wt_out)
    scales = json.load(open(wt_out))["clocks"]["900"]["scales"]
    assert 0.1 <= scales["SM"] <= 1.0 + 1e-9
    assert 0.95 - 1e-9 <= scales["DRAM"] <= 1.05 + 1e-9
