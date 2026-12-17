"""Tests for probe planning, `--dry-run`, `--analyze`, `check_run.py`, grid walk, and C++ measurement helpers."""

import contextlib
import io
import json
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

import counter_table
import energy_model
import fit_busy
from conftest import (
    ADA,
    BINARY,
    BLACKWELL,
    BLACKWELL_MT4G,
    BUFFER,
    DATA,
    MT4G,
    ROOT,
    TURING,
    TURING_V2,
    edited_rows,
    needs_binary,
    program,
    tool,
)

SECTOR = 32
L2_FOOTPRINT = 2 << 20
L1_BYTES = 108288
AFFECTED_SMS = (64, 80, 144)


def walk_sectors(kernel, sms, steps=None, blocks_per_sm=4, block_size=256, footprint=L2_FOOTPRINT):
    blocks = sms * blocks_per_sm
    per_block = block_size * 16 // SECTOR if kernel == "scatter" else block_size
    step = blocks * per_block
    mask = footprint // SECTOR - 1
    start = np.arange(blocks * per_block, dtype=np.int64)
    steps = steps or (mask + 1) // math.gcd(step, mask + 1)
    return (start[None, :] + step * np.arange(steps, dtype=np.int64)[:, None]) & mask, per_block


def walk_per_sm(kernel, sms):
    sectors, per_block = walk_sectors(kernel, sms)
    mine = np.concatenate([np.arange(b * per_block, (b + 1) * per_block) for b in range(0, 4 * sms, sms)])
    simulated = len(np.unique(sectors[:, mine])) * SECTOR
    total = L2_FOOTPRINT // SECTOR
    classes = max(math.gcd(4 * sms * per_block, total) // per_block, 1)
    formula = min(L2_FOOTPRINT, len({i * sms % classes for i in range(4)}) * (L2_FOOTPRINT // classes))
    return simulated, formula


@pytest.mark.parametrize("sms", [64, 68, 80, 82, 132, 144])
def test_grid_walk_per_sm_matches_the_planner(sms):
    for kernel in ("scatter", "partial"):
        simulated, formula = walk_per_sm(kernel, sms)
        assert simulated == formula, (kernel, simulated, formula)
        assert (simulated >= 4 * L1_BYTES) == (sms not in AFFECTED_SMS), (kernel, sms, simulated)


@pytest.mark.parametrize("kernel", ["scatter", "partial"])
@pytest.mark.parametrize("sms", [64, 80, 82])
def test_grid_walk_stays_coalesced(kernel, sms):
    sectors, _ = walk_sectors(kernel, sms, steps=64)
    total = L2_FOOTPRINT // SECTOR
    for row in sectors:
        assert np.bincount(row, minlength=total).max() == -(-len(row) // total)
    per_warp = 16 if kernel == "scatter" else 32
    warps = sectors.reshape(sectors.shape[0], -1, per_warp)
    assert np.all(warps[:, :, 0] % 4 == 0)
    assert np.all(np.diff(warps, axis=2) == 1)


@needs_binary
def test_the_planner_leaves_out_l2_rows_that_would_measure_l1(tmp_path):
    with open(MT4G) as file:
        description = json.load(file)
    for sms in (64, 68, 80, 82, 132, 144):
        description["compute"]["multiProcessorCount"] = sms
        path = tmp_path / f"sm{sms}.json"
        path.write_text(json.dumps(description))
        result = program("--mt4g", str(path), "--dry-run")
        assert result.returncode == 0, result.stdout
        assert "Footprints: L1 32 KiB, L2 2 MiB" in result.stdout and "L1 size: 108288 B" in result.stdout
        affected = sms in AFFECTED_SMS
        assert ("their L2 rows would measure L1" in result.stdout) == affected, sms
        assert f"{237 if affected else 265} configurations" in result.stdout, sms


@needs_binary
@pytest.mark.parametrize("l2_mib, l2, dram, walk", [
    (6, "2 MiB", "256 MiB", None),        # RTX 3090, RTX 2080 Ti (5.5 MiB): the same footprints as before 2026-12-16
    (5.5, "2 MiB", "256 MiB", None),
    (16, "4 MiB", "256 MiB", "512 MiB"),
    (32, "8 MiB", "256 MiB", "1 GiB"),    # RTX 4060 Ti: half of the stream's sectors came from L2 at 256 MiB
    (72, "16 MiB", "1 GiB", "2 GiB"),
])
def test_footprints_follow_the_l2_size(tmp_path, l2_mib, l2, dram, walk):
    with open(MT4G) as file:
        description = json.load(file)
    description["memory"]["l2"]["size"]["value"] = description["memory"]["l2"]["segmentSize"]["size"] = int(l2_mib * (1 << 20))
    path = tmp_path / "gpu.json"
    path.write_text(json.dumps(description))
    result = program("--mt4g", str(path), "--dry-run")
    assert result.returncode == 0, result.stdout
    line = next(line for line in result.stdout.splitlines() if line.startswith("Footprints:"))
    assert f"L2 {l2}, DRAM {dram}" in line, line
    assert (f"({walk} for locality, sub-sector and write-path" in line) if walk else ("share one walk" not in line), line


def test_check_run_passes_on_the_reference_runs():
    result = tool("check_run.py", "Probes", "--counters", "Profile")
    assert "1 warnings, 0 failed" in result.stdout and "locality, write hit their level" in result.stdout
    assert 'mem_lg_cmd_read.sum ("L1 read wavefront" counts 0)' in result.stdout    # a counter added after this run


def test_check_run_finds_a_throttled_row(tmp_path):
    def throttled(row):
        if row["operation"] == "ld" and row["level"] == "DRAM" and row["width_bytes"] == "16" and row["duty_pct"] == "100":
            row["clock_difference_pct"] = "-9.5"
    run = edited_rows(tmp_path, "Probes", "Throttled", throttled)
    shutil.copy(os.path.join(DATA, "Probes_energy_table.json"), run + "_energy_table.json")
    result = tool("check_run.py", run, check=False)
    assert result.returncode == 1 and "FAIL  SM clock of every row" in result.stdout


def test_check_run_on_the_rtx2080ti_runs():
    v5 = tool("check_run.py", "Probes", "--counters", "Profile", cwd=TURING, check=False)
    assert v5.returncode == 0 and "0 failed" in v5.stdout and "PASS  latency probes" in v5.stdout
    result = tool("check_run.py", "Probes", "--counters", "Profile", cwd=TURING_V2, check=False)
    assert "PASS  latency probes" in result.stdout
    assert "WARN  DRAM sectors per L2 read sector <= 1" in result.stdout
    assert "2 failed" in result.stdout and "FAIL  blocks placed one stripe each" in result.stdout
    assert "FAIL  single-wave launches (duration_s / active_s)" in result.stdout and "10 probes above 1.10" in result.stdout


def test_check_run_leaves_broadcast_probes_out_of_the_wavefront_check():
    result = tool("check_run.py", "Broadcast1", "--counters", "BroadcastProfile1", check=False)
    wavefronts = [line for line in result.stdout.splitlines() if "shared wavefronts as designed" in line]
    assert wavefronts and "bcast" not in wavefronts[0]


def test_busy_time_follows_the_launch_and_two_waves_are_flagged(tmp_path):
    def two_waves(row):
        if row["level"] == "DRAM" and row["operation"] == "ld" and row["width_bytes"] == "16":
            row["duration_s"] = repr(2 * float(row["active_s"]))
    run = edited_rows(tmp_path, "Probes", "Waves", two_waves)
    shutil.copy(os.path.join(DATA, "Probes_energy_table.json"), run + "_energy_table.json")
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        _, _, times = energy_model.probe_energies([run])
    rows = [r for r in counter_table.read_rows(run + ".csv")
            if r["level"] == "DRAM" and r["operation"] == "ld" and r["width_bytes"] == "16" and r["duty_pct"] == "100"]
    assert times[("DRAM", "ld", 16)][0] == pytest.approx(
        2 * float(rows[0]["active_s"]) / float(rows[0]["accesses_per_launch"]) * 1e9
    )
    assert "more than one wave" in printed.getvalue() and "DRAM ld w16" in printed.getvalue()
    result = tool("check_run.py", run, check=False)
    assert "FAIL  single-wave launches (duration_s / active_s)" in result.stdout and "ld DRAM w16 (2.00)" in result.stdout


def test_fit_busy_keeps_rows_without_a_clock_difference():
    assert fit_busy.clock_ok(math.nan) and fit_busy.clock_ok(1.5) and not fit_busy.clock_ok(-9.0)


@needs_binary
def test_dry_run_plans():
    default = program("--dry-run", "--mt4g", MT4G)
    assert default.returncode == 0 and "265 configurations (13 of them baselines)" in default.stdout
    assert len(counter_table.read_rows(os.path.join(DATA, "Probes.csv"))) == 265 - 20 - 1 - 2 + 3
    quick = program("--dry-run", "--mt4g", MT4G, "--quick")
    assert quick.returncode == 0 and "40 configurations" in quick.stdout
    profile = program("--dry-run", "--mt4g", MT4G, "--profile")
    assert profile.returncode == 0 and "185 configurations" in profile.stdout
    assert len(counter_table.read_rows(os.path.join(DATA, "Profile.csv"))) == 185 - 20 - 1 - 1
    assert "at duty 50 " in program("--dry-run", "--mt4g", MT4G, "--duty", "50", "--quick").stdout
    only = program("--dry-run", "--mt4g", MT4G, "--only", "latency,banks")
    assert only.returncode == 0 and "43 configurations (3 of them baselines)" in only.stdout


@needs_binary
def test_dry_run_tensor_group():
    assert "tensor" not in program("--dry-run", "--mt4g", MT4G).stdout.split("Plan", 1)[1].split("configurations (")[0]
    tensor = program("--dry-run", "--mt4g", MT4G, "--only", "tensor")
    assert tensor.returncode == 0 and "6 configurations (2 of them baselines)" in tensor.stdout


@needs_binary
def test_latency_group_sweeps_steady_rates():
    output = subprocess.run([BINARY, "--dry-run", "--only", "latency", "--mt4g", MT4G],
                            capture_output=True, text=True, check=True).stdout
    assert re.search(r"latency\s+24 at duty 100", output)


@needs_binary
def test_dry_run_lists_slow_paths_and_the_ncu_pass():
    result = program("--dry-run", "--mt4g", MT4G)
    assert "Slow paths on sm_86: FP64 and DMMA at 1/64 of FP32" in result.stdout
    assert "--ncu-pass" in program("--help").stdout
    refused = program("--dry-run", "--mt4g", MT4G, "--ncu-pass", "--profile")
    assert refused.returncode == 1 and "--ncu-pass is a probe run of its own" in refused.stdout


@needs_binary
def test_tune_option_for_another_gpu_is_known():
    assert "--allow-uncalibrated-device" in program("--help").stdout


@needs_binary
def test_power_reading_option():
    usage = program("--help").stdout
    assert "nvmlDeviceGetSamples" in usage and "buffer for --tune-measure" in usage and "1000 for a --tune-measure" in usage
    for reading in ("auto", "usage", "buffer"):
        assert program("--power-reading", reading, "--dry-run", "--mt4g", MT4G).returncode == 0
    wrong = program("--power-reading", "instant", "--dry-run", "--mt4g", MT4G)
    assert wrong.returncode != 0 and "--power-reading" in wrong.stdout
    zero = program("--validate-ms", "0", "--dry-run", "--mt4g", MT4G)
    assert zero.returncode != 0 and "--validate-ms must be positive" in zero.stdout


@needs_binary
def test_heldout5_and_data_modes_are_accepted():
    for extra in ([], ["--validate-data", "zeros"], ["--validate-data", "random"]):
        result = program("--dry-run", "--mt4g", MT4G, "--validate", "heldout5", *extra)
        assert result.returncode == 0, result.stdout
    assert "heldout5 = atfconv" in program("--help").stdout


@needs_binary
def test_settle_options_are_checked():
    result = program("--dry-run", "--mt4g", MT4G, "--settle", "fast")
    assert result.returncode == 1 and "--settle must be monitor or ktt" in result.stdout
    result = program("--dry-run", "--mt4g", MT4G, "--settle-sem-pct", "0")
    assert result.returncode == 1 and "--settle-sem-pct" in result.stdout


@needs_binary
@pytest.mark.parametrize("arguments, message", [
    (["--duty", "abc"], "--duty"),
    (["--duty", "0"], "--duty"),
    (["--only", "texture"], "--only"),
    (["--block-size", "100"], "--block-size"),
    (["--max-power-diff", "-1"], "--max-power-diff"),
    (["--unroll", "6"], "--unroll"),
    (["--validate", "all", "--profile"], "--profile"),
    (["--tune", "gemm"], "--model-file"),
    (["--tune", "gemm", "--model-file", "x", "--tune-measure", "some"], "--tune-measure"),
    (["--tune", "mixed", "--model-file", "x"], "--tune"),
    (["--tune", "gemm", "--model-file", "x", "--accounting", "idle"], "--accounting"),
    (["--tune", "gemm", "--model-file", "x", "--idle-w", "40"], "--idle-w"),
    (["--tune", "gemm", "--model-file", "x", "--max-energy-increase", "-1"], "--max-energy-increase"),
    (["--no-such-option"], "Unknown option"),
    (["--validate", "heldout9"], "--validate"),
    (["--tune", "gemm", "--model-file", "x", "--tune-memory-clocks", "5001"], "--memory-clock-command"),
    (["--tune", "gemm", "--model-file", "x", "--tune-memory-clocks", "5001", "--memory-clock-command", "lock"], "{mhz}"),
    (["--tune", "gemm", "--model-file", "x", "--tune-power-limits", "250"], "--power-limit-command"),
    (["--tune", "gemm", "--model-file", "x", "--tune-power-limits", "250", "--power-limit-command", "pl 250"], "{w}"),
    (["--tune", "gemm", "--model-file", "x", "--tune-power-limits", "0", "--power-limit-command", "pl {w}"], "above 0"),
    (["--tune", "gemm", "--model-file", "x", "--power-limit-command", "pl {w}"], "goes with --tune-power-limits"),
    (["--validate", "reduction,sortreduce"], "cannot run together"),
    (["--validate", "gemm", "--validate-data", "zeros"], "--validate-data"),
    (["--validate", "atfconv", "--validate-data", "ones"], "--validate-data"),
])
def test_bad_options_are_refused(arguments, message):
    result = program("--dry-run", "--mt4g", MT4G, *arguments)
    assert result.returncode == 1 and message in result.stdout


@needs_binary
def test_analyze_reproduces_the_energy_table(tmp_path):
    shutil.copy(os.path.join(DATA, "Probes.csv"), tmp_path / "Probes.csv")
    prefix = str(tmp_path / "again")
    result = program("--analyze", str(tmp_path / "Probes"), "--mt4g", MT4G, "--output", prefix)
    assert result.returncode == 0, result.stdout[-2000:]
    with open(prefix + "_energy_table.json") as file:
        again = json.load(file)
    with open(os.path.join(DATA, "Probes_energy_table.json")) as file:
        reference = json.load(file)
    key = lambda f: (f["level"], f["operation"], f["width_bytes"])  # noqa: E731
    fits = {key(f): f["pj_per_access"] for f in reference["fits"]}
    assert len(again["fits"]) == len(fits)
    for fit in again["fits"]:
        assert fit["pj_per_access"] == pytest.approx(fits[key(fit)], rel=1e-6)
    assert again["baseline"]["slope_w_per_c"] == pytest.approx(reference["baseline"]["slope_w_per_c"], rel=1e-6)
    assert again["idle"][0]["power_w"] == pytest.approx(reference["idle"][0]["power_w"], rel=1e-6)
    before = counter_table.read_rows(os.path.join(DATA, "Probes.csv"))
    after = counter_table.read_rows(prefix + ".csv")
    assert len(after) == len(before)
    for a, b in zip(before, after):
        assert a["operation"] == b["operation"] and a["note"] == b["note"]
        if a["pj_per_access"]:
            assert float(b["pj_per_access"]) == pytest.approx(float(a["pj_per_access"]), rel=1e-6)


@needs_binary
def test_analyze_keeps_measurement_notes_and_reads_crlf(tmp_path):
    source = os.path.join(DATA, "rtx2080ti_v2", "Probes.csv")
    with open(source, newline="") as file:
        text = file.read().replace("\r\n", "\n")
    (tmp_path / "Probes.csv").write_bytes(text.replace("\n", "\r\n").encode())
    prefix = str(tmp_path / "again")
    result = program("--analyze", str(tmp_path / "Probes"),
                     "--mt4g", os.path.join(ROOT, "models", "NVIDIA_GeForce_RTX_2080_Ti.json"), "--output", prefix)
    assert result.returncode == 0, result.stdout[-2000:]
    before = [r["note"] for r in counter_table.read_rows(source)]
    after = [r["note"] for r in counter_table.read_rows(prefix + ".csv")]
    assert len(before) == len(after)
    kept = sum("registers:" in a for a in after)
    assert kept == sum("registers:" in b for b in before) and kept > 0


def test_clock_mismatch_warns_only_beyond_one_clock_step(cpp_harness):
    lines = subprocess.run([cpp_harness, "clock_mismatch"], stdout=subprocess.PIPE,
                           universal_newlines=True, check=True).stdout.splitlines()
    warned = [line.split("|", 1)[0] == "1" for line in lines]
    assert warned == [False, False, True, False, True, True, False, True, False, False, False, True]
    assert "ran at 1230 MHz under load, not at the expected 1200 MHz" in lines[2]
    assert "memory clock ran at 9751 MHz" in lines[5] and "step of 4750 MHz" not in lines[5]


@pytest.mark.parametrize("calibration, clocks, taken", [
    ("1792", ("900", "1800"), "1800 0"),             # a lock of 1800 MHz that NVML reads as 1792 (RTX 5050)
    ("1200", ("900", "1200", "1350"), "1200 0"),
    ("1200", ("-1", "1500", "1350"), "1350 0.125"),  # not in the list: the nearest one; a free clock only if there is no other
    ("1200", ("-1",), "-1 inf"),
    ("1200", ("0",), "0 0"),                         # no --tune-clocks
])
def test_the_counter_pass_runs_at_the_clock_nearest_to_the_calibration(cpp_harness, calibration, clocks, taken):
    out = subprocess.run([cpp_harness, "clock_distance", calibration, *clocks], stdout=subprocess.PIPE, universal_newlines=True, check=True)
    assert out.stdout.strip() == taken


def test_check_run_finds_the_rtx5050_probes_that_miss_dram():
    result = tool("check_run.py", "Probes", "--counters", "Profile", cwd=BLACKWELL, check=False).stdout
    assert "PASS  no clock limiter active            0 rows with limiters; 153 rows have the flag sw-power-cap without effect" in result
    level = next(line for line in result.splitlines() if "rows, sub-sector, write path: level" in line)
    assert level.startswith("WARN") and "rows-w4 w4 0.00" in level and "22 loads" in level
    low = tool("check_run.py", "LowRows", "--counters", "LowRowsProfile", cwd=BLACKWELL, check=False).stdout
    assert "4 loads; 1 off (share of the L2 sectors that came from DRAM): rows-w1 w4 0.01" in low
    for cwd, run in ((TURING, "Profile"), (DATA, "P5_Profile")):  # a smaller L2: every one of them reads DRAM
        name = "Probes" if run == "Profile" else "P5_Probes"
        assert "PASS  rows, sub-sector, write path: level" in tool("check_run.py", name, "--counters", run, cwd=cwd, check=False).stdout


@needs_binary
def test_the_rows_probe_walks_more_than_the_l2():
    for blocks in ("1", "4"):
        result = program("--mt4g", BLACKWELL_MT4G, "--dry-run", "--only", "rows", "--blocks-per-sm", blocks)
        assert result.returncode == 0, result.stdout
        assert "walk at least 160 MiB together, 6.7 times the L2" in result.stdout, result.stdout
    small = program("--mt4g", BLACKWELL_MT4G, "--dry-run", "--only", "rows", "--l2-kib", str(2 * 1024 * 1024))
    assert "WARNING: the rows probe walks less than 2x the L2" in small.stdout, small.stdout


@needs_binary
def test_the_opcode_group_has_the_simple_operations():
    plan = program("--mt4g", MT4G, "--dry-run", "--only", "opcodes").stdout
    line = next(line for line in plan.splitlines() if line.strip().startswith("opcodes"))
    duties = len(line.split("duty", 1)[1].split()[0].split("/"))
    assert int(line.split()[1]) == (19 + 7 + 6) * duties, line


def test_power_settled_on_synthetic_readings(cpp_harness):
    out = subprocess.run([cpp_harness, "power_settled"], stdout=subprocess.PIPE,
                         universal_newlines=True, check=True).stdout.split()
    ampere, turing, ramp, step, short, ampere_energy, ramp_energy = (int(x) for x in out)
    assert ampere == 1 and turing == 1 and ampere_energy == 1
    assert ramp == 0 and step == 0 and short == 0 and ramp_energy == 0


def test_measured_energy_does_not_depend_on_where_a_pause_lies(cpp_harness):
    """Power and wall time from the same part of the window (2026-12-16, found on the RTX 4060 Ti)."""
    lines = subprocess.run([cpp_harness, "measure_window"], stdout=subprocess.PIPE, universal_newlines=True,
                           check=True).stdout.splitlines()
    rows = [list(map(float, line.split())) for line in lines[:-1]]
    assert len(rows) == 10 and rows[0][0] == -1.0
    exact = (200.0 - 115.0) * 0.01
    assert rows[0][1] == pytest.approx(exact, rel=1e-6) and rows[0][2] == pytest.approx(exact, rel=1e-6)
    now, before = ([row[i] / exact - 1 for row in rows[1:]] for i in (1, 2))
    assert max(map(abs, now)) < 0.04    # what 20 ms samples allow at the edges of a 150 ms pause
    assert max(before) > 0.13 and min(before) < -0.13
    skipped = [float(v) for v in lines[-1].split()]
    assert skipped == pytest.approx([2, 2, 0.3, 0, 4, 0.3, 1, 1, 0.6, 0, 2, 0.6, 1, 1, 1.4, 0, 1, 1.4])


def test_check_run_names_a_counter_the_run_does_not_have():
    result = tool("check_run.py", "Probes", "--counters", "Profile", cwd=ADA, check=False)
    assert "WARN  every event has its counters" in result.stdout
    assert 'idc__requests_lookup_miss_tag_miss.sum ("const L1 miss" counts 0)' in result.stdout
    assert result.stdout.count("its level cannot be checked") == 2 and "nan %" not in result.stdout
    assert "1 failed" in result.stdout    # the locality probes: the footprint was only 8 times the 32 MiB L2
    assert "PASS  every event has its counters" in tool("check_run.py", "Probes", "--counters", "Profile", cwd=TURING).stdout


def test_short_buffer_measurement_orders_like_the_long_one():
    def energies(name):
        return {(r["kernel"], r["configuration"]): (float(r["energy_j"]), float(r["temperature_c"]))
                for r in counter_table.read_rows(os.path.join(BUFFER, name)) if r["energy_j"] not in ("", "nan")}

    long, short = energies("BufA_validation.csv"), energies("BufC_validation.csv")
    keys = sorted(set(long) & set(short))
    assert len(keys) == 140
    ratios = sorted(short[k][0] / long[k][0] for k in keys)
    assert -0.012 < ratios[len(ratios) // 2] - 1 < -0.004
    assert -2.5 < sum(short[k][1] - long[k][1] for k in keys) / len(keys) < -1.0
    right = total = 0
    for kernel in {k for k, _ in keys}:
        ks = [k for k in keys if k[0] == kernel]
        chosen = min(ks, key=lambda k: short[k][0])
        assert long[chosen][0] / min(long[k][0] for k in ks) - 1 < 0.005
        for i in ks:
            for j in ks:
                if long[i][0] * 1.02 < long[j][0]:
                    total += 1
                    right += short[i][0] < short[j][0]
    assert total > 900 and right == total
