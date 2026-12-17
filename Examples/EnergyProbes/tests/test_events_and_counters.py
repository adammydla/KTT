"""Tests for CSV parsing, CUPTI counter metadata, event extraction, NCU counters, and SASS analysis."""

import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess

import pytest

import check_chip_metrics
import check_sass
import counter_table
import energy_events
import energy_model
import energy_predictor
import ncu_counters
import opcode_energy
from conftest import (
    CURRENT_VALIDATION,
    DATA,
    MODEL,
    NCU_RUN,
    ROOT,
    TENSOR_DMMA,
    TENSOR_HFMA2,
    TURING_MODEL,
    tool,
    with_tensor_extras,
)


def test_read_rows_repairs_a_comma_in_the_note(tmp_path):
    path = tmp_path / "run.csv"
    path.write_text("probe,note,counter_a,counter_b\n"
                    "p1,plain,1,2\n"
                    "p2,25 of 68 SMs without 4 blocks, 11 sharing a stripe,3,4\n"
                    "p3,,5,\n")
    rows = counter_table.read_rows(str(path))
    assert [r["counter_a"] for r in rows] == ["1", "3", "5"]
    assert rows[1]["note"] == "25 of 68 SMs without 4 blocks, 11 sharing a stripe"
    assert rows[1]["counter_b"] == "4" and rows[2]["counter_b"] == ""


def test_reference_runs_have_no_shifted_rows():
    for name in ("Probes.csv", "Profile.csv", "Validation_validation.csv"):
        with open(os.path.join(DATA, name), newline="") as file:
            lengths = {len(fields) for fields in csv.reader(file)}
        assert len(lengths) == 1, name


def test_instruction_events_add_up_to_the_instructions(validation):
    for configurations in validation.values():
        for _, row, _, _, _ in configurations:
            counts = energy_events.events(row)
            total = energy_events.counter(row, "smsp__inst_executed.sum")
            instructions = sum(v for k, v in counts.items() if k.startswith("inst") and k != "inst inactive lanes")
            assert instructions <= total * 1.01
            assert instructions >= 0.1 * total


def test_busy_event_follows_the_dram_rate():
    counts = {"DRAM read sector": 1e9, "DRAM write sector": 0.0}
    busy = energy_events.add_busy(dict(counts), 1e9, 95.0)["DRAM busy ns"]
    assert busy == pytest.approx(1e9 * (1 - math.exp(-32 / 95.0)))
    assert energy_events.add_busy(dict(counts), 1e9)["DRAM busy ns"] == pytest.approx(busy)
    assert energy_events.add_busy(dict(counts), 0.0)["DRAM busy ns"] == 0.0


def test_every_counter_of_the_events_is_in_the_counter_table():
    energy_events.events({})


def test_cpp_predictor_knows_the_same_events():
    with open(os.path.join(ROOT, "EnergyModel.cpp")) as file:
        source = file.read()
    for name in energy_events.EVENTS:
        assert '"' + name + '"' in source, name


def test_tensor_pipe_extras_are_priced_as_fp16_and_fp64(validation):
    _, row, _, _, _ = next(iter(validation.values()))[0]
    before, after = energy_events.events(row), energy_events.events(with_tensor_extras(row))
    assert after["inst tensor"] == pytest.approx(before["inst tensor"])
    assert after["inst fp16"] == pytest.approx(before["inst fp16"] + 1000)
    assert after["inst fp64"] == pytest.approx(before["inst fp64"] + 500)
    assert after["inst other"] == pytest.approx(before["inst other"])
    for name in energy_events.EVENTS:
        if name not in ("inst fp16", "inst fp64"):
            assert after[name] == pytest.approx(before[name]), name


def test_optional_counters_are_the_same_in_python_and_cpp():
    with open(os.path.join(ROOT, "EnergyModel.cpp")) as file:
        source = file.read()
    block = source.split("DefaultOptional = {", 1)[1].split("};", 1)[0]
    assert re.findall(r'"([^"]+)"', block) == list(energy_predictor.OPTIONAL_COUNTERS)
    for name in (TENSOR_HFMA2, TENSOR_DMMA, "smsp__inst_executed_pipe_tensor_subpipe_dmma.sum"):
        assert counter_table.ENTRIES[name].get("optional") and name in energy_predictor.OPTIONAL_COUNTERS


def test_counter_table_marks_newer_counters():
    for name in ("smsp__inst_executed_pipe_tc.sum", "smsp__inst_executed_pipe_tmem.sum",
                 "smsp__inst_executed_pipe_tensor_op_gmma.sum", "smsp__inst_executed_pipe_tma.sum",
                 "lrc__ilc_output_sectors.sum"):
        assert counter_table.ENTRIES[name]["min_cc"] >= 9.0 and "use" in counter_table.ENTRIES[name], name
    with open(os.path.join(ROOT, "CounterTable.cpp")) as file:
        assert 'entry.contains("min_cc")' in file.read()


def test_counter_table_has_the_kernel_time_counter():
    entry = counter_table.ENTRIES["gpu__time_duration.sum"]
    assert "use" in entry and "feeds" not in entry


def test_models_request_the_kernel_time_and_the_thread_count(tmp_path, cpp_harness):
    wanted = {"gpu__time_duration.sum", "smsp__thread_inst_executed.sum"}
    legacy = json.load(open(MODEL))
    legacy["counters"]["optional"] = [n for n in legacy["counters"]["optional"] if n not in wanted]
    legacy_path = tmp_path / "legacy.model.json"
    legacy_path.write_text(json.dumps(legacy))
    for path in (MODEL, TURING_MODEL, str(legacy_path)):
        m = energy_predictor.Model.load(path)
        assert wanted <= set(m.counter_names()), path
        names = subprocess.run([cpp_harness, "counters", path], stdout=subprocess.PIPE,
                               universal_newlines=True).stdout.split()
        assert wanted <= set(names), path
        assert not wanted & set(m.required)
    m = energy_predictor.Model.load(MODEL)
    _, row, _, _, _ = next(iter(energy_predictor.from_validation_csv(CURRENT_VALIDATION).values()))[0]
    minimal = {name: row[name] for name in m.counter_names() if name in row and name not in wanted}
    assert m.predict(minimal, 0.01, strict=True).energy_j > 0


def test_negative_lane_counts_count_as_zero(validation):
    _, row, _, _, _ = next(iter(validation.values()))[0]
    bad = dict(row, **{"sm__thread_inst_executed_pipe_alu_pred_on.sum": "-320"})
    assert energy_events.events(bad)["inst alu"] == 0.0


def test_check_chip_metrics(tmp_path):
    def listing(path, drop=()):
        names = {name.split(".", 1)[0] for name in counter_table.NAMES} - set(drop)
        path.write_text("Device TU102 (no GPU)\n" + "".join(f"{n}   Counter   # something\n" for n in sorted(names)))
        return str(path)

    full = tool("check_chip_metrics.py", "--metrics", listing(tmp_path / "ga102.txt"))
    assert "compute capability 8.6" in full.stdout and "MISSING" not in full.stdout
    no_dram = tool("check_chip_metrics.py", "--metrics", listing(
        tmp_path / "gb10b.txt",
        ("dram__sectors_read", "dram__sectors_write", "dram__sectors_op_read", "dram__sectors_op_write"),
    ), check=False)
    assert no_dram.returncode == 1 and "DRAM read sector" in no_dram.stdout
    turing = tool("check_chip_metrics.py", "--metrics", listing(
        tmp_path / "tu102.txt",
        ("smsp__inst_executed_op_ldgsts", "smsp__inst_executed_pipe_tensor_op_dmma",
         "smsp__inst_executed_pipe_tensor_op_hmma_type_hfma2"),
    ))
    assert "compute capability 7.5" in turing.stdout and "ldgsts" not in turing.stdout


def test_chip_map_covers_every_ncu_chip():
    assert all(check_chip_metrics.chip_cc(chip) is not None for chip in check_chip_metrics.KNOWN_CHIPS)
    expected = {"gb10b": 11.0, "gb20b": 12.1, "gb20c": 12.1, "gb110": 10.3, "gb112": 10.3, "gb207": 12.0,
                "gb202": 12.0, "gb100": 10.0, "ga10b": 8.7, "ga102": 8.6, "tu102": 7.5, "gh100": 9.0, "ad102": 8.9}
    assert {chip: check_chip_metrics.chip_cc(chip) for chip in expected} == expected
    assert check_chip_metrics.chip_cc("/some/dir/gb20c.txt") == 12.1
    installed = sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"))
    if installed:
        listed = subprocess.run([installed[-1], "--list-chips"], capture_output=True, text=True).stdout
        chips = [chip.strip() for chip in listed.replace("\n", ",").split(",") if chip.strip()]
        assert chips and all(check_chip_metrics.chip_cc(chip) is not None for chip in chips), chips


def test_wavefront_counter_has_its_hopper_and_blackwell_name(tmp_path):
    def listing(path, drop):
        names = {name.split(".", 1)[0] for name in counter_table.NAMES} - set(drop)
        path.write_text("".join(f"{n}   Counter   # something\n" for n in sorted(names)))
        return str(path)

    lg = "l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read"
    hopper = tool("check_chip_metrics.py", "--metrics", listing(tmp_path / "gh100.txt", (lg,)))
    assert "via l1tex__data_pipe_lsu_wavefronts_mem_lgds_cmd_read.sum" in hopper.stdout and "MISSING" not in hopper.stdout
    neither = tool("check_chip_metrics.py", "--metrics",
                   listing(tmp_path / "gb202.txt", (lg, lg.replace("_lg_", "_lgds_"))), check=False)
    assert neither.returncode == 1 and "L1 read wavefront" in neither.stdout


def test_ncu_counters_agree_with_ktt():
    result = tool("ncu_counters.py", "--output", NCU_RUN, "--compare", "P5_Profile")
    assert "172 probes in both runs" in result.stdout and re.search(r"(\d+) of \1 counters agree within 0.5 %", result.stdout)


def test_model_from_ncu_counters_equals_the_shipped_one(tmp_path):
    output, reference = tmp_path / "ncu.model.json", tmp_path / "cupti.model.json"
    for counters, path in ((NCU_RUN, output), ("P5_Profile", reference)):
        tool("build_model.py", "--power", "P5_Probes,P5_Lanes", "--add-power", "l1stride/I3_Probes", "--counters",
             f"{counters},P5_LanesProfile,l1stride/I3_Profile", "--calibration", "AllMany2Dev2,P5_Val",
             "--output", str(path))
    ncu, shipped = energy_predictor.Model.load(str(output)), energy_predictor.Model.load(str(reference))
    for name, energy in shipped.pj.items():
        tol = 0.15 if name in ("L2 sector miss request", "DRAM row walk ns") else 0.015
        assert ncu.pj[name] == pytest.approx(energy, rel=tol, abs=1.0), name
    assert ncu.uncertainty["dynamic_relative_sd"] == pytest.approx(shipped.uncertainty["dynamic_relative_sd"], abs=0.002)


def test_ncu_counters_merge(tmp_path):
    rows = tmp_path / "Run.csv"
    rows.write_text("probe,operation,level,width_bytes,footprint_bytes,duty_pct,accesses_per_launch,note\n"
                    "global,ld,L2,4,2097152,100,1000,\ncompute,ffma,compute,0,0,100,2000,\n")
    export = tmp_path / "Run_ncu.csv"
    export.write_text('"ID","Kernel Name","dram__sectors_read.sum","l1tex__data_pipe_lsu_wavefronts_mem_lgds_cmd_read.sum",'
                      '"smsp__inst_executed.sum"\n"","","sector","","inst"\n'
                      '"0","probeGlobal","12","34","1,234"\n"1","probeCompute","0","0","5678"\n')
    count, _ = ncu_counters.merge(str(rows), str(export))
    assert count == 2
    merged = counter_table.read_rows(str(rows))
    assert merged[0]["smsp__inst_executed.sum"] == "1234" and merged[1]["smsp__inst_executed.sum"] == "5678"
    assert merged[0]["l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read.sum"] == "34"
    assert "probeGlobal" in merged[0]["note"]
    export.write_text(export.read_text().rsplit("\n", 2)[0] + "\n")
    with pytest.raises(SystemExit, match="probe launches"):
        ncu_counters.merge(str(rows), str(export))


def test_dram_stand_ins_and_system_memory_on_the_ncu_run():
    result = tool("check_run.py", "P5_Probes", "--counters", NCU_RUN, check=False)
    assert "PASS  L2 fills / DRAM read sectors       71 probes at DRAM, median 1.000" in result.stdout
    assert "WARN  L2 write misses / DRAM write sectors" in result.stdout
    assert "PASS  no system-memory traffic" in result.stdout
    assert "PASS  duty windows met (compute probes)" in result.stdout and "dfma at duty 25: ran at 29 %" in result.stdout
    assert counter_table.CANONICAL["lts__d_sectors_fill_device.sum"] == "dram__sectors_read.sum"
    assert counter_table.ENTRIES["lts__d_sectors_fill_device.sum"]["min_cc"] == 12.1


@pytest.mark.skipif(
    not os.environ.get("EP_SLOW")
    or not shutil.which("nvcc", path=os.environ.get("PATH", "") + os.pathsep + "/usr/local/cuda/bin"),
    reason="set EP_SLOW=1 (needs a CUDA toolkit, no GPU)",
)
def test_sass_checks():
    result = tool("check_sass.py", "--arch", "75,86,90", check=False)
    assert result.returncode == 0 and "all checks passed" in result.stdout, result.stdout[-3000:]


def test_sass_loop_finder_accepts_uniform_branches():
    body = [(0x100 + 16 * i, "DADD R2, R2, R4") for i in range(64)]
    for branch in ("BRA.U !UP0, 0x100", "@!P0 BRA 0x100", "BRA.U UP1, 0x100", "BRA 0x100", "@!PT BRA 0x100"):
        addressed = body + [(0x100 + 16 * 64, "ISETP.GE.U32.AND P0, PT, R6, R7, PT"), (0x100 + 16 * 65, branch),
                            (0x100 + 16 * 66, "ATOMS.CAST.SPIN.64 P0, [R2], R4, R6"),
                            (0x100 + 16 * 67, "BRA.U !UP0, 0x100" if "ATOMS" in branch else "@!P0 BRA 0x100c")]
        assert check_sass.main_loop(addressed[:66]).get("DADD") == 64, branch
    assert check_sass.opcode_count_wanted(7, "IADD3", {"IADD3": 32, "UIADD3.64": 1, "IADD.64": 1}) == 32
    assert check_sass.opcode_count_wanted(7, "IADD3", {"IADD3": 33, "UIADD3": 1, "UIADD3.X": 1}) == 33
    assert check_sass.opcode_count_wanted(8, "LOP3.LUT", {"LOP3.LUT": 32, "ULOP3.LUT": 1}) == 32
    assert check_sass.opcode_count_wanted(8, "LOP3.LUT", {"LOP3.LUT": 33}) == 33
    assert check_sass.opcode_count_wanted(4, "DADD", {"DADD": 64}) == 64
    nops = [(0x100, "DFMA R2, R4, R2, R6")] + [(0x110 + 16 * i, "NOP") for i in range(4)] + [(0x150, "BRA.U !UP0, 0x100")]
    assert check_sass.nop_padding(nops) == (4, 6, "DFMA", 1)


def test_the_simple_opcode_probes_have_one_name_everywhere():
    """kernels/Compute.cu, Common.h, Common.cpp, check_sass.py and opcode_energy.py number the same probes."""
    with open(os.path.join(ROOT, "Common.cpp")) as file:
        names = re.search(r"std::string OpcodeName.*?\{(\"\?\".*?)\};", file.read(), re.S).group(1)
    names = re.findall(r'"([^"]+)"', names)
    with open(os.path.join(ROOT, "Common.h")) as file:
        header = file.read()
    first, last = (int(re.search(rf"OpcodeSimple{which} = (\d+)", header).group(1)) for which in ("First", "Last"))
    assert list(opcode_energy.SIMPLE_OPCODES) == list(check_sass.OPCODE_SIMPLE) == list(range(first, last + 1))
    assert len(names) == last + 1
    for code, (name, _, pipe) in {**opcode_energy.OPCODES, **opcode_energy.REUSE_OPCODES, **opcode_energy.SIMPLE_OPCODES}.items():
        assert names[code] == name and pipe in energy_events.EVENTS, code
    with open(os.path.join(ROOT, "kernels", "Compute.cu")) as file:
        kernel = file.read()
    assert f"#define OPCODE_SIMPLE (COMPUTE_OPCODE >= {first} && COMPUTE_OPCODE <= {last})" in kernel
    assert all(f"COMPUTE_OPCODE == {code}" in kernel for code in range(first, last + 1))


def test_only_consumer_blackwell_is_asked_for_its_second_alu():
    names = ["smsp__inst_executed_pipe_aluheavy.sum", "smsp__inst_executed_pipe_fmaheavy_subpipe_alulite.sum"]
    assert all(counter_table.ENTRIES[name]["min_cc"] == 12.0 and "feeds" not in counter_table.ENTRIES[name] for name in names)
    for cc, asked in ((8.6, False), (10.0, False), (12.0, True)):
        entries, _, _ = counter_table.coverage(set(), cc)
        assert all((name in entries) == asked for name in names), cc


def test_sass_check_plans_the_tensor_probes_per_architecture():
    assert [check_sass.planned(13, a) for a in (75, 80, 86, 90, 100)] == [False, True, True, True, True]
    assert [check_sass.planned(16, a) for a in (86, 89, 90, 100, 120, 121)] == [False, True, False, False, True, True]
    assert set(check_sass.TENSOR_OPCODES) == {13, 14, 15, 16}


def test_tensor_probes_stay_out_of_the_fit():
    tensor = {"compute dmma", "compute hmma-sparse", "compute qmma-fp8"}
    assert energy_model.CHECK_PROBES == tensor and energy_model.IMMA_PROBE == "compute imma"
    with open(os.path.join(ROOT, "Common.cpp")) as file:
        source = file.read()
    for label in tensor | {energy_model.IMMA_PROBE}:
        assert '"' + label.split(" ", 1)[1] + '"' in source, label
