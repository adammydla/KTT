"""Shared pytest fixtures, dataset paths, CLI runners, and session-cached C++ test harness."""

import csv
import json
import math
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
DATA = os.path.join(HERE, "data")

MODEL = os.path.join(ROOT, "models", "rtx3090.model.json")
TURING_MODEL = os.path.join(ROOT, "models", "rtx2080ti.model.json")
ADA_MODEL = os.path.join(ROOT, "models", "rtx4060ti.model.json")
BLACKWELL_MODEL = os.path.join(ROOT, "models", "rtx5050.model.json")
MT4G = os.path.join(ROOT, "models", "NVIDIA_GeForce_RTX_3090.json")
BLACKWELL_MT4G = os.path.join(ROOT, "models", "NVIDIA_GeForce_RTX_5050.json")
BINARY = os.environ.get("EP_BINARY", os.path.join(ROOT, "..", "..", "Build", "x86_64_Release", "EnergyProbesCuda"))

MODEL_6CCD32BB = os.path.join(DATA, "model_6ccd32bb", "rtx3090_1200mhz.model.json")
MODEL_68718EA4 = os.path.join(DATA, "model_68718ea4", "rtx3090_1200mhz.model.json")
PREVIOUS_MODEL = os.path.join(DATA, "previous_model", "rtx3090_1200mhz.model.json")
PREVIOUS_OPCODES = os.path.join(DATA, "previous_model", "rtx3090_1200mhz.opcodes.json")
APP_MODEL = os.path.join(DATA, "model_6ccd32bb", "rtx3090_1200mhz.app.json")
OPCODE_TABLE = os.path.join(DATA, "model_6ccd32bb", "rtx3090_1200mhz.opcodes.json")

TURING = os.path.join(DATA, "rtx2080ti")
TURING_V2 = os.path.join(DATA, "rtx2080ti_v2")
ADA = os.path.join(DATA, "rtx4060ti")
BLACKWELL = os.path.join(DATA, "rtx5050")
APPS = os.path.join(DATA, "apps")
NCU_RUN = os.path.join(DATA, "ncu", "NcuProfile1")
BUFFER = os.path.join(DATA, "buffer")

VALIDATION = os.path.join(DATA, "Validation_validation.csv")
CURRENT_VALIDATION = os.path.join(DATA, "P5_Val_validation.csv")
KTT_JSON = os.path.join(DATA, "Ktt_P5Val_gemm_counters.json")

REFERENCE_POWER = "P5_Probes,P5_Lanes"
REFERENCE_ADDED = "l1stride/I3_Probes,reuse/Reuse1,reuse/Reuse2,reuse/Reuse3,lowrows/LowRows1"
REFERENCE_COUNTERS = "P5_Profile,P5_LanesProfile,l1stride/I3_Profile,reuse/ReuseProfile1,lowrows/LowRowsProfile1"
REFERENCE_RUNS = ("--power", REFERENCE_POWER, "--add-power", REFERENCE_ADDED, "--counters", REFERENCE_COUNTERS)
REFERENCE_CALIBRATION = "AllMany2Dev2,P5_Val"
CALIBRATION_RUN = "P5_Probes"
REFERENCE_POOL = ",".join(
    ["recount/AllMany2b", "recount/KttMany1b", "P5_Val", "heldout3/P5_HeldOut3",
     "pool/Clk1200_Val", "pool/Clk1200_Val2", "buffer/BufA", "pool/BufB"]
    + [f"pool/Sweep{s}_{k}" for s in (1, 2)
       for k in ("atfconv", "bicg", "convolution", "gemm", "ktconvolution", "nbody", "pnpoly", "transpose")]
)
NEW_GPU_RUNS = ("--power", "Probes,Lanes", "--add-power", "L1,Reuse1,Reuse2,Reuse3,LowRows",
                "--counters", "Profile,LanesProfile,L1Profile,ReuseProfile,LowRowsProfile")
BLACKWELL_NINE = "Validation,ValidationRed,Validation2,ValidationRed2"
BLACKWELL_VALIDATION = BLACKWELL_NINE + "," + ",".join(
    "Unseen_" + k for k in ("atax1", "atfconv", "conv2d", "conv3d", "corrstd", "fdtd2d", "gesummv", "jacobi2d", "mvt2", "radixblocks",
                            "radixoffsets", "sortreduce", "syr2k", "syrk"))
ADA_VALIDATION = ",".join(f"Validation{n}_{s}" for n in ("", "2") for s in ("all", "heldout", "heldout2"))
PREVIOUS_RUNS = ("--power", "Probes,Tensor1,LatSweep1,Rows1,Lanes1", "--counters", "Profile2,LanesProfile2")

TENSOR_HFMA2 = "smsp__inst_executed_pipe_tensor_op_hmma_type_hfma2.sum"
TENSOR_DMMA = "smsp__inst_executed_pipe_tensor_op_dmma.sum"
TENSOR_IMMA = "smsp__inst_executed_pipe_tensor_op_imma.sum"

sys.path.insert(0, TOOLS)
import counter_table  # noqa: E402
import energy_predictor  # noqa: E402

needs_binary = pytest.mark.skipif(not os.path.isfile(BINARY), reason="EnergyProbesCuda is not built")


def tool(name, *arguments, cwd=DATA, check=True):
    result = subprocess.run([sys.executable, os.path.join(TOOLS, name)] + list(arguments), cwd=cwd,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if check:
        assert result.returncode == 0, result.stdout
    return result


def program(*arguments):
    directory = os.path.dirname(os.path.abspath(BINARY))
    environment = dict(os.environ, LD_LIBRARY_PATH=directory + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
    return subprocess.run([os.path.abspath(BINARY)] + list(arguments), cwd=directory, env=environment,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)


def make_prediction(energy, dynamic, seconds, label=""):
    return energy_predictor.Prediction(
        energy_j=energy, sd_j=0.06 * dynamic, dynamic_j=dynamic, baseline_j=energy - dynamic,
        kernel_s=seconds, power_w=energy / seconds, events={}, shares={}, warnings=[], label=label,
    )


def edited_run(tmp_path, name, change):
    rows = counter_table.read_rows(os.path.join(DATA, CALIBRATION_RUN + ".csv"))
    path = tmp_path / (name + ".csv")
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            if row["level"] != "baseline" and row["pj_per_access"]:
                change(row)
            writer.writerow(row)
    return str(tmp_path / name)


def edited_rows(tmp_path, source, name, change):
    rows = counter_table.read_rows(os.path.join(DATA, source + ".csv"))
    path = tmp_path / (name + ".csv")
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            change(row)
            writer.writerow(row)
    return str(tmp_path / name)


def quick_rows_of(source, target):
    with open(source) as file, open(target, "w", newline="") as out:
        reader = csv.DictReader(file)
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(r for r in reader
                         if r["probe"] in ("global", "compute", "shared") or r["probe"].startswith(("idle", "sleep")))


def clocked_model(tmp_path, scales=None, mhz=1350.0, baseline=None):
    with open(MODEL) as file:
        data = json.load(file)
    data["clocks"] = {
        f"{mhz:.0f}": {
            "sm_clock_mhz": mhz,
            "scales": scales or {"SM": 1.1, "L2": 1.05, "DRAM": 1.0},
            "baseline": baseline or {"mean_w": 120.0, "mean_temperature_c": 66.0, "slope_w_per_c": 0.5},
        }
    }
    path = tmp_path / "clocked.model.json"
    path.write_text(json.dumps(data))
    return str(path), data


def write_counters(path, counters):
    values = {k: counter_table.number(v) for k, v in counters.items()}
    path.write_text("".join(f"{k} {v!r}\n" for k, v in values.items() if not math.isnan(v)))
    return str(path)


def with_tensor_extras(row, hfma2=1000.0, dmma=500.0):
    changed = dict(row)
    changed[TENSOR_HFMA2] = str(hfma2)
    changed[TENSOR_DMMA] = str(dmma)
    for name in ("smsp__inst_executed_pipe_tensor.sum", "smsp__inst_executed.sum"):
        changed[name] = str(float(row.get(name) or 0) + hfma2 + dmma)
    threads = "smsp__thread_inst_executed.sum"
    if row.get(threads):
        changed[threads] = str(float(row[threads]) + 32 * (hfma2 + dmma))
    return changed


@pytest.fixture(scope="session")
def model():
    return energy_predictor.Model.load(MODEL)


@pytest.fixture(scope="session")
def validation():
    return energy_predictor.from_validation_csv(CURRENT_VALIDATION)


@pytest.fixture(scope="session")
def cpp_harness(tmp_path_factory):
    """Compile a single standalone C++ harness linked against EnergyModel.cpp and Common.cpp."""
    work = tmp_path_factory.mktemp("cpp_harness")
    source = work / "harness.cpp"
    source.write_text(r'''
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "Common.h"
#include "EnergyModel.h"
#include "ConfigurationModel.h"

CounterValues ReadCounters(const char* path)
{
    CounterValues c;
    std::ifstream f(path);
    std::string n;
    double v;
    while (f >> n >> v) c[n] = v;
    return c;
}

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "counters")
    {
        EnergyModel model(argv[2]);
        for (const auto& name : model.Counters()) std::printf("%s\n", name.c_str());
    }
    else if (mode == "warnings")
    {
        EnergyModel model(argv[2]);
        const EnergyPrediction p = model.Predict(ReadCounters(argv[3]), std::atof(argv[4]), NAN, NAN, false);
        for (const auto& w : p.warnings) std::printf("%s\n", w.c_str());
    }
    else if (mode == "scale")
    {
        EnergyModel model(argv[2]);
        const CounterValues a = ReadCounters(argv[3]), b = ReadCounters(argv[4]);
        const double sa = std::atof(argv[5]), ta = std::atof(argv[6]), sb = std::atof(argv[7]), tb = std::atof(argv[8]);
        const EnergyPrediction plain = model.Predict(a, sa, ta, NAN, false, "a");
        std::vector<EnergyPrediction> three(3, plain);
        std::vector<double> measured(3, 1.1 * plain.dynamicJ);
        const double s1 = model.KernelScale("a", three, measured);
        const EnergyPrediction scaled = model.Predict(a, sa, ta, NAN, false, "a");
        std::vector<EnergyPrediction> again(3, scaled);
        const double s2 = model.KernelScale("a", again, measured);
        const EnergyPrediction other = model.Predict(b, sb, tb, NAN, false, "b");
        std::printf("%.17g %.17g %.17g %.17g\n", s1, s2, scaled.dynamicJ, model.PairSd(scaled, other));
    }
    else if (mode == "pair_sd")
    {
        EnergyModel model(argv[2]);
        const CounterValues ca = ReadCounters(argv[3]), cb = ReadCounters(argv[4]);
        const double sa = std::atof(argv[5]), ta = std::atof(argv[6]), sb = std::atof(argv[7]), tb = std::atof(argv[8]);
        const EnergyPrediction a = model.Predict(ca, sa, ta, 1200, false), b = model.Predict(cb, sb, tb, 1350, false);
        const EnergyPrediction bSame = model.Predict(cb, sb, tb, 1200, false), unknown = model.Predict(ca, sa, NAN, 1200, false);
        std::printf("%.17g %.17g %.17g %.17g\n", model.PairSd(a, b), model.PairSd(a, bSame),
            model.PairSd(unknown, bSame), ContenderMargin(model, 2.0));
    }
    else if (mode == "computation")
    {
        EnergyModel model(argv[2]);
        const CounterValues a = ReadCounters(argv[3]), b = ReadCounters(argv[4]);
        const double sa = std::atof(argv[5]), sb = std::atof(argv[6]), t = std::atof(argv[7]), wall = std::atof(argv[8]);
        const double below = std::atof(argv[9]);
        const char* accounting[] = {"awake", "above-idle", "dynamic"};
        for (const char* name : accounting)
        {
            model.SetAccounting(AccountingOf(name));
            const EnergyPrediction pa = model.Predict(a, sa, t, NAN, false, "c"), pb = model.Predict(b, sb, t, NAN, false, "c");
            const EnergyPrediction c = model.PredictComputation({{"ka", 1.0, a, sa}, {"kb", 3.0, b, sb}}, wall, t, NAN, below,
                false, "c");
            std::printf("%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", c.energyJ, pa.energyJ + 3.0 * pb.energyJ, c.gapJ,
                c.busyS, c.kernelS, c.dynamicJ, pa.dynamicJ + 3.0 * pb.dynamicJ, model.BaselineW(t) - below);
        }
    }
    else if (mode == "prices_clock")
    {
        EnergyModel model(argv[2]);
        for (int i = 3; i < argc; ++i) std::printf("%d", model.PricesClock(std::atof(argv[i])) ? 1 : 0);
        std::printf("\n");
    }
    else if (mode == "clock_mismatch")
    {
        std::vector<double> sm;
        for (double f = 210; f <= 2100; f += 15) sm.push_back(f);
        const std::vector<double> memory = {405, 810, 5001, 9251, 9501, 9751};
        const double nan = std::nan("");
        const std::string cases[] = {
            ClockMismatch("SM", 1200, 1200, sm, 15), ClockMismatch("SM", 1200, 1215, sm, 15),
            ClockMismatch("SM", 1200, 1230, sm, 15), ClockMismatch("SM", 1200, 1185, {}, 15),
            ClockMismatch("SM", 1200, 1170, {}, 15), ClockMismatch("memory", 5001, 9751, memory, 50),
            ClockMismatch("memory", 9751, 9501, memory, 50), ClockMismatch("memory", 9751, 9250, memory, 50),
            ClockMismatch("SM", nan, 1200, sm, 15), ClockMismatch("SM", 1200, nan, sm, 15),
            // the RTX 5050's clocks lie 7 and 8 MHz apart, and a lock of 1800 MHz reads 1792
            ClockMismatch("SM", 1800, 1792, {1777, 1785, 1792, 1800, 1807}, 15), ClockMismatch("SM", 1800, 1777, {1777, 1785, 1792, 1800, 1807}, 15)
        };
        for (const auto& c : cases) std::printf("%d|%s\n", c.empty() ? 0 : 1, c.c_str());
    }
    else if (mode == "clock_priced")
    {
        EnergyModel model(argv[2]);
        const EnergyPrediction p = model.Predict(ReadCounters(argv[3]), 1.0, NAN, std::atof(argv[4]), false);
        const bool warned = std::any_of(p.warnings.cbegin(), p.warnings.cend(), [](const std::string& w) { return w.rfind("SM clock", 0) == 0; });
        std::printf("%d %d\n", p.clockPriced ? 1 : 0, warned ? 1 : 0);
    }
    else if (mode == "clock_distance")
    {
        // the lists of --tune-clocks: which clock the counter pass takes for a model calibrated at argv[2] MHz (-1: a free clock)
        double nearest = NAN, least = INFINITY;
        for (int i = 3; i < argc; ++i)
        {
            const double distance = ClockDistance(std::atof(argv[i]), std::atof(argv[2]));
            if (std::isnan(nearest) || distance < least) { nearest = std::atof(argv[i]); least = distance; }
        }
        std::printf("%g %g\n", nearest, least);
    }
    else if (mode == "window_time")
    {
        const double nan = std::nan("");
        // (KTT window, KTT burst, burst GPU time): a long kernel slowed under a cap; the same clock; a short kernel behind
        // KTT's hook in both; a short kernel slowed past the hook; no window; no burst time
        std::printf("%.6f %.6f %.6f %.6f %.6f %.6f\n", WindowKernelS(0.07501, 0.06573, 0.0657),
            WindowKernelS(0.04403, 0.04403, 0.044005), WindowKernelS(0.70e-3, 0.68e-3, 0.1e-3), WindowKernelS(1.2e-3, 0.68e-3, 0.3e-3),
            WindowKernelS(nan, 0.01, 0.01), WindowKernelS(0.6e-3, 0.6e-3, nan));
        std::printf("%.6f %.6f %.6f\n", LaunchKernelS(0.0287, 0.0179), LaunchKernelS(0.0179, 0.0180), LaunchKernelS(0.0179, nan));
        std::printf("%d%d%d%d%d\n", ClockMoved(1200, 1200) ? 1 : 0, ClockMoved(1200, 1220) ? 1 : 0, ClockMoved(1060, 820) ? 1 : 0,
            ClockMoved(nan, 820) ? 1 : 0, ClockMoved(1800, 1830) ? 1 : 0);
    }
    else if (mode == "configuration_model")
    {
        // stdin: length cap parameters candidates observations searches; the ranks; "candidate value" per observation; an offset per
        // candidate; the true values. Prints every candidate's prediction; the next one without and with the offsets, after
        // skipping the first, and for an improvement beyond 0.3; then for each search how many steps it took to find the lowest value.
        double length = 0.0, cap = 0.0;
        size_t parameters = 0, candidates = 0, observations = 0, searches = 0;
        std::cin >> length >> cap >> parameters >> candidates >> observations >> searches;
        std::vector<std::vector<float>> ranks(parameters, std::vector<float>(candidates));
        for (auto& column : ranks) for (float& value : column) std::cin >> value;
        ConfigurationModel model(ranks, length, cap);
        std::string text;
        for (size_t i = 0; i < observations; ++i)
        {
            size_t candidate = 0;
            std::cin >> candidate >> text;
            model.Add(candidate, std::strtod(text.c_str(), nullptr));
        }
        std::vector<double> offset(candidates), truth(candidates);
        for (double& o : offset) { std::cin >> text; o = std::strtod(text.c_str(), nullptr); }
        for (double& t : truth) std::cin >> t;
        for (const auto& [mean, sd] : model.Predict()) std::printf("%.9g %.9g\n", mean, sd);
        const size_t first = model.Next();
        const size_t shifted = model.Next(offset);
        const size_t exploring = model.Next({}, 0.3);
        model.Skip(first);  // must be left out, and nothing is learned from it
        std::printf("%zu %zu %zu %zu %zu\n", first, shifted, model.Next(), exploring, model.Observations());
        const size_t lowest = static_cast<size_t>(std::min_element(truth.cbegin(), truth.cend()) - truth.cbegin());
        for (size_t s = 0; s < searches; ++s)
        {
            std::mt19937 generator(static_cast<unsigned>(s));
            ConfigurationModel search(ranks, length, cap);
            while (search.Observations() < 20)
            {
                const size_t c = generator() % candidates;
                if (!search.IsObserved(c)) search.Add(c, truth[c]);
            }
            while (!search.IsObserved(lowest))
            {
                const size_t c = search.Next();
                search.Add(c, truth[c]);
            }
            std::printf("%zu\n", search.Observations());
        }
    }
    else if (mode == "parameter_ranks")
    {
        const std::vector<std::vector<std::pair<std::string, std::string>>> configurations{
            {{"A", "16"}, {"B", "1"}, {"C", "x"}, {"D", "7"}}, {{"A", "2"}, {"B", "1"}, {"C", "y"}, {"D", "7.5"}},
            {{"A", "8"}, {"B", "1"}, {"C", "x"}, {"D", "-1"}}};
        for (const auto& column : ParameterRanks(configurations))
        {
            for (const float rank : column) std::printf("%g ", rank);
            std::printf("\n");
        }
    }
    else if (mode == "measure_window")
    {
        // 10 ms launches at 200 W, one idle pause of 150 ms at the baseline's 115 W somewhere in a 1 s run, power samples every
        // 20 ms: the energy above the baseline per launch, with power and wall time from the same part (MeasureWindow), and as
        // before 2026-12-16 (power of the second half, wall time of the whole run)
        for (double pause = -1.0; pause < 0.95; pause += pause < 0.0 ? 1.1 : 0.1)
        {
            MeasureWindow window(1.0);
            double now = 0.0, mark = 0.0;
            std::vector<std::pair<double, double>> idle;
            do
            {
                if (idle.empty() && pause >= 0.0 && now >= pause)
                {
                    idle.emplace_back(now, now + 0.15);
                    now += 0.15;
                }
                now += 0.01;
                if (window.Launched(now)) mark = now;
            }
            while (!window.Done());
            std::vector<double> t, w;
            for (double s = 0.0; s <= now + 0.03; s += 0.02)
            {
                t.push_back(s);
                w.push_back(s >= now || (!idle.empty() && s >= idle[0].first && s < idle[0].second) ? 115.0 : 200.0);
            }
            const double launches = static_cast<double>(window.Skipped() + window.Launches());
            std::printf("%.3f %.17g %.17g\n", pause, (WindowMeanW(t, w, mark, now) - 115.0) * window.WallS(),
                (WindowMeanW(t, w, now / 2.0, now) - 115.0) * now / launches);
        }
        // launches of 0.3, 0.6 and 1.4 s in a 1 s run: skipped, measured, wall time per launch; and a run measured whole
        for (const double kernel : {0.3, 0.6, 1.4})
        {
            for (const bool skip : {true, false})
            {
                MeasureWindow window(1.0, skip);
                double now = 0.0;
                do { now += kernel; window.Launched(now); } while (!window.Done());
                std::printf("%llu %llu %.6f ", static_cast<unsigned long long>(window.Skipped()),
                    static_cast<unsigned long long>(window.Launches()), window.WallS());
            }
        }
        std::printf("\n");
    }
    else if (mode == "power_settled")
    {
        std::mt19937 rng(7);
        std::normal_distribution<double> noise(0.0, 1.0);
        std::uniform_real_distribution<double> jitter(-0.04, 0.04);
        const auto run = [&](int kind, double length, bool energy)
        {
            std::vector<double> t, p, e;
            double total = 0.0;
            for (double s = 0.0; s <= length + 1e-9; s += 0.05)
            {
                double w = 200.0;
                if (kind == 0) w *= 1.0 + 0.002 * noise(rng);
                if (kind == 1) w *= 1.0 + jitter(rng);
                if (kind == 2) w *= 1.0 + 0.01 * s;
                if (kind == 3) w = s < 5.0 ? 150.0 : 200.0;
                total += w * 0.05;
                t.push_back(s); p.push_back(w); e.push_back(energy ? total : std::nan(""));
            }
            return PowerSettled(t, p, e, 3.0, 4.0, 0.005, energy) ? 1 : 0;
        };
        std::printf("%d %d %d %d %d %d %d\n", run(0, 8.0, false), run(1, 10.0, false), run(2, 10.0, false),
            run(3, 8.0, false), run(0, 5.0, false), run(0, 8.0, true), run(2, 10.0, true));
    }
    else if (mode == "uncertainty_edge")
    {
        EnergyModel model(argv[2]);
        const CounterValues ca = ReadCounters(argv[3]), cb = ReadCounters(argv[4]);
        const double sa = std::atof(argv[5]), ta = std::atof(argv[6]), sb = std::atof(argv[7]), tb = std::atof(argv[8]);
        CounterValues wander = ca;
        wander["sm_clock_min_mhz"] = 1550.0;
        wander["sm_clock_max_mhz"] = 1950.0;
        const EnergyPrediction p1800 = model.Predict(ca, sa, ta, 1800, false, "k");
        const EnergyPrediction p1950 = model.Predict(ca, sa, ta, 1950, false, "k");
        const EnergyPrediction pwander = model.Predict(wander, sa, ta, 1750, false, "k");
        const EnergyPrediction pSameMix = model.Predict(ca, sa, ta, 1200, false, "k");
        const EnergyPrediction pDiffMix = model.Predict(cb, sb, tb, 1200, false, "k");
        const EnergyPrediction pDiffGrp = model.Predict(cb, sb, tb, 1200, false, "k2");
        const double margin810 = ContenderMargin(model, 2.0, 1200.0, 810.0, false);
        const double marginAllMem = ContenderMargin(model, 2.0, NAN, NAN, true);
        model.SetAccounting(EnergyAccounting::AboveIdle);
        const double margin810Idle = ContenderMargin(model, 2.0, 1200.0, 810.0, false);
        std::printf("%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
            p1800.relativeSd, p1950.effectiveClockMHz, p1950.relativeSd, pwander.relativeSd,
            model.PairSd(p1950, pSameMix), model.PairSd(pSameMix, pSameMix),
            model.PairSd(pSameMix, pDiffMix), model.PairSd(pSameMix, pDiffGrp),
            margin810, marginAllMem, std::isnan(margin810Idle) ? -1.0 : margin810Idle, p1800.sdJ, p1950.sdJ);
    }
    else if (mode == "computation_edge")
    {
        EnergyModel model(argv[2]);
        const CounterValues ca = ReadCounters(argv[3]), cb = ReadCounters(argv[4]);
        const double sa = std::atof(argv[5]), sb = std::atof(argv[6]), t = std::atof(argv[7]);
        const EnergyPrediction pa = model.Predict(ca, sa, t, 1200.0, false, "ga");
        const EnergyPrediction pb = model.Predict(cb, sb, t, 1200.0, false, "gb");
        const double wall = sa + sb + 0.01;
        const double lowLimit = std::min(pa.energyJ / sa, pb.energyJ / sb) * 0.8;
        const double partialLimit = 0.5 * (pa.energyJ / sa + pb.energyJ / sb);
        const EnergyPrediction fullClamp = model.PredictComputation({{"a", 1.0, ca, sa}, {"b", 1.0, cb, sb}},
            wall, t, 1200.0, 5.0, false, "ga", NAN, lowLimit);
        const EnergyPrediction partClamp = model.PredictComputation({{"a", 1.0, ca, sa}, {"b", 1.0, cb, sb}},
            wall, t, 1200.0, 5.0, false, "ga", NAN, partialLimit);
        const EnergyPrediction unmeasuredGap = model.PredictComputation({{"a", 1.0, ca, sa}},
            sa + 0.02, t, 1200.0, 0.0, false, "ga");
        const EnergyPrediction measuredGap = model.PredictComputation({{"a", 1.0, ca, sa}},
            sa + 0.02, t, 1200.0, 5.0, false, "ga");
        const EnergyPrediction otherGrp = model.PredictComputation({{"b", 1.0, cb, sb}},
            sb + 0.01, t, 1200.0, 5.0, false, "other");
        ComputationLaunch la{"a", 1.0, ca, sa, 1200.0, NAN}, lb{"b", 1.0, cb, sb, 1650.0, NAN};
        const EnergyPrediction mixedClk = model.PredictComputation({la, lb}, wall, t, 1200.0, 5.0, false, "ga");
        std::printf("%d %.17g %d %.17g %.17g %.17g %.17g %.17g %.17g\n",
            fullClamp.clamped ? 1 : 0, fullClamp.baselineWeight,
            partClamp.clamped ? 1 : 0, partClamp.baselineWeight,
            model.PairSd(partClamp, otherGrp),
            unmeasuredGap.sdJ, measuredGap.sdJ, mixedClk.energyJ, partClamp.gapSdJ);
    }
    else if (mode == "recommend_pareto")
    {
        EnergyModel model(argv[2]);
        const CounterValues ca = ReadCounters(argv[3]);
        const double sa = std::atof(argv[4]), t = std::atof(argv[5]);
        EnergyPrediction p0 = model.Predict(ca, sa, t, 1200.0, false, "k");
        EnergyPrediction p1 = model.Predict(ca, 0.7 * sa, t, 1200.0, false, "k");
        // Make p1 ~6% higher energy than p0 (rejected at strict +5%, accepted at slackZ=2.0) and slightly off Pareto front
        p1.energyJ = p0.energyJ * 1.06;
        p1.dynamicJ = p0.dynamicJ * 1.06;
        EnergyPrediction p2 = model.Predict(ca, 0.65 * sa, t, 1200.0, false, "k");
        p2.energyJ = p0.energyJ * 1.04;
        EnergyPrediction pOff = p2;
        pOff.kernelS = 0.75 * sa;
        pOff.energyJ = p2.energyJ * 1.01;
        const std::vector<EnergyPrediction> list{p0, p1, p2, pOff};
        const auto front = ParetoFront(list);
        const auto pcont = ParetoContenders(model, list, front, 2.0);
        const auto recStrict = model.Recommend({p0, p1}, EnergyObjective::Time, 2.0, NAN, 0.05, 0.0);
        const auto recSlack = model.Recommend({p0, p1}, EnergyObjective::Time, 2.0, NAN, 0.05, 2.0);
        std::printf("%zu %zu %zu", recStrict.index, recSlack.index, pcont.size());
        for (const size_t idx : pcont) std::printf(" %zu", idx);
        std::printf("\n");
    }
    return 0;
}
''')
    ktt = os.path.abspath(os.path.join(ROOT, "..", ".."))
    output = work / "harness"
    built = subprocess.run(
        ["g++", "-std=c++17", "-O1", "-I" + ROOT, "-I" + os.path.join(ktt, "Libraries", "Json-3.9.1"),
         str(source), os.path.join(ROOT, "EnergyModel.cpp"), os.path.join(ROOT, "Common.cpp"), "-o", str(output)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
    )
    assert built.returncode == 0, built.stdout
    return str(output)
