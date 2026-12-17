#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "Options.h"
#include "ProbePlan.h"
#include "ValidationKernels.h"

namespace
{

struct OptionSpec
{
    std::string name;
    std::string value;
    std::string help;
    std::function<void(Options&, const std::string&)> apply;
};

uint64_t Number(const std::string& text, const std::string& option)
{
    if (text.empty() || text.size() > 18 || text.find_first_not_of("0123456789") != std::string::npos)
    {
        throw std::runtime_error(option + " needs a non-negative whole number, not '" + text + "'");
    }
    return std::stoull(text);
}

double Fraction(const std::string& text, const std::string& option)
{
    size_t used = 0;
    double value = 0.0;
    try
    {
        value = std::stod(text, &used);
    }
    catch (const std::exception&)
    {
        used = 0;
    }

    if (text.empty() || used != text.size() || !(value >= 0.0))
    {
        throw std::runtime_error(option + " needs a non-negative number, not '" + text + "'");
    }
    return value;
}

std::string Choice(const std::string& text, const std::string& option, const std::vector<std::string>& choices)
{
    if (std::find(choices.cbegin(), choices.cend(), text) == choices.cend())
    {
        std::string list;
        for (const std::string& choice : choices)
        {
            list += (list.empty() ? "" : ", ") + choice;
        }
        throw std::runtime_error(option + " must be one of: " + list + " (not '" + text + "')");
    }
    return text;
}

std::vector<uint32_t> UintList(const std::string& text, const std::string& option)
{
    std::vector<uint32_t> values;
    for (const std::string& item : SplitCsvLine(text))
    {
        const auto value = static_cast<uint32_t>(Number(item, option));
        if (value == 0)
        {
            throw std::runtime_error(option + " needs values above 0");
        }
        if (std::find(values.cbegin(), values.cend(), value) == values.cend())
        {
            values.push_back(value);
        }
    }
    return values;
}

std::vector<std::string> NameList(const std::string& text, const std::string& option, std::vector<std::string> choices,
    const std::vector<std::pair<std::string, std::vector<std::string>>>& sets = {})
{
    std::vector<std::string> names;
    for (const auto& set : sets)
    {
        choices.push_back(set.first);
    }

    for (const std::string& item : SplitCsvLine(text))
    {
        Choice(item, option, choices);
        const auto set = std::find_if(sets.cbegin(), sets.cend(), [&item](const auto& s) { return s.first == item; });
        for (const std::string& name : set != sets.cend() ? set->second : std::vector<std::string>{item})
        {
            if (std::find(names.cbegin(), names.cend(), name) == names.cend())
            {
                names.push_back(name);
            }
        }
    }
    return names;
}

std::vector<std::string> KernelList(const std::string& text, const std::string& option)
{
    std::vector<std::string> kernels;
    for (const auto& set : ValidationKernelSets())
    {
        kernels.insert(kernels.end(), set.second.cbegin(), set.second.cend());
    }
    return NameList(text, option, kernels, ValidationKernelSets());
}

OptionSpec TextOpt(const std::string& name, const std::string& val, std::string Options::* member, const std::string& help)
{
    return {name, val, help, [=](Options& o, const std::string& v) { o.*member = v; }};
}

OptionSpec UintOpt(const std::string& name, const std::string& val, uint64_t Options::* member, const std::string& help,
    const uint64_t scale = 1)
{
    return {name, val, help, [=](Options& o, const std::string& v) { o.*member = Number(v, name) * scale; }};
}

OptionSpec OptUintOpt(const std::string& name, const std::string& val, std::optional<uint64_t> Options::* member,
    const std::string& help, const uint64_t scale = 1)
{
    return {name, val, help, [=](Options& o, const std::string& v) { o.*member = Number(v, name) * scale; }};
}

OptionSpec FracOpt(const std::string& name, const std::string& val, double Options::* member, const std::string& help)
{
    return {name, val, help, [=](Options& o, const std::string& v) { o.*member = Fraction(v, name); }};
}

OptionSpec OptFracOpt(const std::string& name, const std::string& val, std::optional<double> Options::* member,
    const std::string& help)
{
    return {name, val, help, [=](Options& o, const std::string& v) { o.*member = Fraction(v, name); }};
}

OptionSpec FlagOpt(const std::string& name, bool Options::* member, const bool value, const std::string& help)
{
    return {name, "", help, [=](Options& o, const std::string&) { o.*member = value; }};
}

OptionSpec ChoiceOpt(const std::string& name, const std::string& val, std::string Options::* member,
    const std::vector<std::string>& choices, const std::string& help)
{
    return {name, val, help, [=](Options& o, const std::string& v) { o.*member = Choice(v, name, choices); }};
}

const std::vector<OptionSpec>& OptionSpecs()
{
    static const std::vector<OptionSpec> specs = {
        {"--platform", "N", "platform index (default 0)",
            [](Options& o, const std::string& v) { o.platform = static_cast<ktt::PlatformIndex>(Number(v, "--platform")); }},
        {"--device", "N", "device index (default 0)",
            [](Options& o, const std::string& v) { o.device = static_cast<ktt::DeviceIndex>(Number(v, "--device")); }},
        TextOpt("--mt4g", "FILE", &Options::mt4gFile, "MT4G result JSON of the GPU, for the cache sizes (recommended)"),
        OptUintOpt("--l1-kib", "N", &Options::l1Override, "override the L1 size in KiB", KiB),
        OptUintOpt("--l2-kib", "N", &Options::l2Override, "override the L2 size in KiB", KiB),
        TextOpt("--output", "PREFIX", &Options::outputPrefix, "prefix of the output files (default EnergyProbes)"),
        {"--lock-clock", "MHZ", "lock the SM clock for the run via NVML (needs root), reset at exit",
            [](Options& o, const std::string& v) { o.lockClockMHz = static_cast<uint32_t>(Number(v, "--lock-clock")); }},
        FlagOpt("--clock-locked", &Options::clockLockedExternally, true,
            "the SM clock is already locked (sudo nvidia-smi -i <gpu> -lgc F,F): rows at another\nclock than the baseline's are withheld"),
        {"--expect-clock", "SM[:MEM]", "the SM (and memory) clock in MHz the GPU should run at, as set with nvidia-smi\n"
            "-lgc/-lmc or -ac: after the warm-up the program compares them with the clocks NVML reports under\n"
            "load and warns if one is off by more than a clock step (--lock-clock sets the expected SM clock)",
            [](Options& o, const std::string& v)
            {
                const auto colon = v.find(':');
                o.expectedSmClockMHz = static_cast<double>(Number(v.substr(0, colon), "--expect-clock"));
                if (colon != std::string::npos)
                {
                    o.expectedMemoryClockMHz = static_cast<double>(Number(v.substr(colon + 1), "--expect-clock"));
                }
            }},

        {"--only", "LIST", "probe groups to run (default all but tensor): global, compute, shared, latency, banks,\n"
            "constant, locality, sub-sector, write-path, misaligned, writes; tensor (optional, not part of\n"
            "the calibration): DMMA, sparse HMMA and FP8 mma.sync, checks of the tensor price; the other\n"
            "optional groups (checks): lanes, opcodes, broadcast, reuse, mix, saturate, bypass, l1broadcast, l1stride",
            [](Options& o, const std::string& v) { o.only = NameList(v, "--only", ProbeGroupNames()); }},
        {"--profile", "", "the counter run: CUPTI counters of every probe, at duty 100 with short windows (--duty 100\n"
            "--min-time-ms 500 --max-time-ms 1000 --warmup-s 10 --idle-s 0); the counts are a property of\n"
            "the code, not of the measurement",
            [](Options& o, const std::string&)
            {
                o.profile = true;
                o.duties = {100};
                o.minTimeMs = 500;
                o.maxTimeMs = 1000;
                o.warmupS = 10;
                o.idleS = 0;
            }},
        {"--ncu-pass", "", "the counter run for Nsight Compute instead of KTT's CUPTI profiling (GPUs where KTT's\n"
            "CUPTI Profiling API stops: Rubin and later): every probe configuration launched once, at duty 100,\n"
            "without power, warm-up, sleeps or KTT profiling; run under tools/ncu_counters.py, which merges the\n"
            "counts into the profile CSV",
            [](Options& o, const std::string&)
            {
                o.ncuPass = true;
                o.duties = {100};
                o.warmupS = 0;
                o.idleS = 0;
                o.monitor = false;
            }},
        {"--quick", "", "the 4-minute run that tools/check_model.py compares with a model file: the global, compute\n"
            "and shared probes at duty 100, 5-10 s each. Not a calibration: one duty gives no fit",
            [](Options& o, const std::string&)
            {
                o.only = {"global", "compute", "shared"};
                o.duties = {100};
                o.warmupS = 30;
                o.idleS = 0;
                o.minTimeMs = 5000;
                o.maxTimeMs = 10000;
            }},
        {"--validate", "LIST", "instead of the probes, measure random configurations of KTT example kernels: power and\n"
            "time, then CUPTI counters (for the model's uncertainty, tools/build_model.py --calibration).\n"
            "all = transpose, gemm, nbody, coulomb; heldout = reduction, convolution, pnpoly; heldout2 =\n"
            "bicg, ktconvolution (these nine calibrate the uncertainty); heldout3 = gesummv, syrk, syr2k, conv2d,\n"
            "conv3d (PolyBench, the first frozen evaluation, reused since 2026-11-17); heldout4 = atax1, mvt2,\n"
            "jacobi2d, fdtd2d, corrstd (PolyBench, the frozen evaluation since 2026-11-17); heldout5 = atfconv,\n"
            "sortreduce, radixblocks, radixoffsets (the AtfSamples, Sort and Sort2 examples, frozen 2026-11-17; none of\n"
            "heldout3-5 is for --calibration); diagnose = ludinternal (Rodinia's lud_internal and parts of it)",
            [](Options& o, const std::string& v) { o.validate = KernelList(v, "--validate"); }},
        {"--validate-configs", "N", "--validate: configurations per kernel (default 24); --tune: configurations timed per\n"
            "kernel (default 300, or the whole space when it is smaller)",
            [](Options& o, const std::string& v)
            { o.validateConfigs = Number(v, "--validate-configs"); o.validateConfigsGiven = true; }},
        TextOpt("--validate-data", "MODE", &Options::validateData,
            "--validate: the input data of the kernels: example (default, as each kernel writes it),\n"
            "zeros, or random (uniform floats in [0, 1) or random 32-bit keys); zeros and random only for the\n"
            "kernels that support them (transpose, reduction, atfconv, sortreduce, radixblocks, radixoffsets),\n"
            "to check whether data values move power"),
        OptUintOpt("--validate-ms", "N", &Options::validateMs,
            "--validate, --tune-measure: power measurement per configuration in ms (default 4000;\n"
            "1000 for a --tune-measure that reads NVML's sample buffer)"),
        ChoiceOpt("--power-reading", "WHAT", &Options::powerReading, {"auto", "usage", "buffer"},
            "--validate, --tune-measure: the power of a measurement, over the launches of its second half: usage\n"
            "(nvmlDeviceGetPowerUsage, a 1-s mean that the driver updates every 0.5 s on Ampere), buffer\n"
            "(nvmlDeviceGetSamples, a sample about every 20 ms; usage where the GPU keeps no buffer) or auto\n"
            "(default: buffer for --tune-measure, usage for --validate)"),
        {"--tune", "LIST", "instead of the probes, tune example kernels (names as for --validate) with the energy\n"
            "model: time and CUPTI counters of random configurations, no power measurement; prints the\n"
            "configuration to use and the ones the model cannot tell apart from it; computations = bicgcomp\n"
            "(the Bicg example with 1, 2 or 3 kernels) and sortcomp (radix sort, 24 launches and a copy) are\n"
            "whole computations: every launch priced, plus the time between launches",
            [](Options& o, const std::string& v) { o.tune = KernelList(v, "--tune"); }},
        TextOpt("--predict", "FILE", &Options::predictCsv,
            "the same choice from a --validate run's CSV (PREFIX_validation.csv), without a GPU"),
        TextOpt("--validate-from", "FILE", &Options::validateFromCsv,
            "--validate: measure the configurations of an earlier --validate run (FILE: its\n"
            "PREFIX_validation.csv) instead of random ones, for the kernels --validate names (the same configurations\n"
            "at another clock, for example)"),
        TextOpt("--recount", "FILE", &Options::recountCsv,
            "instead of the probes, the counter pass again over the configurations of a --validate run\n"
            "(FILE: its PREFIX_validation.csv), no power; writes PREFIX_recount.csv (tools/merge_counters.py)"),
        TextOpt("--model-file", "FILE", &Options::modelFile, "the energy model for --tune and --predict (tools/build_model.py writes it)"),
        FlagOpt("--allow-uncalibrated-device", &Options::allowUncalibratedDevice, true,
            "let --tune use a model calibrated on another GPU type (default: refused;\n"
            "the energies need this GPU's own probes, check_model.py says whether a model fits)"),
        ChoiceOpt("--objective", "NAME", &Options::objective, {"energy", "edp", "ed2p", "time"},
            "what --tune and --predict minimise: energy (default), edp, ed2p or time"),
        OptFracOpt("--max-slowdown", "PCT", &Options::maxSlowdownPct, "only configurations at most PCT % slower than the fastest\n"
            "(with --clock-scope program over clocks: the whole program at most PCT % slower than its fastest point)"),
        OptFracOpt("--max-energy-increase", "PCT", &Options::maxEnergyIncreasePct,
            "only configurations at most PCT % above the lowest predicted energy (with\n--objective time: the fastest of the nearly cheapest)"),
        OptFracOpt("--power-limit", "W", &Options::powerLimitW,
            "--tune, --predict: the GPU's power limit; a configuration predicted above it gets the limit\n"
            "times its time (default: NVML's limit with --tune, the model file's with --predict; 0 = none)"),
        ChoiceOpt("--accounting", "NAME", &Options::accounting, {"awake", "above-idle", "dynamic"},
            "which baseline the energy includes: awake (default; kernels back to back), above-idle\n"
            "(the GPU idles with a CUDA context between runs of the work) or dynamic (no baseline)"),
        OptFracOpt("--idle-w", "W", &Options::idleW, "--accounting above-idle: the idle power to subtract (default: the model file's)"),
        FracOpt("--contender-sd", "X", &Options::contenderSd,
            "configurations within X standard deviations of the best are contenders (default 2)"),
        FlagOpt("--no-prune", &Options::prune, false,
            "--tune: profile every configuration (default: one predicted from its time alone to be\n"
            "above the best by more than the model's error is not profiled; see CounterPruning in EnergyTuner.h)"),
        ChoiceOpt("--tune-measure", "WHAT", &Options::tuneMeasure, {"none", "contenders", "all"},
            "--tune: after the model's choice, measure the power of its contenders (and of the\n"
            "fastest configuration) or of all configurations, and take the measured best; default none"),
        FracOpt("--measure-margin", "PCT", &Options::measureMarginPct,
            "--tune-measure: measurements within PCT % of the lowest are not told apart; among\n"
            "them the model's choice, else --measure-tie (default 1)"),
        ChoiceOpt("--measure-tie", "RULE", &Options::measureTie, {"fastest", "lowest"},
            "--tune-measure: when the model's choice is not within --measure-margin of the lowest\n"
            "measurement, take the lowest measurement (default since 2026-12-04) or the fastest configuration\n"
            "within it (the earlier rule; on 9 kernels they differed only on transpose: 1.1 % loss vs 2.9 %)"),
        UintOpt("--measure-warmup-s", "N", &Options::measureWarmupS,
            "--tune-measure: heat the GPU for N s with the first kernel's fastest configuration before the\n"
            "power measurements, as --validate does (default 0 = off; 60 s on 9 kernels on 2026-12-04 did not\n"
            "help: it reads the cooler configurations hot)"),
        UintOpt("--tune-sustain-ms", "N", &Options::tuneSustainMs,
            "--tune with a free SM clock or a power limit below the GPU's: time each configuration at such a\n"
            "point in a run of N ms and take the second half, so that the GPU has settled at the clock it holds\n"
            "under load (default 300; 0: a short burst, which runs too fast there: on 2026-12-04 the kernels took\n"
            "1.47 times as long at 200 W as in the burst)"),
        FlagOpt("--measure-front", &Options::measureFront, true,
            "--tune-measure: also measure every row of the program's trade-off table (fastest, at most 2/5/10/20 %\n"
            "slower, balanced, lowest energy), to compare the measured saving with the predicted one"),
        UintOpt("--measure-max", "N", &Options::measureMax,
            "--tune-measure contenders: measure the choice and at most N - 1 of its contenders, the\n"
            "best predicted first (default 10; 0: all of them). Offline on 26 kernel runs, 10 had the regret of\n"
            "measuring all contenders (max 0.9 %) with at most 11 measurements instead of up to 42"),
        OptUintOpt("--tune-scale-configs", "N", &Options::tuneScaleConfigs,
            "--tune-measure: also measure N configurations spread over each kernel's predicted\n"
            "energy and take the kernel's scale from them (default 8 with more than one kernel, else 0)"),
        ChoiceOpt("--tune-search", "NAME", &Options::tuneSearch, {"model", "mcmc", "random"},
            "--tune: how the timing pass picks its --validate-configs configurations: model (default; 30 random\n"
            "ones, then the one that promises the largest gain, judged by the times of similar configurations;\n"
            "every fourth step explores), mcmc (KTT's Markov-chain searcher, the default until 2026-12-17) or\n"
            "random. All of them time a space no larger than --validate-configs whole. On seven spaces of\n"
            "1,784-18,567 configurations, all timed, 300 by model lost 0.4 % of energy against the best of the\n"
            "space, 300 by mcmc 1.2 % (convolution 0.4 and 4.9 %)"),
        ChoiceOpt("--prune", "MODE", &Options::pruneMode, {"power", "safe"},
            "--tune: which configurations get no counter pass: power (default) bounds a configuration's\n"
            "energy by the lowest average power seen so far at its clock, less 10 %, times its time; safe by the\n"
            "baseline power times its time alone (a guaranteed bound, fewer left out).\n"
            "Offline on 16 runs of ~250 measured configurations, power profiled 28 % of them, safe 72 %, and\n"
            "neither lost the best"),
        ChoiceOpt("--counter-order", "NAME", &Options::counterOrder, {"guided", "fastest"},
            "--tune: which configurations the --counter-budget goes to: guided (default): the 10 fastest, then\n"
            "always the one that promises the lowest energy, from its time and the power of the configurations\n"
            "profiled so far; or the fastest (the default until 2026-12-17, and always with several clocks or\n"
            "power limits)"),
        UintOpt("--counter-budget", "N", &Options::counterBudget,
            "--tune: profile at most N configurations per kernel (default 50; 0: no limit), chosen by\n"
            "--counter-order. With --tune-clocks, only the N fastest at the counter clock are timed at the other\n"
            "clocks. Replayed on 27 kernel runs with every configuration measured, the choice lost 0.22 % with\n"
            "50 profiled and 0.57 % with 30 (guided), 0.37 % and 0.64 % (fastest)"),
        {"--tune-clocks", "LIST", "--tune: also choose the SM clock, from these locked clocks in MHz (e.g.\n"
            "900,1200,1350,1500,1650): the configurations are timed at every clock, their counters\n"
            "collected once (the counts do not depend on the clock), and every (configuration, clock) pair is\n"
            "priced with the model's entry for its clock (tools/add_clock.py adds clocks). Each clock is set\n"
            "with --clock-command, or with NVML (needs root); at the end the clock goes back to --expect-clock,\n"
            "or, without it, to the model's calibration clock. \"free\" in the list: the SM clock unlocked\n"
            "(--clock-free-command), the GPU chooses it, for example under --tune-power-limits. Where it runs\n"
            "beyond the model's clocks, its predicted energy does not count; --tune-measure compares it",
            [](Options& o, const std::string& v)
            {
                o.tuneClocksMHz.clear();
                o.tuneClockFree = false;
                for (const std::string& item : SplitCsvLine(v))
                {
                    if (item == "free")
                    {
                        o.tuneClockFree = true;
                        continue;
                    }
                    const auto mhz = static_cast<uint32_t>(Number(item, "--tune-clocks"));
                    if (std::find(o.tuneClocksMHz.cbegin(), o.tuneClocksMHz.cend(), mhz) == o.tuneClocksMHz.cend())
                    {
                        o.tuneClocksMHz.push_back(mhz);
                    }
                }
            }},
        TextOpt("--clock-command", "CMD", &Options::clockCommand,
            "--tune-clocks: the shell command that locks the SM clock, with {mhz} for the clock and {gpu}\n"
            "for nvidia-smi's index of the GPU, e.g. \"sudo -n nvidia-smi -i {gpu} -lgc {mhz},{mhz}\"\n"
            "(default: NVML's nvmlDeviceSetGpuLockedClocks, which needs root)"),
        TextOpt("--clock-free-command", "CMD", &Options::clockFreeCommand,
            "--tune-clocks free: the shell command that unlocks the SM clock, with {gpu}, e.g.\n"
            "\"sudo -n nvidia-smi -i {gpu} -rgc\" (the clock is locked back with --clock-command at the end)"),
        UintOpt("--clock-settle-s", "N", &Options::clockSettleS,
            "--tune-clocks: seconds to wait after setting a clock (default 5)"),
        {"--tune-memory-clocks", "LIST", "--tune: also choose the memory clock, from these locked memory clocks in MHz (the\n"
            "GPU's supported ones, e.g. 5001,9501 on an RTX 3090): every (SM clock, memory clock, power limit) point is\n"
            "timed, priced with the model's entry for its memory clock (tools/add_clock.py adds one from a probe run at\n"
            "it), and the choice runs over the points. Needs --memory-clock-command",
            [](Options& o, const std::string& v) { o.tuneMemoryClocksMHz = UintList(v, "--tune-memory-clocks"); }},
        TextOpt("--memory-clock-command", "CMD", &Options::memoryClockCommand,
            "--tune-memory-clocks: the shell command that locks the memory clock, with {mhz} and {gpu}, e.g.\n"
            "\"sudo -n nvidia-smi -i {gpu} -lmc {mhz},{mhz}\""),
        TextOpt("--memory-clock-reset-command", "CMD", &Options::memoryClockResetCommand,
            "--tune-memory-clocks: the command run at the end, e.g. \"sudo -n nvidia-smi -i {gpu} -rmc\"\n"
            "(default: none; the last memory clock stays locked)"),
        {"--tune-power-limits", "LIST", "--tune: also choose the GPU's power limit, from these limits in W: under a limit\n"
            "below its power the GPU lowers its SM clock by itself; such rows stay in and are priced at the clock they\n"
            "ran at (between the model's clocks, interpolated). Needs --power-limit-command; the limit at the start is\n"
            "set back at the end",
            [](Options& o, const std::string& v) { o.tunePowerLimitsW = UintList(v, "--tune-power-limits"); }},
        TextOpt("--power-limit-command", "CMD", &Options::powerLimitCommand,
            "--tune-power-limits: the shell command that sets the power limit, with {w} and {gpu}, e.g.\n"
            "\"sudo -n nvidia-smi -i {gpu} -pl {w}\""),
        ChoiceOpt("--clock-scope", "SCOPE", &Options::clockScope, {"program", "kernel"},
            "--tune-clocks, --predict over clocks: one clock for all kernels (program, default: a program runs\n"
            "at one clock, chosen by the sum of its kernels' best at each clock, see --program-weights) or each\n"
            "kernel its own clock (kernel: only if the program can switch clocks between kernels). On 9 kernels x\n"
            "5 clocks on 2026-12-04, one clock lost 1.1-1.7 % against each kernel at its own clock"),
        {"--program-weights", "LIST", "--clock-scope program: how often each kernel runs in one run of the program, as\n"
            "NAME=COUNT,... (default 1 for every kernel; a computation counts whole runs)",
            [](Options& o, const std::string& v)
            {
                o.programWeights.clear();
                for (const std::string& item : SplitCsvLine(v))
                {
                    const size_t at = item.find('=');
                    if (at == std::string::npos || at == 0)
                    {
                        throw std::runtime_error("--program-weights needs NAME=COUNT items, not '" + item + "'");
                    }
                    const double count = Fraction(item.substr(at + 1), "--program-weights");
                    if (!(count > 0.0))
                    {
                        throw std::runtime_error("--program-weights needs counts above 0, not '" + item + "'");
                    }
                    o.programWeights.emplace_back(item.substr(0, at), count);
                }
            }},
        FlagOpt("--lenient", &Options::lenient, true,
            "--tune, --predict: counters the model needs and does not find, and values that are not\n"
            "finite, count as 0 with a warning (default: an error)"),
        FlagOpt("--dry-run", &Options::dryRun, true, "print the plan of the probe run from the --mt4g file and exit, no GPU needed"),
        TextOpt("--analyze", "PREFIX", &Options::analyzePrefix,
            "analyse PREFIX.csv of an earlier probe run again with the --mt4g file, no GPU needed;\nthe outputs go to --output"),

        {"--duty", "LIST", "duties in % of the time issuing accesses (default 100,25); the energy per access is the\n"
            "slope of power over access rate across them",
            [](Options& o, const std::string& v)
            {
                o.duties.clear();
                for (const std::string& item : SplitCsvLine(v))
                {
                    o.duties.push_back(Number(item, "--duty"));
                }
            }},
        UintOpt("--fit-min-duty", "N", &Options::fitMinDuty,
            "fit only over duties of at least N % (default 25: below, power is not linear in the rate)"),
        UintOpt("--idle-s", "N", &Options::idleS,
            "idle power without a kernel for N s: before KTT starts (no CUDA context), before the\nwarm-up and at the end (default 20, 0 = off)"),
        UintOpt("--warmup-s", "N", &Options::warmupS, "heat the GPU for N seconds before measuring (default 120, 0 = off)"),
        UintOpt("--launch-ms", "N", &Options::launchMs, "duration of one probe launch (default 200)"),
        UintOpt("--min-time-ms", "N", &Options::minTimeMs,
            "power measurement per configuration: KTT stops once the samples of the last N ms are\nwithin --max-power-diff of their mean (default 10000)"),
        {"--max-time-ms", "N", "... or after N ms (default 60000)",
            [](Options& o, const std::string& v) { o.maxTimeMs = Number(v, "--max-time-ms"); o.maxTimeGiven = true; }},
        {"--settle", "MODE", "when a probe's power measurement ends: monitor (default with the NVML monitor: the drift\n"
            "between the halves of its last 4 s (from their 1-s means) and their standard error both below --settle-sem-pct, after\n"
            "--min-time-ms; at most --max-time-ms, default then 30000) or ktt (KTT's precise measurement, --max-power-diff;\n"
            "it needs a KTT built with --power-usage)",
            [](Options& o, const std::string& v)
            {
                if (v != "monitor" && v != "ktt")
                {
                    throw std::runtime_error("--settle must be monitor or ktt");
                }
                o.settle = v;
            }},
        {"--settle-sem-pct", "X", "--settle monitor: the largest drift and standard error, % of the power (default 0.5)",
            [](Options& o, const std::string& v) { o.settleSemPct = std::stod(v); }},
        FracOpt("--max-power-diff", "X", &Options::maxPowerDiff,
            "tolerated relative power variation, above 0 and at most 1 (default 0.02)"),
        UintOpt("--block-size", "N", &Options::blockSize, "threads per block, a power of two from 32 to 1024 (default 256)"),
        UintOpt("--blocks-per-sm", "N", &Options::blocksPerSm, "resident blocks per SM (default 4)"),
        UintOpt("--unroll", "N", &Options::unroll, "accesses between timer checks, a multiple of 8 (default 16)"),
        UintOpt("--burst-accesses", "N", &Options::burstAccesses,
            "accesses per thread between two sleeps, a multiple of --unroll (default 64)"),
        UintOpt("--shared-kib", "N", &Options::sharedBytes,
            "shared memory per block of the shared probes, a power of two from 4 (default 8)", KiB),
        FlagOpt("--fixed-order", &Options::randomOrder, false,
            "run the probes of a group in a fixed order (default: random, which decorrelates\nheating from the probe order)"),
        FlagOpt("--force-energy", &Options::forceEnergy, true,
            "also compute withheld energies (power not above baseline, or clock off the baseline's)"),
        UintOpt("--trace-ms", "N", &Options::traceIntervalMs, "NVML trace sampling interval (default 50)"),
        FlagOpt("--no-monitor", &Options::monitor, false, "do not use NVML directly (no clock lock, trace or energy counter)"),
        {"--kernel-dir", "DIR", "directory of the probe kernels (default: kernels/ of this example)",
            [](Options& o, const std::string& v) { o.kernelDirectory = v.empty() || v.back() == '/' ? v : v + '/'; }},
        TextOpt("--counter-table", "FILE", &Options::counterTable,
            "the CUPTI counters to collect (default: tools/counters.json of this example, which\nthe Python tools read too)"),
    };
    return specs;
}

void Check(Options& options)
{
    const auto require = [](const bool condition, const std::string& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    };

    require(IsPowerOfTwo(options.blockSize) && options.blockSize >= 32 && options.blockSize <= 1024,
        "--block-size must be a power of two from 32 to 1024");
    require(options.maxPowerDiff > 0.0 && options.maxPowerDiff <= 1.0, "--max-power-diff must be above 0 and at most 1");
    require(IsPowerOfTwo(options.sharedBytes) && options.sharedBytes >= 4 * KiB, "--shared-kib must be a power of two from 4");
    require(options.blocksPerSm > 0 && options.launchMs > 0 && options.traceIntervalMs > 0,
        "--blocks-per-sm, --launch-ms and --trace-ms must be positive");
    require(options.unroll > 0 && options.unroll % (SectorBytes / 4) == 0, "--unroll must be a positive multiple of 8");
    require(options.burstAccesses > 0 && options.burstAccesses % options.unroll == 0,
        "--burst-accesses must be a positive multiple of --unroll");
    require(options.fitMinDuty >= 1 && options.fitMinDuty <= 100, "--fit-min-duty must be between 1 and 100");
    require(options.validateMs.value_or(1) > 0, "--validate-ms must be positive");
    require(options.settleSemPct > 0.0 && options.settleSemPct <= 10.0, "--settle-sem-pct must be above 0 and at most 10");

    if (!options.monitor)
    {
        options.settle = "ktt";
    }
    if (options.settle == "monitor" && !options.maxTimeGiven && options.maxTimeMs == 60000)
    {
        options.maxTimeMs = 30000;
    }

    require(options.maxTimeMs >= options.minTimeMs, "--max-time-ms must not be smaller than --min-time-ms");
    require(!options.duties.empty() && std::all_of(options.duties.cbegin(), options.duties.cend(),
        [](const uint64_t duty) { return duty >= 1 && duty <= 100; }), "--duty values must be between 1 and 100");
    require((options.tune.empty() && options.predictCsv.empty()) || !options.modelFile.empty(),
        "--tune and --predict need --model-file");
    require(options.tune.empty() || options.predictCsv.empty(), "--tune and --predict exclude each other");
    require(!options.idleW.has_value() || options.accounting == "above-idle", "--idle-w goes with --accounting above-idle");

    const auto has = [&options](const std::string& k)
        { return std::find(options.validate.cbegin(), options.validate.cend(), k) != options.validate.cend(); };
    require(!has("reduction") || !has("sortreduce"), "--validate: reduction and sortreduce cannot run together (both "
        "examples name their kernel reduce, and KTT keeps one definition per name)");
    const auto tunes = [&options](const std::string& k)
        { return std::find(options.tune.cbegin(), options.tune.cend(), k) != options.tune.cend(); };
    require(!tunes("bicgcomp") || !tunes("bicg"), "--tune: bicgcomp and bicg cannot run together (both define bicgFused, "
        "and KTT keeps one definition per name)");
    require(!tunes("sortcomp") || (!tunes("reduction") && !tunes("sortreduce")), "--tune: sortcomp cannot run with reduction "
        "or sortreduce (all define reduce, and KTT keeps one definition per name)");
    require(!tunes("reduction") || !tunes("sortreduce"), "--tune: reduction and sortreduce cannot run together (both name "
        "their kernel reduce)");
    require(options.validateData == "example" || options.validateData == "zeros" || options.validateData == "random",
        "--validate-data must be example, zeros or random");
    require(options.validateData == "example" || std::all_of(options.validate.cbegin(), options.validate.cend(),
        [](const std::string& k) { return SupportsDataMode(k); }),
        "--validate-data zeros or random: a kernel of --validate does not support it");
    require(!options.profile || options.validate.empty(), "--validate collects counters in a pass of its own, remove --profile");
    require(!options.ncuPass || (!options.profile && options.validate.empty() && options.tune.empty()),
        "--ncu-pass is a probe run of its own: remove --profile, --validate and --tune");
    require(options.validateFromCsv.empty() || !options.validate.empty(), "--validate-from goes with --validate");
    require(std::none_of(options.validate.cbegin(), options.validate.cend(), [](const std::string& k) { return IsComputation(k); }),
        "--validate measures single kernels: the computations (bicgcomp, sortcomp) are for --tune");
    require(!options.lockClockMHz.has_value() || options.monitor, "--lock-clock needs the NVML monitor, remove --no-monitor");
    require((options.tuneClocksMHz.empty() && !options.tuneClockFree) || !options.tune.empty(), "--tune-clocks goes with --tune");
    require(!options.tuneClockFree || (!options.clockFreeCommand.empty() && !options.clockCommand.empty()),
        "--tune-clocks free needs --clock-free-command (and --clock-command to lock the clock back)");
    require(options.clockFreeCommand.empty() || options.tuneClockFree, "--clock-free-command goes with --tune-clocks free");
    require(options.tuneClocksMHz.empty() || options.monitor, "--tune-clocks needs the NVML monitor, remove --no-monitor");
    require(options.tuneClocksMHz.empty() || !options.lockClockMHz.has_value(),
        "--tune-clocks sets the clocks itself, remove --lock-clock");
    require(std::all_of(options.tuneClocksMHz.cbegin(), options.tuneClocksMHz.cend(), [](const uint32_t mhz) { return mhz > 0; }),
        "--tune-clocks needs clocks above 0 MHz");
    require(options.clockCommand.empty() || !options.tuneClocksMHz.empty() || options.tuneClockFree,
        "--clock-command goes with --tune-clocks");
    require(!options.measureFront || options.tuneMeasure != "none", "--measure-front goes with --tune-measure");
    require(options.tuneMemoryClocksMHz.empty() || !options.tune.empty(), "--tune-memory-clocks goes with --tune");
    require(options.tuneMemoryClocksMHz.empty() || !options.memoryClockCommand.empty(),
        "--tune-memory-clocks needs --memory-clock-command");
    require(options.memoryClockCommand.empty() || options.memoryClockCommand.find("{mhz}") != std::string::npos,
        "--memory-clock-command needs {mhz} where the clock goes");
    require((options.memoryClockCommand.empty() && options.memoryClockResetCommand.empty()) || !options.tuneMemoryClocksMHz.empty(),
        "--memory-clock-command goes with --tune-memory-clocks");
    require(options.tunePowerLimitsW.empty() || !options.tune.empty(), "--tune-power-limits goes with --tune");
    require(options.tunePowerLimitsW.empty() || !options.powerLimitCommand.empty(),
        "--tune-power-limits needs --power-limit-command");
    require(options.powerLimitCommand.empty() || options.powerLimitCommand.find("{w}") != std::string::npos,
        "--power-limit-command needs {w} where the limit goes");
    require(options.powerLimitCommand.empty() || !options.tunePowerLimitsW.empty(),
        "--power-limit-command goes with --tune-power-limits");
    require((options.tuneMemoryClocksMHz.empty() && options.tunePowerLimitsW.empty()) || options.monitor,
        "--tune-memory-clocks and --tune-power-limits need the NVML monitor, remove --no-monitor");
    require(options.clockCommand.empty() || options.clockCommand.find("{mhz}") != std::string::npos,
        "--clock-command needs {mhz} where the clock goes");

    std::sort(options.duties.begin(), options.duties.end(), std::greater<uint64_t>());
    options.duties.erase(std::unique(options.duties.begin(), options.duties.end()), options.duties.end());
}

} // namespace

bool ClockIsLocked(const Options& options)
{
    return options.lockClockMHz.has_value() || options.clockLockedExternally;
}

bool UseSampleBuffer(const Options& options, const bool tuneMeasure, const bool gpuHasBuffer)
{
    return gpuHasBuffer && (options.powerReading == "buffer" || (options.powerReading == "auto" && tuneMeasure));
}

uint64_t MeasureMs(const Options& options, const bool tuneMeasure, const bool buffer)
{
    return options.validateMs.value_or(tuneMeasure && buffer ? 1000 : 4000);
}

void PrintUsage()
{
    std::cout << "Usage: EnergyProbesCuda [options]\n";
    for (const OptionSpec& spec : OptionSpecs())
    {
        std::stringstream help(spec.help);
        std::string line;
        std::getline(help, line);
        std::cout << "  " << std::left << std::setw(26) << (spec.name + (spec.value.empty() ? "" : " " + spec.value)) << line << "\n";
        while (std::getline(help, line))
        {
            std::cout << std::string(28, ' ') << line << "\n";
        }
    }
}

Options ParseOptions(int argc, char** argv)
{
    Options options;
    const auto& specs = OptionSpecs();

    for (const bool presets : {true, false})
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string argument = argv[i];
            if (argument == "--help" || argument == "-h")
            {
                PrintUsage();
                std::exit(0);
            }

            const auto spec = std::find_if(specs.cbegin(), specs.cend(), [&](const OptionSpec& s) { return s.name == argument; });
            if (spec == specs.cend())
            {
                throw std::runtime_error("Unknown option " + argument + " (use --help)");
            }
            if (!spec->value.empty() && i + 1 >= argc)
            {
                throw std::runtime_error("Missing value for option " + argument);
            }

            const std::string value = spec->value.empty() ? std::string() : std::string(argv[++i]);
            if ((argument == "--profile" || argument == "--quick") == presets)
            {
                spec->apply(options, value);
            }
        }
    }

    Check(options);
    return options;
}
