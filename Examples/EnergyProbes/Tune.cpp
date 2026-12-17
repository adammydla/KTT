#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <Ktt.h>

#include "Common.h"
#include "EnergyModel.h"
#include "EnergyTuner.h"
#include "GpuSession.h"
#include "ModelSearcher.h"
#include "Modes.h"
#include "NvmlMonitor.h"
#include "Options.h"
#include "ValidationKernels.h"

namespace
{

using TuneRow = TunedConfiguration;
constexpr double PowerDrop = 0.10;      // --prune power: the lowest average power seen so far, less 10 %
constexpr double ClockOffShare = 0.02;  // --tune-clocks: a row more than 2 % off its clock is left out
constexpr uint64_t TunedConfigs = 300;  // --tune without --validate-configs: configurations timed per kernel
using Measure = std::function<void(TuneRow&)>;

EnergyObjective ObjectiveOf(const std::string& name)
{
    return name == "energy" ? EnergyObjective::Energy : name == "edp" ? EnergyObjective::Edp
        : name == "ed2p" ? EnergyObjective::Ed2p : EnergyObjective::Time;
}

std::string Text(const double value, const int digits)
{
    std::ostringstream stream;
    stream << std::setprecision(digits) << value;
    return stream.str();
}

struct KernelRows
{
    std::string kernel;
    std::vector<TuneRow*> rows;
    std::vector<EnergyPrediction> predictions;
    // Some rows ran at a clock beyond the model's (EnergyPrediction::clockPriced) and others did not: only the latter are compared
    // by their prediction. The others can still win when they are measured.
    bool pricedOnly = false;

    bool InChoice(const size_t i) const { return !pricedOnly || predictions[i].clockPriced; }
};

bool Contains(const std::vector<size_t>& indices, const size_t index)
{
    return std::find(indices.cbegin(), indices.cend(), index) != indices.cend();
}

// A kernel row as by Predict, a computation's row (launches) as by PredictComputation.
EnergyPrediction PredictRow(const EnergyModel& model, const TuneRow& row, const double temperatureC, const double clockMHz,
    const bool strict, const double gapBelowBaselineW)
{
    if (!row.launches.empty())
    {
        return model.PredictComputation(row.launches, row.computationWallS, temperatureC, clockMHz, gapBelowBaselineW, strict,
            row.kernel, row.memoryClockMHz, row.tunePowerLimitW);
    }
    return model.Predict(row.counters, row.kernelS, temperatureC, clockMHz, strict, row.kernel, row.memoryClockMHz,
        row.tunePowerLimitW);
}

bool Priceable(const TuneRow& row)
{
    if (!(row.kernelS > 0.0))
    {
        return false;
    }
    if (!row.launches.empty())
    {
        return row.computationWallS > 0.0 && std::all_of(row.launches.cbegin(), row.launches.cend(),
            [](const ComputationLaunch& l) { return !l.counters.empty() && l.kernelS > 0.0; });
    }
    return !row.counters.empty();
}

std::string LaunchText(const TuneRow& row)
{
    std::string text;
    for (const auto& launch : row.launches)
    {
        text += (text.empty() ? "" : " + ") + launch.name + " x" + Fixed(launch.count, 0);
    }
    return text;
}

// A computation's choice: where its energy goes, launch by launch and between the launches.
void PrintComputation(const KernelRows& k, const EnergyRecommendation& choice)
{
    const EnergyPrediction& p = k.predictions[choice.index];
    const TuneRow& row = *k.rows[choice.index];
    if (p.launchJ.empty() || !(p.energyJ > 0.0))
    {
        return;
    }
    std::cout << "  where the energy of one computation goes (predicted): " << Text(p.kernelS * 1e3, 4) << " ms, of it "
        << Text(p.busyS * 1e3, 4) << " ms in kernels\n";
    for (size_t i = 0; i < p.launchJ.size() && i < row.launches.size(); ++i)
    {
        std::cout << "    " << std::setw(24) << std::left << row.launches[i].name << std::right << " x" << std::setw(3)
            << Fixed(row.launches[i].count, 0) << std::setw(10) << Text(row.launches[i].count * row.launches[i].kernelS * 1e3, 4)
            << " ms" << std::setw(10) << Text(p.launchJ[i].second, 4) << " J" << std::setw(7)
            << Fixed(100.0 * p.launchJ[i].second / p.energyJ, 1) << " %\n";
    }
    std::cout << "    " << std::setw(28) << std::left << "between the launches" << std::right << std::setw(10)
        << Text((p.kernelS - p.busyS) * 1e3, 4) << " ms" << std::setw(10) << Text(p.gapJ, 4) << " J" << std::setw(7)
        << Fixed(100.0 * p.gapJ / p.energyJ, 1) << " %\n";
}

// An operating point: SM clock (--tune-clocks), memory clock (--tune-memory-clocks), power limit (--tune-power-limits);
// 0 where a row has none. A row is a (configuration, point) pair, labelled with its point.
using Point = std::tuple<double, double, double>;
constexpr double ClockBeyondModel = -2.0;  // --predict: the SM clock of rows that ran beyond the model's clocks (-1: a free clock)

double Zero(const double value)
{
    return std::isnan(value) ? 0.0 : value;
}

Point ClockKey(const TuneRow& row)
{
    return {Zero(row.tuneClockMHz), Zero(row.tuneMemoryClockMHz), Zero(row.tunePowerLimitW)};
}

std::string PointText(const Point& point)
{
    std::string text;
    const auto add = [&text](const std::string& part) { text += (text.empty() ? "" : ", ") + part; };
    if (std::get<0>(point) > 0.0)
    {
        add(Fixed(std::get<0>(point), 0) + " MHz");
    }
    else if (std::get<0>(point) < 0.0)
    {
        add(std::get<0>(point) == ClockBeyondModel ? "clocks beyond the model" : "free SM clock");
    }
    if (std::get<1>(point) > 0.0)
    {
        add("memory " + Fixed(std::get<1>(point), 0) + " MHz");
    }
    if (std::get<2>(point) > 0.0)
    {
        add(Fixed(std::get<2>(point), 0) + " W");
    }
    return text.empty() ? std::string("-") : text;
}

std::string ClockLabel(const TuneRow& row)
{
    const Point point = ClockKey(row);
    return point == Point{} ? "" : " @ " + PointText(point);
}

// Measure in order of the clock, so that the clock changes as rarely as possible.
void SortByClock(std::vector<size_t>& indices, const KernelRows& k)
{
    std::stable_sort(indices.begin(), indices.end(), [&k](const size_t a, const size_t b)
        { return ClockKey(*k.rows[a]) < ClockKey(*k.rows[b]); });
}

// --tune-clocks: the best admissible configuration at each clock against the fastest pair.
void PrintClocks(const KernelRows& k, const std::vector<double>& values, const size_t use, const size_t fastest)
{
    std::set<Point> clocks;
    for (const TuneRow* row : k.rows)
    {
        clocks.insert(ClockKey(*row));
    }
    if (clocks.size() < 2)
    {
        return;
    }

    const EnergyPrediction& reference = k.predictions[fastest];
    std::cout << "  best configuration at each clock (predicted, against the fastest pair):\n    " << std::left << std::setw(26)
        << "point" << std::right << std::setw(10) << "t [ms]" << std::setw(12) << "E [J]" << std::setw(10) << "+- sd" << std::setw(9) << "time"
        << std::setw(9) << "energy" << "  configuration\n";
    for (const Point& clock : clocks)
    {
        size_t best = k.rows.size();
        for (size_t i = 0; i < k.rows.size(); ++i)
        {
            if (ClockKey(*k.rows[i]) == clock && !std::isnan(values[i])
                && (best == k.rows.size() || values[i] < values[best]))
            {
                best = i;
            }
        }
        if (best == k.rows.size())
        {
            bool beyond = false;
            for (size_t i = 0; i < k.rows.size(); ++i)
            {
                beyond = beyond || (ClockKey(*k.rows[i]) == clock && !k.InChoice(i));
            }
            std::cout << "    " << std::left << std::setw(26) << PointText(clock) << std::right
                << (beyond ? "  (no prices for this clock)\n" : "  (no admissible configuration)\n");
            continue;
        }
        const EnergyPrediction& p = k.predictions[best];
        std::cout << "    " << std::left << std::setw(26) << PointText(clock) << std::right << std::setw(10) << Text(p.kernelS * 1e3, 4)
            << std::setw(12) << Text(p.energyJ, 4) << std::setw(10) << Text(p.sdJ, 2)
            << std::setw(8) << Fixed(100.0 * (p.kernelS / reference.kernelS - 1.0), 1) << "%"
            << std::setw(8) << Fixed(100.0 * (p.energyJ / reference.energyJ - 1.0), 1) << "%  " << k.rows[best]->configuration
            << (best == use ? "  [use]" : "") << "\n";
    }
}

// --tune-clocks, --tune-memory-clocks, --tune-power-limits: sets an operating point (the SM clock with --clock-command
// or NVML, the memory clock and the power limit with their commands), waits --clock-settle-s once, and puts them back.
class ClockSwitch
{
public:
    ClockSwitch(const Options& options, NvmlMonitor& monitor, const double restoreMHz, double& memoryNowMHz) :
        m_Options(options),
        m_Monitor(monitor),
        m_RestoreMHz(restoreMHz),
        m_RestoreLimitW(monitor.GetPowerLimitW()),
        m_MemoryNowMHz(memoryNowMHz)
    {}

    ClockSwitch(const ClockSwitch&) = delete;
    ClockSwitch& operator=(const ClockSwitch&) = delete;

    ~ClockSwitch()
    {
        try
        {
            Restore();
        }
        catch (const std::exception& error)
        {
            std::cout << "WARNING: could not set the clocks back: " << error.what() << "\n";
        }
    }

    void Set(const Point& point)
    {
        const auto [sm, memory, limit] = point;
        bool changed = false;
        if (sm < 0.0 && m_CurrentMHz != sm)
        {
            Run(m_Options.clockFreeCommand, "", 0, "--clock-free-command");
            m_CurrentMHz = sm;
            m_Changed = changed = true;
        }
        if (sm > 0.0 && sm != m_CurrentMHz)
        {
            const auto target = static_cast<uint32_t>(std::lround(sm));
            if (m_Options.clockCommand.empty())
            {
                m_Monitor.LockClocks(target);
            }
            else
            {
                Run(m_Options.clockCommand, "{mhz}", target, "--clock-command");
            }
            m_CurrentMHz = sm;
            m_Changed = changed = true;
        }
        if (memory > 0.0 && memory != m_MemoryMHz)
        {
            Run(m_Options.memoryClockCommand, "{mhz}", static_cast<uint32_t>(std::lround(memory)), "--memory-clock-command");
            m_MemoryMHz = memory;
            m_MemoryNowMHz = memory;
            m_MemoryChanged = changed = true;
        }
        if (limit > 0.0 && limit != m_LimitW)
        {
            Run(m_Options.powerLimitCommand, "{w}", static_cast<uint32_t>(std::lround(limit)), "--power-limit-command");
            m_LimitW = limit;
            m_LimitChanged = changed = true;
        }
        if (changed)
        {
            std::this_thread::sleep_for(std::chrono::seconds(m_Options.clockSettleS));
            std::cout << "Point set to " << PointText(point) << " (NVML reads " << Fixed(m_Monitor.CurrentSmClockMHz(), 0)
                << " MHz, " << Fixed(m_Monitor.GetPowerLimitW(), 0) << " W)\n";
        }
    }

    // With --clock-command, back to the clock before the run; NVML's lock is reset when the monitor closes. The memory
    // clock with --memory-clock-reset-command, the power limit to the one at the start.
    void Restore()
    {
        if (m_Changed && !m_Options.clockCommand.empty() && m_RestoreMHz > 0.0)
        {
            m_Changed = false;
            Run(m_Options.clockCommand, "{mhz}", static_cast<uint32_t>(std::lround(m_RestoreMHz)), "--clock-command");
            m_CurrentMHz = m_RestoreMHz;
            std::cout << "Clock back at " << Fixed(m_RestoreMHz, 0) << " MHz\n";
        }
        if (m_MemoryChanged)
        {
            m_MemoryChanged = false;
            if (m_Options.memoryClockResetCommand.empty())
            {
                std::cout << "NOTE: the memory clock stays locked at " << Fixed(m_MemoryMHz, 0)
                    << " MHz (no --memory-clock-reset-command)\n";
            }
            else
            {
                Run(m_Options.memoryClockResetCommand, "", 0, "--memory-clock-reset-command");
                m_MemoryNowMHz = NaN;
                std::cout << "Memory clock reset\n";
            }
            m_MemoryMHz = NaN;
        }
        if (m_LimitChanged && m_RestoreLimitW > 0.0)
        {
            m_LimitChanged = false;
            Run(m_Options.powerLimitCommand, "{w}", static_cast<uint32_t>(std::lround(m_RestoreLimitW)), "--power-limit-command");
            m_LimitW = m_RestoreLimitW;
            std::cout << "Power limit back at " << Fixed(m_RestoreLimitW, 0) << " W\n";
        }
    }

private:
    void Run(const std::string& pattern, const std::string& key, const uint32_t value, const std::string& option) const
    {
        std::string command = pattern;
        const auto replace = [&command](const std::string& from, const std::string& to)
        {
            for (size_t at = command.find(from); !from.empty() && at != std::string::npos; at = command.find(from, at + to.size()))
            {
                command.replace(at, from.size(), to);
            }
        };
        if (command.find("{gpu}") != std::string::npos)
        {
            const auto index = m_Monitor.GetNvmlIndex();
            if (!index.has_value())
            {
                throw std::runtime_error(option + " uses {gpu}, but NVML gave no index for this GPU");
            }
            replace("{gpu}", std::to_string(index.value()));
        }
        replace(key, std::to_string(value));
        std::cout << "Command: " << command << "\n" << std::flush;
        const int status = std::system(command.c_str());
        if (status != 0)
        {
            throw std::runtime_error(option + " failed (status " + std::to_string(status) + "): " + command);
        }
    }

    const Options& m_Options;
    NvmlMonitor& m_Monitor;
    double m_RestoreMHz;
    double m_RestoreLimitW;
    double& m_MemoryNowMHz;
    double m_CurrentMHz = NaN;
    double m_MemoryMHz = NaN;
    double m_LimitW = NaN;
    bool m_Changed = false;
    bool m_MemoryChanged = false;
    bool m_LimitChanged = false;
};

void PrintFront(const KernelRows& k, const EnergyRecommendation& choice,
    const std::vector<size_t>& front, const std::vector<size_t>& steps, const Options& options)
{
    const auto& predictions = k.predictions;
    std::cout << "  energy-time trade-off: " << front.size() << " configuration(s) on the Pareto front, " << steps.size()
        << " told apart (each saves more than " << Text(options.contenderSd, 3) << " sd of energy\n  against the next "
        << "faster one):\n    " << std::setw(10) << "t [ms]" << std::setw(12) << "E [J]" << std::setw(10) << "+- sd"
        << std::setw(9) << "time" << std::setw(9) << "energy" << "  configuration\n";
    const EnergyPrediction& fastest = predictions[front.front()];

    for (const size_t i : front)
    {
        if (!Contains(steps, i) && i != choice.index)
        {
            continue;
        }
        const EnergyPrediction& p = predictions[i];
        std::cout << "    " << std::setw(10) << Text(p.kernelS * 1e3, 4) << std::setw(12) << Text(p.energyJ, 4)
            << std::setw(10) << Text(p.sdJ, 2) << std::setw(8) << Fixed(100.0 * (p.kernelS / fastest.kernelS - 1.0), 1)
            << "%" << std::setw(8) << Fixed(100.0 * (p.energyJ / fastest.energyJ - 1.0), 1) << "%  " << p.label
            << (i == choice.index ? "  [use]" : "") << (Contains(steps, i) ? "" : "  [not told apart from a faster one]") << "\n";
    }
}

void PrintChoice(const KernelRows& k, const EnergyRecommendation& choice, const size_t fastest,
    const std::vector<size_t>& front, const std::vector<size_t>& steps, const Options& options)
{
    const auto& predictions = k.predictions;
    const EnergyPrediction& best = predictions[choice.index];
    std::cout << "  use: " << best.label << "\n       " << Text(best.energyJ, 4) << " J +- " << Text(best.sdJ, 2)
        << (best.launchJ.empty() ? " per launch (" : " per computation (") << Text(best.dynamicJ, 4) << " dynamic), "
        << Text(best.kernelS * 1e3, 4) << " ms\n";

    if (choice.contenders.empty())
    {
        std::cout << "  confident: every other admissible configuration is predicted worse by more than "
            << Text(options.contenderSd, 3) << " sd\n";
    }
    else
    {
        std::cout << "  " << choice.contenders.size() << " contender(s) within " << Text(options.contenderSd, 3)
            << " sd (measure them if the difference matters):\n";
        for (const size_t i : choice.contenders)
        {
            std::cout << "    +" << Fixed(100.0 * (choice.values[i] / choice.values[choice.index] - 1.0), 1) << " %  "
                << predictions[i].label << "  (" << Text(predictions[i].energyJ, 4) << " J, "
                << Text(predictions[i].kernelS * 1e3, 4) << " ms)\n";
        }
    }

    if (fastest != choice.index)
    {
        std::cout << "  against the fastest configuration: " << Fixed(100.0 * (best.energyJ / predictions[fastest].energyJ - 1.0), 1)
            << " % energy, +" << Fixed(100.0 * (best.kernelS / predictions[fastest].kernelS - 1.0), 1) << " % time\n";
    }

    PrintFront(k, choice, front, steps, options);
    const auto offClock = static_cast<size_t>(std::count_if(predictions.cbegin(), predictions.cend(), [](const auto& p)
    {
        return std::any_of(p.warnings.cbegin(), p.warnings.cend(), [](const std::string& w) { return w.rfind("SM clock", 0) == 0; });
    }));

    if (2 * offClock > predictions.size())
    {
        std::cout << "  NOTICE: " << offClock << " of " << predictions.size() << " configurations ran at another SM "
            << "clock than the model's. On a GPU that is not\n  clock-locked and runs at its power limit, energy is "
            << "close to the limit times the time: rank by time there\n  (--objective time).\n";
    }

    std::vector<std::string> warnings;
    for (const auto& p : predictions)
    {
        for (const auto& warning : p.warnings)
        {
            if ((offClock < 4 || warning.rfind("SM clock", 0) != 0)
                && std::find(warnings.cbegin(), warnings.cend(), warning) == warnings.cend())
            {
                warnings.push_back(warning);
                std::cout << "  WARNING: " << warning << "\n";
            }
        }
    }
}

double MeasuredClock(const TuneRow& row)
{
    return !std::isnan(row.measuredSmClockMHz) ? row.measuredSmClockMHz : row.smClockMHz;
}

// What a measured row is to the kernel's choice (extra: its choice at the program's other candidate clocks).
const char* Role(const EnergyRecommendation& choice, const size_t fastest, const std::vector<size_t>& extra, const size_t i)
{
    return i == choice.index ? "the model's choice" : Contains(choice.contenders, i) ? "a contender"
        : i == fastest ? "the fastest configuration" : Contains(extra, i) ? "its choice at another clock" : "another configuration";
}

double MeasuredValue(const TuneRow& row, const EnergyObjective objective)
{
    EnergyPrediction p;
    p.energyJ = row.measuredJ;
    p.kernelS = row.measuredS;
    return ObjectiveValue(p, objective);
}

struct Measured
{
    std::vector<size_t> rows;   // the rows measured, in measuring order
    Point lastClock{};          // the point of the last measurement (ClockKey), where the kernel-scale measurements stay
};

// Measures the choice, its contenders (at most --measure-max in all), the fastest configuration and the extra rows, in
// order of the clock.
Measured MeasureCandidates(const EnergyModel& model, KernelRows& k, const EnergyRecommendation& choice, const size_t fastest,
    const std::vector<size_t>& extra, const Options& options, const Measure& measure, const double gapBelowBaselineW)
{
    std::vector<size_t> candidates{choice.index};
    const size_t contenders = options.measureMax > 0 && options.tuneMeasure == "contenders"
        ? std::min<size_t>(choice.contenders.size(), options.measureMax - 1) : choice.contenders.size();
    candidates.insert(candidates.end(), choice.contenders.cbegin(), choice.contenders.cbegin() + contenders);

    if (contenders < choice.contenders.size())
    {
        std::cout << "  measuring the choice and " << contenders << " of its " << choice.contenders.size()
            << " contenders (--measure-max " << options.measureMax << ")\n";
    }
    for (const size_t i : extra)
    {
        if (!Contains(candidates, i))
        {
            candidates.push_back(i);
        }
    }
    for (size_t i = 0; i < k.rows.size(); ++i)
    {
        if ((i == fastest || options.tuneMeasure == "all") && !Contains(candidates, i))
        {
            candidates.push_back(i);
        }
    }
    SortByClock(candidates, k);

    std::cout << "  measured with NVML (energy = baseline x kernel time + the power above it x wall time; predicted "
        << "at the measurement's temperature):\n    " << std::setw(10) << "E [J]" << std::setw(8) << "P [W]"
        << std::setw(10) << "t [ms]" << std::setw(11) << "predicted" << "  configuration\n";
    Measured result;
    result.lastClock = candidates.empty() ? Point{} : ClockKey(*k.rows[candidates.back()]);

    for (const size_t i : candidates)
    {
        TuneRow& row = *k.rows[i];
        measure(row);
        if (std::isnan(row.measuredJ))
        {
            continue;
        }

        const double atMeasurement = PredictRow(model, row, row.measuredTemperatureC, MeasuredClock(row), false,
            gapBelowBaselineW).energyJ;
        std::cout << "    " << std::setw(10) << Text(row.measuredJ, 4) << std::setw(8) << Fixed(row.measuredPowerW, 1)
            << std::setw(10) << Text(row.measuredS * 1e3, 4) << std::setw(9)
            << (k.InChoice(i) ? Fixed(100.0 * (atMeasurement / row.measuredJ - 1.0), 1) : "no") << (k.InChoice(i) ? " %  " : "    ")
            << row.configuration << ClockLabel(row)
            << "  (" << Role(choice, fastest, extra, i) << ")\n";
        result.rows.push_back(i);
    }
    return result;
}

// The final choice among measured rows: the model's choice if it is within --measure-margin of the lowest measurement,
// else --measure-tie (the lowest, or the fastest within the margin). Returns k.rows.size() when none was measured.
size_t FinalChoice(KernelRows& k, const size_t modelChoice, const EnergyRecommendation& choice, const size_t fastest,
    const std::vector<size_t>& extra, const std::vector<size_t>& measuredRows, const Options& options)
{
    const EnergyObjective objective = ObjectiveOf(options.objective);
    const auto measured = [&](const size_t i) { return MeasuredValue(*k.rows[i], objective); };
    std::vector<size_t> tied;
    size_t lowest = k.rows.size();
    for (const size_t i : measuredRows)
    {
        if (!std::isnan(k.rows[i]->measuredJ))
        {
            tied.push_back(i);
            lowest = lowest == k.rows.size() || measured(i) < measured(lowest) ? i : lowest;
        }
    }
    if (tied.empty())
    {
        return k.rows.size();
    }

    const double limit = measured(lowest) * (1.0 + options.measureMarginPct / 100.0);
    tied.erase(std::remove_if(tied.begin(), tied.end(), [&](const size_t i) { return measured(i) > limit; }), tied.end());
    const size_t final = Contains(tied, modelChoice) ? modelChoice : options.measureTie == "lowest" ? lowest
        : *std::min_element(tied.cbegin(), tied.cend(),
        [&](const size_t a, const size_t b) { return k.rows[a]->measuredS < k.rows[b]->measuredS; });
    k.rows[final]->measuredChoice = "final";
    AppendNote(k.rows[final]->measuredRole, "final");

    std::cout << "  " << tied.size() << " measured within " << Fixed(options.measureMarginPct, 1)
        << " % of the lowest (--measure-margin, the repeatability of a measurement)\n  final choice: "
        << Role(choice, fastest, extra, final);
    if (final != modelChoice && !std::isnan(k.rows[modelChoice]->measuredJ))
    {
        std::cout << ", " << Fixed(100.0 * (measured(modelChoice) / measured(final) - 1.0), 1)
            << " % better than the model's choice (measured " << options.objective << ")";
    }
    if (final != fastest && !std::isnan(k.rows[fastest]->measuredJ))
    {
        std::cout << ", " << Fixed(100.0 * (measured(fastest) / measured(final) - 1.0), 1) << " % better than the fastest";
    }
    std::cout << "\n  " << k.rows[final]->configuration << ClockLabel(*k.rows[final]) << "\n";
    return final;
}

// --tune-clocks: the configurations come from the clock already set (one scale for all clocks), unless it has too few.
void ScaleKernel(EnergyModel& model, KernelRows& k, const uint64_t count, const Measure& measure, const Point& clock,
    const double gapBelowBaselineW)
{
    std::vector<size_t> order;
    for (size_t i = 0; i < k.rows.size(); ++i)
    {
        if (ClockKey(*k.rows[i]) == clock)
        {
            order.push_back(i);
        }
    }
    if (order.size() < std::min<size_t>(count, k.rows.size()))
    {
        order.resize(k.rows.size());
        std::iota(order.begin(), order.end(), size_t{0});
    }
    std::sort(order.begin(), order.end(), [&](const size_t a, const size_t b)
        { return k.predictions[a].unscaledDynamicJ < k.predictions[b].unscaledDynamicJ; });

    std::vector<size_t> picked;
    for (uint64_t q = 0; q < std::min<uint64_t>(count, order.size()); ++q)
    {
        const size_t i = order[count == 1 ? order.size() / 2 : static_cast<size_t>(std::llround(static_cast<double>(q)
            * static_cast<double>(order.size() - 1) / static_cast<double>(count - 1)))];
        if (!Contains(picked, i))
        {
            picked.push_back(i);
        }
    }
    SortByClock(picked, k);

    std::vector<EnergyPrediction> predictions;
    std::vector<double> measuredDynamic;
    for (const size_t i : picked)
    {
        TuneRow& row = *k.rows[i];
        if (std::isnan(row.measuredJ))
        {
            measure(row);
        }
        AppendNote(row.measuredRole, "scale");
        if (!std::isnan(row.measuredJ))
        {
            predictions.push_back(k.predictions[i]);
            if (row.launches.empty())
            {
                measuredDynamic.push_back(row.measuredJ - model.BaselineW(row.measuredTemperatureC, MeasuredClock(row)) * row.measuredS);
            }
            else
            {
                TuneRow measured = row;
                measured.computationWallS = row.measuredS;
                measuredDynamic.push_back(row.measuredJ - PredictRow(model, measured, row.measuredTemperatureC, MeasuredClock(row),
                    false, gapBelowBaselineW).baselineJ);
            }
        }
    }

    const double scale = model.KernelScale(k.kernel, predictions, measuredDynamic);
    if (std::isnan(scale))
    {
        std::cout << "  no kernel scale: " << measuredDynamic.size() << " of the " << picked.size()
            << " configurations for it were measured (3 needed)\n";
        return;
    }

    for (TuneRow* row : k.rows)
    {
        row->scaledPredictedJ = PredictRow(model, *row, row->temperatureC, row->smClockMHz, false, gapBelowBaselineW).energyJ;
    }
    std::cout << "  the kernel's scale from " << measuredDynamic.size() << " configurations spread over its predicted "
        << "dynamic energy: x " << Fixed(scale, 3) << " (column scaled_predicted_j)\n";
}

// One kernel (or computation) in a report.
struct KernelState
{
    KernelRows k;
    std::vector<TuneRow*> all;
    EnergyRecommendation own;          // over all its (configuration, clock) pairs
    EnergyRecommendation choice;       // the one used: own, or among its pairs at the program's clock
    std::vector<size_t> front;
    std::vector<size_t> steps;
    size_t fastestPair = 0;            // the fastest pair of all
    size_t fastest = 0;                // the fastest admissible at the choice's clock (program scope), else fastestPair
    std::vector<size_t> extra;         // program scope: its choice at the program's other candidate clocks
    Measured measured;
    std::string problem;               // the CSV note of every row when no choice was made
    std::string error;
    bool recommended = false;
    long pruned = 0;
    long budget = 0;
    bool pairs = false;
    double weight = 1.0;
};

// --clock-scope program: one clock for the whole program; at each clock, each kernel takes its lowest-energy pair there.
struct ProgramClock
{
    Point clock{};
    std::vector<size_t> picks;         // per kernel state (states without a choice: unused), the row at this clock
    std::string missing;               // a kernel without an admissible pair at this clock
    bool beyond = false;               // the model has no prices for it: never chosen by prediction; picks are each kernel's fastest
    double energyJ = 0.0;
    double timeS = 0.0;
    double value = NaN;
    double sdJ = 0.0;                  // sd of the predicted program energy
    double diffSd = 0.0;               // sd of the difference of the objective against the chosen clock
    bool contender = false;
    bool candidate = false;            // measured: the chosen clock and the two contenders closest in value
    double measuredJ = NaN;
    double measuredS = NaN;
    double measuredValue = NaN;
};

double ProgramScale(const double timeS, const EnergyObjective objective)
{
    return objective == EnergyObjective::Edp ? timeS : objective == EnergyObjective::Ed2p ? timeS * timeS
        : objective == EnergyObjective::Time ? 0.0 : 1.0;
}

double ProgramValue(const double energyJ, const double timeS, const EnergyObjective objective)
{
    return objective == EnergyObjective::Time ? timeS : energyJ * ProgramScale(timeS, objective);
}

size_t BestAt(const KernelState& s, const Point& clock)
{
    size_t best = s.k.rows.size();
    for (size_t i = 0; i < s.k.rows.size(); ++i)
    {
        if (ClockKey(*s.k.rows[i]) == clock && s.k.InChoice(i)
            && (best == s.k.rows.size() || s.k.predictions[i].energyJ < s.k.predictions[best].energyJ))
        {
            best = i;
        }
    }
    return best;
}

// The kernel's fastest row at a point the model has no prices for (k.rows.size(): it ran within the model's clocks there, or not at
// all). Such a clock is far above the model's, often at the power limit, where the lowest energy follows the shortest time.
size_t FastestBeyond(const KernelRows& k, const Point& clock)
{
    size_t fastest = k.rows.size();
    for (size_t i = 0; i < k.rows.size(); ++i)
    {
        if (ClockKey(*k.rows[i]) == clock && !k.InChoice(i)
            && (fastest == k.rows.size() || k.predictions[i].kernelS < k.predictions[fastest].kernelS))
        {
            fastest = i;
        }
    }
    return fastest;
}

// The kernel's choice among some of its rows (the others are not admissible), with its Pareto front among them.
EnergyRecommendation RecommendAmong(const EnergyModel& model, KernelState& s, const std::vector<size_t>& among,
    const Options& options, const double maxSlowdown = NaN, const double maxEnergyIncrease = NaN)
{
    std::vector<EnergyPrediction> subset;
    for (const size_t i : among)
    {
        subset.push_back(s.k.predictions[i]);
    }
    const EnergyRecommendation sub = model.Recommend(subset, ObjectiveOf(options.objective), options.contenderSd, maxSlowdown,
        maxEnergyIncrease);
    EnergyRecommendation full;
    full.index = among[sub.index];
    full.values.assign(s.k.rows.size(), NaN);
    for (size_t j = 0; j < among.size(); ++j)
    {
        full.values[among[j]] = sub.values[j];
    }
    for (const size_t c : sub.contenders)
    {
        full.contenders.push_back(among[c]);
    }
    const std::vector<size_t> front = ParetoFront(subset);
    s.front.clear();
    s.steps.clear();
    for (const size_t j : front)
    {
        s.front.push_back(among[j]);
    }
    for (const size_t j : ParetoSteps(model, subset, front, options.contenderSd))
    {
        s.steps.push_back(among[j]);
    }
    return full;
}

// Returns the index of the chosen clock in programs, or programs.size() when no clock suits every kernel.
size_t ChooseProgramClock(const EnergyModel& model, const std::vector<KernelState>& states, const Options& options,
    std::vector<ProgramClock>& programs)
{
    const EnergyObjective objective = ObjectiveOf(options.objective);
    std::set<Point> clocks;
    for (const auto& s : states)
    {
        if (!s.recommended)
        {
            continue;
        }
        for (const TuneRow* row : s.k.rows)
        {
            clocks.insert(ClockKey(*row));
        }
    }

    size_t chosen = clocks.size();
    for (const Point& clock : clocks)
    {
        ProgramClock p;
        p.clock = clock;
        p.picks.assign(states.size(), 0);
        double variance = 0.0;
        for (size_t s = 0; s < states.size(); ++s)
        {
            if (!states[s].recommended)
            {
                continue;
            }
            const size_t pick = BestAt(states[s], clock);
            if (pick == states[s].k.rows.size())
            {
                p.missing = states[s].k.kernel;
                p.beyond = FastestBeyond(states[s].k, clock) < states[s].k.rows.size();
                break;
            }
            p.picks[s] = pick;
            const EnergyPrediction& prediction = states[s].k.predictions[pick];
            p.energyJ += states[s].weight * prediction.energyJ;
            p.timeS += states[s].weight * prediction.kernelS;
            variance += std::pow(states[s].weight * prediction.sdJ, 2);
        }
        if (p.missing.empty())
        {
            p.value = ProgramValue(p.energyJ, p.timeS, objective);
            p.sdJ = std::sqrt(variance);
            if (chosen == clocks.size() || p.value < programs[chosen].value)
            {
                chosen = programs.size();
            }
        }
        programs.push_back(std::move(p));
    }
    if (chosen >= programs.size())
    {
        return programs.size();
    }

    const ProgramClock& best = programs[chosen];
    for (auto& p : programs)
    {
        if (&p == &best || std::isnan(p.value) || objective == EnergyObjective::Time)
        {
            continue;
        }
        double variance = 0.0;
        for (size_t s = 0; s < states.size(); ++s)
        {
            if (states[s].recommended)
            {
                variance += std::pow(states[s].weight * model.PairSd(states[s].k.predictions[p.picks[s]],
                    states[s].k.predictions[best.picks[s]], ProgramScale(p.timeS, objective),
                    ProgramScale(best.timeS, objective)), 2);
            }
        }
        p.diffSd = std::sqrt(variance);
        p.contender = p.value - best.value <= options.contenderSd * p.diffSd;
    }
    return chosen;
}

void PrintProgram(const std::vector<KernelState>& states, const std::vector<ProgramClock>& programs, const size_t chosen,
    const Options& options)
{
    size_t kernels = 0;
    std::string weights;
    double ownJ = 0.0;
    for (const auto& s : states)
    {
        if (s.recommended)
        {
            ++kernels;
            weights += (weights.empty() ? "" : ", ") + s.k.kernel + " x" + Text(s.weight, 4);
            ownJ += s.weight * s.k.predictions[s.own.index].energyJ;
        }
    }
    std::cout << "\nProgram clock (--clock-scope program): one clock for the " << kernels << " kernel(s), each at its "
        << "lowest-energy configuration\n  there; per run of the program: " << weights << " (--program-weights)\n    "
        << std::left << std::setw(26) << "point" << std::right << std::setw(11) << "t [ms]" << std::setw(12) << "E [J]"
        << std::setw(10) << "+- sd" << std::setw(9) << "time" << std::setw(9) << "energy" << "\n";

    size_t fastest = programs.size();
    for (size_t i = 0; i < programs.size(); ++i)
    {
        if (!std::isnan(programs[i].value) && (fastest == programs.size() || programs[i].timeS < programs[fastest].timeS))
        {
            fastest = i;
        }
    }
    for (size_t i = 0; i < programs.size(); ++i)
    {
        const ProgramClock& p = programs[i];
        std::cout << "    " << std::left << std::setw(26) << PointText(p.clock) << std::right;
        if (std::isnan(p.value))
        {
            std::cout << (p.beyond ? "  (the model has no prices for this clock" + std::string(p.candidate ? "; measured below)\n"
                : "; --tune-measure contenders compares it)\n") : "  (" + p.missing + " has no admissible configuration at this clock)\n");
            continue;
        }
        std::cout << std::setw(11) << Text(p.timeS * 1e3, 4) << std::setw(12) << Text(p.energyJ, 4) << std::setw(10)
            << Text(p.sdJ, 2) << std::setw(8) << Fixed(100.0 * (p.timeS / programs[fastest].timeS - 1.0), 1) << "%"
            << std::setw(8) << Fixed(100.0 * (p.energyJ / programs[fastest].energyJ - 1.0), 1) << "%"
            << (i == chosen ? "  [use]" : p.contender ? "  [not told apart: within " + Text(options.contenderSd, 3) + " sd]"
                : "") << "\n";
    }
    std::cout << "  each kernel at its own best clock instead (needs clock changes between kernels): "
        << Fixed(100.0 * (ownJ / programs[chosen].energyJ - 1.0), 1) << " % energy (--clock-scope kernel)\n";
}

// The measured program: at each candidate clock, each kernel's lowest measurement there.
size_t MeasuredProgramClock(const std::vector<KernelState>& states, std::vector<ProgramClock>& programs, const size_t chosen,
    const Options& options)
{
    const EnergyObjective objective = ObjectiveOf(options.objective);
    std::vector<size_t> candidates;
    for (size_t c = 0; c < programs.size(); ++c)
    {
        ProgramClock& p = programs[c];
        if (c != chosen && !p.candidate)
        {
            continue;
        }
        double energyJ = 0.0;
        double timeS = 0.0;
        bool complete = true;
        for (const auto& s : states)
        {
            if (!s.recommended)
            {
                continue;
            }
            const TuneRow* lowest = nullptr;
            for (const size_t i : s.measured.rows)
            {
                const TuneRow* row = s.k.rows[i];
                if (ClockKey(*row) == p.clock && !std::isnan(row->measuredJ)
                    && (lowest == nullptr || MeasuredValue(*row, objective) < MeasuredValue(*lowest, objective)))
                {
                    lowest = row;
                }
            }
            if (lowest == nullptr)
            {
                complete = false;
                break;
            }
            energyJ += s.weight * lowest->measuredJ;
            timeS += s.weight * lowest->measuredS;
        }
        if (complete)
        {
            p.measuredJ = energyJ;
            p.measuredS = timeS;
            p.measuredValue = ProgramValue(energyJ, timeS, objective);
            candidates.push_back(c);
        }
    }
    if (!Contains(candidates, chosen))
    {
        std::cout << "\nProgram clock, measured: not every kernel has a measurement at " << PointText(programs[chosen].clock)
            << "; the point stays\n";
        return chosen;
    }

    size_t lowest = chosen;
    for (const size_t c : candidates)
    {
        lowest = programs[c].measuredValue < programs[lowest].measuredValue ? c : lowest;
    }
    const double limit = programs[lowest].measuredValue * (1.0 + options.measureMarginPct / 100.0);
    size_t final = lowest;
    if (programs[chosen].measuredValue <= limit)
    {
        final = chosen;
    }
    else if (options.measureTie == "fastest")
    {
        for (const size_t c : candidates)
        {
            if (programs[c].measuredValue <= limit && programs[c].measuredS < programs[final].measuredS)
            {
                final = c;
            }
        }
    }

    std::cout << "\nProgram clock, measured (each kernel's lowest measurement at the point):\n    " << std::left << std::setw(26)
        << "point" << std::right << std::setw(11) << "t [ms]" << std::setw(12) << "E [J]" << std::setw(11) << "predicted" << "\n";
    for (const size_t c : candidates)
    {
        const ProgramClock& p = programs[c];
        std::cout << "    " << std::left << std::setw(26) << PointText(p.clock) << std::right << std::setw(11)
            << Text(p.measuredS * 1e3, 4) << std::setw(12) << Text(p.measuredJ, 4) << std::setw(9)
            << (p.beyond ? std::string("no") : Fixed(100.0 * (p.energyJ / p.measuredJ - 1.0), 1)) << (p.beyond ? "  " : " %")
            << (c == final ? "  [final]" : "") << (c == chosen ? "  (the model's choice)" : "")
            << (p.beyond ? "  (against the model's choice: " + Fixed(100.0 * (p.measuredJ / programs[chosen].measuredJ - 1.0), 1)
                + " % energy, " + Fixed(100.0 * (p.measuredS / programs[chosen].measuredS - 1.0), 1) + " % time)" : std::string()) << "\n";
    }
    if (final != chosen)
    {
        std::cout << "  final point " << PointText(programs[final].clock) << ": "
            << Fixed(100.0 * (programs[chosen].measuredValue / programs[final].measuredValue - 1.0), 1)
            << " % better than the model's clock (measured " << options.objective << ")\n";
    }
    return final;
}

void WriteProgram(const std::string& file, const std::vector<ProgramClock>& programs, const size_t chosen, const size_t final)
{
    std::ofstream output(file);
    output << "clock_mhz,memory_clock_mhz,power_limit_w,predicted_j,predicted_sd_j,predicted_s,objective,diff_sd,choice,"
        << "measured_j,measured_s,measured_choice,note\n";
    for (size_t c = 0; c < programs.size(); ++c)
    {
        const ProgramClock& p = programs[c];
        const auto predicted = [&p](const double value) { return CsvValue(std::isnan(p.value) ? NaN : value, 12); };
        output << CsvValue(std::get<0>(p.clock)) << "," << CsvValue(std::get<1>(p.clock)) << "," << CsvValue(std::get<2>(p.clock))
            << "," << predicted(p.energyJ) << "," << predicted(p.sdJ) << "," << predicted(p.timeS) << "," << predicted(p.value) << ","
            << predicted(p.diffSd) << ","
            << (c == chosen ? "best" : p.contender ? "contender" : "") << "," << CsvValue(p.measuredJ, 12) << ","
            << CsvValue(p.measuredS, 12) << "," << (c == final && !std::isnan(p.measuredJ) ? "final" : "") << ","
            << CsvText(p.beyond ? "no prices for this clock" : p.missing.empty() ? "" : p.missing + " has no admissible configuration")
            << "\n";
    }
}

// The program's time-energy front. At each clock (with --clock-scope kernel: over all pairs at once), every kernel starts
// at its fastest configuration and moves along the lower convex hull of its (time, energy) points, the move that saves the
// most energy per added time first. A point is one clock and one configuration per kernel; the points of all clocks that
// no other point beats in both time and energy form the front.
struct ProgramPoint
{
    Point clock{};
    bool own = false;                  // each kernel at its own point (--clock-scope kernel)
    std::vector<size_t> picks;         // per kernel state, the row
    double energyJ = 0.0;
    double timeS = 0.0;
};

std::vector<size_t> LowerHull(const KernelRows& k, std::vector<size_t> rows)
{
    const auto t = [&k](const size_t i) { return k.predictions[i].kernelS; };
    const auto e = [&k](const size_t i) { return k.predictions[i].energyJ; };
    std::sort(rows.begin(), rows.end(), [&](const size_t a, const size_t b) { return t(a) != t(b) ? t(a) < t(b) : e(a) < e(b); });
    std::vector<size_t> hull;
    for (const size_t i : rows)
    {
        if (!hull.empty() && !(e(i) < e(hull.back())))
        {
            continue;
        }
        while (hull.size() >= 2)
        {
            const size_t o = hull[hull.size() - 2];
            const size_t a = hull.back();
            if ((t(a) - t(o)) * (e(i) - e(o)) - (e(a) - e(o)) * (t(i) - t(o)) > 0.0)
            {
                break;
            }
            hull.pop_back();
        }
        hull.push_back(i);
    }
    return hull;
}

std::vector<ProgramPoint> ProgramFront(const std::vector<KernelState>& states, const bool perClock)
{
    std::set<Point> clocks;
    for (const auto& s : states)
    {
        if (!s.recommended)
        {
            continue;
        }
        for (const TuneRow* row : s.k.rows)
        {
            clocks.insert(perClock ? ClockKey(*row) : Point{});
        }
    }

    std::vector<ProgramPoint> points;
    for (const Point& clock : clocks)
    {
        std::vector<std::vector<size_t>> hulls(states.size());
        std::vector<size_t> position(states.size(), 0);
        ProgramPoint point;
        point.clock = clock;
        point.own = !perClock;
        point.picks.assign(states.size(), 0);
        bool complete = true;
        for (size_t s = 0; s < states.size() && complete; ++s)
        {
            if (!states[s].recommended)
            {
                continue;
            }
            std::vector<size_t> rows;
            for (size_t i = 0; i < states[s].k.rows.size(); ++i)
            {
                if ((!perClock || ClockKey(*states[s].k.rows[i]) == clock) && states[s].k.InChoice(i))
                {
                    rows.push_back(i);
                }
            }
            hulls[s] = LowerHull(states[s].k, rows);
            complete = !hulls[s].empty();
            if (complete)
            {
                point.picks[s] = hulls[s].front();
                point.energyJ += states[s].weight * states[s].k.predictions[point.picks[s]].energyJ;
                point.timeS += states[s].weight * states[s].k.predictions[point.picks[s]].kernelS;
            }
        }
        if (!complete)
        {
            continue;
        }
        points.push_back(point);
        while (true)
        {
            size_t move = states.size();
            double rate = 0.0;
            for (size_t s = 0; s < states.size(); ++s)
            {
                if (!states[s].recommended || position[s] + 1 >= hulls[s].size())
                {
                    continue;
                }
                const EnergyPrediction& from = states[s].k.predictions[hulls[s][position[s]]];
                const EnergyPrediction& to = states[s].k.predictions[hulls[s][position[s] + 1]];
                const double saved = (from.energyJ - to.energyJ) / (to.kernelS - from.kernelS);
                if (move == states.size() || saved > rate)
                {
                    move = s;
                    rate = saved;
                }
            }
            if (move == states.size())
            {
                break;
            }
            const EnergyPrediction& from = states[move].k.predictions[hulls[move][position[move]]];
            ++position[move];
            const EnergyPrediction& to = states[move].k.predictions[hulls[move][position[move]]];
            point.picks[move] = hulls[move][position[move]];
            point.energyJ += states[move].weight * (to.energyJ - from.energyJ);
            point.timeS += states[move].weight * (to.kernelS - from.kernelS);
            points.push_back(point);
        }
    }

    std::sort(points.begin(), points.end(), [](const ProgramPoint& a, const ProgramPoint& b)
        { return a.timeS != b.timeS ? a.timeS < b.timeS : a.energyJ < b.energyJ; });
    std::vector<ProgramPoint> front;
    for (auto& p : points)
    {
        if (front.empty() || p.energyJ < front.back().energyJ)
        {
            front.push_back(std::move(p));
        }
    }
    return front;
}

// The sd of the energy difference of two points: the kernels whose pair differs.
double PointDiffSd(const EnergyModel& model, const std::vector<KernelState>& states, const ProgramPoint& a,
    const ProgramPoint& b)
{
    double variance = 0.0;
    for (size_t s = 0; s < states.size(); ++s)
    {
        if (states[s].recommended && a.picks[s] != b.picks[s])
        {
            variance += std::pow(states[s].weight * model.PairSd(states[s].k.predictions[a.picks[s]],
                states[s].k.predictions[b.picks[s]]), 2);
        }
    }
    return std::sqrt(variance);
}

// The point with the lowest objective among those within the limits (against the fastest and the cheapest point).
size_t SelectPoint(const std::vector<ProgramPoint>& front, const EnergyObjective objective, const double maxSlowdown,
    const double maxEnergyIncrease)
{
    double fastest = front.front().timeS;
    double cheapest = front.front().energyJ;
    for (const auto& p : front)
    {
        fastest = std::min(fastest, p.timeS);
        cheapest = std::min(cheapest, p.energyJ);
    }
    size_t best = front.size();
    for (size_t i = 0; i < front.size(); ++i)
    {
        if ((std::isnan(maxSlowdown) || front[i].timeS <= fastest * (1.0 + maxSlowdown))
            && (std::isnan(maxEnergyIncrease) || front[i].energyJ <= cheapest * (1.0 + maxEnergyIncrease))
            && (best == front.size() || ProgramValue(front[i].energyJ, front[i].timeS, objective)
                < ProgramValue(front[best].energyJ, front[best].timeS, objective)))
        {
            best = i;
        }
    }
    return best;
}

struct TradeRow
{
    std::string label;
    size_t point = 0;
    double measuredJ = NaN;
    double measuredS = NaN;
};

std::vector<TradeRow> TradeRows(const std::vector<ProgramPoint>& front)
{
    std::vector<TradeRow> rows{{"fastest", SelectPoint(front, EnergyObjective::Time, NaN, NaN)}};
    for (const double pct : {2.0, 5.0, 10.0, 20.0})
    {
        rows.push_back({"at most " + Fixed(pct, 0) + " % slower", SelectPoint(front, EnergyObjective::Energy, pct / 100.0, NaN)});
    }
    rows.push_back({"balanced (lowest E x t)", SelectPoint(front, EnergyObjective::Edp, NaN, NaN)});
    rows.push_back({"lowest energy", SelectPoint(front, EnergyObjective::Energy, NaN, NaN)});
    return rows;
}

std::string ClockText(const ProgramPoint& point)
{
    return point.own ? std::string("own") : PointText(point.clock);
}

void PrintTradeoff(const EnergyModel& model, const std::vector<KernelState>& states, const std::vector<ProgramPoint>& front,
    const std::vector<TradeRow>& rows, const size_t used, const Options& options)
{
    const ProgramPoint& fastest = front[rows.front().point];
    std::cout << "\nTrade-off for the whole program (predicted; each row the lowest energy within its limit, "
        << (fastest.own ? "each kernel at its own clock" : "one clock for all kernels") << ";\n  select one with "
        << "--max-slowdown PCT or --objective edp; the energy saving is told apart if above " << Text(options.contenderSd, 3)
        << " sd):\n    " << std::left << std::setw(26) << "" << std::setw(26) << "point" << std::right << std::setw(11) << "t [ms]"
        << std::setw(12) << "E [J]" << std::setw(9) << "time" << std::setw(9) << "energy" << "  saving\n";
    for (const auto& row : rows)
    {
        const ProgramPoint& p = front[row.point];
        const bool apart = p.energyJ < fastest.energyJ
            && fastest.energyJ - p.energyJ > options.contenderSd * PointDiffSd(model, states, p, fastest);
        std::cout << "    " << std::left << std::setw(26) << row.label << std::setw(26) << ClockText(p) << std::right
            << std::setw(11) << Text(p.timeS * 1e3, 4) << std::setw(12) << Text(p.energyJ, 4) << std::setw(8)
            << Fixed(100.0 * (p.timeS / fastest.timeS - 1.0), 1) << "%" << std::setw(8)
            << Fixed(100.0 * (p.energyJ / fastest.energyJ - 1.0), 1) << "%  "
            << (&row == &rows.front() ? "" : p.energyJ >= fastest.energyJ ? "none" : apart ? "told apart" : "not told apart")
            << (row.point == used ? "  [use]" : "") << "\n";
    }
}

// --measure-front: every row's configurations, measured (in order of the clock), against the predicted saving.
void MeasureFront(std::vector<KernelState>& states, const std::vector<ProgramPoint>& front, std::vector<TradeRow>& rows,
    const Measure& measure, const std::string& file)
{
    std::vector<std::pair<size_t, size_t>> needed;
    for (const auto& row : rows)
    {
        for (size_t s = 0; s < states.size(); ++s)
        {
            const std::pair<size_t, size_t> pick{s, front[row.point].picks[s]};
            if (states[s].recommended && std::find(needed.cbegin(), needed.cend(), pick) == needed.cend())
            {
                needed.push_back(pick);
            }
        }
    }
    std::stable_sort(needed.begin(), needed.end(), [&states](const auto& a, const auto& b)
        { return ClockKey(*states[a.first].k.rows[a.second]) < ClockKey(*states[b.first].k.rows[b.second]); });
    size_t measured = 0;
    for (const auto& [s, i] : needed)
    {
        TuneRow& row = *states[s].k.rows[i];
        if (std::isnan(row.measuredJ))
        {
            measure(row);
            ++measured;
        }
        AppendNote(row.measuredRole, "front");
    }

    for (auto& row : rows)
    {
        double energyJ = 0.0;
        double timeS = 0.0;
        for (size_t s = 0; s < states.size(); ++s)
        {
            if (states[s].recommended)
            {
                const TuneRow& r = *states[s].k.rows[front[row.point].picks[s]];
                energyJ += states[s].weight * r.measuredJ;
                timeS += states[s].weight * r.measuredS;
            }
        }
        row.measuredJ = energyJ;
        row.measuredS = timeS;
    }

    const TradeRow& fastest = rows.front();
    const ProgramPoint& fastestPoint = front[fastest.point];
    std::cout << "\nTrade-off, measured (--measure-front; " << measured << " new measurements, the others reused):\n    "
        << std::left << std::setw(26) << "" << std::setw(26) << "point" << std::right << std::setw(11) << "t [ms]" << std::setw(12)
        << "E [J]" << std::setw(9) << "time" << std::setw(9) << "energy" << std::setw(12) << "predicted" << "\n";
    std::ofstream output(file);
    output << "row,clock_mhz,memory_clock_mhz,power_limit_w,predicted_j,predicted_s,measured_j,measured_s,configurations\n";
    for (const auto& row : rows)
    {
        const ProgramPoint& p = front[row.point];
        std::cout << "    " << std::left << std::setw(26) << row.label << std::setw(26) << ClockText(p) << std::right
            << std::setw(11) << Text(row.measuredS * 1e3, 4) << std::setw(12) << Text(row.measuredJ, 4) << std::setw(8)
            << Fixed(100.0 * (row.measuredS / fastest.measuredS - 1.0), 1) << "%" << std::setw(8)
            << Fixed(100.0 * (row.measuredJ / fastest.measuredJ - 1.0), 1) << "%" << std::setw(10)
            << Fixed(100.0 * (p.energyJ / fastestPoint.energyJ - 1.0), 1) << " %\n";
        std::string configurations;
        for (size_t s = 0; s < states.size(); ++s)
        {
            if (states[s].recommended)
            {
                const TuneRow& r = *states[s].k.rows[p.picks[s]];
                configurations += (configurations.empty() ? "" : " | ") + r.kernel + ": " + r.configuration + ClockLabel(r);
            }
        }
        output << CsvText(row.label) << "," << CsvValue(p.own ? NaN : std::get<0>(p.clock)) << ","
            << CsvValue(p.own ? NaN : std::get<1>(p.clock)) << "," << CsvValue(p.own ? NaN : std::get<2>(p.clock)) << ","
            << CsvValue(p.energyJ, 12) << "," << CsvValue(p.timeS, 12)
            << "," << CsvValue(row.measuredJ, 12) << "," << CsvValue(row.measuredS, 12) << "," << CsvText(configurations) << "\n";
    }
    std::cout << "Wrote " << file << "\n";
}

// Whether some rows ran within the model's clocks and others beyond them; says so.
bool PricesOnlySome(const EnergyModel& model, std::vector<TuneRow>& rows)
{
    size_t beyond = 0;
    size_t within = 0;
    double low = std::numeric_limits<double>::infinity();
    double high = 0.0;
    for (const auto& row : rows)
    {
        if (row.predicted && !row.prediction.clockPriced)
        {
            ++beyond;
            low = std::min(low, row.prediction.effectiveClockMHz);
            high = std::max(high, row.prediction.effectiveClockMHz);
        }
        else if (row.predicted)
        {
            ++within;
        }
    }
    if (beyond == 0 || within == 0)
    {
        return false;
    }
    for (auto& row : rows)
    {
        if (row.predicted && !row.prediction.clockPriced)
        {
            AppendNote(row.note, "beyond the model's clocks");
        }
    }
    std::vector<double> known = model.AddedClocksMHz();
    known.push_back(model.ClockMHz());
    const auto [lowest, highest] = std::minmax_element(known.cbegin(), known.cend());
    std::cout << "NOTICE: " << beyond << " of " << beyond + within << " configurations ran at " << Fixed(low, 0)
        << (high > low + 0.5 ? "-" + Fixed(high, 0) : std::string()) << " MHz, but the model has prices for " << Fixed(*lowest, 0) << "-"
        << Fixed(*highest, 0) << " MHz only. Their predicted energy is far off, so it takes no part in the choice; "
        << "--tune-measure compares them by measurement, tools/add_clock.py adds a clock (--lenient: compare the predictions anyway)\n";
    return true;
}

// The picks of a point the model has no prices for: every kernel's fastest configuration there, also where a kernel ran within the
// model's clocks. False if a kernel has none.
bool PickFastestBeyond(const std::vector<KernelState>& states, ProgramClock& p)
{
    for (size_t s = 0; s < states.size(); ++s)
    {
        const KernelRows& k = states[s].k;
        size_t fastest = k.rows.size();
        for (size_t i = 0; i < k.rows.size() && states[s].recommended; ++i)
        {
            if (ClockKey(*k.rows[i]) == p.clock && (fastest == k.rows.size() || k.predictions[i].kernelS < k.predictions[fastest].kernelS))
            {
                fastest = i;
            }
        }
        if (states[s].recommended && fastest == k.rows.size())
        {
            return false;
        }
        p.picks[s] = states[s].recommended ? fastest : 0;
    }
    return true;
}

int Report(const EnergyModel& fileModel, std::vector<TuneRow>& rows, const Options& options, const std::string& file,
    const Measure& measure = {}, const double gapBelowBaselineW = 0.0)
{
    EnergyModel model = fileModel;
    model.SetAccounting(AccountingOf(options.accounting), options.idleW.value_or(NaN));
    const double maxSlowdown = options.maxSlowdownPct.has_value() ? options.maxSlowdownPct.value() / 100.0 : NaN;
    const double maxEnergyIncrease = options.maxEnergyIncreasePct.has_value() ? options.maxEnergyIncreasePct.value() / 100.0 : NaN;

    std::string added;
    for (const double mhz : model.AddedClocksMHz())
    {
        added += (added.empty() ? " (added clocks: " : ", ") + Fixed(mhz, 0);
    }
    std::cout << "\nModel: " << model.DeviceName() << " at " << Fixed(model.ClockMHz(), 0) << " MHz"
        << (added.empty() ? "" : added + " MHz)")
        << (model.KernelCorrection() != 1.0 ? ", dynamic energy divided by " + Fixed(model.KernelCorrection(), 3) + " (known bias)"
            : std::string()) << ", relative sd of the dynamic energy " << Fixed(100.0 * model.RelativeSd(), 1) << " %, power limit "
        << (std::isnan(model.PowerLimitW()) ? std::string("none") : Fixed(model.PowerLimitW(), 0) + " W")
        << ", accounting " << options.accounting
        << (model.Accounting() == EnergyAccounting::AboveIdle ? " (idle " + Fixed(model.IdlePowerW(), 1) + " W)" : "") << "\n";

    std::vector<std::string> kernels;
    for (auto& row : rows)
    {
        if (std::find(kernels.cbegin(), kernels.cend(), row.kernel) == kernels.cend())
        {
            kernels.push_back(row.kernel);
        }
        if (!Priceable(row))
        {
            continue;
        }
        try
        {
            row.prediction = PredictRow(model, row, row.temperatureC, row.smClockMHz, !options.lenient, gapBelowBaselineW);
            row.prediction.label = row.configuration + ClockLabel(row);
            row.predicted = true;
        }
        catch (const std::exception& error)
        {
            AppendNote(row.note, error.what());
        }
    }
    // the shortest time needs no prices
    const bool byTimeAlone = ObjectiveOf(options.objective) == EnergyObjective::Time && std::isnan(maxEnergyIncrease);
    const bool pricedOnly = !options.lenient && !byTimeAlone && PricesOnlySome(model, rows);
    const bool compareBeyond = static_cast<bool>(measure) && std::isnan(maxSlowdown) && std::isnan(maxEnergyIncrease);

    for (const auto& [name, count] : options.programWeights)
    {
        if (std::find(kernels.cbegin(), kernels.cend(), name) == kernels.cend())
        {
            std::cout << "WARNING: --program-weights names " << name << ", which is not among the kernels\n";
        }
    }

    // every kernel's choice over all its pairs
    std::vector<KernelState> states;
    std::set<Point> allClocks;
    bool failed = false;
    for (const auto& kernel : kernels)
    {
        KernelState s;
        s.k.kernel = kernel;
        s.k.pricedOnly = pricedOnly;
        for (auto& row : rows)
        {
            if (row.kernel == kernel)
            {
                s.all.push_back(&row);
                if (row.predicted)
                {
                    s.k.rows.push_back(&row);
                    s.k.predictions.push_back(row.prediction);
                    allClocks.insert(ClockKey(row));
                }
            }
        }
        for (const auto& [name, count] : options.programWeights)
        {
            s.weight = name == kernel ? count : s.weight;
        }
        s.budget = std::count_if(s.all.cbegin(), s.all.cend(), [](const TuneRow* row)
            { return row->note.find("--counter-budget") != std::string::npos; });
        s.pruned = std::count_if(s.all.cbegin(), s.all.cend(), [](const TuneRow* row)
            { return row->note.find("(pruned)") != std::string::npos; }) - s.budget;
        s.pairs = std::any_of(s.all.cbegin(), s.all.cend(), [](const TuneRow* row) { return !std::isnan(row->tuneClockMHz); });

        try
        {
            if (s.k.rows.empty())
            {
                const auto noted = std::find_if(s.all.cbegin(), s.all.cend(), [](const TuneRow* row) { return !row->note.empty(); });
                throw std::runtime_error(noted != s.all.cend() ? (*noted)->note : "no configuration has a time and counters");
            }
            std::vector<size_t> among;
            for (size_t i = 0; i < s.k.rows.size(); ++i)
            {
                if (s.k.InChoice(i))
                {
                    among.push_back(i);
                }
            }
            if (among.empty())
            {
                throw std::runtime_error("every configuration ran at a clock the model has no prices for");
            }
            s.own = RecommendAmong(model, s, among, options, maxSlowdown, maxEnergyIncrease);
            s.recommended = true;
            s.choice = s.own;
            s.fastestPair = *std::min_element(among.cbegin(), among.cend(), [&s](const size_t a, const size_t b)
                { return s.k.predictions[a].kernelS < s.k.predictions[b].kernelS; });
            s.fastest = s.fastestPair;
        }
        catch (const std::exception& error)
        {
            s.error = error.what();
            s.problem = s.k.rows.empty() ? "" : "no admissible configuration";
            failed = true;
        }
        states.push_back(std::move(s));
    }

    // --clock-scope program: one clock for all kernels, then each kernel's choice among its pairs at that clock
    std::vector<ProgramClock> programs;
    size_t programChoice = 0;
    const bool program = options.clockScope == "program" && allClocks.size() > 1
        && std::any_of(states.cbegin(), states.cend(), [](const KernelState& s) { return s.recommended; });
    bool programChosen = false;
    std::vector<ProgramPoint> front;
    std::vector<TradeRow> tradeRows;
    const auto recommendedKernels = std::count_if(states.cbegin(), states.cend(), [](const KernelState& s) { return s.recommended; });
    if (program)
    {
        programChoice = ChooseProgramClock(model, states, options, programs);
        front = ProgramFront(states, true);
        const EnergyObjective objective = ObjectiveOf(options.objective);
        const bool plain = objective == EnergyObjective::Energy && std::isnan(maxSlowdown) && std::isnan(maxEnergyIncrease);
        size_t used = front.empty() ? 0 : SelectPoint(front, objective, maxSlowdown, maxEnergyIncrease);
        if (programChoice == programs.size() || front.empty())
        {
            std::cout << "\nProgram clock: no clock has a configuration of every kernel; each kernel takes its own clock\n";
        }
        else if (used == front.size())
        {
            std::cout << "\nProgram clock: no point of the program's front is within --max-slowdown and --max-energy-increase;"
                << " each kernel takes its own clock\n";
            failed = true;
        }
        else
        {
            programChosen = true;
            tradeRows = TradeRows(front);
            // points the model cannot price are compared by measuring every kernel's fastest configuration there
            for (ProgramClock& p : programs)
            {
                p.candidate = p.beyond && compareBeyond && PickFastestBeyond(states, p);
            }
            if (plain)
            {
                // the lowest energy: the clock of ChooseProgramClock, the front's point at that clock
                for (size_t i = 0; i < front.size(); ++i)
                {
                    used = front[i].clock == programs[programChoice].clock
                        && (used >= front.size() || front[used].clock != front[i].clock || front[i].energyJ < front[used].energyJ)
                        ? i : used;
                }
            }
            else
            {
                // a point within limits or by another objective: its clock; no other clock is measured
                for (size_t c = 0; c < programs.size(); ++c)
                {
                    programs[c].contender = false;
                    programChoice = programs[c].clock == front[used].clock ? c : programChoice;
                }
            }
            PrintProgram(states, programs, programChoice, options);
            PrintTradeoff(model, states, front, tradeRows, used, options);
            const Point clock = programs[programChoice].clock;
            // the program's other candidate clocks: the two contenders closest in value
            std::vector<size_t> others;
            for (size_t c = 0; c < programs.size(); ++c)
            {
                if (programs[c].contender)
                {
                    others.push_back(c);
                }
            }
            std::sort(others.begin(), others.end(), [&programs](const size_t a, const size_t b)
                { return programs[a].value < programs[b].value; });
            others.resize(std::min<size_t>(others.size(), 2));
            programs[programChoice].candidate = true;
            for (const size_t c : others)
            {
                programs[c].candidate = true;
            }
            for (size_t s = 0; s < states.size(); ++s)
            {
                KernelState& state = states[s];
                if (!state.recommended)
                {
                    continue;
                }
                std::vector<size_t> among;
                for (size_t i = 0; i < state.k.rows.size(); ++i)
                {
                    if (ClockKey(*state.k.rows[i]) == clock)
                    {
                        among.push_back(i);
                    }
                }
                state.choice = RecommendAmong(model, state, among, options);
                if (!plain)
                {
                    // the point's configuration; contenders: at most as slow, within the energy's sd
                    const size_t pick = front[used].picks[s];
                    const EnergyPrediction& chosen = state.k.predictions[pick];
                    state.choice.index = pick;
                    state.choice.contenders.clear();
                    for (const size_t i : among)
                    {
                        const EnergyPrediction& other = state.k.predictions[i];
                        state.choice.values[i] = other.energyJ;
                        if (i != pick && other.kernelS <= chosen.kernelS
                            && other.energyJ - chosen.energyJ <= options.contenderSd * model.PairSd(other, chosen))
                        {
                            state.choice.contenders.push_back(i);
                        }
                    }
                    std::sort(state.choice.contenders.begin(), state.choice.contenders.end(), [&state](const size_t a,
                        const size_t b) { return state.k.predictions[a].energyJ < state.k.predictions[b].energyJ; });
                }
                state.fastest = *std::min_element(among.cbegin(), among.cend(), [&state](const size_t a, const size_t b)
                    { return state.k.predictions[a].kernelS < state.k.predictions[b].kernelS; });
                for (const size_t c : others)
                {
                    state.extra.push_back(programs[c].picks[s]);
                }
                for (const ProgramClock& p : programs)
                {
                    if (p.beyond && p.candidate)
                    {
                        state.extra.push_back(p.picks[s]);
                    }
                }
            }
        }
    }
    else if (recommendedKernels > 1 || allClocks.size() > 1)
    {
        front = ProgramFront(states, allClocks.size() == 1);
        if (!front.empty())
        {
            tradeRows = TradeRows(front);
            PrintTradeoff(model, states, front, tradeRows, front.size(), options);
        }
    }

    const uint64_t scaleConfigs = options.tuneScaleConfigs.value_or(options.tune.size() > 1 ? 8 : 0);
    for (auto& s : states)
    {
        for (const Point& clock : programChosen || !compareBeyond || !s.recommended ? std::set<Point>{} : allClocks)
        {
            const size_t fastest = FastestBeyond(s.k, clock);
            if (fastest < s.k.rows.size())
            {
                s.extra.push_back(fastest);
            }
        }
        std::cout << "\n" << s.k.kernel << ": " << s.k.rows.size() << " of " << s.all.size()
            << (s.pairs ? " (configuration, clock) pairs" : " configurations") << " predicted, objective " << options.objective
            << (programChosen && s.recommended ? ", at the program's point " + PointText(programs[programChoice].clock) : "")
            << "\n";
        if (s.pruned > 0)
        {
            std::cout << "  " << s.pruned << " not profiled: from their time alone above the best by more than the model's "
                << "error (--no-prune profiles them)\n";
        }
        if (s.budget > 0)
        {
            std::cout << "  " << s.budget << " not profiled: " << (options.counterOrder == "guided" && !s.pairs
                ? "they promise less than the " : "slower than the ") << options.counterBudget
                << " profiled (--counter-budget)\n";
        }
        if (!s.recommended)
        {
            std::cout << "  " << s.error << "\n";
            continue;
        }

        PrintChoice(s.k, s.choice, s.fastest, s.front, s.steps, options);
        PrintComputation(s.k, s.choice);
        PrintClocks(s.k, s.own.values, s.choice.index, s.fastestPair);

        if (measure)
        {
            s.measured = MeasureCandidates(model, s.k, s.choice, s.fastest, s.extra, options, measure, gapBelowBaselineW);
            if (!programChosen)
            {
                FinalChoice(s.k, s.choice.index, s.choice, s.fastest, s.extra, s.measured.rows, options);
            }
            if (scaleConfigs > 0)
            {
                ScaleKernel(model, s.k, scaleConfigs, measure, s.measured.lastClock, gapBelowBaselineW);
            }
        }
    }

    size_t programFinal = programChoice;
    if (programChosen && measure)
    {
        programFinal = MeasuredProgramClock(states, programs, programChoice, options);
        const Point clock = programs[programFinal].clock;
        std::cout << "\nFinal choices at " << PointText(clock) << ":\n";
        for (size_t s = 0; s < states.size(); ++s)
        {
            KernelState& state = states[s];
            if (!state.recommended)
            {
                continue;
            }
            std::vector<size_t> atClock;
            for (const size_t i : state.measured.rows)
            {
                if (ClockKey(*state.k.rows[i]) == clock)
                {
                    atClock.push_back(i);
                }
            }
            std::cout << state.k.kernel << ":\n";
            const size_t modelChoice = programFinal == programChoice ? state.choice.index : programs[programFinal].picks[s];
            if (FinalChoice(state.k, modelChoice, state.choice, state.fastest, state.extra, atClock, options) == state.k.rows.size())
            {
                std::cout << "  no measurement at this clock\n";
            }
        }
    }
    if (options.measureFront && measure && !tradeRows.empty())
    {
        MeasureFront(states, front, tradeRows, measure, file.substr(0, file.rfind(".csv")) + "_front.csv");
    }
    if (programChosen)
    {
        const std::string programFile = file.substr(0, file.rfind(".csv")) + "_program.csv";
        WriteProgram(programFile, programs, programChoice, programFinal);
        std::cout << "\nWrote " << programFile << "\n";
    }

    std::ofstream output(file);
    output << "kernel,configuration,kernel_s,ktt_kernel_s,temperature_c,sm_clock_mhz,predicted_j,predicted_sd_j,predicted_dynamic_j,"
        << "baseline_j,accounting,choice,pareto,measured_power_w,measured_s,measured_j,measured_temperature_c,measured_choice,"
        << "scaled_predicted_j,measured_wall_s,measured_busy,measured_role,note,tune_clock_mhz,computation_wall_s,launches,"
        << "predicted_gap_j,kernel_scope_choice,tune_memory_clock_mhz,tune_power_limit_w,memory_clock_mhz\n";
    for (const auto& s : states)
    {
        for (const TuneRow* row : s.all)
        {
            const auto index = static_cast<size_t>(std::find(s.k.rows.cbegin(), s.k.rows.cend(), row) - s.k.rows.cbegin());
            const bool known = s.recommended && index < s.k.rows.size();
            const std::string mark = !known ? "" : index == s.choice.index ? "best"
                : Contains(s.choice.contenders, index) ? "contender" : "";
            const bool predicted = row->predicted && s.problem.empty();
            output << CsvText(row->kernel) << "," << CsvText(row->configuration) << "," << CsvValue(row->kernelS, 12) << ","
                << CsvValue(row->kttKernelS, 12) << "," << CsvValue(row->temperatureC) << "," << CsvValue(row->smClockMHz) << ","
                << CsvValue(predicted ? row->prediction.energyJ : NaN, 12) << ","
                << CsvValue(predicted ? row->prediction.sdJ : NaN, 12) << ","
                << CsvValue(predicted ? row->prediction.dynamicJ : NaN, 12) << ","
                << CsvValue(predicted ? row->prediction.baselineJ : NaN, 12) << "," << options.accounting << "," << mark
                << "," << (!known ? "" : Contains(s.steps, index) ? "step" : Contains(s.front, index) ? "front" : "")
                << "," << CsvValue(row->measuredPowerW) << "," << CsvValue(row->measuredS, 12) << ","
                << CsvValue(row->measuredJ, 12) << "," << CsvValue(row->measuredTemperatureC) << "," << row->measuredChoice
                << "," << CsvValue(row->scaledPredictedJ, 12) << "," << CsvValue(row->measuredWallS, 12) << ","
                << CsvValue(row->busy, 4) << "," << CsvText(row->measuredRole) << ","
                << CsvText(s.problem.empty() ? row->note : s.problem) << "," << CsvValue(row->tuneClockMHz) << ","
                << CsvValue(row->computationWallS, 12) << "," << CsvText(LaunchText(*row)) << ","
                << CsvValue(predicted && !row->launches.empty() ? row->prediction.gapJ : NaN, 12) << ","
                << (known && index == s.own.index ? "best" : "") << "," << CsvValue(row->tuneMemoryClockMHz) << ","
                << CsvValue(row->tunePowerLimitW) << "," << CsvValue(row->memoryClockMHz) << "\n";
        }
    }

    std::cout << "\nWrote " << file << "\n";
    return failed ? 1 : 0;
}

double PowerLimitOf(const Options& options, const double fallback)
{
    return options.powerLimitW.has_value() ? (options.powerLimitW.value() > 0.0 ? options.powerLimitW.value() : NaN) : fallback;
}

} // namespace

int RunPredict(const Options& options)
{
    EnergyModel model(options.modelFile);
    model.SetPowerLimitW(PowerLimitOf(options, model.FilePowerLimitW()));
    const CsvTable table = ReadCsvTable(options.predictCsv, true);

    const size_t kernel = table.ColumnIndex("kernel");
    const size_t configuration = table.ColumnIndex("configuration");
    const size_t valid = table.ColumnIndex("valid");
    const size_t seconds = table.ColumnIndex("kernel_s");
    const size_t note = table.ColumnIndex("note");
    const size_t temperature = table.HasColumn("temperature_c") ? table.columns.at("temperature_c") : table.header.size();
    const size_t clock = table.HasColumn("sm_clock_mhz") ? table.columns.at("sm_clock_mhz") : table.header.size();
    const size_t memoryClock = table.HasColumn("memory_clock_mhz") ? table.columns.at("memory_clock_mhz") : table.header.size();
    const size_t minClock = table.HasColumn("sm_clock_min_mhz") ? table.columns.at("sm_clock_min_mhz")
        : table.HasColumn("trace_sm_clock_min_mhz") ? table.columns.at("trace_sm_clock_min_mhz") : table.header.size();
    const size_t maxClock = table.HasColumn("sm_clock_max_mhz") ? table.columns.at("sm_clock_max_mhz")
        : table.HasColumn("trace_sm_clock_max_mhz") ? table.columns.at("trace_sm_clock_max_mhz") : table.header.size();
    const size_t repeat = table.HasColumn("repeat") ? table.columns.at("repeat") : table.header.size();
    std::vector<TuneRow> rows;

    for (const auto& cells : table.rows)
    {
        if (cells.size() < table.header.size() || cells[valid] != "1"
            || (repeat < table.header.size() && !cells[repeat].empty() && cells[repeat] != "0"))
        {
            continue;
        }

        TuneRow row;
        row.kernel = cells[kernel];
        row.configuration = cells[configuration];
        row.kernelS = CsvTable::Number(cells, seconds);
        row.temperatureC = CsvTable::Number(cells, temperature);
        row.smClockMHz = CsvTable::Number(cells, clock);
        row.memoryClockMHz = CsvTable::Number(cells, memoryClock);
        const double cmin = CsvTable::Number(cells, minClock);
        const double cmax = CsvTable::Number(cells, maxClock);
        if (!std::isnan(cmin))
        {
            row.counters["sm_clock_min_mhz"] = cmin;
        }
        if (!std::isnan(cmax))
        {
            row.counters["sm_clock_max_mhz"] = cmax;
        }

        for (size_t i = note + 1; i < table.header.size(); ++i)
        {
            const double counter = CsvTable::Number(cells, i);
            if (!std::isnan(counter))
            {
                row.counters[table.header[i]] = counter;
            }
        }
        rows.push_back(std::move(row));
    }

    if (rows.empty())
    {
        throw std::runtime_error(options.predictCsv + " has no valid rows");
    }

    // rows at more than one of the model's clocks or memory clocks (validation runs merged): each is a (configuration,
    // point) pair
    std::set<double> clocks;
    std::set<double> memories;
    const auto clockOf = [&model](const TuneRow& row)
    {
        return model.Predict({}, 1.0, NaN, row.smClockMHz, false).clockPriced ? model.PricedClockMHz(row.smClockMHz) : ClockBeyondModel;
    };
    for (const auto& row : rows)
    {
        clocks.insert(clockOf(row));
        if (row.memoryClockMHz > 0.0)
        {
            memories.insert(std::round(row.memoryClockMHz));
        }
    }
    if (clocks.size() > 1 || memories.size() > 1)
    {
        for (auto& row : rows)
        {
            row.tuneClockMHz = clockOf(row);
            row.tuneMemoryClockMHz = memories.size() > 1 && row.memoryClockMHz > 0.0 ? std::round(row.memoryClockMHz) : NaN;
        }
    }
    return Report(model, rows, options, options.outputPrefix + "_predicted.csv");
}

int RunTune(const Options& options)
{
    const EnergyModel model(options.modelFile);
    ktt::Tuner tuner(options.platform, options.device, ktt::ComputeApi::CUDA);
    ConfigureTuner(tuner, ktt::LoggingLevel::Warning);
    const std::string device = tuner.GetCurrentDeviceInfo().GetName();

    const uint64_t timedCount = options.validateConfigsGiven ? options.validateConfigs : TunedConfigs;
    std::cout << "Tuning for " << options.objective << " with the energy model (no power measurement): up to "
        << timedCount << " configurations each of";
    for (const auto& name : options.tune)
    {
        std::cout << " " << name;
    }
    std::cout << " on " << device << "\n";

    // --tune-clocks: every clock must have an entry in the model file
    const std::vector<double> clocks(options.tuneClocksMHz.cbegin(), options.tuneClocksMHz.cend());
    std::string unpriced;
    for (const double mhz : clocks)
    {
        if (!model.PricesClock(mhz))
        {
            unpriced += (unpriced.empty() ? "" : ", ") + Fixed(mhz, 0);
        }
    }
    if (!unpriced.empty())
    {
        const std::string text = "the model file prices no clock near " + unpriced + " MHz (tools/add_clock.py adds one)";
        if (!options.lenient)
        {
            throw std::runtime_error(text + "; --lenient uses the nearest clock's prices, good for ranking only");
        }
        std::cout << "WARNING: " << text << ": priced at the nearest clock, good for ranking only (--lenient)\n";
    }
    // --tune-memory-clocks: every memory clock must have an entry too
    std::string unpricedMemory;
    for (const uint32_t mhz : options.tuneMemoryClocksMHz)
    {
        if (!model.PricesMemoryClock(mhz))
        {
            unpricedMemory += (unpricedMemory.empty() ? "" : ", ") + std::to_string(mhz);
        }
    }
    if (!unpricedMemory.empty())
    {
        const std::string text = "the model file prices no memory clock near " + unpricedMemory + " MHz (tools/add_clock.py "
            "adds one from a probe run at it)";
        if (!options.lenient)
        {
            throw std::runtime_error(text + "; --lenient prices them at the calibration memory clock");
        }
        std::cout << "WARNING: " << text << ": priced at the calibration memory clock (--lenient)\n";
    }

    // the operating points: every SM clock x memory clock x power limit given (0: the GPU's current setting); the counter
    // pass runs at the model's calibration clock and memory clock and the highest limit, where given
    std::vector<double> smList(clocks.cbegin(), clocks.cend());
    if (options.tuneClockFree)
    {
        smList.push_back(-1.0);  // the SM clock unlocked (--clock-free-command)
    }
    std::vector<double> memoryList(options.tuneMemoryClocksMHz.cbegin(), options.tuneMemoryClocksMHz.cend());
    std::vector<double> limitList(options.tunePowerLimitsW.cbegin(), options.tunePowerLimitsW.cend());
    const auto orZero = [](std::vector<double>& list) { if (list.empty()) { list.push_back(0.0); } };
    orZero(smList);
    orZero(memoryList);
    orZero(limitList);
    std::vector<Point> points;
    for (const double sm : smList)
    {
        for (const double memory : memoryList)
        {
            for (const double limit : limitList)
            {
                points.emplace_back(sm, memory, limit);
            }
        }
    }
    const double preferredMemory = std::isnan(model.MemoryClockMHz()) ? 0.0 : model.MemoryClockMHz();
    const auto score = [&](const Point& p)
    {
        return std::make_tuple(ClockDistance(std::get<0>(p), model.ClockMHz()), ClockDistance(std::get<1>(p), preferredMemory),
            std::get<2>(p) == *std::max_element(limitList.cbegin(), limitList.cend()) ? 0 : 1);
    };
    const Point counterPoint = *std::min_element(points.cbegin(), points.cend(),
        [&](const Point& a, const Point& b) { return score(a) < score(b); });
    const bool switching = points.size() > 1 || std::get<0>(counterPoint) > 0.0 || std::get<1>(counterPoint) > 0.0
        || std::get<2>(counterPoint) > 0.0;
    const auto setFields = [](TuneRow& row, const Point& p)
    {
        row.tuneClockMHz = std::get<0>(p) != 0.0 ? std::get<0>(p) : NaN;  // -1: the SM clock free
        row.tuneMemoryClockMHz = std::get<1>(p) > 0.0 ? std::get<1>(p) : NaN;
        row.tunePowerLimitW = std::get<2>(p) > 0.0 ? std::get<2>(p) : NaN;
        row.memoryClockMHz = row.tuneMemoryClockMHz;
    };

    if (device != model.DeviceName())
    {
        if (!options.allowUncalibratedDevice)
        {
            throw std::runtime_error("the model was calibrated on " + model.DeviceName() + ", this GPU is " + device
                + ": calibrate this GPU (README), or pass --allow-uncalibrated-device to use the model anyway");
        }
        std::cout << "WARNING: the model was calibrated on " << model.DeviceName() << ", this GPU is " << device
            << " (--allow-uncalibrated-device): its energies are not this GPU's; check it with tools/check_model.py\n";
    }

    std::unique_ptr<NvmlMonitor> monitor = OpenOptionalMonitor(options);
    // the GPU's power limit before any point is set: a point below it, or with a free SM clock, is timed sustained
    const double startLimitW = monitor != nullptr && monitor->GetPowerLimitW() > 0.0 ? monitor->GetPowerLimitW() : NaN;
    const auto sustained = [&](const Point& p)
    {
        return options.tuneSustainMs > 0 && (std::get<0>(p) < 0.0
            || (std::get<2>(p) > 0.0 && (std::isnan(startLimitW) || std::get<2>(p) < startLimitW - 0.5)));
    };
    if (monitor != nullptr)
    {
        const std::string mismatch = ProfileMismatch(model.PowerProfiles(), monitor->GetBoard()["power_profiles_enforced"]);
        if (!mismatch.empty())
        {
            std::cout << "WARNING: " << mismatch << "\n";
        }
    }

    std::unique_ptr<ClockSwitch> clockSwitch;
    double memoryNowMHz = NaN;  // the memory clock set, for the baseline of the power measurements
    if (switching)
    {
        if (monitor == nullptr)
        {
            throw std::runtime_error("--tune-clocks, --tune-memory-clocks and --tune-power-limits need the NVML monitor, which "
                "could not be opened");
        }
        // back to --expect-clock, else to the calibration clock as --tune-clocks writes it (1800, not the 1792 NVML reads)
        const double restore = !std::isnan(options.expectedSmClockMHz) ? options.expectedSmClockMHz
            : std::get<0>(counterPoint) > 0.0 && ClockDistance(std::get<0>(counterPoint), model.ClockMHz()) == 0.0
            ? std::get<0>(counterPoint) : model.ClockMHz();
        std::cout << "Operating points: " << points.size() << " (SM clock x memory clock x power limit); timing at each, "
            << "counters once at " << PointText(counterPoint) << (clocks.empty() ? std::string() : "; the SM clock set with "
            + (options.clockCommand.empty() ? std::string("NVML (reset at exit)") : "--clock-command (back to "
                + Fixed(restore, 0) + " MHz at the end)")) << "\n";
        clockSwitch = std::make_unique<ClockSwitch>(options, *monitor, restore, memoryNowMHz);
        clockSwitch->Set(counterPoint);
    }

    EnergyModel limited = model;
    limited.SetPowerLimitW(PowerLimitOf(options, monitor != nullptr && monitor->GetPowerLimitW() > 0.0
        ? monitor->GetPowerLimitW() : NaN));

    bool buffer = false;
    uint64_t measureMs = MeasureMs(options, true, false);
    if (options.tuneMeasure != "none")
    {
        std::tie(buffer, measureMs) = PreparePowerMeasurement(options, monitor.get(), true, "--tune-measure");
        std::cout << "Power measurements: " << measureMs << " ms each, the mean over the second half of "
            << (buffer ? "NVML's sample buffer" : "nvmlDeviceGetPowerUsage") << " (--power-reading, --validate-ms)\n";
    }

    PowerMeter meter;
    if (monitor != nullptr)
    {
        NvmlMonitor* const nvml = monitor.get();
        meter = MonitorMeter(*nvml, [count = 0]() mutable { return "tune " + std::to_string(++count); }, options.traceIntervalMs);
        meter.stop = [nvml, buffer, warned = false]() mutable
        {
            const TraceSummary trace = nvml->Stop();
            if (buffer && trace.bufferSamples < MinBufferSamples && !warned)
            {
                std::cout << "WARNING: " << trace.bufferSamples << " NVML buffer samples in the measured part of a "
                    << "measurement; it uses nvmlDeviceGetPowerUsage instead, which needs --validate-ms 4000\n";
                warned = true;
            }
            return MeterReading{MeasuredPowerW(trace, buffer), trace.meanTemperatureC, trace.meanClockMHz};
        };
    }
    meter.baselineW = [model, &memoryNowMHz](const double temperatureC, const double smClockMHz)
        { return model.BaselineW(temperatureC, smClockMHz, memoryNowMHz); };
    EnergyTuner energyTuner(tuner, meter);
    const double kttOverheadS = MeasureKttOverhead(tuner, energyTuner);

    // all kernels first, so that missing host memory for their data shows before any timing
    std::vector<ktt::KernelId> kernelIds;
    for (const auto& name : options.tune)
    {
        const ValidationKernel kernel = AddValidationKernel(tuner, name, kernelPrefix + "../Examples/");
        if (kernel.launcher)
        {
            energyTuner.AddComputation(name, kernel.kernel, kernel.definitions, kernel.launcher, kernel.compilerOptions);
        }
        else
        {
            energyTuner.AddKernel(name, kernel.kernel, kernel.definition, kernel.compilerOptions);
        }
        // every searcher times a space no larger than the count whole (KTT builds the space when tuning starts)
        if (options.tuneSearch == "model")
        {
            tuner.SetSearcher(kernel.kernel, std::make_unique<ModelSearcher>());
        }
        else if (options.tuneSearch == "mcmc")
        {
            tuner.SetSearcher(kernel.kernel, std::make_unique<ktt::McmcSearcher>());
        }
        else
        {
            tuner.SetSearcher(kernel.kernel, std::make_unique<ktt::RandomSearcher>());
        }
        kernelIds.push_back(kernel.kernel);
    }
    for (size_t i = 0; i < options.tune.size(); ++i)
    {
        const auto timingStart = std::chrono::steady_clock::now();
        energyTuner.TimeConfigurations(options.tune[i], timedCount);
        const uint64_t space = tuner.GetConfigurationsCount(kernelIds[i]);
        std::cout << options.tune[i] << ": " << space << " configurations in its space, " << std::min(space, timedCount)
            << " timed (" << (timedCount >= space ? "all" : options.tuneSearch) << ") in "
            << Fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - timingStart).count(), 1) << " s\n";
    }

    energyTuner.SetClockFree(std::get<0>(counterPoint) < 0.0);
    if (sustained(counterPoint))
    {
        std::cout << "WARNING: the counter point " << PointText(counterPoint) << " has a free SM clock or a lower power "
            << "limit, and its times come from short bursts, which run faster than under load; include a locked SM clock "
            << "in --tune-clocks\n";
    }

    // --tune-clocks: the same configurations at the other clocks (their counts come from the counter pass); with a counter
    // budget only the fastest at the counter clock, since only those get counters (the best configuration at each clock
    // was among the 5 fastest of 24 at 1200 MHz in every kernel of ClkTune_All)
    const uint64_t clockFastest = options.prune ? options.counterBudget : 0;
    if (points.size() > 1 && clockFastest > 0)
    {
        std::cout << "Other points: the " << clockFastest << " fastest configurations of each kernel at "
            << PointText(counterPoint) << " (--counter-budget)\n";
    }
    std::vector<TuneRow> otherClocks;
    for (const Point& point : points)
    {
        if (point == counterPoint)
        {
            continue;
        }
        clockSwitch->Set(point);
        energyTuner.SetSustainS(sustained(point) ? static_cast<double>(options.tuneSustainMs) * 1e-3 : 0.0);
        std::vector<TuneRow> timed = energyTuner.TimeAtCurrentClock(options.tune, clockFastest);
        energyTuner.SetSustainS(0.0);
        size_t off = 0;
        size_t capped = 0;
        size_t kept = 0;
        const double mhz = std::get<0>(point);
        for (auto& row : timed)
        {
            setFields(row, point);
            // under a power limit the GPU may lower the clock: such rows stay and are priced at the clock they ran at
            if (mhz > 0.0 && !std::isnan(row.smClockMHz) && std::abs(row.smClockMHz / mhz - 1.0) > ClockOffShare)
            {
                if (std::get<2>(point) > 0.0 && row.smClockMHz < mhz)
                {
                    AppendNote(row.note, "ran at " + Fixed(row.smClockMHz, 0) + " MHz under the power limit");
                    ++capped;
                }
                else
                {
                    AppendNote(row.note, "ran at " + Fixed(row.smClockMHz, 0) + " MHz, not " + Fixed(mhz, 0) + " MHz (left out)");
                    row.kernelS = NaN;
                    ++off;
                }
            }
            kept += row.kernelS > 0.0;
            otherClocks.push_back(std::move(row));
        }
        std::cout << "  " << PointText(point) << ": " << kept << " configurations timed"
            << (sustained(point) ? " (sustained, " + std::to_string(options.tuneSustainMs) + " ms each)" : std::string())
            << (capped > 0 ? ", " + std::to_string(capped) + " below the SM clock under the power limit" : std::string())
            << (off > 0 ? ", " + std::to_string(off) + " left out: the GPU ran at another clock" : std::string()) << "\n";
    }
    if (clockSwitch != nullptr)
    {
        clockSwitch->Set(counterPoint);
    }

    EnergyModel choiceModel = limited;
    choiceModel.SetAccounting(AccountingOf(options.accounting), options.idleW.value_or(NaN));
    CounterPruning pruning;
    if (options.prune && options.tuneMeasure != "all"
        && (!options.maxEnergyIncreasePct.has_value() || options.objective == "energy"))
    {
        pruning.model = &choiceModel;
        pruning.objective = ObjectiveOf(options.objective);
        pruning.margin = ContenderMargin(choiceModel, options.contenderSd, NaN, NaN,
            !options.tuneMemoryClocksMHz.empty());
        pruning.powerDrop = options.pruneMode == "power" ? PowerDrop : NaN;
        pruning.budget = options.counterBudget;
        pruning.guided = options.counterOrder == "guided";
        pruning.launchOverheadS = std::isnan(kttOverheadS) ? pruning.launchOverheadS
            : std::max(2.0 * kttOverheadS, CounterPruning::MinLaunchOverheadS);
        pruning.maxSlowdown = options.maxSlowdownPct.has_value() ? options.maxSlowdownPct.value() / 100.0 : NaN;
        pruning.otherClocks = points.size() > 1 ? &otherClocks : nullptr;
        pruning.perClock = points.size() > 1 && options.clockScope == "program";
        if (pruning.objective != EnergyObjective::Time && pruning.margin >= 0.0)
        {
            std::cout << "Counter pass: " << (pruning.guided && points.size() == 1 ? "the " + std::to_string(
                CounterPruning::GuidedAfter) + " fastest, then those that promise the lowest " + options.objective : "fastest first")
                << "; a configuration predicted from its time alone to be more than "
                << Fixed(100.0 * pruning.margin, 1) << " % above the best " << options.objective << " so far is not "
                << "profiled (--prune " << options.pruneMode << (options.pruneMode == "power" ? ": the lowest average power "
                "so far, less " + Fixed(100.0 * PowerDrop, 0) + " %, times its time" : ": the baseline times its time")
                << (options.counterBudget > 0 ? "; at most " + std::to_string(options.counterBudget) + " per kernel" : std::string())
                << "; --no-prune profiles all)\n";
        }
    }

    const auto countersStart = std::chrono::steady_clock::now();
    std::vector<TuneRow> rows = energyTuner.CollectCounters(model.Counters(), options.outputPrefix, pruning);
    const double countersS = std::chrono::duration<double>(std::chrono::steady_clock::now() - countersStart).count();
    // the empty kernel (MeasureKttOverhead) only serves the power measurements
    std::optional<TuneRow> gapRow;
    const auto gapAt = std::find_if(rows.begin(), rows.end(), [](const TuneRow& r) { return r.kernel == LaunchGapKernel; });
    if (gapAt != rows.end())
    {
        gapRow = std::move(*gapAt);
        rows.erase(gapAt);
    }
    const auto profiledRows = std::count_if(rows.cbegin(), rows.cend(), [](const TuneRow& r)
        { return !r.counters.empty() || (!r.launches.empty() && !r.launches.front().counters.empty()); });
    std::cout << "Counter pass: " << profiledRows << " of " << rows.size() << " configurations profiled in " << Fixed(countersS, 1)
        << " s\n";
    if (switching)
    {
        const size_t counted = rows.size();
        for (size_t i = 0; i < counted; ++i)
        {
            setFields(rows[i], counterPoint);
        }
        for (auto& other : otherClocks)
        {
            const auto source = std::find_if(rows.cbegin(), rows.cbegin() + static_cast<std::ptrdiff_t>(counted),
                [&other](const TuneRow& r) { return r.kernel == other.kernel && r.configuration == other.configuration; });
            if (source == rows.cbegin() + static_cast<std::ptrdiff_t>(counted))
            {
                continue;
            }
            if (!source->launches.empty() && !other.launches.empty() && other.kernelS > 0.0)
            {
                // a computation: this clock's times and wall time, the counter pass's counts
                for (auto& launch : other.launches)
                {
                    const auto counted = std::find_if(source->launches.cbegin(), source->launches.cend(),
                        [&launch](const ComputationLaunch& l) { return l.name == launch.name; });
                    if (counted == source->launches.cend() || counted->counters.empty())
                    {
                        launch.counters.clear();
                        continue;
                    }
                    const double ns = launch.kernelS * 1e9;
                    launch.counters = counted->counters;
                    launch.counters["gpu__time_duration.sum"] = ns;
                }
            }
            else if (!source->counters.empty() && other.kernelS > 0.0)
            {
                const double ns = other.counters.count("gpu__time_duration.sum") > 0 ? other.counters.at("gpu__time_duration.sum")
                    : other.kernelS * 1e9;
                other.counters = source->counters;
                other.counters["gpu__time_duration.sum"] = ns;
            }
            else if (source->note.find("(pruned)") != std::string::npos)
            {
                AppendNote(other.note, source->note);
            }
            rows.push_back(std::move(other));
        }
    }
    Measure measure;
    double gapBelowBaselineW = 0.0;
    if (options.tuneMeasure != "none")
    {
        const double seconds = static_cast<double>(measureMs) * 1e-3;
        if (options.measureWarmupS > 0)
        {
            // the first kernel's fastest configuration at the counter clock heats the GPU, as --validate's warm-up does
            const TuneRow* heat = nullptr;
            for (const auto& r : rows)
            {
                if (r.kernelS > 0.0 && (heat == nullptr || r.kernel == heat->kernel)
                    && (ClockKey(r) == Point{} || ClockKey(r) == counterPoint)
                    && (heat == nullptr || r.kernelS < heat->kernelS))
                {
                    heat = &r;
                }
            }
            if (heat != nullptr)
            {
                TuneRow warm = *heat;
                // in pieces of at most 5 s: KTT keeps a result per launch, and short kernels launch often
                for (uint64_t done = 0; done < options.measureWarmupS; done += 5)
                {
                    energyTuner.MeasurePower(warm, static_cast<double>(std::min<uint64_t>(5, options.measureWarmupS - done)));
                }
                std::cout << "Warm-up: " << options.measureWarmupS << " s of " << warm.kernel << " " << warm.configuration
                    << " (--measure-warmup-s): " << Fixed(warm.measuredPowerW, 1) << " W, " << Fixed(warm.measuredTemperatureC, 1)
                    << " C\n";
            }
        }
        if (gapRow.has_value())
        {
            energyTuner.MeasurePower(*gapRow, seconds);
            if (gapRow->measuredPowerW > 0.0)
            {
                const double below = model.BaselineW(gapRow->measuredTemperatureC, MeasuredClock(*gapRow), memoryNowMHz)
                    - gapRow->measuredPowerW;
                energyTuner.SetGapBelowBaselineW(below);
                gapBelowBaselineW = below;
                std::cout << "Power between launches: " << Text(gapRow->measuredPowerW, 4) << " W, " << Text(below, 3)
                    << " W below the model's baseline\n";
            }
        }
        measure = [&energyTuner, &clockSwitch, seconds](TuneRow& row)
        {
            if (clockSwitch != nullptr && ClockKey(row) != Point{})
            {
                clockSwitch->Set(ClockKey(row));
            }
            energyTuner.MeasurePower(row, seconds);
        };
    }

    const auto reportStart = std::chrono::steady_clock::now();
    const int result = Report(limited, rows, options, options.outputPrefix + "_tune.csv", measure, gapBelowBaselineW);
    std::cout << "Choice" << (measure ? " and measurements" : "") << ": "
        << Fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - reportStart).count(), 1) << " s\n";
    if (clockSwitch != nullptr)
    {
        clockSwitch->Restore();
    }
    if (monitor != nullptr && options.tuneMeasure != "none")
    {
        monitor->WriteBufferSamples(options.outputPrefix + "_tune_buffer.csv");
    }
    return result;
}
