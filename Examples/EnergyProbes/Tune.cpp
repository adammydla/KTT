#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Ktt.h>

#include "Common.h"
#include "EnergyModel.h"
#include "EnergyTuner.h"
#include "GpuSession.h"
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
            row.kernel);
    }
    return model.Predict(row.counters, row.kernelS, temperatureC, clockMHz, strict, row.kernel);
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

// --tune-clocks: a row is a (configuration, clock) pair, labelled with its clock
std::string ClockLabel(const TuneRow& row)
{
    return std::isnan(row.tuneClockMHz) ? "" : " @ " + Fixed(row.tuneClockMHz, 0) + " MHz";
}

double ClockKey(const TuneRow& row)
{
    return std::isnan(row.tuneClockMHz) ? 0.0 : row.tuneClockMHz;
}

// Measure in order of the clock, so that the clock changes as rarely as possible.
void SortByClock(std::vector<size_t>& indices, const KernelRows& k)
{
    std::stable_sort(indices.begin(), indices.end(), [&k](const size_t a, const size_t b)
        { return ClockKey(*k.rows[a]) < ClockKey(*k.rows[b]); });
}

// --tune-clocks: the best admissible configuration at each clock against the fastest pair.
void PrintClocks(const KernelRows& k, const EnergyRecommendation& choice, const size_t fastest)
{
    std::set<double> clocks;
    for (const TuneRow* row : k.rows)
    {
        clocks.insert(ClockKey(*row));
    }
    if (clocks.size() < 2)
    {
        return;
    }

    const EnergyPrediction& reference = k.predictions[fastest];
    std::cout << "  best configuration at each clock (predicted, against the fastest pair):\n    " << std::setw(6) << "MHz"
        << std::setw(10) << "t [ms]" << std::setw(12) << "E [J]" << std::setw(10) << "+- sd" << std::setw(9) << "time"
        << std::setw(9) << "energy" << "  configuration\n";
    for (const double clock : clocks)
    {
        size_t best = k.rows.size();
        for (size_t i = 0; i < k.rows.size(); ++i)
        {
            if (ClockKey(*k.rows[i]) == clock && !std::isnan(choice.values[i])
                && (best == k.rows.size() || choice.values[i] < choice.values[best]))
            {
                best = i;
            }
        }
        if (best == k.rows.size())
        {
            std::cout << "    " << std::setw(6) << Fixed(clock, 0) << "  (no admissible configuration)\n";
            continue;
        }
        const EnergyPrediction& p = k.predictions[best];
        std::cout << "    " << std::setw(6) << Fixed(clock, 0) << std::setw(10) << Text(p.kernelS * 1e3, 4)
            << std::setw(12) << Text(p.energyJ, 4) << std::setw(10) << Text(p.sdJ, 2)
            << std::setw(8) << Fixed(100.0 * (p.kernelS / reference.kernelS - 1.0), 1) << "%"
            << std::setw(8) << Fixed(100.0 * (p.energyJ / reference.energyJ - 1.0), 1) << "%  " << k.rows[best]->configuration
            << (best == choice.index ? "  [use]" : "") << "\n";
    }
}

// --tune-clocks: sets the SM clock with --clock-command or NVML, waits --clock-settle-s, and puts the clock back.
class ClockSwitch
{
public:
    ClockSwitch(const Options& options, NvmlMonitor& monitor, const double restoreMHz) :
        m_Options(options),
        m_Monitor(monitor),
        m_RestoreMHz(restoreMHz)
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
            std::cout << "WARNING: could not set the clock back: " << error.what() << "\n";
        }
    }

    void Set(const double mhz)
    {
        if (mhz == m_CurrentMHz)
        {
            return;
        }
        const auto target = static_cast<uint32_t>(std::lround(mhz));
        if (m_Options.clockCommand.empty())
        {
            m_Monitor.LockClocks(target);
        }
        else
        {
            const std::string command = Command(target);
            std::cout << "Clock: " << command << "\n" << std::flush;
            const int status = std::system(command.c_str());
            if (status != 0)
            {
                throw std::runtime_error("--clock-command failed (status " + std::to_string(status) + "): " + command);
            }
        }
        m_CurrentMHz = mhz;
        m_Changed = true;
        std::this_thread::sleep_for(std::chrono::seconds(m_Options.clockSettleS));
        std::cout << "SM clock set to " << target << " MHz (NVML reads " << Fixed(m_Monitor.CurrentSmClockMHz(), 0)
            << " MHz)\n";
    }

    // With --clock-command, back to the clock before the run; NVML's lock is reset when the monitor closes.
    void Restore()
    {
        if (!m_Changed || m_Options.clockCommand.empty() || !(m_RestoreMHz > 0.0))
        {
            return;
        }
        m_Changed = false;
        Set(m_RestoreMHz);
        std::cout << "Clock back at " << Fixed(m_RestoreMHz, 0) << " MHz\n";
        m_Changed = false;
    }

private:
    std::string Command(const uint32_t mhz) const
    {
        std::string command = m_Options.clockCommand;
        const auto replace = [&command](const std::string& key, const std::string& value)
        {
            for (size_t at = command.find(key); at != std::string::npos; at = command.find(key, at + value.size()))
            {
                command.replace(at, key.size(), value);
            }
        };
        if (command.find("{gpu}") != std::string::npos)
        {
            const auto index = m_Monitor.GetNvmlIndex();
            if (!index.has_value())
            {
                throw std::runtime_error("--clock-command uses {gpu}, but NVML gave no index for this GPU");
            }
            replace("{gpu}", std::to_string(index.value()));
        }
        replace("{mhz}", std::to_string(mhz));
        return command;
    }

    const Options& m_Options;
    NvmlMonitor& m_Monitor;
    double m_RestoreMHz;
    double m_CurrentMHz = NaN;
    bool m_Changed = false;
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

// Returns the clock of the last measurement (ClockKey), where the kernel-scale measurements then stay.
double MeasureCandidates(const EnergyModel& model, KernelRows& k, const EnergyRecommendation& choice, const size_t fastest,
    const Options& options, const Measure& measure, const double gapBelowBaselineW)
{
    const EnergyObjective objective = ObjectiveOf(options.objective);
    std::vector<size_t> candidates{choice.index};
    const size_t contenders = options.measureMax > 0 && options.tuneMeasure == "contenders"
        ? std::min<size_t>(choice.contenders.size(), options.measureMax - 1) : choice.contenders.size();
    candidates.insert(candidates.end(), choice.contenders.cbegin(), choice.contenders.cbegin() + contenders);

    if (contenders < choice.contenders.size())
    {
        std::cout << "  measuring the choice and " << contenders << " of its " << choice.contenders.size()
            << " contenders (--measure-max " << options.measureMax << ")\n";
    }
    for (size_t i = 0; i < k.rows.size(); ++i)
    {
        if ((i == fastest || options.tuneMeasure == "all") && !Contains(candidates, i))
        {
            candidates.push_back(i);
        }
    }
    SortByClock(candidates, k);

    const auto measured = [&](const size_t i)
    {
        EnergyPrediction p;
        p.energyJ = k.rows[i]->measuredJ;
        p.kernelS = k.rows[i]->measuredS;
        return ObjectiveValue(p, objective);
    };
    const auto role = [&](const size_t i)
    {
        return i == choice.index ? "the model's choice" : Contains(choice.contenders, i) ? "a contender"
            : i == fastest ? "the fastest configuration" : "another configuration";
    };

    std::cout << "  measured with NVML (energy = baseline x kernel time + the power above it x wall time; predicted "
        << "at the measurement's temperature):\n    " << std::setw(10) << "E [J]" << std::setw(8) << "P [W]"
        << std::setw(10) << "t [ms]" << std::setw(11) << "predicted" << "  configuration\n";
    std::vector<size_t> tied;
    size_t lowest = k.rows.size();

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
            << Fixed(100.0 * (atMeasurement / row.measuredJ - 1.0), 1) << " %  " << row.configuration << ClockLabel(row)
            << "  (" << role(i) << ")\n";
        tied.push_back(i);
        lowest = lowest == k.rows.size() || measured(i) < measured(lowest) ? i : lowest;
    }
    const double lastClock = candidates.empty() ? 0.0 : ClockKey(*k.rows[candidates.back()]);
    if (tied.empty())
    {
        return lastClock;
    }

    const double limit = measured(lowest) * (1.0 + options.measureMarginPct / 100.0);
    tied.erase(std::remove_if(tied.begin(), tied.end(), [&](const size_t i) { return measured(i) > limit; }), tied.end());
    const size_t final = Contains(tied, choice.index) ? choice.index : options.measureTie == "lowest" ? lowest
        : *std::min_element(tied.cbegin(), tied.cend(),
        [&](const size_t a, const size_t b) { return k.rows[a]->measuredS < k.rows[b]->measuredS; });
    k.rows[final]->measuredChoice = "final";
    AppendNote(k.rows[final]->measuredRole, "final");

    std::cout << "  " << tied.size() << " measured within " << Fixed(options.measureMarginPct, 1)
        << " % of the lowest (--measure-margin, the repeatability of a measurement)\n  final choice: " << role(final);
    if (final != choice.index && !std::isnan(k.rows[choice.index]->measuredJ))
    {
        std::cout << ", " << Fixed(100.0 * (measured(choice.index) / measured(final) - 1.0), 1)
            << " % better than the model's choice (measured " << options.objective << ")";
    }
    if (final != fastest && !std::isnan(k.rows[fastest]->measuredJ))
    {
        std::cout << ", " << Fixed(100.0 * (measured(fastest) / measured(final) - 1.0), 1) << " % better than the fastest";
    }
    std::cout << "\n  " << k.rows[final]->configuration << ClockLabel(*k.rows[final]) << "\n";
    return lastClock;
}

// --tune-clocks: the configurations come from the clock already set (one scale for all clocks), unless it has too few.
void ScaleKernel(EnergyModel& model, KernelRows& k, const uint64_t count, const Measure& measure, const double clock,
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
        << (added.empty() ? "" : added + " MHz)") << ", relative sd of the dynamic energy "
        << Fixed(100.0 * model.RelativeSd(), 1) << " %, power limit "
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

    std::ofstream output(file);
    output << "kernel,configuration,kernel_s,ktt_kernel_s,temperature_c,sm_clock_mhz,predicted_j,predicted_sd_j,predicted_dynamic_j,"
        << "baseline_j,accounting,choice,pareto,measured_power_w,measured_s,measured_j,measured_temperature_c,measured_choice,"
        << "scaled_predicted_j,measured_wall_s,measured_busy,measured_role,note,tune_clock_mhz,computation_wall_s,launches,predicted_gap_j\n";
    bool failed = false;

    for (const auto& kernel : kernels)
    {
        KernelRows k{kernel, {}, {}};
        std::vector<TuneRow*> all;
        for (auto& row : rows)
        {
            if (row.kernel == kernel)
            {
                all.push_back(&row);
                if (row.predicted)
                {
                    k.rows.push_back(&row);
                    k.predictions.push_back(row.prediction);
                }
            }
        }

        const auto budget = std::count_if(all.cbegin(), all.cend(), [](const TuneRow* row)
            { return row->note.find("--counter-budget") != std::string::npos; });
        const auto pruned = std::count_if(all.cbegin(), all.cend(), [](const TuneRow* row)
            { return row->note.find("(pruned)") != std::string::npos; }) - budget;
        const bool pairs = std::any_of(all.cbegin(), all.cend(), [](const TuneRow* row) { return !std::isnan(row->tuneClockMHz); });
        std::cout << "\n" << kernel << ": " << k.rows.size() << " of " << all.size()
            << (pairs ? " (configuration, clock) pairs" : " configurations") << " predicted, objective " << options.objective << "\n";
        if (pruned > 0)
        {
            std::cout << "  " << pruned << " not profiled: from their time alone above the best by more than the model's "
                << "error (--no-prune profiles them)\n";
        }
        if (budget > 0)
        {
            std::cout << "  " << budget << " not profiled: slower than the " << options.counterBudget << " profiled "
                << "(--counter-budget)\n";
        }

        EnergyRecommendation choice;
        std::vector<size_t> front;
        std::vector<size_t> steps;
        std::string problem;
        bool recommended = true;

        try
        {
            if (k.rows.empty())
            {
                const auto noted = std::find_if(all.cbegin(), all.cend(), [](const TuneRow* row) { return !row->note.empty(); });
                throw std::runtime_error(noted != all.cend() ? (*noted)->note : "no configuration has a time and counters");
            }
            choice = model.Recommend(k.predictions, ObjectiveOf(options.objective), options.contenderSd, maxSlowdown,
                maxEnergyIncrease);
        }
        catch (const std::exception& error)
        {
            std::cout << "  " << error.what() << "\n";
            problem = k.rows.empty() ? "" : "no admissible configuration";
            recommended = false;
            failed = true;
        }

        if (recommended)
        {
            const auto fastest = static_cast<size_t>(std::min_element(k.predictions.cbegin(), k.predictions.cend(),
                [](const EnergyPrediction& a, const EnergyPrediction& b) { return a.kernelS < b.kernelS; }) - k.predictions.cbegin());
            front = ParetoFront(k.predictions);
            steps = ParetoSteps(model, k.predictions, front, options.contenderSd);
            PrintChoice(k, choice, fastest, front, steps, options);
            PrintComputation(k, choice);
            PrintClocks(k, choice, fastest);

            if (measure)
            {
                const double lastClock = MeasureCandidates(model, k, choice, fastest, options, measure, gapBelowBaselineW);
                const uint64_t scaleConfigs = options.tuneScaleConfigs.value_or(options.tune.size() > 1 ? 8 : 0);
                if (scaleConfigs > 0)
                {
                    ScaleKernel(model, k, scaleConfigs, measure, lastClock, gapBelowBaselineW);
                }
            }
        }

        for (const TuneRow* row : all)
        {
            const auto index = static_cast<size_t>(std::find(k.rows.cbegin(), k.rows.cend(), row) - k.rows.cbegin());
            const std::string mark = !recommended || index >= k.rows.size() ? "" : index == choice.index ? "best"
                : Contains(choice.contenders, index) ? "contender" : "";
            const bool predicted = row->predicted && problem.empty();
            output << CsvText(row->kernel) << "," << CsvText(row->configuration) << "," << CsvValue(row->kernelS, 12) << ","
                << CsvValue(row->kttKernelS, 12) << "," << CsvValue(row->temperatureC) << "," << CsvValue(row->smClockMHz) << ","
                << CsvValue(predicted ? row->prediction.energyJ : NaN, 12) << ","
                << CsvValue(predicted ? row->prediction.sdJ : NaN, 12) << ","
                << CsvValue(predicted ? row->prediction.dynamicJ : NaN, 12) << ","
                << CsvValue(predicted ? row->prediction.baselineJ : NaN, 12) << "," << options.accounting << "," << mark
                << "," << (index >= k.rows.size() || !recommended ? "" : Contains(steps, index) ? "step"
                    : Contains(front, index) ? "front" : "")
                << "," << CsvValue(row->measuredPowerW) << "," << CsvValue(row->measuredS, 12) << ","
                << CsvValue(row->measuredJ, 12) << "," << CsvValue(row->measuredTemperatureC) << "," << row->measuredChoice
                << "," << CsvValue(row->scaledPredictedJ, 12) << "," << CsvValue(row->measuredWallS, 12) << ","
                << CsvValue(row->busy, 4) << "," << CsvText(row->measuredRole) << ","
                << CsvText(problem.empty() ? row->note : problem) << "," << CsvValue(row->tuneClockMHz) << ","
                << CsvValue(row->computationWallS, 12) << "," << CsvText(LaunchText(*row)) << ","
                << CsvValue(predicted && !row->launches.empty() ? row->prediction.gapJ : NaN, 12) << "\n";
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

    // rows at more than one of the model's clocks (validation runs merged): each is a (configuration, clock) pair
    std::set<double> clocks;
    for (const auto& row : rows)
    {
        clocks.insert(model.PricedClockMHz(row.smClockMHz));
    }
    if (clocks.size() > 1)
    {
        for (auto& row : rows)
        {
            row.tuneClockMHz = model.PricedClockMHz(row.smClockMHz);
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
    const double counterClock = clocks.empty() ? NaN
        : std::find(clocks.cbegin(), clocks.cend(), model.ClockMHz()) != clocks.cend() ? model.ClockMHz() : clocks.front();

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
    if (monitor != nullptr)
    {
        const std::string mismatch = ProfileMismatch(model.PowerProfiles(), monitor->GetBoard()["power_profiles_enforced"]);
        if (!mismatch.empty())
        {
            std::cout << "WARNING: " << mismatch << "\n";
        }
    }

    std::unique_ptr<ClockSwitch> clockSwitch;
    if (!clocks.empty())
    {
        if (monitor == nullptr)
        {
            throw std::runtime_error("--tune-clocks needs the NVML monitor, which could not be opened");
        }
        const double restore = !std::isnan(options.expectedSmClockMHz) ? options.expectedSmClockMHz : model.ClockMHz();
        std::cout << "Clocks: " << clocks.size() << " (";
        for (size_t i = 0; i < clocks.size(); ++i)
        {
            std::cout << (i == 0 ? "" : ", ") << Fixed(clocks[i], 0);
        }
        std::cout << " MHz); timing at each, counters once at " << Fixed(counterClock, 0) << " MHz; set with "
            << (options.clockCommand.empty() ? std::string("NVML (reset at exit)") : "--clock-command (back to "
                + Fixed(restore, 0) + " MHz at the end)") << "\n";
        clockSwitch = std::make_unique<ClockSwitch>(options, *monitor, restore);
        clockSwitch->Set(counterClock);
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
        const uint64_t traceMs = options.traceIntervalMs;
        meter.start = [nvml, traceMs, count = 0]() mutable { nvml->Start("tune " + std::to_string(++count), traceMs); };
        meter.stop = [nvml, buffer, warned = false]() mutable
        {
            const TraceSummary trace = nvml->Stop();
            if (buffer && trace.bufferSamples < MinBufferSamples && !warned)
            {
                std::cout << "WARNING: " << trace.bufferSamples << " NVML buffer samples in the second half of a "
                    << "measurement; it uses nvmlDeviceGetPowerUsage instead, which needs --validate-ms 4000\n";
                warned = true;
            }
            return MeterReading{MeasuredPowerW(trace, buffer), trace.meanTemperatureC, trace.meanClockMHz};
        };
    }
    meter.baselineW = [model](const double temperatureC, const double smClockMHz) { return model.BaselineW(temperatureC, smClockMHz); };
    EnergyTuner energyTuner(tuner, meter);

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
        // either searcher times a space no larger than the count whole (KTT builds the space when tuning starts)
        if (options.tuneSearch == "mcmc")
        {
            tuner.SetSearcher(kernel.kernel, std::make_unique<ktt::McmcSearcher>());
        }
        else
        {
            tuner.SetSearcher(kernel.kernel, std::make_unique<ktt::RandomSearcher>());
        }
        const auto timingStart = std::chrono::steady_clock::now();
        energyTuner.TimeConfigurations(name, timedCount);
        const uint64_t space = tuner.GetConfigurationsCount(kernel.kernel);
        std::cout << name << ": " << space << " configurations in its space, " << std::min(space, timedCount) << " timed ("
            << (timedCount >= space ? "all" : options.tuneSearch) << ") in "
            << Fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - timingStart).count(), 1) << " s\n";
    }

    if (options.tuneMeasure != "none")
    {
        const ValidationKernel gap = AddValidationKernel(tuner, LaunchGapKernel, kernelPrefix + "../Examples/");
        energyTuner.AddKernel(LaunchGapKernel, gap.kernel, gap.definition, gap.compilerOptions);
        energyTuner.TimeConfigurations(LaunchGapKernel, 1);
    }

    // --tune-clocks: the same configurations at the other clocks (their counts come from the counter pass); with a counter
    // budget only the fastest at the counter clock, since only those get counters (the best configuration at each clock
    // was among the 5 fastest of 24 at 1200 MHz in every kernel of ClkTune_All)
    const uint64_t clockFastest = options.prune ? options.counterBudget : 0;
    if (!clocks.empty() && clockFastest > 0)
    {
        std::cout << "Other clocks: the " << clockFastest << " fastest configurations of each kernel at " << Fixed(counterClock, 0)
            << " MHz (--counter-budget)\n";
    }
    std::vector<TuneRow> otherClocks;
    for (const double mhz : clocks)
    {
        if (mhz == counterClock)
        {
            continue;
        }
        clockSwitch->Set(mhz);
        std::vector<TuneRow> timed = energyTuner.TimeAtCurrentClock(options.tune, clockFastest);
        size_t off = 0;
        size_t kept = 0;
        for (auto& row : timed)
        {
            row.tuneClockMHz = mhz;
            if (!std::isnan(row.smClockMHz) && std::abs(row.smClockMHz / mhz - 1.0) > ClockOffShare)
            {
                AppendNote(row.note, "ran at " + Fixed(row.smClockMHz, 0) + " MHz, not " + Fixed(mhz, 0) + " MHz (left out)");
                row.kernelS = NaN;
                ++off;
            }
            kept += row.kernelS > 0.0;
            otherClocks.push_back(std::move(row));
        }
        std::cout << "  " << Fixed(mhz, 0) << " MHz: " << kept << " configurations timed"
            << (off > 0 ? ", " + std::to_string(off) + " left out: the GPU ran at another clock" : std::string()) << "\n";
    }
    if (clockSwitch != nullptr)
    {
        clockSwitch->Set(counterClock);
    }

    EnergyModel choiceModel = limited;
    choiceModel.SetAccounting(AccountingOf(options.accounting), options.idleW.value_or(NaN));
    CounterPruning pruning;
    if (options.prune && options.tuneMeasure != "all"
        && (!options.maxEnergyIncreasePct.has_value() || options.objective == "energy"))
    {
        pruning.model = &choiceModel;
        pruning.objective = ObjectiveOf(options.objective);
        pruning.margin = ContenderMargin(choiceModel, options.contenderSd);
        pruning.powerDrop = options.pruneMode == "power" ? PowerDrop : NaN;
        pruning.budget = options.counterBudget;
        pruning.maxSlowdown = options.maxSlowdownPct.has_value() ? options.maxSlowdownPct.value() / 100.0 : NaN;
        pruning.otherClocks = clocks.empty() ? nullptr : &otherClocks;
        if (pruning.objective != EnergyObjective::Time && pruning.margin >= 0.0)
        {
            std::cout << "Counter pass: fastest first; a configuration predicted from its time alone to be more than "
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
    const auto profiledRows = std::count_if(rows.cbegin(), rows.cend(), [](const TuneRow& r)
        { return !r.counters.empty() || (!r.launches.empty() && !r.launches.front().counters.empty()); });
    std::cout << "Counter pass: " << profiledRows << " of " << rows.size() << " configurations profiled in " << Fixed(countersS, 1)
        << " s\n";
    if (!clocks.empty())
    {
        const size_t counted = rows.size();
        for (size_t i = 0; i < counted; ++i)
        {
            rows[i].tuneClockMHz = rows[i].kernel == LaunchGapKernel ? NaN : counterClock;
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
                if (r.kernel != LaunchGapKernel && r.kernelS > 0.0 && (heat == nullptr || r.kernel == heat->kernel)
                    && (std::isnan(r.tuneClockMHz) || r.tuneClockMHz == counterClock)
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
        const auto gapRow = std::find_if(rows.begin(), rows.end(), [](const TuneRow& r) { return r.kernel == LaunchGapKernel; });
        if (gapRow != rows.end())
        {
            energyTuner.MeasurePower(*gapRow, seconds);
            if (gapRow->measuredPowerW > 0.0)
            {
                const double below = model.BaselineW(gapRow->measuredTemperatureC, MeasuredClock(*gapRow)) - gapRow->measuredPowerW;
                energyTuner.SetGapBelowBaselineW(below);
                gapBelowBaselineW = below;
                std::cout << "Power between launches: " << Text(gapRow->measuredPowerW, 4) << " W, " << Text(below, 3)
                    << " W below the model's baseline\n";
            }
            rows.erase(gapRow);
        }
        measure = [&energyTuner, &clockSwitch, seconds](TuneRow& row)
        {
            if (clockSwitch != nullptr && !std::isnan(row.tuneClockMHz))
            {
                clockSwitch->Set(row.tuneClockMHz);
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
