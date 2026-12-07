#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

#include <Ktt.h>

#include "Analysis.h"
#include "CounterTable.h"
#include "EnergyTuner.h"
#include "GpuSession.h"
#include "Modes.h"
#include "ProbeKernels.h"
#include "ValidationKernels.h"

namespace
{

constexpr size_t ValidationSleepEvery = 50;

std::vector<std::string> CollectCanonicalCounterNames(const std::vector<TunedConfiguration>& rows)
{
    std::set<std::string> names;
    for (const auto& row : rows)
    {
        for (const auto& [counter, _] : row.counters)
        {
            names.insert(CanonicalCounter(counter));
        }
    }
    return std::vector<std::string>(names.cbegin(), names.cend());
}

void WriteValidationCsv(const std::vector<TunedConfiguration>& rows, const std::vector<TraceSummary>& traces,
    const BaselineModel& baseline, const double gapBelowBaselineW, const std::string& file)
{
    const std::vector<std::string> counterNames = CollectCanonicalCounterNames(rows);
    std::ofstream output(file);
    output << "kernel,configuration,valid,wall_s,kernel_s,busy,power_w,sm_clock_mhz,memory_clock_mhz,temperature_c,fan_pct,"
        << "clock_limiters,sm_clock_min_mhz,sm_clock_max_mhz,limited_share,baseline_w,baseline_mean_w,baseline_temperature_c,baseline_slope_w_per_c,dynamic_energy_j,"
        << "energy_j,ktt_kernel_s,gap_below_baseline_w,note";
    WriteCounterHeader(output, counterNames);
    output << "\n";

    std::cout << "\nValidation kernels (per launch; baseline " << Fixed(baseline.meanW, 1) << " W at "
        << Fixed(baseline.meanTemperatureC, 1) << " C, " << Fixed(baseline.slopeWPerC, 2) << " W/C):\n  " << std::left
        << std::setw(14) << "kernel" << std::right << std::setw(10) << "t [ms]" << std::setw(7) << "busy" << std::setw(9)
        << "P [W]" << std::setw(9) << "P-base" << std::setw(10) << "E [mJ]" << std::setw(7) << "T [C]" << "  configuration\n";

    for (size_t i = 0; i < rows.size(); ++i)
    {
        const TunedConfiguration& row = rows[i];
        const TraceSummary& trace = traces[i];
        const bool valid = !std::isnan(row.measuredPowerW);
        const double baselineW = valid ? baseline.At(row.measuredTemperatureC) : NaN;
        const double dynamicJ = (row.measuredPowerW - baselineW) * row.measuredWallS
            + gapBelowBaselineW * (row.measuredWallS - row.measuredS);
        const double energyJ = baselineW * row.measuredS + dynamicJ;
        std::string note = row.note;

        if (valid && std::abs(trace.meanClockMHz - baseline.clockMHz) > ClockTolerance * baseline.clockMHz)
        {
            AppendNote(note, "SM clock " + Fixed(trace.meanClockMHz, 0) + " MHz differs from the baseline's");
        }

        output << CsvText(row.kernel) << "," << CsvText(row.configuration) << "," << valid << ","
            << CsvValue(row.measuredWallS) << "," << CsvValue(row.measuredS) << "," << CsvValue(row.busy) << ","
            << CsvValue(row.measuredPowerW) << "," << CsvValue(trace.meanClockMHz) << "," << CsvValue(trace.meanMemoryClockMHz)
            << "," << CsvValue(row.measuredTemperatureC) << "," << CsvValue(trace.meanFanPct) << ","
            << CsvText(DescribeReasons(trace.reasons, true)) << "," << CsvValue(trace.minClockMHz) << ","
            << CsvValue(trace.maxClockMHz) << "," << CsvValue(trace.windowMs > 0.0 ? trace.limitedMs / trace.windowMs : NaN)
            << "," << CsvValue(baselineW) << "," << CsvValue(baseline.meanW)
            << "," << CsvValue(baseline.meanTemperatureC) << "," << CsvValue(baseline.temperatureModel ? baseline.slopeWPerC : 0.0)
            << "," << CsvValue(dynamicJ) << "," << CsvValue(energyJ) << "," << CsvValue(row.measuredKttS) << ","
            << CsvValue(gapBelowBaselineW) << "," << CsvText(note);
        WriteCounterCells(output, counterNames, CanonicalizeCounters(row.counters));
        output << "\n";

        std::cout << "  " << std::left << std::setw(14) << row.kernel << std::right << std::setw(10)
            << Fixed(row.measuredS * 1e3, 2) << std::setw(6) << Fixed(100.0 * row.busy, 0) << "%" << std::setw(9)
            << Fixed(row.measuredPowerW, 1) << std::setw(9) << Fixed(row.measuredPowerW - baselineW, 1) << std::setw(10)
            << Fixed(energyJ * 1e3, 1) << std::setw(7) << Fixed(row.measuredTemperatureC, 0) << "  " << row.configuration
            << (note.empty() ? "" : "  [" + note + "]") << "\n";
    }
}

ktt::KernelConfiguration ParseConfiguration(ktt::Tuner& tuner, const ktt::KernelId kernel, const std::string& text)
{
    ktt::ParameterInput input;
    std::istringstream stream(text);
    std::string pair;

    while (stream >> pair)
    {
        const size_t equals = pair.find('=');
        if (equals == std::string::npos)
        {
            throw std::runtime_error("not a configuration: " + text);
        }

        const std::string name = pair.substr(0, equals);
        const std::string value = pair.substr(equals + 1);
        std::vector<ktt::ParameterValue> candidates;
        try
        {
            candidates.emplace_back(static_cast<uint64_t>(std::stoull(value)));
            candidates.emplace_back(static_cast<int64_t>(std::stoll(value)));
        }
        catch (const std::exception&) {}
        try
        {
            candidates.emplace_back(std::stod(value));
        }
        catch (const std::exception&) {}
        if (value == "true" || value == "false")
        {
            candidates.emplace_back(value == "true");
        }
        candidates.emplace_back(value);

        bool found = false;
        for (const auto& candidate : candidates)
        {
            try
            {
                tuner.CreateConfiguration(kernel, {{name, candidate}});
                input.emplace_back(name, candidate);
                found = true;
                break;
            }
            catch (const std::exception&) {}
        }
        if (!found)
        {
            throw std::runtime_error("no value of parameter " + name + " fits " + value);
        }
    }
    return tuner.CreateConfiguration(kernel, input);
}

std::pair<std::vector<std::string>, std::map<std::string, std::vector<std::string>>> RunConfigurations(const std::string& file)
{
    const CsvTable table = ReadCsvTable(file, false);
    if (table.header.size() < 4 || table.header[0] != "kernel" || table.header[1] != "configuration" || table.header[2] != "valid")
    {
        throw std::runtime_error(file + " is not the CSV of a --validate run");
    }

    std::vector<std::string> kernels;
    std::map<std::string, std::vector<std::string>> configurations;

    for (const auto& cells : table.rows)
    {
        if (cells.size() < 3 || cells[2] != "1" || cells[0].empty())
        {
            continue;
        }
        auto& list = configurations[cells[0]];
        if (list.empty())
        {
            kernels.push_back(cells[0]);
        }
        if (std::find(list.cbegin(), list.cend(), cells[1]) == list.cend())
        {
            list.push_back(cells[1]);
        }
    }
    return {kernels, configurations};
}

} // namespace

int RunRecount(const Options& options)
{
    const auto [kernels, configurations] = RunConfigurations(options.recountCsv);
    GpuSession session(options);
    ktt::Tuner& tuner = session.GetTuner();
    EnergyTuner energy(tuner);
    SetValidationData(options.validateData);
    std::cout << "Counting " << options.recountCsv << " again: no power measurement\n";

    for (const auto& name : kernels)
    {
        const ValidationKernel kernel = AddValidationKernel(tuner, name, kernelPrefix + "../Examples/");
        energy.AddKernel(name, kernel.kernel, kernel.definition, kernel.compilerOptions);
        std::vector<ktt::KernelConfiguration> parsed;
        for (const auto& text : configurations.at(name))
        {
            parsed.push_back(ParseConfiguration(tuner, kernel.kernel, text));
        }
        std::cout << "  " << name << ": " << parsed.size() << " configurations" << std::endl;
        energy.TimeConfigurations(name, parsed);
    }

    const std::vector<TunedConfiguration> rows = energy.CollectCounters(ModelCounters(options.counterTable,
        session.GetHardware().ComputeCapability()), options.outputPrefix);
    const std::vector<std::string> counterNames = CollectCanonicalCounterNames(rows);

    const std::string file = options.outputPrefix + "_recount.csv";
    std::ofstream output(file);
    output << "kernel,configuration,kernel_s,ktt_kernel_s,note";
    WriteCounterHeader(output, counterNames);
    output << "\n";

    size_t counted = 0;
    for (const auto& row : rows)
    {
        output << CsvText(row.kernel) << "," << CsvText(row.configuration) << "," << CsvValue(row.kernelS) << ","
            << CsvValue(row.kttKernelS) << "," << CsvText(row.note);
        WriteCounterCells(output, counterNames, CanonicalizeCounters(row.counters));
        output << "\n";
        counted += row.counters.empty() ? 0 : 1;
    }

    std::cout << "Wrote " << file << " (" << counted << " of " << rows.size() << " configurations counted)\n";
    return counted == rows.size() ? 0 : 1;
}

int RunValidation(const Options& options)
{
    GpuSession session(options);
    session.OpenMonitor();
    NvmlMonitor* const monitor = session.GetMonitor();
    const auto [buffer, measureMs] = PreparePowerMeasurement(options, monitor, false, "--validate");
    const double measureS = static_cast<double>(measureMs) * 1e-3;

    std::cout << "Validation: " << (options.validateFromCsv.empty() ? std::to_string(options.validateConfigs) + " random"
        : "the earlier run's") << " configurations each of";
    for (const auto& name : options.validate)
    {
        std::cout << " " << name;
    }
    std::cout << ": time and CUPTI counters, then " << measureMs << " ms of power measurement per configuration ("
        << (buffer ? "NVML's sample buffer" : "nvmlDeviceGetPowerUsage") << "), with a sleep baseline before and after "
        << "every kernel (and every " << ValidationSleepEvery << " configurations within one)\n";

    ktt::Tuner& tuner = session.GetTuner();
    const BaselineKernels baseline = AddBaselineKernels(tuner, options, session.GetBlocks(),
        session.GetHardware().multiprocessors);
    const ktt::KernelId warmup = session.CreateKernel("warmup", baseline.spin, Configure{}, false, baseline.counts);
    SleepBaselines sleeps(session, baseline.sleep, baseline.counts, options.validate.size() + 1);

    std::string label;
    TraceSummary trace;
    PowerMeter meter;
    meter.start = [&]() { monitor->Start(label, options.traceIntervalMs); };
    meter.stop = [&]()
    {
        trace = monitor->Stop();
        return MeterReading{MeasuredPowerW(trace, buffer), trace.meanTemperatureC, trace.meanClockMHz};
    };
    EnergyTuner energy(tuner, meter);

    SetValidationData(options.validateData);
    if (options.validateData != "example")
    {
        std::cout << "Input data of the kernels: " << options.validateData << "\n";
    }

    std::map<std::string, std::vector<std::string>> replay;
    if (!options.validateFromCsv.empty())
    {
        replay = RunConfigurations(options.validateFromCsv).second;
        std::cout << "Configurations from " << options.validateFromCsv << "\n";
    }

    std::map<std::string, ktt::KernelId> kernelIds;
    for (const auto& name : options.validate)
    {
        const ValidationKernel kernel = AddValidationKernel(tuner, name, kernelPrefix + "../Examples/");
        energy.AddKernel(name, kernel.kernel, kernel.definition, kernel.compilerOptions);
        tuner.SetSearcher(kernel.kernel, std::make_unique<ktt::RandomSearcher>());
        kernelIds[name] = kernel.kernel;
        if (!options.validateFromCsv.empty() && replay[name].empty())
        {
            throw std::runtime_error(options.validateFromCsv + " has no valid configuration of " + name);
        }
    }

    const ValidationKernel gap = AddValidationKernel(tuner, LaunchGapKernel, kernelPrefix + "../Examples/");
    energy.AddKernel(LaunchGapKernel, gap.kernel, gap.definition, gap.compilerOptions);
    session.MeasureIdle("idle-start");
    energy.TimeConfigurations(LaunchGapKernel, 1);
    energy.SetClockFree(!ClockIsLocked(options));

    for (const auto& name : options.validate)
    {
        std::cout << "\n=== Validation kernel " << name << ": time ===" << std::endl;
        if (options.validateFromCsv.empty())
        {
            energy.TimeConfigurations(name, options.validateConfigs);
            continue;
        }
        std::vector<ktt::KernelConfiguration> parsed;
        for (const auto& text : replay.at(name))
        {
            parsed.push_back(ParseConfiguration(tuner, kernelIds.at(name), text));
        }
        std::cout << "  " << parsed.size() << " configurations from " << options.validateFromCsv << std::endl;
        energy.TimeConfigurations(name, parsed);
    }

    std::cout << "\n=== Counters ===" << std::endl;
    std::vector<TunedConfiguration> rows = energy.CollectCounters(ModelCounters(options.counterTable,
        session.GetHardware().ComputeCapability()), options.outputPrefix);
    std::vector<TraceSummary> traces(rows.size());
    session.WarmUp(warmup);
    sleeps.RunNext();

    const auto gapRow = std::find_if(rows.begin(), rows.end(), [](const TunedConfiguration& r) { return r.kernel == LaunchGapKernel; });
    double gapPowerW = NaN;
    double gapTemperatureC = NaN;
    if (gapRow != rows.end() && gapRow->kttKernelS > 0.0)
    {
        std::cout << "\n=== Power between launches (empty kernel) ===" << std::endl;
        label = LaunchGapKernel;
        energy.MeasurePower(*gapRow, measureS);
        gapPowerW = gapRow->measuredPowerW;
        gapTemperatureC = gapRow->measuredTemperatureC;
    }
    if (gapRow != rows.end())
    {
        traces.erase(traces.begin() + (gapRow - rows.begin()));
        rows.erase(gapRow);
    }

    for (const auto& name : options.validate)
    {
        std::cout << "\n=== Validation kernel " << name << ": power ===" << std::endl;
        const auto total = static_cast<size_t>(std::count_if(rows.cbegin(), rows.cend(),
            [&name](const auto& row) { return row.kernel == name && row.kernelS > 0.0; }));
        size_t measured = 0;

        for (size_t i = 0; i < rows.size(); ++i)
        {
            if (rows[i].kernel == name && rows[i].kernelS > 0.0)
            {
                label = name + " " + rows[i].configuration;
                energy.MeasurePower(rows[i], measureS);
                traces[i] = trace;
                ++measured;
                if (measured % ValidationSleepEvery == 0 && measured < total)
                {
                    sleeps.RunNext();
                }
            }
        }
        sleeps.RunNext();
    }

    session.MeasureIdle("idle-end");
    session.WriteTrace();
    const BaselineModel model = FitBaseline(session.GetRows());
    WriteCsv(session.GetRows(), options.outputPrefix + ".csv");

    if (model.runs == 0)
    {
        std::cout << "\nNo power data was collected. Rebuild KTT with --power-usage and run on a GPU that reports power "
            << "through NVML.\n";
        return 1;
    }

    double gapBelowBaselineW = model.At(gapTemperatureC) - gapPowerW;
    if (std::isnan(gapBelowBaselineW))
    {
        std::cout << "WARNING: the power between launches was not measured; it is taken at the baseline.\n";
        gapBelowBaselineW = 0.0;
    }

    std::cout << "\nPower between launches: " << Fixed(gapPowerW, 1) << " W at " << Fixed(gapTemperatureC, 0) << " C, "
        << Fixed(gapBelowBaselineW, 1) << " W below the baseline\n";
    WriteValidationCsv(rows, traces, model, gapBelowBaselineW, options.outputPrefix + "_validation.csv");
    std::cout << "\nWrote " << options.outputPrefix << "_validation.csv (one row per configuration), " << options.outputPrefix
        << ".csv (idle and sleep rows) and " << options.outputPrefix << "_trace.csv\n";
    return 0;
}
