#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <tuple>

#include "Analysis.h"

namespace
{

void PrintRows(const std::vector<Row>& rows)
{
    std::cout << "\n" << std::left << std::setw(12) << "probe" << std::setw(26) << "op" << std::setw(10) << "footprint"
        << std::setw(11) << "level" << std::right << std::setw(3) << "W" << std::setw(5) << "duty" << std::setw(8) << "P [W]"
        << std::setw(7) << "MHz" << std::setw(5) << "T[C]" << std::setw(9) << "GB/s" << std::setw(9) << "G/s" << std::setw(11)
        << "pJ/access" << "  note\n";

    for (const auto& row : rows)
    {
        const bool probe = IsProbeRow(row);
        const double rate = row.accesses > 0 && probe ? static_cast<double>(row.accesses) / row.durationS * 1e-9 : NaN;
        std::cout << std::left << std::setw(12) << row.probe << std::setw(26) << row.operation << std::setw(10)
            << (row.footprint > 0 ? FormatBytes(row.footprint) : "-") << std::setw(11) << row.level << std::right
            << std::setw(3) << (row.width > 0 ? std::to_string(row.width) : "-") << std::setw(5)
            << (probe ? std::to_string(row.duty) : "-") << std::setw(8) << Fixed(row.powerW, 1) << std::setw(7)
            << Fixed(row.smClockMHz, 0) << std::setw(5) << Fixed(row.temperatureC, 0) << std::setw(9)
            << Fixed(row.bandwidthGBs, 0) << std::setw(9) << Fixed(rate, 1) << std::setw(11) << Fixed(row.pJPerAccess, 1)
            << "  " << row.note << "\n";
    }
}

void PrintBaselineAndClock(const std::vector<Row>& rows, const BaselineModel& baseline, const Options& options)
{
    std::cout << "\nBaseline (sleep kernel): " << baseline.runs << " runs, " << Fixed(baseline.minW, 1) << "-"
        << Fixed(baseline.maxW, 1) << " W at " << Fixed(baseline.minTemperatureC, 1) << "-" << Fixed(baseline.maxTemperatureC, 1)
        << " C, SM clock " << Fixed(baseline.clockMHz, 0) << " MHz\n";

    if (baseline.temperatureModel)
    {
        std::cout << "  temperature model: " << Fixed(baseline.meanW, 1) << " W + " << Fixed(baseline.slopeWPerC, 2)
            << " W/C x (T - " << Fixed(baseline.meanTemperatureC, 1) << " C); each probe uses the baseline at its own temperature\n";
    }
    else
    {
        std::cout << "  " << baseline.note << "\n";
    }

    size_t probes = 0;
    size_t matched = 0;
    size_t unsettled = 0;

    for (const auto& row : rows)
    {
        if (IsProbeRow(row) && row.hasPower && row.accesses > 0)
        {
            ++probes;
            matched += ClockMatched(row) ? 1 : 0;
            unsettled += row.powerSettled == 0 ? 1 : 0;
        }
    }

    std::cout << matched << " of " << probes << " probe rows ran within " << Fixed(ClockTolerance * 100.0, 0)
        << " % of the baseline SM clock";
    if (!ClockIsLocked(options))
    {
        std::cout << ". The SM clock was not locked: a row at another clock is compared with a baseline at a different clock "
            << "and voltage, so its energy is biased. Lock the clock for final numbers";
    }
    std::cout << ".\n";

    if (unsettled > 0)
    {
        std::cout << "NOTE: in " << unsettled << " configurations the power reading did not settle before --max-time-ms "
            << "(power_settled 0 in the CSV).\n";
    }
}

void PrintFits(const std::vector<ProbeFit>& fits, const Options& options)
{
    std::cout << "\nFit across duties (clock-matched rows, duties >= " << options.fitMinDuty
        << " %): power above baseline = fixed + energy per access x access rate\n  " << std::left << std::setw(26) << "op"
        << std::setw(10) << "footprint" << std::setw(11) << "level" << std::right << std::setw(3) << "W" << std::setw(11)
        << "duties" << std::setw(12) << "pJ/access" << std::setw(11) << "fixed [W]" << "\n";

    for (const auto& fit : fits)
    {
        std::cout << "  " << std::left << std::setw(26) << fit.operation << std::setw(10)
            << (fit.footprint > 0 ? FormatBytes(fit.footprint) : "-") << std::setw(11) << fit.level << std::right
            << std::setw(3) << (fit.width > 0 ? std::to_string(fit.width) : "-") << std::setw(11) << fit.duties
            << std::setw(12) << Fixed(fit.pJPerAccess, 1) << std::setw(11) << Fixed(fit.fixedW, 1)
            << (fit.pJPerAccess < 0.0 ? "  negative: rows not comparable" : "") << "\n";
    }
    if (fits.empty())
    {
        std::cout << "  none: a fit needs two clock-matched duties of a probe (a run at one duty is a counter run or a check)\n";
    }
}

nlohmann::json EnergyTable(const std::vector<Row>& rows, const std::vector<ProbeFit>& fits, const BaselineModel& baseline,
    const Hardware& hardware, const Options& options, const NvmlMonitor* monitor)
{
    nlohmann::json table;
    table["device"] = hardware.name;
    table["compute_capability"] = std::to_string(hardware.computeCapabilityMajor) + "."
        + std::to_string(hardware.computeCapabilityMinor);
    table["sm_clock_mhz"] = ToJson(baseline.clockMHz);
    table["fit_min_duty_pct"] = options.fitMinDuty;
    table["baseline"] = {{"runs", baseline.runs}, {"mean_w", ToJson(baseline.meanW)},
        {"slope_w_per_c", baseline.slopeWPerC}, {"mean_temperature_c", ToJson(baseline.meanTemperatureC)}};
    table["idle"] = nlohmann::json::array();
    table["fits"] = nlohmann::json::array();

    for (const auto& row : rows)
    {
        if (row.level == "idle" && row.hasPower)
        {
            table["idle"].push_back({{"label", row.probe}, {"power_w", ToJson(row.powerW)},
                {"temperature_c", ToJson(row.temperatureC)}, {"sm_clock_mhz", ToJson(row.smClockMHz)},
                {"memory_clock_mhz", ToJson(row.memoryClockMHz)}});
        }
    }

    for (const auto& fit : fits)
    {
        table["fits"].push_back({{"operation", fit.operation}, {"level", fit.level}, {"footprint_bytes", fit.footprint},
            {"width_bytes", fit.width}, {"duties", fit.duties}, {"pj_per_access", ToJson(fit.pJPerAccess)},
            {"fixed_w", ToJson(fit.fixedW)}, {"r2", ToJson(fit.r2)}});
    }

    if (monitor != nullptr)
    {
        const DeviceProvenance provenance = monitor->GetProvenance();
        const auto textOrNull = [](const std::string& text) { return text.empty() ? nlohmann::json() : nlohmann::json(text); };
        table["provenance"] = {{"driver_version", textOrNull(provenance.driverVersion)},
            {"cuda_driver_version", textOrNull(provenance.cudaDriverVersion)}, {"uuid", textOrNull(provenance.uuid)},
            {"serial", textOrNull(provenance.serial)}, {"power_limit_w", ToJson(provenance.powerLimitW)}};
        table["board"] = monitor->GetBoard();
    }

    table["cuda_context"] = DescribeCudaContext();
    return table;
}

} // namespace

BaselineModel FitBaseline(const std::vector<Row>& rows)
{
    BaselineModel model;
    std::vector<std::pair<double, double>> points;
    double sumW = 0.0;
    double sumClock = 0.0;
    size_t clocks = 0;

    for (const auto& row : rows)
    {
        if (row.level != "baseline" || !row.hasPower)
        {
            continue;
        }
        ++model.runs;
        sumW += row.powerW;
        model.minW = std::fmin(model.minW, row.powerW);
        model.maxW = std::fmax(model.maxW, row.powerW);

        if (!std::isnan(row.temperatureC))
        {
            points.emplace_back(row.temperatureC, row.powerW);
            model.minTemperatureC = std::fmin(model.minTemperatureC, row.temperatureC);
            model.maxTemperatureC = std::fmax(model.maxTemperatureC, row.temperatureC);
        }
        if (!std::isnan(row.smClockMHz))
        {
            sumClock += row.smClockMHz;
            ++clocks;
        }
    }

    if (model.runs == 0)
    {
        return model;
    }

    model.meanW = sumW / static_cast<double>(model.runs);
    model.clockMHz = clocks > 0 ? sumClock / static_cast<double>(clocks) : NaN;
    double sumTemperature = 0.0;
    for (const auto& [temperature, _] : points)
    {
        sumTemperature += temperature;
    }
    model.meanTemperatureC = points.empty() ? NaN : sumTemperature / static_cast<double>(points.size());
    const Line line = FitLine(points);

    if (points.size() < 3 || points.size() != model.runs)
    {
        model.note = "fewer than 3 baseline runs with a temperature, using the mean";
    }
    else if (model.maxTemperatureC - model.minTemperatureC < 2.0)
    {
        model.note = "baseline temperatures within 2 C, using the mean";
    }
    else if (!(line.slope >= 0.0 && line.slope <= 5.0))
    {
        model.note = "fitted slope of " + Fixed(line.slope, 2) + " W/C is implausible, using the mean";
    }
    else
    {
        model.slopeWPerC = line.slope;
        model.temperatureModel = true;
    }
    return model;
}

bool ClockMatched(const Row& row)
{
    return !std::isnan(row.clockDifference) && std::abs(row.clockDifference) <= ClockTolerance;
}

void ComputeEnergies(std::vector<Row>& rows, const BaselineModel& baseline, const bool clockLocked, const bool force)
{
    for (auto& row : rows)
    {
        if (!IsProbeRow(row) || !row.hasPower || row.accesses == 0)
        {
            continue;
        }

        bool withhold = false;
        row.baselineW = baseline.At(row.temperatureC);

        if (!std::isnan(row.smClockMHz) && baseline.clockMHz > 0.0)
        {
            row.clockDifference = (row.smClockMHz - baseline.clockMHz) / baseline.clockMHz;
            if (!ClockMatched(row))
            {
                withhold = clockLocked;
                AppendNote(row.note, "SM clock " + SignedPercent(row.clockDifference) + " vs baseline"
                    + (clockLocked ? "" : " (biased)"));
            }
        }
        if (row.powerW <= row.baselineW)
        {
            withhold = true;
            AppendNote(row.note, "power not above baseline");
        }
        if (!row.limiters.empty())
        {
            AppendNote(row.note, "clock limited by " + row.limiters);
        }
        if (withhold && !force)
        {
            AppendNote(row.note, "energy withheld");
            continue;
        }
        if (withhold)
        {
            AppendNote(row.note, "forced");
        }

        row.dynamicJ = (row.powerW - row.baselineW) * row.durationS;
        row.pJPerAccess = row.dynamicJ / static_cast<double>(row.accesses) * 1e12;
    }
}

std::vector<ProbeFit> FitProbes(const std::vector<Row>& rows, const uint64_t minDuty)
{
    static const std::vector<std::string> levels = {"shared", "L1", "L2", "mixed", "DRAM", "none", "compute"};
    std::map<std::tuple<size_t, std::string, uint64_t, uint64_t>, std::vector<const Row*>> probes;

    for (const auto& row : rows)
    {
        if (IsProbeRow(row) && !std::isnan(row.pJPerAccess) && ClockMatched(row) && row.durationS > 0.0 && row.duty >= minDuty)
        {
            const size_t level = static_cast<size_t>(std::find(levels.cbegin(), levels.cend(), row.level) - levels.cbegin());
            probes[{level, row.operation, row.footprint, row.width}].push_back(&row);
        }
    }

    std::vector<ProbeFit> fits;
    for (auto& [_, members] : probes)
    {
        std::sort(members.begin(), members.end(), [](const Row* a, const Row* b) { return a->duty > b->duty; });
        std::vector<std::pair<double, double>> points;
        ProbeFit fit;

        for (const Row* row : members)
        {
            fit.duties += (fit.duties.empty() ? "" : "/") + std::to_string(row->duty);
            points.emplace_back(static_cast<double>(row->accesses) / row->durationS, row->powerW - row->baselineW);
        }

        const Line line = FitLine(points);
        if (std::isnan(line.slope))
        {
            continue;
        }

        fit.operation = members.front()->operation;
        fit.level = members.front()->level;
        fit.footprint = members.front()->footprint;
        fit.width = members.front()->width;
        fit.points = members.size();
        fit.pJPerAccess = line.slope * 1e12;
        fit.fixedW = line.intercept;
        fit.r2 = line.r2;
        fits.push_back(std::move(fit));
    }
    return fits;
}

void ReportProbeRun(std::vector<Row>& rows, const BaselineModel& baseline, const Hardware& hardware, const Options& options,
    const NvmlMonitor* monitor)
{
    ComputeEnergies(rows, baseline, ClockIsLocked(options), options.forceEnergy);
    const std::vector<ProbeFit> fits = FitProbes(rows, options.fitMinDuty);
    PrintRows(rows);
    PrintBaselineAndClock(rows, baseline, options);
    PrintFits(fits, options);
    WriteCsv(rows, options.outputPrefix + ".csv");
    WriteCompactJson(EnergyTable(rows, fits, baseline, hardware, options, monitor), options.outputPrefix + "_energy_table.json");
    std::cout << "\nWrote " << options.outputPrefix << ".csv and " << options.outputPrefix << "_energy_table.json; check the "
        << "run with tools/check_run.py " << options.outputPrefix << "\n";
}
