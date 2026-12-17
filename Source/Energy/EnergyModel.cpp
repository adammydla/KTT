#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <json.hpp>

#include <Api/Energy/EnergyModel.h>
#include <Api/KttException.h>

namespace ktt
{

namespace
{

constexpr int ModelVersion = 1;
constexpr double ClockTolerance = 0.05;
constexpr double ExactClock = 0.01;
constexpr double UnpricedShare = 0.01;
constexpr double RowWalkShare = 0.75;
constexpr double RowWalkScaleGbs = 20.0;
constexpr double SystemMemoryShare = 0.02;
constexpr double SystemMemorySectors = 1e5;
constexpr double SystemMemoryRate = 5e7;
constexpr double LimitRelativeSd = 0.021;
constexpr double InterClockSd = 0.03;
constexpr double InterClockSpanMHz = 150.0;
constexpr double ExtrapolationSdPerFrac = 0.5;
constexpr double WanderThreshold = 0.02;
constexpr double WanderSdPerFrac = 0.25;
constexpr double KernelScaleMinDynamicShare = 0.15;
constexpr double SubsystemCorrMax = 0.60;
constexpr double UnmeasuredGapSdW = 5.0;
const double NotANumber = std::numeric_limits<double>::quiet_NaN();

int ClockDomain(const std::string& event)
{
    return event.rfind("DRAM", 0) == 0 ? 2 : event.rfind("L2", 0) == 0 ? 1 : 0;
}

int SubsystemIndex(const std::string& event)
{
    if (event == "inst alu" || event == "inst fma (fp32, imad)" || event == "inst fp16" || event == "inst fp64"
        || event == "inst tensor" || event == "inst tensor imma" || event == "inst xu (mufu)")
    {
        return 0;
    }
    if (event == "inst lsu shared" || event == "inst lsu global" || event == "inst lsu other"
        || event == "inst other" || event == "inst tex" || event == "inst inactive lanes")
    {
        return 1;
    }
    if (event == "L1 sector" || event == "L1 read wavefront" || event == "L1 tex sector"
        || event == "shared ld wavefront" || event == "shared st wavefront"
        || event == "shared ld conflict" || event == "shared st conflict" || event == "shared atom wavefront")
    {
        return 2;
    }
    if (event == "const request" || event == "const L1 miss")
    {
        return 3;
    }
    if (event == "L2 read sector" || event == "L2 write sector" || event == "L2 read request"
        || event == "L2 write request" || event == "L2 atom sector" || event == "L2 red sector")
    {
        return 4;
    }
    if (event == "L2 read miss request" || event == "L2 sector miss request" || event == "L2 partial write miss request"
        || event == "DRAM read sector" || event == "DRAM write sector" || event == "DRAM busy ns" || event == "DRAM row walk ns")
    {
        return 5;
    }
    return -1;
}

double EffectiveClockOf(const EnergyPrediction& prediction)
{
    return !std::isnan(prediction.effectiveClockMHz) ? prediction.effectiveClockMHz : prediction.pricedClockMHz;
}

std::pair<bool, bool> OperatingPointDiff(const EnergyPrediction& a, const EnergyPrediction& b)
{
    const double ca = EffectiveClockOf(a);
    const double cb = EffectiveClockOf(b);
    const double ma = a.pricedMemoryClockMHz;
    const double mb = b.pricedMemoryClockMHz;
    const bool memDiff = !std::isnan(ma) && !std::isnan(mb)
        && std::abs(ma - mb) > 1e-6 * std::max({std::abs(ma), std::abs(mb), 1.0});
    const bool clkDiff = !std::isnan(ca) && !std::isnan(cb)
        && std::abs(ca - cb) > 1e-6 * std::max({std::abs(ca), std::abs(cb), 1.0});
    return {clkDiff, memDiff};
}

const std::vector<std::vector<std::string>> RequiredKeys = {{"device"}, {"options"}, {"events"}, {"baseline", "mean_w"},
    {"baseline", "mean_temperature_c"}, {"baseline", "slope_w_per_c"}, {"uncertainty", "dynamic_relative_sd"},
    {"counters", "required"}, {"counters", "lsu_shared"}, {"counters", "lsu_global"}, {"counters", "aliases"}};

const std::vector<std::string> DefaultOptional = {"sm__thread_inst_executed_pipe_alu_pred_on.sum",
    "sm__thread_inst_executed_pipe_fma_pred_on.sum", "sm__thread_inst_executed_pipe_fp16_pred_on.sum",
    "sm__thread_inst_executed_pipe_fma_type_fp16_pred_on.sum", "smsp__inst_executed_pipe_fp16.sum",
    "smsp__inst_executed_pipe_fma_type_fp16.sum", "smsp__inst_executed_pipe_tensor_op_hmma_type_hfma2.sum",
    "smsp__inst_executed_pipe_tensor_op_dmma.sum", "smsp__inst_executed_pipe_tensor_subpipe_dmma.sum",
    "smsp__inst_executed_pipe_tensor_op_imma.sum",
    "smsp__thread_inst_executed.sum", "gpu__time_duration.sum"};

std::string ValueText(const double value)
{
    if (std::isinf(value))
    {
        return value > 0.0 ? "inf" : "-inf";
    }
    std::string text = std::to_string(value);
    text.erase(text.find_last_not_of('0') + 1);
    return text.back() == '.' ? text.substr(0, text.size() - 1) : text;
}

double NumberOr(const nlohmann::json& object, const char* key, const double fallback)
{
    return object.contains(key) && object.at(key).is_number() ? object.at(key).get<double>() : fallback;
}

bool PositiveFinite(const double value)
{
    return value > 0.0 && std::isfinite(value);
}

std::string Percent(const double fraction)
{
    const std::string text = std::to_string(std::round(1000.0 * fraction) / 10.0);
    return text.substr(0, text.find('.') + 2);
}

} // namespace

struct EnergyModel::Impl
{
    struct AddedClock
    {
        double mhz = 0.0;
        double memoryMHz = NotANumber;
        double scales[3] = {1.0, 1.0, 1.0};
        std::vector<std::pair<std::string, double>> energies;
        double baselineW = 0.0;
        double baselineTemperatureC = 0.0;
        double baselineSlope = 0.0;
        double relativeSd = NotANumber;
    };

    struct Pricing
    {
        double scales[3] = {1.0, 1.0, 1.0};
        double baselineW = 0.0;
        double baselineTemperatureC = 0.0;
        double baselineSlope = 0.0;
        bool smPriced = true;
        double memoryMHz = NotANumber;
        double effectiveClockMHz = NotANumber;
        double relativeSd = NotANumber;
        double extrapolation = 0.0;
    };

    bool valid = false;
    std::string device;
    nlohmann::json powerProfiles;
    double clockMHz = NotANumber;
    double memoryClockMHz = NotANumber;
    std::vector<AddedClock> memoryClocks;
    std::vector<std::pair<std::string, double>> energies;
    std::vector<std::string> unpriced;
    std::vector<std::string> required;
    std::vector<std::pair<std::string, std::string>> groups;
    std::map<std::string, std::vector<std::string>> aliases;
    std::vector<std::string> lsuShared;
    std::vector<std::string> lsuGlobal;
    std::vector<AddedClock> clocks;
    double busyScaleGbs = 95.0;
    double kernelCorrection = 1.0;
    double baselineW = 0.0;
    double baselineTemperatureC = 0.0;
    double baselineSlope = 0.0;
    double relativeSd = 0.06;
    double baselineSdW = 0.0;
    double baselineBetweenRunSdW = 0.0;
    double unknownTemperatureSdW = 0.0;
    double powerLimitW = NotANumber;
    double filePowerLimitW = NotANumber;
    double betweenKernelsSd = NotANumber;
    std::map<std::string, std::pair<double, size_t>> kernelScales;
    double contextIdleW = NotANumber;
    std::vector<std::string> optional;
    std::string sourceLabel;
    EnergyAccounting accounting = EnergyAccounting::Awake;
    double idleW = NotANumber;

    void RequireValid() const
    {
        if (!valid)
        {
            throw KttException("EnergyModel has not been loaded from a valid model file");
        }
    }

    void InitFromJson(const nlohmann::json& root, const std::string& label)
    {
        sourceLabel = label;

        if (!root.is_object() || root.value("format", std::string()) != "energyprobes-model")
        {
            throw KttException(label + " is not an EnergyProbes model file");
        }
        if (root.value("version", 0) > ModelVersion)
        {
            throw KttException(label + " has a newer format version than KTT supports");
        }

        for (const auto& key : RequiredKeys)
        {
            const nlohmann::json* entry = &root;
            std::string path;
            for (const auto& part : key)
            {
                path += (path.empty() ? "" : "/") + part;
                if (!entry->is_object() || !entry->contains(part))
                {
                    throw KttException(label + ": missing " + path);
                }
                entry = &entry->at(part);
            }
        }

        try
        {
            Load(root);
            valid = true;
        }
        catch (const nlohmann::json::exception& error)
        {
            throw KttException(label + ": " + error.what());
        }
    }

    void Load(const nlohmann::json& root)
    {
        const auto& dev = root.at("device");
        device = dev.value("name", std::string());
        powerProfiles = dev.contains("power_profiles") ? dev.at("power_profiles") : nlohmann::json();
        clockMHz = NumberOr(dev, "sm_clock_mhz", NotANumber);
        memoryClockMHz = NumberOr(dev, "memory_clock_mhz", NotANumber);
        filePowerLimitW = NumberOr(dev, "power_limit_w", NotANumber);

        const auto& counters = root.at("counters");
        required = counters.at("required").get<std::vector<std::string>>();
        lsuShared = counters.at("lsu_shared").get<std::vector<std::string>>();
        lsuGlobal = counters.at("lsu_global").get<std::vector<std::string>>();

        aliases.clear();
        for (const auto& item : counters.at("aliases").items())
        {
            aliases[item.value().get<std::string>()].push_back(item.key());
        }
        groups.clear();
        if (counters.contains("group_columns"))
        {
            for (const auto& item : counters.at("group_columns").items())
            {
                groups.emplace_back(item.key(), item.value().get<std::string>());
            }
        }

        busyScaleGbs = NumberOr(root.at("options"), "busy_scale_gbs", 95.0);
        const bool busyIsNumber = !root.at("options").contains("busy_scale_gbs")
            || (root.at("options").at("busy_scale_gbs").is_number() && !root.at("options").at("busy_scale_gbs").is_boolean());
        if (!busyIsNumber || !PositiveFinite(busyScaleGbs))
        {
            throw KttException(sourceLabel + ": options/busy_scale_gbs must be a positive number of GB/s");
        }

        kernelCorrection = 1.0;
        if (root.contains("kernel_correction") && root.at("kernel_correction").is_object()
            && root.at("kernel_correction").contains("divide_by"))
        {
            const auto& divisor = root.at("kernel_correction").at("divide_by");
            kernelCorrection = (divisor.is_number() && !divisor.is_boolean()) ? divisor.get<double>() : NotANumber;
            if (!PositiveFinite(kernelCorrection))
            {
                throw KttException(sourceLabel + ": kernel_correction/divide_by must be a positive number");
            }
        }

        energies.clear();
        unpriced.clear();
        for (const auto& [name, unusedCount] : ComputeEvents(CounterValues{}, 0.0))
        {
            (void)unusedCount;
            double energy = 0.0;
            if (root.at("events").contains(name))
            {
                const auto& entry = root.at("events").at(name);
                energy = entry.at("pj").get<double>();
                if (entry.value("status", std::string()) == "no probe")
                {
                    unpriced.push_back(name);
                }
            }
            energies.emplace_back(name, energy);
        }

        if (!root.at("events").contains("inst tensor imma"))
        {
            const auto tensor = std::find_if(energies.cbegin(), energies.cend(),
                [](const auto& e) { return e.first == "inst tensor"; });
            std::find_if(energies.begin(), energies.end(),
                [](const auto& e) { return e.first == "inst tensor imma"; })->second = tensor->second;
        }

        for (const auto& item : root.at("events").items())
        {
            if (std::none_of(energies.cbegin(), energies.cend(), [&item](const auto& e) { return e.first == item.key(); }))
            {
                throw KttException(sourceLabel + " has an event this model does not recognize: " + item.key());
            }
        }

        const auto& baseline = root.at("baseline");
        baselineW = baseline.at("mean_w").get<double>();
        baselineTemperatureC = baseline.at("mean_temperature_c").get<double>();
        baselineSlope = baseline.at("slope_w_per_c").get<double>();

        const auto& uncertainty = root.at("uncertainty");
        relativeSd = uncertainty.at("dynamic_relative_sd").get<double>();
        baselineSdW = NumberOr(uncertainty, "baseline_sd_w", 0.0);
        baselineBetweenRunSdW = NumberOr(uncertainty, "baseline_between_run_sd_w", 0.0);
        unknownTemperatureSdW = NumberOr(uncertainty, "baseline_unknown_temperature_sd_w", 0.0);
        betweenKernelsSd = NumberOr(uncertainty, "dynamic_bias_sd_between_kernels", NotANumber);
        contextIdleW = NumberOr(baseline, "context_idle_w", NotANumber);
        optional = counters.contains("optional") && counters.at("optional").is_array()
            ? counters.at("optional").get<std::vector<std::string>>() : std::vector<std::string>{};

        for (const auto& name : DefaultOptional)
        {
            if (std::find(optional.cbegin(), optional.cend(), name) == optional.cend())
            {
                optional.push_back(name);
            }
        }

        clocks.clear();
        memoryClocks.clear();
        if (root.contains("clocks") && root.at("clocks").is_object())
        {
            for (const auto& item : root.at("clocks").items())
            {
                const auto& entry = item.value();
                const std::string where = sourceLabel + ": clocks/" + item.key();
                if (!entry.is_object() || !entry.contains("scales") || !entry.contains("baseline"))
                {
                    throw KttException(where + " needs sm_clock_mhz, scales (SM, L2, DRAM) and a baseline");
                }

                AddedClock clock;
                clock.mhz = entry.contains("sm_clock_mhz") ? entry.at("sm_clock_mhz").get<double>() : std::stod(item.key());
                clock.memoryMHz = entry.contains("memory_clock_mhz") && !entry.at("memory_clock_mhz").is_null()
                    ? entry.at("memory_clock_mhz").get<double>() : NotANumber;
                const auto& scales = entry.at("scales");
                const double sm = scales.at("SM").get<double>();
                const double l2 = scales.at("L2").get<double>();
                const double dram = scales.at("DRAM").get<double>();

                if (!PositiveFinite(clock.mhz) || !PositiveFinite(sm) || !PositiveFinite(l2) || !PositiveFinite(dram)
                    || !(std::isnan(clock.memoryMHz) || PositiveFinite(clock.memoryMHz)))
                {
                    throw KttException(where + ": the clocks and the scales must be positive numbers");
                }
                clock.scales[0] = sm;
                clock.scales[1] = l2;
                clock.scales[2] = dram;

                for (const auto& [name, energy] : energies)
                {
                    clock.energies.emplace_back(name, energy * clock.scales[ClockDomain(name)]);
                }

                const auto& clockBaseline = entry.at("baseline");
                clock.baselineW = clockBaseline.at("mean_w").get<double>();
                clock.baselineTemperatureC = clockBaseline.at("mean_temperature_c").get<double>();
                clock.baselineSlope = clockBaseline.at("slope_w_per_c").get<double>();
                if (entry.contains("scores") && entry.at("scores").is_object())
                {
                    const double relSd = NumberOr(entry.at("scores"), "dynamic_relative_sd", NotANumber);
                    clock.relativeSd = PositiveFinite(relSd) ? relSd : NotANumber;
                }
                const bool otherMemory = !std::isnan(clock.memoryMHz) && !std::isnan(memoryClockMHz)
                    && std::abs(clock.memoryMHz / memoryClockMHz - 1.0) > ExactClock;
                (otherMemory ? memoryClocks : clocks).push_back(std::move(clock));
            }
        }
    }

    const AddedClock* ClockFor(const double smClockMHz) const
    {
        if (std::isnan(smClockMHz) || !(smClockMHz > 0.0) || clocks.empty())
        {
            return nullptr;
        }

        const AddedClock* nearest = nullptr;
        double distance = std::isnan(clockMHz) ? std::numeric_limits<double>::infinity() : std::abs(smClockMHz - clockMHz);
        for (const auto& clock : clocks)
        {
            if (std::abs(smClockMHz - clock.mhz) < distance)
            {
                distance = std::abs(smClockMHz - clock.mhz);
                nearest = &clock;
            }
        }
        return nearest != nullptr && std::abs(smClockMHz / nearest->mhz - 1.0) <= ClockTolerance ? nearest : nullptr;
    }

    Pricing SmPoint(const double smClockMHz) const
    {
        Pricing own;
        own.baselineW = baselineW;
        own.baselineTemperatureC = baselineTemperatureC;
        own.baselineSlope = baselineSlope;
        own.effectiveClockMHz = clockMHz;
        own.relativeSd = relativeSd;
        own.extrapolation = 0.0;
        if (std::isnan(smClockMHz) || !(smClockMHz > 0.0) || clocks.empty())
        {
            if (!std::isnan(smClockMHz) && smClockMHz > 0.0 && PositiveFinite(clockMHz)
                && std::abs(smClockMHz / clockMHz - 1.0) > ClockTolerance)
            {
                own.smPriced = false;
                own.effectiveClockMHz = smClockMHz;
                own.extrapolation = std::abs(smClockMHz - clockMHz) / clockMHz;
            }
            return own;
        }

        std::vector<std::pair<double, Pricing>> points;
        if (!std::isnan(clockMHz))
        {
            points.emplace_back(clockMHz, own);
        }
        for (const auto& clock : clocks)
        {
            Pricing p;
            std::copy(std::begin(clock.scales), std::end(clock.scales), std::begin(p.scales));
            p.baselineW = clock.baselineW;
            p.baselineTemperatureC = clock.baselineTemperatureC;
            p.baselineSlope = clock.baselineSlope;
            p.effectiveClockMHz = clock.mhz;
            p.relativeSd = PositiveFinite(clock.relativeSd) ? clock.relativeSd : relativeSd;
            p.extrapolation = 0.0;
            points.emplace_back(clock.mhz, p);
        }
        std::stable_sort(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const auto nearest = std::min_element(points.cbegin(), points.cend(), [smClockMHz](const auto& a, const auto& b)
            { return std::abs(a.first - smClockMHz) < std::abs(b.first - smClockMHz); });
        if (std::abs(smClockMHz / nearest->first - 1.0) <= ExactClock)
        {
            return nearest->second;
        }

        const auto above = std::find_if(points.cbegin(), points.cend(), [smClockMHz](const auto& p) { return p.first > smClockMHz; });
        if (above != points.cbegin() && above != points.cend())
        {
            const auto& low = *(above - 1);
            const auto& high = *above;
            const double w = (smClockMHz - low.first) / (high.first - low.first);
            Pricing p;
            for (int d = 0; d < 3; ++d)
            {
                p.scales[d] = low.second.scales[d] + w * (high.second.scales[d] - low.second.scales[d]);
            }
            p.baselineW = low.second.baselineW + w * (high.second.baselineW - low.second.baselineW);
            p.baselineTemperatureC = low.second.baselineTemperatureC
                + w * (high.second.baselineTemperatureC - low.second.baselineTemperatureC);
            p.baselineSlope = low.second.baselineSlope + w * (high.second.baselineSlope - low.second.baselineSlope);
            p.effectiveClockMHz = smClockMHz;
            p.relativeSd = low.second.relativeSd + w * (high.second.relativeSd - low.second.relativeSd);
            p.extrapolation = 0.0;
            return p;
        }

        Pricing end = nearest->second;
        end.smPriced = std::abs(smClockMHz / nearest->first - 1.0) <= ClockTolerance;
        end.effectiveClockMHz = smClockMHz;
        end.extrapolation = std::abs(smClockMHz - nearest->first) / nearest->first;
        return end;
    }

    Pricing PriceAt(const double smClockMHz, const double memClockMHz) const
    {
        Pricing p = SmPoint(smClockMHz);
        p.memoryMHz = memoryClockMHz;
        if (std::isnan(memClockMHz) || std::isnan(memoryClockMHz) || std::abs(memClockMHz / memoryClockMHz - 1.0) <= ExactClock)
        {
            return p;
        }
        const double sm = !std::isnan(smClockMHz) && smClockMHz > 0.0 ? smClockMHz : clockMHz;
        const AddedClock* entry = nullptr;
        for (const auto& clock : memoryClocks)
        {
            if (std::abs(memClockMHz / clock.memoryMHz - 1.0) <= ExactClock
                && (entry == nullptr || std::abs(clock.mhz - sm) < std::abs(entry->mhz - sm)))
            {
                entry = &clock;
            }
        }
        p.memoryMHz = NotANumber;
        if (entry == nullptr)
        {
            return p;
        }
        p.memoryMHz = entry->memoryMHz;
        if (std::abs(sm / entry->mhz - 1.0) <= ExactClock)
        {
            std::copy(std::begin(entry->scales), std::end(entry->scales), std::begin(p.scales));
            p.baselineW = entry->baselineW;
            p.baselineTemperatureC = entry->baselineTemperatureC;
            p.baselineSlope = entry->baselineSlope;
            p.effectiveClockMHz = entry->mhz;
            if (PositiveFinite(entry->relativeSd))
            {
                p.relativeSd = entry->relativeSd;
            }
            p.extrapolation = 0.0;
            return p;
        }
        const Pricing at = SmPoint(entry->mhz);
        for (int d = 0; d < 3; ++d)
        {
            p.scales[d] *= entry->scales[d] / at.scales[d];
        }
        p.baselineW += entry->baselineW - (at.baselineW + at.baselineSlope * (entry->baselineTemperatureC - at.baselineTemperatureC));
        if (PositiveFinite(entry->relativeSd))
        {
            p.relativeSd = std::max(p.relativeSd, entry->relativeSd);
        }
        return p;
    }

    double Value(const CounterValues& counters, const std::string& name) const
    {
        auto found = counters.find(name);
        if (found != counters.cend() && !std::isnan(found->second))
        {
            return found->second;
        }
        const auto aliasIt = aliases.find(name);
        if (aliasIt != aliases.cend())
        {
            for (const auto& alias : aliasIt->second)
            {
                found = counters.find(alias);
                if (found != counters.cend() && !std::isnan(found->second))
                {
                    return found->second;
                }
            }
        }
        return NotANumber;
    }

    double Count(const CounterValues& counters, const std::string& name) const
    {
        const double val = Value(counters, name);
        return std::isnan(val) || val < 0.0 ? 0.0 : val;
    }

    std::vector<std::pair<std::string, double>> ComputeEvents(const CounterValues& c, const double kernelS) const
    {
        const double total = Count(c, "smsp__inst_executed.sum");
        const double alu = Count(c, "smsp__inst_executed_pipe_alu.sum");
        const double fma = Count(c, "smsp__inst_executed_pipe_fma.sum");
        const bool separateFp16 = !std::isnan(Value(c, "smsp__inst_executed_pipe_fp16.sum"));
        const double fp16 = Count(c, separateFp16 ? "smsp__inst_executed_pipe_fp16.sum" : "smsp__inst_executed_pipe_fma_type_fp16.sum");
        const double fp64 = Count(c, "smsp__inst_executed_pipe_fp64.sum");
        const double tensor = Count(c, "smsp__inst_executed_pipe_tensor.sum");
        const double tensorHfma2 = Count(c, "smsp__inst_executed_pipe_tensor_op_hmma_type_hfma2.sum");
        const double tensorDmma = Count(c, "smsp__inst_executed_pipe_tensor_op_dmma.sum")
            + Count(c, "smsp__inst_executed_pipe_tensor_subpipe_dmma.sum");
        const double tensorImma = Count(c, "smsp__inst_executed_pipe_tensor_op_imma.sum");
        const double xu = Count(c, "smsp__inst_executed_pipe_xu.sum");
        const double lsu = Count(c, "smsp__inst_executed_pipe_lsu.sum");
        const double tex = Count(c, "smsp__inst_executed_pipe_tex.sum");

        const auto lanes = [this, &c](const std::string& name, const double warpCount)
        {
            const double value = Value(c, name);
            return std::isnan(value) ? warpCount : std::max(value, 0.0) / 32.0;
        };

        const double aluLanes = lanes("sm__thread_inst_executed_pipe_alu_pred_on.sum", alu);
        const double fmaLanes = lanes("sm__thread_inst_executed_pipe_fma_pred_on.sum", fma);
        const double fp16Lanes = lanes(separateFp16 ? "sm__thread_inst_executed_pipe_fp16_pred_on.sum"
            : "sm__thread_inst_executed_pipe_fma_type_fp16_pred_on.sum", fp16);
        const double ldConflicts = Count(c, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum");
        const double stConflicts = Count(c, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum");
        const double atomicMisses = Count(c, "lts__t_requests_srcunit_tex_op_atom_lookup_miss.sum")
            + Count(c, "lts__t_requests_srcunit_tex_op_red_lookup_miss.sum");
        double sharedInst = 0.0;
        double globalInst = 0.0;

        for (const auto& name : lsuShared)
        {
            sharedInst += Count(c, name);
        }
        for (const auto& name : lsuGlobal)
        {
            globalInst += Count(c, name);
        }

        const double threadInst = Value(c, "smsp__thread_inst_executed.sum");
        const double inactive = std::isnan(threadInst) ? 0.0 : std::max(total - std::max(threadInst, 0.0) / 32.0, 0.0);
        const double dramRead = Count(c, "dram__sectors_read.sum");
        const double dramWrite = Count(c, "dram__sectors_write.sum");
        const double l2ReadSectors = Count(c, "lts__t_sectors_srcunit_tex_op_read.sum");
        const double sectorMisses = l2ReadSectors > 0.0 ? std::max(Count(c, "lts__t_requests_srcunit_tex_op_read.sum")
            * std::min(dramRead / l2ReadSectors, 1.0) - Count(c, "lts__t_requests_srcunit_tex_op_read_lookup_miss.sum"), 0.0)
            : 0.0;
        double busyNs = 0.0;
        double rowWalkNs = 0.0;
        const double ns = kernelS * 1e9;

        if (ns > 0.0)
        {
            const double rate = (dramRead + dramWrite) * 32.0 / ns;
            busyNs = ns * -std::expm1(-rate / busyScaleGbs);
            if (dramRead > 0.0)
            {
                const double share = std::min(sectorMisses / dramRead / RowWalkShare, 1.0);
                rowWalkNs = ns * share * -std::expm1(-dramRead * 32.0 / ns / RowWalkScaleGbs);
            }
        }

        return {
            {"inst alu", aluLanes},
            {"inst fma (fp32, imad)", separateFp16 ? fmaLanes : std::max(fmaLanes - fp16Lanes, 0.0)},
            {"inst fp16", fp16Lanes + tensorHfma2},
            {"inst fp64", fp64 + tensorDmma},
            {"inst tensor", std::max(tensor - tensorHfma2 - tensorDmma - tensorImma, 0.0)},
            {"inst tensor imma", tensorImma},
            {"inst xu (mufu)", xu},
            {"inst lsu shared", sharedInst},
            {"inst lsu global", globalInst},
            {"inst lsu other", std::max(lsu - sharedInst - globalInst, 0.0)},
            {"inst tex", tex},
            {"inst other", std::max(total - alu - fma - fp64 - tensor - xu - lsu - tex - (separateFp16 ? fp16 : 0.0), 0.0)},
            {"inst inactive lanes", inactive},
            {"L1 sector", Count(c, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
                + Count(c, "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum")
                + Count(c, "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum")
                + Count(c, "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")},
            {"L1 read wavefront", Count(c, "l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read.sum")},
            {"L1 tex sector", Count(c, "l1tex__t_sectors_pipe_tex_mem_texture.sum")},
            {"L2 read sector", Count(c, "lts__t_sectors_srcunit_tex_op_read.sum")},
            {"L2 write sector", Count(c, "lts__t_sectors_srcunit_tex_op_write.sum")},
            {"L2 read request", Count(c, "lts__t_requests_srcunit_tex_op_read.sum")},
            {"L2 write request", Count(c, "lts__t_requests_srcunit_tex_op_write.sum")},
            {"L2 read miss request", Count(c, "lts__t_requests_srcunit_tex_op_read_lookup_miss.sum") + atomicMisses},
            {"L2 sector miss request", sectorMisses},
            {"L2 partial write miss request", std::max(Count(c, "lts__t_requests_srcunit_tex_op_write_lookup_miss.sum")
                + atomicMisses - dramWrite / 4.0, 0.0)},
            {"DRAM read sector", dramRead},
            {"DRAM write sector", dramWrite},
            {"L2 atom sector", Count(c, "lts__t_sectors_srcunit_tex_op_atom.sum")},
            {"L2 red sector", Count(c, "lts__t_sectors_srcunit_tex_op_red.sum")},
            {"shared ld wavefront", std::max(Count(c, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum") - ldConflicts, 0.0)},
            {"shared st wavefront", std::max(Count(c, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum") - stConflicts, 0.0)},
            {"shared ld conflict", ldConflicts},
            {"shared st conflict", stConflicts},
            {"shared atom wavefront", Count(c, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_atom.sum")},
            {"const request", Count(c, "idc__requests.sum")},
            {"const L1 miss", Count(c, "idc__requests_lookup_miss_tag_miss.sum")},
            {"DRAM busy ns", busyNs},
            {"DRAM row walk ns", rowWalkNs},
        };
    }

    double IdlePowerWImpl() const
    {
        if (!std::isnan(idleW))
        {
            return idleW;
        }
        if (std::isnan(contextIdleW))
        {
            throw KttException(sourceLabel + ": no idle power in the model file");
        }
        return contextIdleW;
    }

    double BaselineWImpl(const double temperatureC, const double smClockMHz, const double memClockMHz) const
    {
        const Pricing p = PriceAt(smClockMHz, memClockMHz);
        return std::isnan(temperatureC) ? p.baselineW : p.baselineW + p.baselineSlope * (temperatureC - p.baselineTemperatureC);
    }

    double BetweenKernelsSdImpl() const
    {
        return std::isnan(betweenKernelsSd) ? relativeSd : betweenKernelsSd;
    }

    double IndependentSd(const EnergyPrediction& prediction, const EnergyPrediction& other) const
    {
        double rel = PositiveFinite(prediction.relativeSd) ? prediction.relativeSd : relativeSd;
        if (prediction.clamped)
        {
            return prediction.dynamicSdJ;
        }
        if (prediction.group != other.group)
        {
            const auto scaled = kernelScales.find(prediction.group);
            const double bias = scaled == kernelScales.cend() ? BetweenKernelsSdImpl()
                : std::hypot(rel / std::sqrt(static_cast<double>(scaled->second.second)), EnergyModel::ScaleRunSd);
            rel = std::hypot(rel, bias);
        }
        const auto [clkDiff, memDiff] = OperatingPointDiff(prediction, other);
        double sep = 0.0;
        if (memDiff)
        {
            sep = 1.0;
        }
        else if (clkDiff)
        {
            sep = std::min(std::abs(EffectiveClockOf(prediction) - EffectiveClockOf(other)) / InterClockSpanMHz, 1.0);
        }
        if (sep > 0.0)
        {
            rel = std::hypot(rel, (InterClockSd / std::sqrt(2.0)) * sep);
        }
        const double unclamped = (prediction.clampedDynamicSdJ > 0.0 || prediction.unclampedDynamicJ > 0.0)
            ? prediction.unclampedDynamicJ : prediction.dynamicJ;
        return std::hypot(rel * unclamped, prediction.clampedDynamicSdJ);
    }
};

EnergyModel::EnergyModel() :
    m_Impl(std::make_unique<Impl>())
{}

EnergyModel::EnergyModel(const std::string& filePath) :
    m_Impl(std::make_unique<Impl>())
{
    *this = LoadFromFile(filePath);
}

EnergyModel::EnergyModel(const EnergyModel& other) :
    m_Impl(other.m_Impl ? std::make_unique<Impl>(*other.m_Impl) : std::make_unique<Impl>())
{}

EnergyModel::EnergyModel(EnergyModel&& other) noexcept = default;
EnergyModel::~EnergyModel() = default;

EnergyModel& EnergyModel::operator=(const EnergyModel& other)
{
    if (this != &other)
    {
        m_Impl = other.m_Impl ? std::make_unique<Impl>(*other.m_Impl) : std::make_unique<Impl>();
    }
    return *this;
}

EnergyModel& EnergyModel::operator=(EnergyModel&& other) noexcept = default;

EnergyModel EnergyModel::LoadFromFile(const std::string& filePath)
{
    std::ifstream input(filePath);
    if (!input)
    {
        throw KttException("Unable to open the model file " + filePath);
    }

    nlohmann::json root;
    try
    {
        input >> root;
    }
    catch (const nlohmann::json::exception& error)
    {
        throw KttException(filePath + ": not JSON (" + error.what() + ")");
    }

    EnergyModel model;
    model.m_Impl->InitFromJson(root, filePath);
    return model;
}

EnergyModel EnergyModel::LoadFromJsonString(const std::string& jsonText, const std::string& sourceLabel)
{
    nlohmann::json root;
    try
    {
        root = nlohmann::json::parse(jsonText);
    }
    catch (const nlohmann::json::exception& error)
    {
        throw KttException(sourceLabel + ": not JSON (" + error.what() + ")");
    }

    EnergyModel model;
    model.m_Impl->InitFromJson(root, sourceLabel);
    return model;
}

bool EnergyModel::IsValid() const
{
    return m_Impl && m_Impl->valid;
}

const std::string& EnergyModel::DeviceName() const
{
    m_Impl->RequireValid();
    return m_Impl->device;
}

double EnergyModel::ClockMHz() const
{
    m_Impl->RequireValid();
    return m_Impl->clockMHz;
}

std::string EnergyModel::GetPowerProfilesJson() const
{
    m_Impl->RequireValid();
    return m_Impl->powerProfiles.is_null() ? std::string() : m_Impl->powerProfiles.dump();
}

std::vector<double> EnergyModel::AddedClocksMHz() const
{
    m_Impl->RequireValid();
    std::vector<double> clocks;
    for (const auto& clock : m_Impl->clocks)
    {
        clocks.push_back(clock.mhz);
    }
    std::sort(clocks.begin(), clocks.end());
    return clocks;
}

double EnergyModel::PricedClockMHz(const double smClockMHz) const
{
    m_Impl->RequireValid();
    const auto* clock = m_Impl->ClockFor(smClockMHz);
    return clock != nullptr ? clock->mhz : m_Impl->clockMHz;
}

bool EnergyModel::PricesClock(const double smClockMHz) const
{
    m_Impl->RequireValid();
    return smClockMHz > 0.0 && (m_Impl->ClockFor(smClockMHz) != nullptr
        || (!std::isnan(m_Impl->clockMHz) && std::abs(smClockMHz / m_Impl->clockMHz - 1.0) <= ClockTolerance));
}

double EnergyModel::MemoryClockMHz() const
{
    m_Impl->RequireValid();
    return m_Impl->memoryClockMHz;
}

std::vector<double> EnergyModel::AddedMemoryClocksMHz() const
{
    m_Impl->RequireValid();
    std::vector<double> clocks;
    for (const auto& clock : m_Impl->memoryClocks)
    {
        if (std::find(clocks.cbegin(), clocks.cend(), clock.memoryMHz) == clocks.cend())
        {
            clocks.push_back(clock.memoryMHz);
        }
    }
    std::sort(clocks.begin(), clocks.end());
    return clocks;
}

bool EnergyModel::PricesMemoryClock(const double memClockMHz) const
{
    m_Impl->RequireValid();
    if (!(memClockMHz > 0.0) || std::isnan(m_Impl->memoryClockMHz)
        || std::abs(memClockMHz / m_Impl->memoryClockMHz - 1.0) <= ExactClock)
    {
        return true;
    }
    return std::any_of(m_Impl->memoryClocks.cbegin(), m_Impl->memoryClocks.cend(), [memClockMHz](const Impl::AddedClock& c)
        { return std::abs(memClockMHz / c.memoryMHz - 1.0) <= ExactClock; });
}

double EnergyModel::RelativeSd() const
{
    m_Impl->RequireValid();
    return m_Impl->relativeSd;
}

double EnergyModel::KernelCorrection() const
{
    m_Impl->RequireValid();
    return m_Impl->kernelCorrection;
}

void EnergyModel::SetPowerLimitW(const double watts)
{
    m_Impl->RequireValid();
    m_Impl->powerLimitW = watts;
}

double EnergyModel::PowerLimitW() const
{
    m_Impl->RequireValid();
    return m_Impl->powerLimitW;
}

double EnergyModel::FilePowerLimitW() const
{
    m_Impl->RequireValid();
    return m_Impl->filePowerLimitW;
}

void EnergyModel::SetAccounting(const EnergyAccounting accounting, const double idleW)
{
    m_Impl->RequireValid();
    m_Impl->accounting = accounting;
    m_Impl->idleW = idleW;
}

EnergyAccounting EnergyModel::Accounting() const
{
    m_Impl->RequireValid();
    return m_Impl->accounting;
}

double EnergyModel::IdlePowerW() const
{
    m_Impl->RequireValid();
    return m_Impl->IdlePowerWImpl();
}

std::vector<std::string> EnergyModel::Counters() const
{
    m_Impl->RequireValid();
    std::vector<std::string> names = m_Impl->required;
    for (const auto& group : m_Impl->groups)
    {
        names.push_back(group.second);
    }
    for (const auto* list : {&m_Impl->lsuShared, &m_Impl->lsuGlobal, &m_Impl->optional})
    {
        names.insert(names.end(), list->cbegin(), list->cend());
    }

    const size_t own = names.size();
    for (size_t i = 0; i < own; ++i)
    {
        const auto aliasIt = m_Impl->aliases.find(names[i]);
        if (aliasIt != m_Impl->aliases.cend())
        {
            names.insert(names.end(), aliasIt->second.cbegin(), aliasIt->second.cend());
        }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

std::vector<std::string> EnergyModel::MissingCounters(const CounterValues& counters) const
{
    m_Impl->RequireValid();
    std::vector<std::string> missing;
    for (const auto& name : m_Impl->required)
    {
        if (std::isnan(m_Impl->Value(counters, name)))
        {
            missing.push_back(name);
        }
    }
    return missing;
}

double EnergyModel::BaselineW(const double temperatureC, const double smClockMHz, const double memoryClockMHz) const
{
    m_Impl->RequireValid();
    return m_Impl->BaselineWImpl(temperatureC, smClockMHz, memoryClockMHz);
}

std::vector<std::pair<std::string, double>> EnergyModel::Events(const CounterValues& counters, const double kernelS) const
{
    m_Impl->RequireValid();
    return m_Impl->ComputeEvents(counters, kernelS);
}

EnergyPrediction EnergyModel::Predict(const CounterValues& input, const double kernelS, const double temperatureC,
    const double smClockMHz, const bool strict, const std::string& group, const double memoryClockMHz,
    const double powerLimitW) const
{
    m_Impl->RequireValid();
    if (!(kernelS > 0.0) || std::isinf(kernelS))
    {
        throw KttException("EnergyModel::Predict: the kernel's time must be positive and finite");
    }

    EnergyPrediction prediction;
    prediction.kernelS = kernelS;
    prediction.group = group;

    CounterValues counters = input;
    std::vector<std::string> negative;
    std::vector<std::string> infinite;

    for (const auto& name : Counters())
    {
        const auto found = counters.find(name);
        if (found != counters.end() && (found->second < 0.0 || std::isinf(found->second)))
        {
            (std::isinf(found->second) ? infinite : negative).push_back(name);
        }
    }

    if (!infinite.empty() && strict)
    {
        std::string text = "counter values that are not finite:";
        for (const auto& name : infinite)
        {
            text += " " + name + " = " + ValueText(counters.at(name));
        }
        throw KttException(text);
    }

    if (!negative.empty() || !infinite.empty())
    {
        std::string text = "counter values that are negative or not finite count as 0:";
        for (const auto* list : {&negative, &infinite})
        {
            for (const auto& name : *list)
            {
                text += " " + name + " = " + ValueText(counters.at(name));
                counters[name] = 0.0;
            }
        }
        prediction.warnings.push_back(text);
    }

    const std::vector<std::string> missing = MissingCounters(counters);
    if (!missing.empty())
    {
        std::string text = "counters the model needs are missing:";
        for (const auto& name : missing)
        {
            text += " " + name;
        }
        if (strict)
        {
            throw KttException(text);
        }
        prediction.warnings.push_back(text + "; their events count as 0");
    }

    for (const auto& [groupName, groupColumn] : m_Impl->groups)
    {
        if (std::isnan(m_Impl->Value(counters, groupColumn)))
        {
            const std::string text = "the model was fitted with the " + groupName + ", which these counters do not have";
            if (strict)
            {
                throw KttException(text);
            }
            prediction.warnings.push_back(text);
        }
    }

    prediction.events = m_Impl->ComputeEvents(counters, kernelS);
    const double instructions = m_Impl->Count(counters, "smsp__inst_executed.sum");
    const auto scaleEntry = m_Impl->kernelScales.find(group);
    const double scale = scaleEntry != m_Impl->kernelScales.cend() ? scaleEntry->second.first : 1.0;
    const auto* clock = m_Impl->ClockFor(smClockMHz);
    const double pricedClockMHz = clock != nullptr ? clock->mhz : m_Impl->clockMHz;
    const auto pricing = m_Impl->PriceAt(smClockMHz, memoryClockMHz);

    for (size_t i = 0; i < prediction.events.size(); ++i)
    {
        const auto& [name, count] = prediction.events[i];
        const double pj = m_Impl->energies[i].second * pricing.scales[ClockDomain(name)] / m_Impl->kernelCorrection;
        const double partJ = count * pj * 1e-12 * scale;
        prediction.unscaledDynamicJ += count * pj * 1e-12;
        prediction.dynamicJ += partJ;
        const int subIdx = SubsystemIndex(name);
        if (subIdx >= 0)
        {
            prediction.subsystemJ[static_cast<size_t>(subIdx)] += partJ;
        }

        if (count > 0.0 && std::find(m_Impl->unpriced.cbegin(), m_Impl->unpriced.cend(), name) != m_Impl->unpriced.cend())
        {
            if (name.rfind("inst", 0) != 0)
            {
                prediction.warnings.push_back(name + " occurs, but no probe priced it (counts as free)");
            }
            else if (instructions > 0.0 && count / instructions >= UnpricedShare)
            {
                prediction.warnings.push_back(name + ": " + Percent(count / instructions)
                    + " % of the warp instructions, but no probe priced it (counts as free)");
            }
        }
    }

    const double systemMemory = m_Impl->Count(counters, "lts__t_sectors_aperture_sysmem.sum");
    const double l2Sectors = m_Impl->Count(counters, "lts__t_sectors_op_read.sum") + m_Impl->Count(counters, "lts__t_sectors_op_write.sum");
    if (l2Sectors > 0.0 && systemMemory > SystemMemoryShare * l2Sectors && systemMemory > SystemMemorySectors
        && !(systemMemory <= SystemMemoryRate * kernelS))
    {
        prediction.warnings.push_back(Percent(systemMemory / l2Sectors) + " % of the L2 sectors are system memory (managed "
            "memory on the host, zero-copy, C2C): no event prices that traffic");
    }

    if (!std::isnan(memoryClockMHz) && !std::isnan(m_Impl->memoryClockMHz) && std::isnan(pricing.memoryMHz))
    {
        std::string known;
        for (const double mhz : AddedMemoryClocksMHz())
        {
            known += (known.empty() ? "" : ", ") + std::to_string(std::lround(mhz));
        }
        prediction.warnings.push_back("memory clock " + std::to_string(std::lround(memoryClockMHz)) + " MHz has no entry in the "
            "model (calibrated at " + std::to_string(std::lround(m_Impl->memoryClockMHz)) + " MHz; added: "
            + (known.empty() ? std::string("none") : known) + "): priced at the calibration memory clock");
    }
    if (!std::isnan(smClockMHz) && !std::isnan(m_Impl->clockMHz) && !pricing.smPriced)
    {
        std::string added;
        for (const double mhz : AddedClocksMHz())
        {
            added += (added.empty() ? " (added clocks: " : ", ") + std::to_string(std::lround(mhz));
        }
        prediction.warnings.push_back("SM clock " + std::to_string(std::lround(smClockMHz)) + " MHz, model calibrated at "
            + std::to_string(std::lround(m_Impl->clockMHz)) + " MHz" + (added.empty() ? "" : added + " MHz)")
            + ": the prediction is only good for ranking");
    }

    prediction.pricedClockMHz = pricedClockMHz;
    prediction.effectiveClockMHz = pricing.effectiveClockMHz;
    prediction.clockPriced = pricing.smPriced;
    prediction.pricedMemoryClockMHz = pricing.memoryMHz;
    prediction.temperatureKnown = !std::isnan(temperatureC);
    const double awakeJ = BaselineW(temperatureC, smClockMHz, memoryClockMHz) * kernelS;
    double baselineSd = m_Impl->baselineSdW * kernelS;
    if (std::isnan(temperatureC))
    {
        baselineSd = std::hypot(baselineSd, m_Impl->unknownTemperatureSdW * kernelS);
    }
    const double singleBaselineSd = std::hypot(baselineSd, m_Impl->baselineBetweenRunSdW * kernelS);

    double cmin = m_Impl->Value(counters, "sm_clock_min_mhz");
    if (std::isnan(cmin))
    {
        cmin = m_Impl->Value(counters, "trace_sm_clock_min_mhz");
    }
    double cmax = m_Impl->Value(counters, "sm_clock_max_mhz");
    if (std::isnan(cmax))
    {
        cmax = m_Impl->Value(counters, "trace_sm_clock_max_mhz");
    }
    double wander = 0.0;
    if (!std::isnan(cmin) && !std::isnan(cmax) && cmin > 0.0 && cmax > cmin)
    {
        const double cmean = !std::isnan(smClockMHz) && smClockMHz > 0.0 ? smClockMHz : 0.5 * (cmin + cmax);
        if (cmean > 0.0)
        {
            wander = (cmax - cmin) / cmean;
        }
    }
    double relative = PositiveFinite(pricing.relativeSd) ? pricing.relativeSd : m_Impl->relativeSd;
    if (pricing.extrapolation > 0.0)
    {
        relative = std::hypot(relative, ExtrapolationSdPerFrac * pricing.extrapolation);
    }
    if (wander > WanderThreshold)
    {
        relative = std::hypot(relative, WanderSdPerFrac * wander);
    }
    prediction.relativeSd = relative;
    prediction.dynamicSdJ = relative * prediction.dynamicJ;
    prediction.unclampedDynamicJ = prediction.dynamicJ;
    prediction.clampedDynamicSdJ = 0.0;

    const double limitW = !(powerLimitW > 0.0) ? m_Impl->powerLimitW
        : std::isnan(m_Impl->powerLimitW) ? powerLimitW : std::min(m_Impl->powerLimitW, powerLimitW);
    if (!std::isnan(limitW) && awakeJ + prediction.dynamicJ > limitW * kernelS)
    {
        prediction.warnings.push_back("predicted power " + std::to_string(std::lround((awakeJ + prediction.dynamicJ) / kernelS))
            + " W is above the GPU's limit of " + std::to_string(std::lround(limitW))
            + " W: the GPU will lower its clock; energy taken as the limit times the time");
        prediction.dynamicJ = std::max(limitW * kernelS - awakeJ, 0.0);
        const double wanderSd = wander > WanderThreshold ? WanderSdPerFrac * wander : 0.0;
        const double clampedRel = std::hypot(LimitRelativeSd, std::hypot(ExtrapolationSdPerFrac * pricing.extrapolation, wanderSd));
        prediction.dynamicSdJ = clampedRel * limitW * kernelS;
        prediction.clamped = true;
        prediction.unclampedDynamicJ = 0.0;
        prediction.clampedDynamicSdJ = prediction.dynamicSdJ;
    }

    const double subtract = m_Impl->accounting == EnergyAccounting::Awake ? 0.0
        : m_Impl->accounting == EnergyAccounting::AboveIdle ? IdlePowerW() * kernelS : awakeJ;
    prediction.baselineWeight = (prediction.clamped ? 0.0 : 1.0) - (m_Impl->accounting == EnergyAccounting::Dynamic ? 1.0 : 0.0);
    prediction.baselineJ = awakeJ - subtract;
    prediction.energyJ = prediction.baselineJ + prediction.dynamicJ;
    prediction.sdJ = std::hypot(prediction.dynamicSdJ, prediction.baselineWeight * singleBaselineSd);
    return prediction;
}

EnergyPrediction EnergyModel::PredictComputation(const std::vector<ComputationLaunch>& launches, const double wallS,
    const double temperatureC, const double smClockMHz, const double gapBelowBaselineW, const bool strict,
    const std::string& group, const double memoryClockMHz, const double powerLimitW, const double gapSdW) const
{
    m_Impl->RequireValid();
    if (launches.empty())
    {
        throw KttException("EnergyModel::PredictComputation: no launches");
    }

    EnergyPrediction total;
    total.group = group;
    double clampedS = 0.0;
    double weightedRelSd = 0.0;
    double unclampedDynSum = 0.0;
    double dominantEnergy = -1.0;

    for (const auto& launch : launches)
    {
        const double launchSm = !std::isnan(launch.smClockMHz) && launch.smClockMHz > 0.0 ? launch.smClockMHz : smClockMHz;
        const double launchMem = !std::isnan(launch.memoryClockMHz) && launch.memoryClockMHz > 0.0 ? launch.memoryClockMHz : memoryClockMHz;
        const EnergyPrediction p = Predict(launch.counters, launch.kernelS, temperatureC, launchSm, strict, group,
            launchMem, powerLimitW);
        const double count = launch.count;
        const double launchEnergy = count * p.energyJ;
        total.dynamicJ += count * p.dynamicJ;
        total.unscaledDynamicJ += count * p.unscaledDynamicJ;
        total.dynamicSdJ += count * p.dynamicSdJ;
        total.baselineJ += count * p.baselineJ;
        total.busyS += count * launch.kernelS;
        clampedS += p.clamped ? count * launch.kernelS : 0.0;
        total.clampedDynamicSdJ += count * p.clampedDynamicSdJ;
        total.unclampedDynamicJ += count * p.unclampedDynamicJ;
        for (size_t k = 0; k < total.subsystemJ.size(); ++k)
        {
            total.subsystemJ[k] += count * p.subsystemJ[k];
        }
        if (!p.clamped)
        {
            weightedRelSd += count * p.dynamicJ * p.relativeSd;
            unclampedDynSum += count * p.dynamicJ;
        }
        if (launchEnergy > dominantEnergy)
        {
            dominantEnergy = launchEnergy;
            total.pricedClockMHz = p.pricedClockMHz;
            total.effectiveClockMHz = p.effectiveClockMHz;
            total.pricedMemoryClockMHz = p.pricedMemoryClockMHz;
        }
        total.temperatureKnown = p.temperatureKnown;
        total.clockPriced = total.clockPriced && p.clockPriced;
        total.launchJ.emplace_back(launch.name, launchEnergy);

        if (total.events.empty())
        {
            total.events = p.events;
            for (auto& event : total.events)
            {
                event.second *= count;
            }
        }
        else
        {
            for (size_t i = 0; i < p.events.size() && i < total.events.size(); ++i)
            {
                total.events[i].second += count * p.events[i].second;
            }
        }
        for (const auto& warning : p.warnings)
        {
            if (std::find(total.warnings.cbegin(), total.warnings.cend(), warning) == total.warnings.cend())
            {
                total.warnings.push_back(warning);
            }
        }
    }

    if (wallS < total.busyS * (1.0 - ClockTolerance))
    {
        total.warnings.push_back("the computation's wall time is shorter than its kernels' time: the time between its "
            "launches is taken as 0");
    }
    const double gapS = std::max(wallS - total.busyS, 0.0);
    const double gapW = BaselineW(temperatureC, smClockMHz, memoryClockMHz)
        - (std::isnan(gapBelowBaselineW) ? 0.0 : gapBelowBaselineW);
    total.gapJ = m_Impl->accounting == EnergyAccounting::Awake ? gapW * gapS
        : m_Impl->accounting == EnergyAccounting::AboveIdle ? std::max(gapW - IdlePowerW(), 0.0) * gapS : 0.0;
    total.baselineJ += total.gapJ;
    total.kernelS = std::max(wallS, total.busyS);
    total.clamped = total.busyS > 0.0 && clampedS >= total.busyS * (1.0 - 1e-12);
    total.baselineWeight = m_Impl->accounting == EnergyAccounting::Dynamic ? 0.0
        : (total.kernelS > 0.0 ? std::max(total.kernelS - clampedS, 0.0) / total.kernelS : 1.0);
    total.relativeSd = unclampedDynSum > 0.0 ? weightedRelSd / unclampedDynSum : m_Impl->relativeSd;

    const double effectiveGapSdW = m_Impl->accounting == EnergyAccounting::Dynamic ? 0.0
        : !std::isnan(gapSdW) ? gapSdW : (std::isnan(gapBelowBaselineW) || gapBelowBaselineW == 0.0 ? UnmeasuredGapSdW : 0.0);
    total.gapSdJ = effectiveGapSdW * gapS;

    double baselineSd = m_Impl->baselineSdW * total.kernelS;
    if (std::isnan(temperatureC))
    {
        baselineSd = std::hypot(baselineSd, m_Impl->unknownTemperatureSdW * total.kernelS);
    }
    const double singleBaselineSd = std::hypot(baselineSd, m_Impl->baselineBetweenRunSdW * total.kernelS);
    total.energyJ = total.baselineJ + total.dynamicJ;
    total.sdJ = std::hypot(total.dynamicSdJ, std::hypot(total.baselineWeight * singleBaselineSd, total.gapSdJ));
    return total;
}

double EnergyModel::BetweenKernelsSd() const
{
    m_Impl->RequireValid();
    return m_Impl->BetweenKernelsSdImpl();
}

double EnergyModel::BaselineSdW() const
{
    m_Impl->RequireValid();
    return std::hypot(m_Impl->baselineSdW, m_Impl->unknownTemperatureSdW);
}

double EnergyModel::KernelScale(const std::string& group, const std::vector<EnergyPrediction>& predictions,
    const std::vector<double>& measuredDynamicJ, const size_t minimum)
{
    m_Impl->RequireValid();
    double sumLogAll = 0.0;
    size_t countAll = 0;
    double sumLogHigh = 0.0;
    size_t countHigh = 0;
    for (size_t i = 0; i < predictions.size() && i < measuredDynamicJ.size(); ++i)
    {
        const double p = predictions[i].unscaledDynamicJ;
        const double m = measuredDynamicJ[i];
        if (p > 0.0 && m > 0.0)
        {
            const double lr = std::log(m / p);
            sumLogAll += lr;
            ++countAll;
            const double totalE = predictions[i].baselineJ + p;
            if (!(totalE > 0.0) || p >= KernelScaleMinDynamicShare * totalE)
            {
                sumLogHigh += lr;
                ++countHigh;
            }
        }
    }
    const bool useHigh = countHigh >= minimum && countHigh > 0;
    const size_t count = useHigh ? countHigh : countAll;
    const double sumLog = useHigh ? sumLogHigh : sumLogAll;
    if (count < minimum || count == 0)
    {
        return NotANumber;
    }
    m_Impl->kernelScales[group] = {std::exp(sumLog / static_cast<double>(count)), count};
    return m_Impl->kernelScales[group].first;
}

double EnergyModel::PairSd(const EnergyPrediction& a, const EnergyPrediction& b, const double scaleA, const double scaleB) const
{
    m_Impl->RequireValid();
    const bool unknown = !(a.temperatureKnown && b.temperatureKnown);
    const double baselineSd = std::hypot(m_Impl->baselineSdW, unknown ? m_Impl->unknownTemperatureSdW : 0.0);
    const double ta = a.baselineWeight * a.kernelS * scaleA;
    const double tb = b.baselineWeight * b.kernelS * scaleB;
    const auto [clkDiff, memDiff] = OperatingPointDiff(a, b);
    const bool apart = clkDiff || memDiff;
    double baselineTerm = 0.0;
    if (apart)
    {
        const double apartBase = std::hypot(baselineSd, m_Impl->baselineBetweenRunSdW);
        baselineTerm = std::pow(apartBase * ta, 2) + std::pow(apartBase * tb, 2);
    }
    else
    {
        baselineTerm = std::pow(baselineSd * (ta - tb), 2);
    }
    const double ia = m_Impl->IndependentSd(a, b) * scaleA;
    const double ib = m_Impl->IndependentSd(b, a) * scaleB;
    double rho = 0.0;
    if (!apart && a.group == b.group && !a.clamped && !b.clamped)
    {
        double na = 0.0;
        double nb = 0.0;
        double dot = 0.0;
        for (size_t k = 0; k < a.subsystemJ.size(); ++k)
        {
            na += a.subsystemJ[k] * a.subsystemJ[k];
            nb += b.subsystemJ[k] * b.subsystemJ[k];
            dot += a.subsystemJ[k] * b.subsystemJ[k];
        }
        if (na > 0.0 && nb > 0.0)
        {
            const double cosSim = std::max(0.0, std::min(1.0, dot / (std::sqrt(na) * std::sqrt(nb))));
            rho = SubsystemCorrMax * cosSim;
        }
    }
    const double dynTerm = std::max(ia * ia + ib * ib - 2.0 * rho * ia * ib, 0.0);
    const double gapTerm = std::pow(a.gapSdJ * scaleA, 2) + std::pow(b.gapSdJ * scaleB, 2);
    return std::sqrt(dynTerm + baselineTerm + gapTerm);
}

EnergyRecommendation EnergyModel::Recommend(const std::vector<EnergyPrediction>& predictions, const EnergyObjective objective,
    const double z, const double maxSlowdown, const double maxEnergyIncrease, const double slackZ) const
{
    m_Impl->RequireValid();
    if (predictions.empty())
    {
        throw KttException("EnergyModel::Recommend: no predictions");
    }

    if (objective == EnergyObjective::BoundedSlowdown)
    {
        if (std::isnan(maxSlowdown) || maxSlowdown < 0.0)
        {
            throw KttException("EnergyModel::Recommend: BoundedSlowdown requires non-negative maxSlowdown");
        }
        return Recommend(predictions, EnergyObjective::Energy, z, maxSlowdown, maxEnergyIncrease, slackZ);
    }
    if (objective == EnergyObjective::BoundedEnergyIncrease)
    {
        if (std::isnan(maxEnergyIncrease) || maxEnergyIncrease < 0.0)
        {
            throw KttException("EnergyModel::Recommend: BoundedEnergyIncrease requires non-negative maxEnergyIncrease");
        }
        return Recommend(predictions, EnergyObjective::Time, z, maxSlowdown, maxEnergyIncrease, slackZ);
    }
    if (objective == EnergyObjective::Pareto)
    {
        const auto front = ParetoFront(predictions);
        if (front.empty())
        {
            throw KttException("EnergyModel::Recommend: empty Pareto front");
        }
        const auto edpRec = Recommend(predictions, EnergyObjective::Edp, z, maxSlowdown, maxEnergyIncrease, slackZ);
        EnergyRecommendation result;
        result.values.resize(predictions.size(), NotANumber);
        for (size_t i = 0; i < predictions.size(); ++i)
        {
            result.values[i] = predictions[i].energyJ;
        }
        result.index = edpRec.index;
        result.contenders = ParetoContenders(*this, predictions, front, z);
        return result;
    }

    double fastest = predictions[0].kernelS;
    size_t cheapestIdx = 0;
    for (size_t i = 0; i < predictions.size(); ++i)
    {
        fastest = std::min(fastest, predictions[i].kernelS);
        if (predictions[i].energyJ < predictions[cheapestIdx].energyJ)
        {
            cheapestIdx = i;
        }
    }
    const auto& cheapestPred = predictions[cheapestIdx];
    const double cheapest = cheapestPred.energyJ;

    EnergyRecommendation result;
    result.values.assign(predictions.size(), NotANumber);
    size_t byTime = 0;
    size_t byEnergy = 0;
    bool any = false;

    for (size_t i = 0; i < predictions.size(); ++i)
    {
        const auto& p = predictions[i];
        const bool timeOk = std::isnan(maxSlowdown) || p.kernelS <= fastest * (1.0 + maxSlowdown);
        const bool energyOk = std::isnan(maxEnergyIncrease) || (slackZ > 0.0
            ? p.energyJ <= cheapest * (1.0 + maxEnergyIncrease) + slackZ * PairSd(p, cheapestPred)
            : p.energyJ <= cheapest * (1.0 + maxEnergyIncrease));
        byTime += timeOk ? 1 : 0;
        byEnergy += energyOk ? 1 : 0;

        if (timeOk && energyOk)
        {
            result.values[i] = ObjectiveValue(p, objective);
            if (!any || result.values[i] < result.values[result.index])
            {
                result.index = i;
                any = true;
            }
        }
    }

    if (!any)
    {
        throw KttException("no configuration is admissible: the slowdown limit admits " + std::to_string(byTime)
            + " of " + std::to_string(predictions.size()) + ", the energy-increase limit " + std::to_string(byEnergy)
            + ", and none is in both");
    }
    if (objective == EnergyObjective::Time)
    {
        return result;
    }

    const auto& best = predictions[result.index];
    const double scaleBest = ObjectiveScale(best, objective);
    for (size_t i = 0; i < predictions.size(); ++i)
    {
        if (i == result.index || std::isnan(result.values[i]))
        {
            continue;
        }
        const auto& p = predictions[i];
        if (result.values[i] - result.values[result.index] <= z * PairSd(p, best, ObjectiveScale(p, objective), scaleBest))
        {
            result.contenders.push_back(i);
        }
    }

    std::sort(result.contenders.begin(), result.contenders.end(), [&result](const size_t a, const size_t b)
        { return result.values[a] < result.values[b]; });
    return result;
}

EnergyRecommendation EnergyModel::Recommend(const std::vector<EnergyPrediction>& predictions,
    const EnergyTradeoffPolicy& policy) const
{
    return Recommend(predictions, policy.objective, policy.z, policy.maxSlowdown, policy.maxEnergyIncrease, policy.slackZ);
}

double ObjectiveValue(const EnergyPrediction& prediction, const EnergyObjective objective)
{
    return objective == EnergyObjective::Time ? prediction.kernelS
        : prediction.energyJ * ObjectiveScale(prediction, objective);
}

double ObjectiveScale(const EnergyPrediction& prediction, const EnergyObjective objective)
{
    switch (objective)
    {
    case EnergyObjective::Energy:
    case EnergyObjective::Pareto:
    case EnergyObjective::BoundedSlowdown:
        return 1.0;
    case EnergyObjective::Edp:
        return prediction.kernelS;
    case EnergyObjective::Ed2p:
        return prediction.kernelS * prediction.kernelS;
    case EnergyObjective::Time:
    case EnergyObjective::BoundedEnergyIncrease:
        return 0.0;
    }
    return 1.0;
}

std::vector<size_t> ParetoFront(const std::vector<EnergyPrediction>& predictions)
{
    std::vector<size_t> order(predictions.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&predictions](const size_t a, const size_t b)
    {
        return predictions[a].kernelS != predictions[b].kernelS ? predictions[a].kernelS < predictions[b].kernelS
            : predictions[a].energyJ < predictions[b].energyJ;
    });

    std::vector<size_t> front;
    for (const size_t i : order)
    {
        if (front.empty() || predictions[i].energyJ < predictions[front.back()].energyJ)
        {
            front.push_back(i);
        }
    }
    return front;
}

std::vector<size_t> ParetoSteps(const EnergyModel& model, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& front, const double z)
{
    std::vector<size_t> steps;
    for (const size_t i : front)
    {
        if (steps.empty() || predictions[steps.back()].energyJ - predictions[i].energyJ
            > z * model.PairSd(predictions[i], predictions[steps.back()]))
        {
            steps.push_back(i);
        }
    }
    return steps;
}

std::vector<size_t> ParetoContenders(const EnergyModel& model, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& front, const double z)
{
    std::vector<bool> inFront(predictions.size(), false);
    for (const size_t f : front)
    {
        inFront[f] = true;
    }
    std::vector<size_t> contenders;
    for (size_t i = 0; i < predictions.size(); ++i)
    {
        if (inFront[i])
        {
            continue;
        }
        size_t ref = predictions.size();
        for (const size_t f : front)
        {
            if (predictions[f].kernelS <= predictions[i].kernelS)
            {
                ref = f;
            }
            else
            {
                break;
            }
        }
        if (ref == predictions.size())
        {
            continue;
        }
        if (predictions[i].energyJ - predictions[ref].energyJ <= z * model.PairSd(predictions[i], predictions[ref]))
        {
            contenders.push_back(i);
        }
    }
    std::sort(contenders.begin(), contenders.end(), [&predictions](const size_t a, const size_t b)
    {
        return predictions[a].kernelS != predictions[b].kernelS ? predictions[a].kernelS < predictions[b].kernelS
            : predictions[a].energyJ < predictions[b].energyJ;
    });
    return contenders;
}

double ContenderMargin(const EnergyModel& model, const double z, const double smClockMHz, const double memoryClockMHz,
    const bool includeMemoryClocks)
{
    const bool specific = !std::isnan(smClockMHz) || !std::isnan(memoryClockMHz) || includeMemoryClocks;
    std::vector<double> smList;
    if (!std::isnan(smClockMHz))
    {
        smList.push_back(smClockMHz);
    }
    else
    {
        smList.push_back(NotANumber);
        for (const double clock : model.AddedClocksMHz())
        {
            smList.push_back(clock);
        }
    }
    std::vector<double> memList;
    if (!std::isnan(memoryClockMHz))
    {
        memList.push_back(memoryClockMHz);
    }
    else if (includeMemoryClocks)
    {
        memList.push_back(NotANumber);
        for (const double mem : model.AddedMemoryClocksMHz())
        {
            memList.push_back(mem);
        }
    }
    else
    {
        memList.push_back(NotANumber);
    }

    double baselineW = std::numeric_limits<double>::infinity();
    double relSd = model.RelativeSd();
    for (const double sm : smList)
    {
        for (const double mem : memList)
        {
            const EnergyPrediction p = model.Predict({}, 1.0, NotANumber, sm, false, "", mem);
            baselineW = std::min(baselineW, p.energyJ);
            if (specific && PositiveFinite(p.relativeSd))
            {
                relSd = std::max(relSd, p.relativeSd);
            }
        }
    }
    if (!(baselineW > 0.0) || !std::isfinite(baselineW))
    {
        return NotANumber;
    }

    const double c = z * (relSd + model.BaselineSdW() / baselineW);
    if (c >= 1.0)
    {
        return NotANumber;
    }
    const double a = 1.0 - c * c;
    return (1.0 + std::sqrt(1.0 - a * a)) / a - 1.0;
}

} // namespace ktt
