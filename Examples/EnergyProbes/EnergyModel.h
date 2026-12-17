// Standalone C++ energy predictor from CUPTI counters + kernel duration (depends only on STL + nlohmann::json).
#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <json.hpp>

using CounterValues = std::map<std::string, double>;

struct EnergyPrediction
{
    std::string label;
    double energyJ = 0.0;
    double sdJ = 0.0;
    double dynamicJ = 0.0;
    double baselineJ = 0.0;
    double kernelS = 0.0;
    std::vector<std::pair<std::string, double>> events;
    std::vector<std::string> warnings;
    double dynamicSdJ = 0.0;
    double baselineWeight = 1.0;
    bool clamped = false;
    std::string group;
    double unscaledDynamicJ = 0.0;
    double pricedClockMHz = std::numeric_limits<double>::quiet_NaN();
    double pricedMemoryClockMHz = std::numeric_limits<double>::quiet_NaN();  // NaN: no memory clock known or priced
    // false: the SM clock is more than 5 % beyond the model's clocks. The prices of its nearest clock are too low above it (RTX 5050:
    // 13 J predicted, 20 J measured at 2850 MHz, the model ending at 1939), so the energy is not comparable with other clocks'.
    bool clockPriced = true;
    bool temperatureKnown = false;
    // computations (PredictComputation): kernelS is the computation's wall time, busyS its kernels' time, gapJ the
    // energy of the time between its launches (part of baselineJ), launchJ the energy of each definition's launches
    double busyS = 0.0;
    double gapJ = 0.0;
    std::vector<std::pair<std::string, double>> launchJ;
    double effectiveClockMHz = std::numeric_limits<double>::quiet_NaN();
    double relativeSd = std::numeric_limits<double>::quiet_NaN();
    double clampedDynamicSdJ = 0.0;
    double unclampedDynamicJ = 0.0;
    double gapSdJ = 0.0;
    std::array<double, 6> subsystemJ = {};
};

// One kernel definition's launches in a computation: the counters and time of one launch, and how many there are.
struct ComputationLaunch
{
    std::string name;
    double count = 1.0;
    CounterValues counters;
    double kernelS = 0.0;
    double smClockMHz = std::numeric_limits<double>::quiet_NaN();
    double memoryClockMHz = std::numeric_limits<double>::quiet_NaN();
};

enum class EnergyAccounting
{
    Awake,
    AboveIdle,
    Dynamic
};

enum class EnergyObjective
{
    Energy,
    Edp,
    Ed2p,
    Time
};

struct EnergyRecommendation
{
    size_t index = 0;
    std::vector<size_t> contenders;
    std::vector<double> values;
};

class EnergyModel
{
public:
    explicit EnergyModel(const std::string& file);

    const std::string& DeviceName() const { return m_Device; }
    double ClockMHz() const { return m_ClockMHz; }
    const nlohmann::json& PowerProfiles() const { return m_PowerProfiles; }

    std::vector<double> AddedClocksMHz() const;
    double PricedClockMHz(double smClockMHz) const;
    bool PricesClock(double smClockMHz) const;
    // The memory clock of the calibration (NaN if the file does not say), and the added memory clocks.
    double MemoryClockMHz() const { return m_MemoryClockMHz; }
    std::vector<double> AddedMemoryClocksMHz() const;
    bool PricesMemoryClock(double memoryClockMHz) const;
    double RelativeSd() const { return m_RelativeSd; }
    // What a kernel's energy above the baseline is divided by: the known bias of kernels that were left out of the fit
    // (tools/build_model.py writes it where it is clear; 2026-12-17). 1: no correction.
    double KernelCorrection() const { return m_KernelCorrection; }

    void SetPowerLimitW(const double watts) { m_PowerLimitW = watts; }
    double PowerLimitW() const { return m_PowerLimitW; }
    double FilePowerLimitW() const { return m_FilePowerLimitW; }

    void SetAccounting(const EnergyAccounting accounting, const double idleW = std::numeric_limits<double>::quiet_NaN())
    {
        m_Accounting = accounting;
        m_IdleW = idleW;
    }
    EnergyAccounting Accounting() const { return m_Accounting; }
    double IdlePowerW() const;

    std::vector<std::string> Counters() const;
    std::vector<std::string> MissingCounters(const CounterValues& counters) const;

    double BaselineW(double temperatureC = std::numeric_limits<double>::quiet_NaN(),
        double smClockMHz = std::numeric_limits<double>::quiet_NaN(),
        double memoryClockMHz = std::numeric_limits<double>::quiet_NaN()) const;

    std::vector<std::pair<std::string, double>> Events(const CounterValues& counters, double kernelS) const;

    // powerLimitW: the row's own power limit (a --tune-power-limits point; 2026-12-05), clamped at the lower of it and
    // SetPowerLimitW's
    EnergyPrediction Predict(const CounterValues& counters, double kernelS,
        double temperatureC = std::numeric_limits<double>::quiet_NaN(),
        double smClockMHz = std::numeric_limits<double>::quiet_NaN(), bool strict = true,
        const std::string& group = "", double memoryClockMHz = std::numeric_limits<double>::quiet_NaN(),
        double powerLimitW = std::numeric_limits<double>::quiet_NaN()) const;

    // A whole computation: every launch priced as by Predict, plus the time between them (wall time less the kernels'
    // time) at the baseline less gapBelowBaselineW (the power between launches, measured by --tune-measure).
    EnergyPrediction PredictComputation(const std::vector<ComputationLaunch>& launches, double wallS,
        double temperatureC = std::numeric_limits<double>::quiet_NaN(),
        double smClockMHz = std::numeric_limits<double>::quiet_NaN(), double gapBelowBaselineW = 0.0,
        bool strict = true, const std::string& group = "",
        double memoryClockMHz = std::numeric_limits<double>::quiet_NaN(),
        double powerLimitW = std::numeric_limits<double>::quiet_NaN(),
        double gapSdW = std::numeric_limits<double>::quiet_NaN()) const;

    double BetweenKernelsSd() const;
    double BaselineSdW() const;

    double KernelScale(const std::string& group, const std::vector<EnergyPrediction>& predictions,
        const std::vector<double>& measuredDynamicJ, size_t minimum = 3);

    static constexpr double ScaleRunSd = 0.024;

    double PairSd(const EnergyPrediction& a, const EnergyPrediction& b, double scaleA = 1.0, double scaleB = 1.0) const;

    EnergyRecommendation Recommend(const std::vector<EnergyPrediction>& predictions,
        EnergyObjective objective = EnergyObjective::Energy, double z = 2.0,
        double maxSlowdown = std::numeric_limits<double>::quiet_NaN(),
        double maxEnergyIncrease = std::numeric_limits<double>::quiet_NaN(),
        double slackZ = 0.0) const;

private:
    struct AddedClock
    {
        double mhz = 0.0;
        double memoryMHz = std::numeric_limits<double>::quiet_NaN();  // NaN: the calibration's memory clock
        double scales[3] = {1.0, 1.0, 1.0};                            // SM, L2, DRAM
        std::vector<std::pair<std::string, double>> energies;
        double baselineW = 0.0;
        double baselineTemperatureC = 0.0;
        double baselineSlope = 0.0;
        double relativeSd = std::numeric_limits<double>::quiet_NaN();
    };

    // The prices at a pair of clocks (Pricing in tools/energy_predictor.py): scales per clock domain and the baseline.
    struct Pricing
    {
        double scales[3] = {1.0, 1.0, 1.0};
        double baselineW = 0.0;
        double baselineTemperatureC = 0.0;
        double baselineSlope = 0.0;
        bool smPriced = true;
        double memoryMHz = std::numeric_limits<double>::quiet_NaN();
        double effectiveClockMHz = std::numeric_limits<double>::quiet_NaN();
        double relativeSd = std::numeric_limits<double>::quiet_NaN();
        double extrapolation = 0.0;
    };
    Pricing SmPoint(double smClockMHz) const;
    Pricing PriceAt(double smClockMHz, double memoryClockMHz) const;

    void Load(const nlohmann::json& root);
    const AddedClock* ClockFor(double smClockMHz) const;
    double Value(const CounterValues& counters, const std::string& name) const;
    double Count(const CounterValues& counters, const std::string& name) const;
    double IndependentSd(const EnergyPrediction& prediction, const EnergyPrediction& other) const;

    std::string m_Device;
    nlohmann::json m_PowerProfiles;
    double m_ClockMHz = std::numeric_limits<double>::quiet_NaN();
    double m_MemoryClockMHz = std::numeric_limits<double>::quiet_NaN();
    std::vector<AddedClock> m_MemoryClocks;  // entries at other memory clocks
    std::vector<std::pair<std::string, double>> m_Energies;
    std::vector<std::string> m_Unpriced;
    std::vector<std::string> m_Required;
    std::vector<std::pair<std::string, std::string>> m_Groups;
    std::map<std::string, std::vector<std::string>> m_Aliases;
    std::vector<std::string> m_LsuShared;
    std::vector<std::string> m_LsuGlobal;
    std::vector<AddedClock> m_Clocks;
    double m_BusyScaleGbs = 95.0;
    double m_KernelCorrection = 1.0;
    double m_BaselineW = 0.0;
    double m_BaselineTemperatureC = 0.0;
    double m_BaselineSlope = 0.0;
    double m_RelativeSd = 0.06;
    double m_BaselineSdW = 0.0;
    double m_BaselineBetweenRunSdW = 0.0;
    double m_UnknownTemperatureSdW = 0.0;
    double m_PowerLimitW = std::numeric_limits<double>::quiet_NaN();
    double m_FilePowerLimitW = std::numeric_limits<double>::quiet_NaN();
    double m_BetweenKernelsSd = std::numeric_limits<double>::quiet_NaN();
    std::map<std::string, std::pair<double, size_t>> m_KernelScales;
    double m_ContextIdleW = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::string> m_Optional;
    std::string m_File;
    EnergyAccounting m_Accounting = EnergyAccounting::Awake;
    double m_IdleW = std::numeric_limits<double>::quiet_NaN();
};

EnergyAccounting AccountingOf(const std::string& name);
double ObjectiveValue(const EnergyPrediction& prediction, EnergyObjective objective);
double ObjectiveScale(const EnergyPrediction& prediction, EnergyObjective objective);
std::vector<size_t> ParetoFront(const std::vector<EnergyPrediction>& predictions);
std::vector<size_t> ParetoSteps(const EnergyModel& model, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& front, double z = 2.0);
std::vector<size_t> ParetoContenders(const EnergyModel& model, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& front, double z = 2.0);
double ContenderMargin(const EnergyModel& model, double z = 2.0,
    double smClockMHz = std::numeric_limits<double>::quiet_NaN(),
    double memoryClockMHz = std::numeric_limits<double>::quiet_NaN(),
    bool includeMemoryClocks = false);
