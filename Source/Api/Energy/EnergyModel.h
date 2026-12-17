/** @file EnergyModel.h
  * Counter-driven GPU energy model, predictor, and uncertainty-aware recommender.
  */
#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Api/Energy/EnergyObjective.h>
#include <Api/Energy/EnergyPrediction.h>
#include <KttPlatform.h>

namespace ktt
{

class KTT_API EnergyModel
{
public:
    static constexpr double ScaleRunSd = 0.024;

    EnergyModel();
    explicit EnergyModel(const std::string& filePath);
    EnergyModel(const EnergyModel& other);
    EnergyModel(EnergyModel&& other) noexcept;
    ~EnergyModel();

    EnergyModel& operator=(const EnergyModel& other);
    EnergyModel& operator=(EnergyModel&& other) noexcept;

    static EnergyModel LoadFromFile(const std::string& filePath);
    static EnergyModel LoadFromJsonString(const std::string& jsonText, const std::string& sourceLabel = "<memory>");

    bool IsValid() const;

    const std::string& DeviceName() const;
    double ClockMHz() const;
    std::string GetPowerProfilesJson() const;

    std::vector<double> AddedClocksMHz() const;
    double PricedClockMHz(double smClockMHz) const;
    bool PricesClock(double smClockMHz) const;

    double MemoryClockMHz() const;
    std::vector<double> AddedMemoryClocksMHz() const;
    bool PricesMemoryClock(double memoryClockMHz) const;
    double RelativeSd() const;
    double KernelCorrection() const;

    void SetPowerLimitW(double watts);
    double PowerLimitW() const;
    double FilePowerLimitW() const;

    void SetAccounting(EnergyAccounting accounting, double idleW = std::numeric_limits<double>::quiet_NaN());
    EnergyAccounting Accounting() const;
    double IdlePowerW() const;

    std::vector<std::string> Counters() const;
    std::vector<std::string> MissingCounters(const CounterValues& counters) const;

    double BaselineW(double temperatureC = std::numeric_limits<double>::quiet_NaN(),
        double smClockMHz = std::numeric_limits<double>::quiet_NaN(),
        double memoryClockMHz = std::numeric_limits<double>::quiet_NaN()) const;

    std::vector<std::pair<std::string, double>> Events(const CounterValues& counters, double kernelS) const;

    EnergyPrediction Predict(const CounterValues& counters, double kernelS,
        double temperatureC = std::numeric_limits<double>::quiet_NaN(),
        double smClockMHz = std::numeric_limits<double>::quiet_NaN(), bool strict = true,
        const std::string& group = "", double memoryClockMHz = std::numeric_limits<double>::quiet_NaN(),
        double powerLimitW = std::numeric_limits<double>::quiet_NaN()) const;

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

    double PairSd(const EnergyPrediction& a, const EnergyPrediction& b, double scaleA = 1.0, double scaleB = 1.0) const;

    EnergyRecommendation Recommend(const std::vector<EnergyPrediction>& predictions,
        EnergyObjective objective = EnergyObjective::Energy, double z = 2.0,
        double maxSlowdown = std::numeric_limits<double>::quiet_NaN(),
        double maxEnergyIncrease = std::numeric_limits<double>::quiet_NaN(),
        double slackZ = 0.0) const;

    EnergyRecommendation Recommend(const std::vector<EnergyPrediction>& predictions,
        const EnergyTradeoffPolicy& policy) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_Impl;
};

KTT_API double ObjectiveValue(const EnergyPrediction& prediction, EnergyObjective objective);
KTT_API double ObjectiveScale(const EnergyPrediction& prediction, EnergyObjective objective);
KTT_API std::vector<size_t> ParetoFront(const std::vector<EnergyPrediction>& predictions);
KTT_API std::vector<size_t> ParetoSteps(const EnergyModel& model, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& front, double z = 2.0);
KTT_API std::vector<size_t> ParetoContenders(const EnergyModel& model, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& front, double z = 2.0);
KTT_API double ContenderMargin(const EnergyModel& model, double z = 2.0,
    double smClockMHz = std::numeric_limits<double>::quiet_NaN(),
    double memoryClockMHz = std::numeric_limits<double>::quiet_NaN(),
    bool includeMemoryClocks = false);

} // namespace ktt
