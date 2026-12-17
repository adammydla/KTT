/** @file EnergyPrediction.h
  * Energy prediction, measurement, recommendation, and Pareto front result structures.
  */
#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <Api/Energy/HardwareOperatingPoint.h>
#include <KttPlatform.h>

namespace ktt
{

using CounterValues = std::map<std::string, double>;

struct KTT_API ComputationLaunch
{
    std::string name;
    double count = 1.0;
    CounterValues counters;
    double kernelS = 0.0;
    double smClockMHz = std::numeric_limits<double>::quiet_NaN();
    double memoryClockMHz = std::numeric_limits<double>::quiet_NaN();
};

struct KTT_API EnergyPrediction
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
    double pricedMemoryClockMHz = std::numeric_limits<double>::quiet_NaN();
    // false when SM clock is beyond ClockTolerance of the model's calibrated/added clocks
    bool clockPriced = true;
    bool temperatureKnown = false;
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

struct KTT_API DeviceTelemetrySnapshot
{
    double temperatureC = std::numeric_limits<double>::quiet_NaN();
    double smClockMHz = std::numeric_limits<double>::quiet_NaN();
    double memoryClockMHz = std::numeric_limits<double>::quiet_NaN();
    double powerLimitW = std::numeric_limits<double>::quiet_NaN();
};

struct KTT_API EnergyMeasurement
{
    double powerW = std::numeric_limits<double>::quiet_NaN();
    double durationS = std::numeric_limits<double>::quiet_NaN();
    double wallS = std::numeric_limits<double>::quiet_NaN();
    double busyFraction = std::numeric_limits<double>::quiet_NaN();
    double energyJ = std::numeric_limits<double>::quiet_NaN();
    double temperatureC = std::numeric_limits<double>::quiet_NaN();
    double smClockMHz = std::numeric_limits<double>::quiet_NaN();
    double memoryClockMHz = std::numeric_limits<double>::quiet_NaN();
    size_t sampleCount = 0;
    std::string method;

    bool IsValid() const;
};

struct KTT_API EnergyRecommendation
{
    size_t index = 0;
    std::vector<size_t> contenders;
    std::vector<double> values;
};

struct KTT_API ParetoPoint
{
    size_t resultIndex = 0;
    double durationS = 0.0;
    double energyJ = 0.0;
    double sdJ = 0.0;
    bool verified = false;
    HardwareOperatingPoint operatingPoint;
};

struct KTT_API ParetoTradeStep
{
    size_t fromIndex = 0;
    size_t toIndex = 0;
    double deltaTimeS = 0.0;
    double deltaEnergyJ = 0.0;
    double joulesPerSecond = 0.0;
    double zScore = 0.0;
};

} // namespace ktt
