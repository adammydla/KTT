/** @file ProgramEnergyResult.h
  * Input specification and result structures for whole-program multi-kernel energy tuning.
  */
#pragma once

#include <optional>
#include <vector>

#include <Api/Configuration/KernelConfiguration.h>
#include <Api/Energy/EnergyPrediction.h>
#include <Api/Energy/HardwareOperatingPoint.h>
#include <Api/Output/KernelResult.h>
#include <KttPlatform.h>
#include <KttTypes.h>

namespace ktt
{

struct KTT_API ProgramKernelSpec
{
    KernelId kernelId = InvalidKernelId;
    KernelDimensions dimensions;
    double weight = 1.0;
    std::optional<KernelConfiguration> fixedConfiguration;
};

struct KTT_API ProgramChoice
{
    KernelId kernelId = InvalidKernelId;
    KernelConfiguration configuration;
    HardwareOperatingPoint operatingPoint;
    EnergyPrediction prediction;
    EnergyMeasurement measurement;
    double weight = 1.0;
    KernelResult result;
};

struct KTT_API ProgramEnergyResult
{
    std::vector<ProgramChoice> choices;
    double totalEnergyJ = 0.0;
    double totalTimeS = 0.0;
    double totalSdJ = 0.0;
    std::vector<ParetoPoint> paretoFront;
    std::vector<std::vector<ProgramChoice>> paretoPortfolios;
    std::vector<ParetoTradeStep> paretoSteps;
};

} // namespace ktt
