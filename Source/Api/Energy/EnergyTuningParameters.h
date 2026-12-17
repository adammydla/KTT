/** @file EnergyTuningParameters.h
  * Configuration options controlling KTT native energy and trade-off autotuning.
  */
#pragma once

#include <cstdint>

#include <Api/Energy/EnergyObjective.h>
#include <Api/Energy/HardwareOperatingPoint.h>
#include <KttPlatform.h>

namespace ktt
{

struct KTT_API EnergyTuningParameters
{
    EnergyTradeoffPolicy policy = EnergyTradeoffPolicy::MinEnergy();
    CounterPruningMode pruningMode = CounterPruningMode::Auto;
    uint64_t counterBudget = 50;
    CounterOrdering counterOrdering = CounterOrdering::Guided;
    double powerDrop = 0.10;
    bool verifyContenders = true;
    double verifyDurationS = 1.0;
    double verifySlackZ = 2.0;
    bool verifyParetoFront = false;
    double sustainDurationS = 0.0;
    uint64_t timedLaunches = 3;
    HardwareTuningSpace hardwareSpace;
    ClockScope clockScope = ClockScope::Program;
    double gapBelowBaselineW = 0.0;
    bool strictModel = true;
};

} // namespace ktt
