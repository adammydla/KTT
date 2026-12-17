/** @file EnergyReport.h
  * Aggregate output returned by native KTT single-kernel energy and trade-off tuning.
  */
#pragma once

#include <cstddef>
#include <vector>

#include <Api/Energy/EnergyPrediction.h>
#include <Api/Output/KernelResult.h>
#include <KttPlatform.h>

namespace ktt
{

struct KTT_API EnergyReport
{
    std::vector<KernelResult> results;
    EnergyRecommendation recommendation;
    std::vector<ParetoPoint> paretoFront;
    std::vector<ParetoTradeStep> paretoSteps;
    size_t recommendedIndex = 0;
    size_t verifiedCount = 0;
    size_t profiledCount = 0;
    size_t prunedCount = 0;
};

} // namespace ktt
