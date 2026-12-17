#pragma once

#include <vector>

#include <Api/Energy/EnergyModel.h>
#include <Api/Energy/EnergyObjective.h>
#include <Api/Output/KernelResult.h>

namespace ktt
{

double EvaluateObjectiveScore(const KernelResult& result, const EnergyTradeoffPolicy& policy);

KernelResult SelectBestResult(const std::vector<KernelResult>& results, const EnergyTradeoffPolicy& policy,
    const EnergyModel* model = nullptr);

} // namespace ktt
