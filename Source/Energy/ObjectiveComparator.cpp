#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Api/KttException.h>
#include <Energy/ObjectiveComparator.h>

namespace ktt
{

namespace
{

double EffectiveDurationSeconds(const KernelResult& result)
{
    if (result.HasEnergyMeasurement() && result.GetEnergyMeasurement().IsValid()
        && std::isfinite(result.GetEnergyMeasurement().wallS) && result.GetEnergyMeasurement().wallS > 0.0)
    {
        return result.GetEnergyMeasurement().wallS;
    }
    if (result.HasEnergyPrediction() && std::isfinite(result.GetEnergyPrediction().kernelS)
        && result.GetEnergyPrediction().kernelS > 0.0)
    {
        return result.GetEnergyPrediction().kernelS;
    }
    if (result.GetResults().size() <= 1 && result.GetKernelDuration() > 0)
    {
        return static_cast<double>(result.GetKernelDuration()) * 1e-9;
    }
    return static_cast<double>(result.GetTotalDuration()) * 1e-9;
}

} // namespace

double EvaluateObjectiveScore(const KernelResult& result, const EnergyTradeoffPolicy& policy)
{
    if (!result.IsValid())
    {
        return std::numeric_limits<double>::infinity();
    }

    const double durationS = EffectiveDurationSeconds(result);
    if (policy.objective == EnergyObjective::Time || policy.objective == EnergyObjective::BoundedEnergyIncrease)
    {
        return durationS;
    }

    const double energyJ = result.GetEffectiveEnergyJ();
    if (!std::isfinite(energyJ))
    {
        return durationS;
    }

    switch (policy.objective)
    {
    case EnergyObjective::Energy:
    case EnergyObjective::BoundedSlowdown:
    case EnergyObjective::Pareto:
        return energyJ;
    case EnergyObjective::Edp:
        return energyJ * durationS;
    case EnergyObjective::Ed2p:
        return energyJ * durationS * durationS;
    case EnergyObjective::Time:
    case EnergyObjective::BoundedEnergyIncrease:
        return durationS;
    }
    return energyJ;
}

KernelResult SelectBestResult(const std::vector<KernelResult>& results, const EnergyTradeoffPolicy& policy,
    const EnergyModel* model)
{
    if (results.empty())
    {
        throw KttException("Unable to select the best result because input vector is empty");
    }

    if (policy.objective == EnergyObjective::Time && std::isnan(policy.maxEnergyIncrease))
    {
        Nanoseconds bestTime = results[0].GetKernelDuration();
        size_t bestIdx = 0;
        bool anyValid = results[0].IsValid();
        for (size_t i = 0; i < results.size(); ++i)
        {
            if (results[i].IsValid() && (!anyValid || results[i].GetKernelDuration() < bestTime))
            {
                bestTime = results[i].GetKernelDuration();
                bestIdx = i;
                anyValid = true;
            }
            else if (!anyValid && results[i].GetKernelDuration() < bestTime)
            {
                bestTime = results[i].GetKernelDuration();
                bestIdx = i;
            }
        }
        return results[bestIdx];
    }

    std::vector<size_t> validIndices;
    std::vector<EnergyPrediction> predictions;
    bool allHavePredictions = true;

    for (size_t i = 0; i < results.size(); ++i)
    {
        if (!results[i].IsValid())
        {
            continue;
        }
        validIndices.push_back(i);
        if (results[i].HasEnergyPrediction())
        {
            predictions.push_back(results[i].GetEnergyPrediction());
        }
        else
        {
            allHavePredictions = false;
        }
    }

    if (validIndices.empty())
    {
        throw KttException("Unable to select the best result because no valid result exists");
    }

    if (model != nullptr && model->IsValid() && allHavePredictions && !predictions.empty())
    {
        const auto rec = model->Recommend(predictions, policy);
        return results[validIndices[rec.index]];
    }

    double fastestS = std::numeric_limits<double>::infinity();
    double cheapestJ = std::numeric_limits<double>::infinity();
    for (const size_t idx : validIndices)
    {
        fastestS = std::min(fastestS, EffectiveDurationSeconds(results[idx]));
        const double e = results[idx].GetEffectiveEnergyJ();
        if (std::isfinite(e))
        {
            cheapestJ = std::min(cheapestJ, e);
        }
    }

    size_t bestIdx = results.size();
    double bestScore = std::numeric_limits<double>::infinity();

    for (const size_t idx : validIndices)
    {
        const auto& res = results[idx];
        const double t = EffectiveDurationSeconds(res);
        const double e = res.GetEffectiveEnergyJ();
        const bool timeOk = std::isnan(policy.maxSlowdown) || t <= fastestS * (1.0 + policy.maxSlowdown);
        const bool energyOk = std::isnan(policy.maxEnergyIncrease) || !std::isfinite(cheapestJ)
            || (std::isfinite(e) && e <= cheapestJ * (1.0 + policy.maxEnergyIncrease));
        if (!timeOk || !energyOk)
        {
            continue;
        }
        const double score = EvaluateObjectiveScore(res, policy);
        if (bestIdx == results.size() || score < bestScore)
        {
            bestScore = score;
            bestIdx = idx;
        }
    }

    if (bestIdx == results.size())
    {
        throw KttException("No kernel result satisfies the requested tradeoff constraints");
    }

    return results[bestIdx];
}

} // namespace ktt
