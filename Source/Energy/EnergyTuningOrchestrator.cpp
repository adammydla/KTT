#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <utility>

#include <Api/KttException.h>
#include <Api/Searcher/EnergyGuidedSearcher.h>
#include <Api/Searcher/McmcSearcher.h>
#include <Energy/ConfigurationModel.h>
#include <Energy/EnergyTuningOrchestrator.h>
#include <Energy/ObjectiveComparator.h>
#include <Utility/Logger/Logger.h>
#include <Utility/Timer/ScopeTimer.h>
#include <Utility/Timer/Timestamp.h>

namespace ktt
{

namespace
{

struct EngineModeGuard
{
    ComputeEngine& engine;
    PowerCollectionMode savedPowerMode;
    bool savedProfiling;

    explicit EngineModeGuard(ComputeEngine& e) :
        engine(e),
        savedPowerMode(e.GetPowerCollectionMode()),
        savedProfiling(e.IsProfilingActive())
    {}

    ~EngineModeGuard()
    {
        engine.SetPowerCollectionMode(savedPowerMode);
        engine.SetProfiling(savedProfiling);
    }
};

struct ScoreFunctionGuard
{
    ConfigurationManager& configManager;
    KernelId kernelId;
    McmcSearcher* mcmcSearcher = nullptr;
    EnergyGuidedSearcher* energySearcher = nullptr;

    ScoreFunctionGuard(ConfigurationManager& cm, const KernelId id, const EnergyTradeoffPolicy& policy) :
        configManager(cm),
        kernelId(id)
    {
        auto scoreFn = [policy](const KernelResult& res) -> double
        {
            return EvaluateObjectiveScore(res, policy);
        };
        configManager.SetScoreFunction(id, scoreFn);

        Searcher* searcher = configManager.GetSearcher(id);
        if (auto* mcmc = dynamic_cast<McmcSearcher*>(searcher); mcmc != nullptr && !mcmc->HasScoreFunction())
        {
            mcmc->SetScoreFunction(scoreFn);
            mcmcSearcher = mcmc;
        }
        if (auto* eg = dynamic_cast<EnergyGuidedSearcher*>(searcher); eg != nullptr && !eg->HasScoreFunction())
        {
            eg->SetScoreFunction(scoreFn);
            energySearcher = eg;
        }
    }

    ~ScoreFunctionGuard()
    {
        configManager.ClearScoreFunction(kernelId);
        if (mcmcSearcher != nullptr)
        {
            mcmcSearcher->SetScoreFunction({});
        }
        if (energySearcher != nullptr)
        {
            energySearcher->SetScoreFunction({});
        }
    }
};

double CounterNumericValue(const KernelProfilingCounter& counter)
{
    switch (counter.GetType())
    {
    case ProfilingCounterType::Int:
        return static_cast<double>(counter.GetValueInt());
    case ProfilingCounterType::Double:
    case ProfilingCounterType::Percent:
        return counter.GetValueDouble();
    default:
        return static_cast<double>(counter.GetValueUint());
    }
}

double EffectiveDurationS(const KernelResult& result)
{
    const Nanoseconds total = result.GetTotalDuration();
    const Nanoseconds kernel = result.GetKernelDuration();
    const Nanoseconds chosen = total > 0 ? total : kernel;
    return static_cast<double>(chosen) * 1e-9;
}

double KernelDurationS(const KernelResult& result)
{
    const Nanoseconds kernel = result.GetKernelDuration();
    if (kernel > 0)
    {
        return static_cast<double>(kernel) * 1e-9;
    }
    return EffectiveDurationS(result);
}

double MeanTemperatureC(const KernelResult& result)
{
    double sum = 0.0;
    size_t count = 0;
    for (const auto& c : result.GetResults())
    {
        if (c.HasTemperatureData() && std::isfinite(c.GetTemperature()))
        {
            sum += c.GetTemperature();
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : std::numeric_limits<double>::quiet_NaN();
}

double MeanSmClockMHz(const KernelResult& result, const double fallback)
{
    double sum = 0.0;
    size_t count = 0;
    for (const auto& c : result.GetResults())
    {
        if (c.HasSMFrequencyData() && c.GetSMFrequency() > 0)
        {
            sum += static_cast<double>(c.GetSMFrequency());
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : fallback;
}

double MeanMemClockMHz(const KernelResult& result)
{
    double sum = 0.0;
    size_t count = 0;
    for (const auto& c : result.GetResults())
    {
        if (c.HasMemoryFrequencyData() && c.GetMemoryFrequency() > 0)
        {
            sum += static_cast<double>(c.GetMemoryFrequency());
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : std::numeric_limits<double>::quiet_NaN();
}

bool AllComputationsHaveCounters(const KernelResult& result)
{
    const auto& comps = result.GetResults();
    return !comps.empty() && std::all_of(comps.cbegin(), comps.cend(), [](const ComputationResult& c)
    {
        return c.HasProfilingData() && !c.GetProfilingData().GetCounters().empty();
    });
}

bool TryPriceResult(const EnergyModel& model, const std::string& kernelName, const bool multiLaunchMode,
    KernelResult& result, const DeviceTelemetrySnapshot& telemetry, const EnergyTuningParameters& params)
{
    if (!result.IsValid() || !AllComputationsHaveCounters(result))
    {
        return false;
    }

    const auto& comps = result.GetResults();
    const double temperatureC = !std::isnan(telemetry.temperatureC) ? telemetry.temperatureC : MeanTemperatureC(result);
    const double smClockMHz = !std::isnan(telemetry.smClockMHz) ? telemetry.smClockMHz : MeanSmClockMHz(result, model.ClockMHz());
    const double memClockMHz = !std::isnan(telemetry.memoryClockMHz) ? telemetry.memoryClockMHz : MeanMemClockMHz(result);
    const double limitW = model.PowerLimitW();

    EnergyPrediction pred;
    if (multiLaunchMode || comps.size() > 1)
    {
        std::vector<ComputationLaunch> launches;
        launches.reserve(comps.size());
        double sumKernelS = 0.0;
        for (const auto& comp : comps)
        {
            const CounterValues counters = EnergyTuningOrchestrator::ExtractCounters(comp);
            double ks = static_cast<double>(comp.GetDuration()) * 1e-9;
            if (!(ks > 0.0))
            {
                const auto durIt = counters.find("gpu__time_duration.sum");
                if (durIt != counters.cend() && durIt->second > 0.0)
                {
                    ks = durIt->second * 1e-9;
                }
            }
            if (!(ks > 0.0))
            {
                return false;
            }
            sumKernelS += ks;
            launches.push_back({comp.GetKernelFunction(), 1.0, counters, ks, smClockMHz, memClockMHz});
        }
        const double totalWallS = std::max(sumKernelS, EffectiveDurationS(result));
        pred = model.PredictComputation(launches, totalWallS, temperatureC, smClockMHz,
            params.gapBelowBaselineW, params.strictModel, kernelName, memClockMHz, limitW);
    }
    else
    {
        const CounterValues counters = EnergyTuningOrchestrator::ExtractCounters(comps[0]);
        double ks = static_cast<double>(comps[0].GetDuration()) * 1e-9;
        if (!(ks > 0.0))
        {
            ks = KernelDurationS(result);
        }
        if (!(ks > 0.0))
        {
            const auto durIt = counters.find("gpu__time_duration.sum");
            if (durIt != counters.cend() && durIt->second > 0.0)
            {
                ks = durIt->second * 1e-9;
            }
        }
        if (!(ks > 0.0))
        {
            return false;
        }
        pred = model.Predict(counters, ks, temperatureC, smClockMHz, params.strictModel, kernelName,
            memClockMHz, limitW);
    }

    result.SetEnergyPrediction(pred);
    return true;
}

CounterPruningMode ResolvePruningMode(const EnergyTuningParameters& params)
{
    if (params.pruningMode != CounterPruningMode::Auto)
    {
        return params.pruningMode;
    }
    switch (params.policy.objective)
    {
    case EnergyObjective::Pareto:
    case EnergyObjective::BoundedSlowdown:
    case EnergyObjective::BoundedEnergyIncrease:
        return CounterPruningMode::ParetoSafe;
    default:
        return CounterPruningMode::Power;
    }
}

EnergyObjective BaseScalarObjective(const EnergyObjective objective)
{
    switch (objective)
    {
    case EnergyObjective::BoundedSlowdown:
    case EnergyObjective::BoundedEnergyIncrease:
    case EnergyObjective::Pareto:
        return EnergyObjective::Energy;
    case EnergyObjective::Time:
        return EnergyObjective::Time;
    default:
        return objective;
    }
}

double ObjectiveBoundValue(const double energyLbJ, const double durationS, const EnergyObjective obj)
{
    switch (obj)
    {
    case EnergyObjective::Time:
        return durationS;
    case EnergyObjective::Edp:
        return energyLbJ * durationS;
    case EnergyObjective::Ed2p:
        return energyLbJ * durationS * durationS;
    default:
        return energyLbJ;
    }
}

std::vector<size_t> SelectStratifiedParetoBudget(const std::vector<size_t>& sortedValid,
    const std::vector<double>& durationsS, const double fastestS, const EnergyTuningParameters& params)
{
    std::vector<size_t> feasible;
    for (const size_t idx : sortedValid)
    {
        if (std::isnan(params.policy.maxSlowdown)
            || durationsS[idx] <= fastestS * (1.0 + params.policy.maxSlowdown) * 1.05)
        {
            feasible.push_back(idx);
        }
    }

    if (params.counterBudget == 0 || feasible.size() <= params.counterBudget)
    {
        return feasible;
    }

    const size_t budget = static_cast<size_t>(params.counterBudget);
    const size_t fastestHalf = std::max<size_t>(1, budget / 2);
    std::vector<size_t> chosen;
    std::set<size_t> seen;
    chosen.reserve(budget);

    for (size_t i = 0; i < fastestHalf && i < feasible.size(); ++i)
    {
        chosen.push_back(feasible[i]);
        seen.insert(feasible[i]);
    }

    const size_t remainingSlots = budget - chosen.size();
    const size_t tailCount = feasible.size() - fastestHalf;
    if (remainingSlots > 0 && tailCount > 0)
    {
        for (size_t s = 0; s < remainingSlots; ++s)
        {
            const size_t pos = fastestHalf + (s * (tailCount - 1)) / std::max<size_t>(1, remainingSlots - 1);
            if (seen.insert(feasible[pos]).second)
            {
                chosen.push_back(feasible[pos]);
            }
        }
        for (size_t i = 0; i < feasible.size() && chosen.size() < budget; ++i)
        {
            if (seen.insert(feasible[i]).second)
            {
                chosen.push_back(feasible[i]);
            }
        }
    }
    return chosen;
}

const KernelResult* FindMatchingResult(const std::vector<KernelResult>& results, const KernelConfiguration& cfg)
{
    for (const auto& res : results)
    {
        if (res.GetConfiguration() == cfg)
        {
            return &res;
        }
    }
    return nullptr;
}

void FinalizeReportSelection(const EnergyModel& model, const EnergyTuningParameters& params,
    const std::vector<size_t>& pricedIndices, const std::vector<EnergyPrediction>& predictions,
    EnergyReport& report, std::vector<size_t>& outFrontLocal, std::vector<size_t>& outStepsLocal,
    size_t& outUnpricedFastestResultIdx)
{
    outUnpricedFastestResultIdx = report.results.size();
    const bool pureTime = (params.policy.objective == EnergyObjective::Time && std::isnan(params.policy.maxEnergyIncrease));
    size_t withinClockCount = 0;
    size_t beyondClockCount = 0;
    for (const auto& pred : predictions)
    {
        if (pred.clockPriced)
        {
            ++withinClockCount;
        }
        else
        {
            ++beyondClockCount;
        }
    }
    const bool mixedPriced = !pureTime && withinClockCount > 0 && beyondClockCount > 0;

    std::vector<size_t> activeLocalIndices;
    std::vector<size_t> activeResultIndices;
    std::vector<EnergyPrediction> activePredictions;
    if (mixedPriced)
    {
        double fastestBeyondS = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < predictions.size(); ++k)
        {
            if (predictions[k].clockPriced)
            {
                activeLocalIndices.push_back(k);
                activeResultIndices.push_back(pricedIndices[k]);
                activePredictions.push_back(predictions[k]);
            }
            else if (predictions[k].kernelS < fastestBeyondS)
            {
                fastestBeyondS = predictions[k].kernelS;
                outUnpricedFastestResultIdx = pricedIndices[k];
            }
        }
    }
    else
    {
        activeLocalIndices.resize(predictions.size());
        std::iota(activeLocalIndices.begin(), activeLocalIndices.end(), size_t{0});
        activeResultIndices = pricedIndices;
        activePredictions = predictions;
    }

    report.recommendation = model.Recommend(activePredictions, params.policy);
    const auto activeFront = ParetoFront(activePredictions);
    const auto activeSteps = ParetoSteps(model, activePredictions, activeFront, params.policy.z);

    outFrontLocal.clear();
    outFrontLocal.reserve(activeFront.size());
    for (const size_t fActive : activeFront)
    {
        outFrontLocal.push_back(activeLocalIndices[fActive]);
    }
    outStepsLocal.clear();
    outStepsLocal.reserve(activeSteps.size());
    for (const size_t sActive : activeSteps)
    {
        outStepsLocal.push_back(activeLocalIndices[sActive]);
    }

    EnergyRecommendation mappedRec;
    mappedRec.index = activeResultIndices[report.recommendation.index];
    mappedRec.values.assign(report.results.size(), std::numeric_limits<double>::quiet_NaN());
    for (size_t k = 0; k < activeResultIndices.size() && k < report.recommendation.values.size(); ++k)
    {
        mappedRec.values[activeResultIndices[k]] = report.recommendation.values[k];
    }
    for (const size_t cActive : report.recommendation.contenders)
    {
        mappedRec.contenders.push_back(activeResultIndices[cActive]);
    }
    report.recommendation = std::move(mappedRec);
    report.recommendedIndex = report.recommendation.index;

    report.paretoFront.clear();
    for (const size_t fLocal : outFrontLocal)
    {
        const size_t rIdx = pricedIndices[fLocal];
        ParetoPoint pt;
        pt.resultIndex = rIdx;
        pt.durationS = predictions[fLocal].kernelS;
        pt.energyJ = predictions[fLocal].energyJ;
        pt.sdJ = predictions[fLocal].sdJ;
        pt.verified = false;
        pt.operatingPoint = report.results[rIdx].GetOperatingPoint();
        report.paretoFront.push_back(pt);
    }

    report.paretoSteps.clear();
    for (size_t i = 1; i < outStepsLocal.size(); ++i)
    {
        const size_t fromLocal = outStepsLocal[i - 1];
        const size_t toLocal = outStepsLocal[i];
        const double dt = predictions[toLocal].kernelS - predictions[fromLocal].kernelS;
        const double dE = predictions[fromLocal].energyJ - predictions[toLocal].energyJ;
        const double pairSd = model.PairSd(predictions[fromLocal], predictions[toLocal]);

        ParetoTradeStep step;
        step.fromIndex = pricedIndices[fromLocal];
        step.toIndex = pricedIndices[toLocal];
        step.deltaTimeS = dt;
        step.deltaEnergyJ = dE;
        step.joulesPerSecond = dt > 0.0 ? dE / dt : std::numeric_limits<double>::infinity();
        step.zScore = pairSd > 0.0 ? dE / pairSd : std::numeric_limits<double>::infinity();
        report.paretoSteps.push_back(step);
    }
}

void RunPass2Pruning(const EnergyModel& model, const EnergyTuningParameters& params,
    const std::vector<size_t>& validSorted, const std::vector<double>& durationsS,
    const std::vector<DeviceTelemetrySnapshot>& telemetries, EnergyReport& report,
    std::vector<size_t>& pricedIndices, std::vector<EnergyPrediction>& predictions,
    const std::function<bool(size_t)>& priceFn)
{
    constexpr size_t GuidedAfter = 10;
    constexpr double GuidedLength = 2.0;

    const CounterPruningMode pruningMode = ResolvePruningMode(params);
    const EnergyObjective baseObj = BaseScalarObjective(params.policy.objective);
    const double fastestS = durationsS[validSorted.front()];

    const std::vector<size_t> candidates = (pruningMode == CounterPruningMode::ParetoSafe)
        ? SelectStratifiedParetoBudget(validSorted, durationsS, fastestS, params)
        : validSorted;

    double rawMargin = ContenderMargin(model, params.policy.z);
    if (!std::isfinite(rawMargin) || rawMargin < 0.0)
    {
        rawMargin = 0.30;
    }
    const double marginFactor = 1.0 + rawMargin;

    double minObsPowerW = std::numeric_limits<double>::infinity();
    double bestObjValue = std::numeric_limits<double>::infinity();
    double bestEnergyAtOrFaster = std::numeric_limits<double>::infinity();
    bool havePricedFloor = false;

    const auto recordPredictionForBounds = [&](const EnergyPrediction& pred, const size_t pos,
        std::optional<ConfigurationModel>& powerModel, const bool guided)
    {
        const double avgPowerW = pred.kernelS > 0.0 ? pred.energyJ / pred.kernelS : 0.0;
        if (pred.clockPriced || !havePricedFloor)
        {
            if (pred.clockPriced && !havePricedFloor)
            {
                havePricedFloor = true;
                minObsPowerW = std::numeric_limits<double>::infinity();
                bestObjValue = std::numeric_limits<double>::infinity();
                bestEnergyAtOrFaster = std::numeric_limits<double>::infinity();
            }
            if (avgPowerW > 0.0 && std::isfinite(avgPowerW))
            {
                minObsPowerW = std::min(minObsPowerW, avgPowerW);
            }
            bestEnergyAtOrFaster = std::min(bestEnergyAtOrFaster, pred.energyJ);
            bestObjValue = std::min(bestObjValue, ObjectiveValue(pred, baseObj));
        }

        if (guided && powerModel.has_value())
        {
            if (pred.clockPriced)
            {
                powerModel->Add(pos, std::max(avgPowerW, 1e-6));
            }
            else
            {
                powerModel->Skip(pos);
            }
        }
    };

    const bool guided = (params.counterOrdering == CounterOrdering::Guided)
        && (pruningMode != CounterPruningMode::ParetoSafe)
        && (pruningMode != CounterPruningMode::Off || params.counterBudget > 0)
        && validSorted.size() > GuidedAfter;

    std::optional<ConfigurationModel> powerModel;
    std::vector<double> known;
    if (guided)
    {
        const double exponent = (baseObj == EnergyObjective::Edp) ? 2.0
            : (baseObj == EnergyObjective::Ed2p ? 3.0 : 1.0);
        const double slowest = std::isnan(params.policy.maxSlowdown)
            ? std::numeric_limits<double>::infinity()
            : fastestS * (1.0 + params.policy.maxSlowdown) * 1.05;

        std::vector<std::vector<std::pair<std::string, std::string>>> cfgText;
        cfgText.reserve(validSorted.size());
        known.reserve(validSorted.size());
        for (const size_t idx : validSorted)
        {
            cfgText.emplace_back();
            for (const auto& pair : report.results[idx].GetConfiguration().GetPairs())
            {
                cfgText.back().emplace_back(pair.GetName(), pair.GetValueString());
            }
            const double durS = durationsS[idx];
            known.push_back((durS > 0.0 && durS <= slowest)
                ? exponent * std::log(durS)
                : std::numeric_limits<double>::infinity());
        }
        powerModel.emplace(EncodeConfigurations(cfgText), GuidedLength);
    }

    const std::set<size_t> candidateSet(candidates.cbegin(), candidates.cend());
    std::vector<uint8_t> visited(validSorted.size(), 0);

    const auto nextPosition = [&]() -> size_t
    {
        if (guided && report.profiledCount >= GuidedAfter
            && (params.counterBudget == 0 || report.profiledCount < params.counterBudget)
            && powerModel->Observations() < ConfigurationModel::MaxObservations)
        {
            for (size_t pos = 0; pos < visited.size(); ++pos)
            {
                if (visited[pos] != 0 && !powerModel->IsObserved(pos))
                {
                    known[pos] = std::numeric_limits<double>::infinity();
                    powerModel->Skip(pos);
                }
            }
            const size_t candidatePos = powerModel->Next(known);
            if (candidatePos < validSorted.size())
            {
                return candidatePos;
            }
        }
        return static_cast<size_t>(std::find(visited.cbegin(), visited.cend(), uint8_t{0}) - visited.cbegin());
    };

    for (size_t step = 0; step < validSorted.size(); ++step)
    {
        const size_t pos = nextPosition();
        if (pos >= validSorted.size())
        {
            break;
        }
        visited[pos] = 1;
        const size_t idx = validSorted[pos];

        if (report.results[idx].HasEnergyPrediction())
        {
            const EnergyPrediction pred = report.results[idx].GetEnergyPrediction();
            ++report.profiledCount;
            recordPredictionForBounds(pred, pos, powerModel, guided);
            pricedIndices.push_back(idx);
            predictions.push_back(pred);
            continue;
        }

        if (candidateSet.find(idx) == candidateSet.cend())
        {
            ++report.prunedCount;
            continue;
        }
        if (params.counterBudget > 0 && report.profiledCount >= params.counterBudget)
        {
            ++report.prunedCount;
            continue;
        }

        const double durS = durationsS[idx];
        const auto& snap = telemetries[idx];
        const double baselineW = model.BaselineW(snap.temperatureC,
            !std::isnan(snap.smClockMHz) ? snap.smClockMHz : model.ClockMHz(),
            snap.memoryClockMHz);

        bool prune = false;
        if (!std::isnan(params.policy.maxSlowdown) && durS > fastestS * (1.0 + params.policy.maxSlowdown) * 1.05)
        {
            prune = true;
        }
        else if (pruningMode == CounterPruningMode::Baseline && std::isfinite(bestObjValue))
        {
            const double lbJ = baselineW * durS;
            if (ObjectiveBoundValue(lbJ, durS, baseObj) > bestObjValue * marginFactor)
            {
                prune = true;
            }
        }
        else if (pruningMode == CounterPruningMode::Power && std::isfinite(bestObjValue) && std::isfinite(minObsPowerW))
        {
            const double powerFloorW = std::max(baselineW, minObsPowerW * (1.0 - params.powerDrop));
            const double lbJ = powerFloorW * durS;
            if (ObjectiveBoundValue(lbJ, durS, baseObj) > bestObjValue * marginFactor)
            {
                prune = true;
            }
        }
        else if (pruningMode == CounterPruningMode::ParetoSafe && std::isfinite(bestEnergyAtOrFaster))
        {
            const double lbJ = baselineW * durS;
            if (lbJ > bestEnergyAtOrFaster * marginFactor)
            {
                prune = true;
            }
        }

        if (prune)
        {
            ++report.prunedCount;
            continue;
        }

        ++report.profiledCount;
        if (priceFn(idx))
        {
            const EnergyPrediction pred = report.results[idx].GetEnergyPrediction();
            recordPredictionForBounds(pred, pos, powerModel, guided);
            pricedIndices.push_back(idx);
            predictions.push_back(pred);
        }
        else if (guided && powerModel.has_value())
        {
            powerModel->Skip(pos);
        }
    }
}

} // namespace

EnergyTuningOrchestrator::EnergyTuningOrchestrator(ComputeEngine& engine, KernelRunner& kernelRunner,
    ConfigurationManager& configManager) :
    m_Engine(engine),
    m_KernelRunner(kernelRunner),
    m_ConfigurationManager(configManager)
{}

CounterValues EnergyTuningOrchestrator::ExtractCounters(const ComputationResult& computation)
{
    CounterValues counters;
    if (!computation.HasProfilingData())
    {
        return counters;
    }
    for (const auto& counter : computation.GetProfilingData().GetCounters())
    {
        counters[counter.GetName()] = CounterNumericValue(counter);
    }
    return counters;
}

EnergyReport EnergyTuningOrchestrator::TuneEnergy(const Kernel& kernel, const KernelDimensions& dimensions,
    std::unique_ptr<StopCondition> stopCondition, const EnergyModel& model, const EnergyTuningParameters& params,
    const std::optional<PreciseMeasurementParameters>& preciseParams, const bool tuneOptions,
    const KernelConfiguration& baseConfiguration)
{
    if (!model.IsValid())
    {
        throw KttException("TuneEnergy requires a valid EnergyModel (call SetEnergyModel() first)");
    }

    EngineModeGuard modeGuard(m_Engine);
    m_Engine.SetPowerCollectionMode(PowerCollectionMode::OnDemand);
    m_Engine.SetProfiling(false);

    const KernelId id = kernel.GetId();
    if (tuneOptions)
    {
        m_ConfigurationManager.ClearData(id, true);
    }
    else if (m_ConfigurationManager.HasData(id) && m_ConfigurationManager.IsDataProcessed(id))
    {
        m_ConfigurationManager.ClearData(id, false);
    }
    if (!m_ConfigurationManager.HasData(id))
    {
        m_ConfigurationManager.InitializeData(kernel, tuneOptions, baseConfiguration);
    }

    ScoreFunctionGuard scoreGuard(m_ConfigurationManager, id, params.policy);

    const uint64_t totalConfigs = m_ConfigurationManager.GetTotalConfigurationsCount(id);
    if (stopCondition != nullptr)
    {
        stopCondition->Initialize(totalConfigs);
    }

    const bool multiLaunch = kernel.IsComposite() || kernel.HasLauncher();
    const bool pureTime = (params.policy.objective == EnergyObjective::Time && std::isnan(params.policy.maxEnergyIncrease));
    Searcher* searcher = m_ConfigurationManager.GetSearcher(id);
    const auto* egSearcher = dynamic_cast<const EnergyGuidedSearcher*>(searcher);
    const bool onlineEnergy = !pureTime
        && ((egSearcher != nullptr && egSearcher->IsOnlineEnergy())
            || m_ConfigurationManager.HasMultipleParameterGroups(id));
    if (onlineEnergy)
    {
        m_Engine.SetProfilingCounters(model.Counters());
    }

    EnergyReport report;
    std::vector<DeviceTelemetrySnapshot> telemetries;
    const uint64_t timedLaunches = std::max<uint64_t>(1, params.timedLaunches);

    // Pass 1: clean timing + validation (plus inline CUPTI when searcher/parameter-group needs online energy)
    while (!m_ConfigurationManager.IsDataProcessed(id))
    {
        const KernelConfiguration config = m_ConfigurationManager.GetCurrentConfiguration(id);
        m_KernelRunner.SetPreciseMeasurementParameters(preciseParams);
        KernelResult firstResult = m_KernelRunner.RunKernel(kernel, config, dimensions, KernelRunMode::OfflineTuning, {}, true);
        KernelResult chosenResult = firstResult;

        if (firstResult.IsValid() && timedLaunches > 1)
        {
            std::vector<std::pair<Nanoseconds, KernelResult>> timedRuns;
            timedRuns.reserve(static_cast<size_t>(timedLaunches - 1));
            for (uint64_t launch = 1; launch < timedLaunches; ++launch)
            {
                m_KernelRunner.SetPreciseMeasurementParameters(preciseParams);
                KernelResult run = m_KernelRunner.RunKernel(kernel, config, dimensions, KernelRunMode::OfflineTuning, {}, true);
                if (run.IsValid())
                {
                    timedRuns.emplace_back(run.GetTotalDuration(), std::move(run));
                }
            }
            if (!timedRuns.empty())
            {
                std::sort(timedRuns.begin(), timedRuns.end(), [](const auto& a, const auto& b)
                {
                    return a.first < b.first;
                });
                chosenResult = std::move(timedRuns[timedRuns.size() / 2].second);
                chosenResult.SetValidationOverhead(firstResult.GetValidationOverhead());
            }
        }

        const DeviceTelemetrySnapshot snap = m_Engine.QueryDeviceTelemetry();

        if (onlineEnergy && chosenResult.IsValid())
        {
            KernelResult profiled = m_KernelRunner.RunKernelWithLauncherProfiling(kernel, config, dimensions,
                KernelRunMode::OfflineTuning, {}, &chosenResult);
            TryPriceResult(model, kernel.GetName(), multiLaunch, profiled, snap, params);
            chosenResult = std::move(profiled);
        }

        const Nanoseconds searcherOverhead = RunScopeTimer([this, id, &chosenResult]()
        {
            m_ConfigurationManager.CalculateNextConfiguration(id, chosenResult);
        });
        chosenResult.SetSearcherOverhead(searcherOverhead);

        report.results.push_back(std::move(chosenResult));
        telemetries.push_back(snap);

        if (stopCondition != nullptr)
        {
            stopCondition->Update(report.results.back());
            if (stopCondition->IsFulfilled())
            {
                break;
            }
        }
    }

    m_KernelRunner.ClearReferenceResult(kernel);

    // Collect valid timed indices sorted fastest-first
    std::vector<size_t> validSorted;
    std::vector<double> durationsS(report.results.size(), std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < report.results.size(); ++i)
    {
        if (report.results[i].IsValid())
        {
            durationsS[i] = multiLaunch ? EffectiveDurationS(report.results[i]) : KernelDurationS(report.results[i]);
            validSorted.push_back(i);
        }
    }

    if (validSorted.empty())
    {
        throw KttException("TuneEnergy finished with no valid configuration for kernel " + kernel.GetName());
    }

    std::sort(validSorted.begin(), validSorted.end(), [&durationsS](const size_t a, const size_t b)
    {
        return durationsS[a] < durationsS[b];
    });

    // Pure Time objective without energy bound needs zero CUPTI counter passes
    if (pureTime)
    {
        report.recommendedIndex = validSorted.front();
        report.recommendation.index = report.recommendedIndex;
        report.recommendation.values.assign(report.results.size(), std::numeric_limits<double>::quiet_NaN());
        for (const size_t idx : validSorted)
        {
            report.recommendation.values[idx] = durationsS[idx];
        }
        return report;
    }

    // Pass 2: objective-adaptive pruning + multi-range CUPTI counter collection
    m_Engine.SetProfilingCounters(model.Counters());
    std::vector<size_t> pricedIndices;
    std::vector<EnergyPrediction> predictions;

    RunPass2Pruning(model, params, validSorted, durationsS, telemetries, report, pricedIndices, predictions,
        [&](const size_t idx) -> bool
    {
        KernelResult profiled = m_KernelRunner.RunKernelWithLauncherProfiling(kernel,
            report.results[idx].GetConfiguration(), dimensions, KernelRunMode::OfflineTuning, {},
            &report.results[idx]);
        const bool priced = TryPriceResult(model, kernel.GetName(), multiLaunch, profiled, telemetries[idx], params);
        report.results[idx] = std::move(profiled);
        return priced;
    });

    if (predictions.empty())
    {
        throw KttException("TuneEnergy could not price any valid configuration for kernel " + kernel.GetName());
    }

    std::vector<size_t> frontLocal;
    std::vector<size_t> stepsLocal;
    size_t unpricedFastestIdx = report.results.size();
    FinalizeReportSelection(model, params, pricedIndices, predictions, report, frontLocal, stepsLocal, unpricedFastestIdx);

    // Pass 3: optional NVML 20ms sample-buffer contender verification
    VerifyContenders(kernel, dimensions, model, params, report, pricedIndices, predictions, frontLocal, stepsLocal,
        unpricedFastestIdx);

    return report;
}

void EnergyTuningOrchestrator::VerifyContenders(const Kernel& kernel, const KernelDimensions& dimensions,
    const EnergyModel& model, const EnergyTuningParameters& params, EnergyReport& report,
    const std::vector<size_t>& pricedIndices, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& frontLocalIndices, const std::vector<size_t>& stepLocalIndices,
    const size_t extraVerifyResultIdx)
{
    if (!params.verifyContenders || !m_Engine.SupportsPowerWindowMeasurement() || !(params.verifyDurationS > 0.0))
    {
        return;
    }

    std::vector<size_t> verifyResultIndices;
    std::set<size_t> seen;
    const auto addResultIdx = [&](const size_t rIdx)
    {
        if (seen.insert(rIdx).second)
        {
            verifyResultIndices.push_back(rIdx);
        }
    };

    if (params.verifyParetoFront)
    {
        for (const size_t sLocal : stepLocalIndices)
        {
            addResultIdx(pricedIndices[sLocal]);
        }
        const auto pContenders = ParetoContenders(model, predictions, frontLocalIndices, params.verifySlackZ);
        for (const size_t cLocal : pContenders)
        {
            addResultIdx(pricedIndices[cLocal]);
        }
    }
    else if (!report.recommendation.contenders.empty())
    {
        addResultIdx(report.recommendation.index);
        for (const size_t cIdx : report.recommendation.contenders)
        {
            addResultIdx(cIdx);
        }
    }

    if (extraVerifyResultIdx < report.results.size())
    {
        addResultIdx(report.recommendation.index);
        addResultIdx(extraVerifyResultIdx);
    }

    if (verifyResultIndices.empty())
    {
        return;
    }

    const bool multiLaunch = kernel.IsComposite() || kernel.HasLauncher();

    for (const size_t rIdx : verifyResultIndices)
    {
        const KernelConfiguration& cfg = report.results[rIdx].GetConfiguration();
        m_KernelRunner.SetupBuffers(kernel);
        EnergyMeasurement meas;
        try
        {
            meas = m_Engine.MeasurePowerWindow([&]() -> uint64_t
            {
                m_KernelRunner.SetPreciseMeasurementParameters(std::nullopt);
                m_KernelRunner.RunKernel(kernel, cfg, dimensions, KernelRunMode::OfflineTuning, {}, false, false);
                return 1ULL;
            }, params.verifyDurationS);
        }
        catch (...)
        {
            m_KernelRunner.CleanupBuffers(kernel);
            throw;
        }
        m_KernelRunner.CleanupBuffers(kernel);

        const double pass0KernelS = (multiLaunch || report.results[rIdx].GetResults().size() > 1)
            ? EffectiveDurationS(report.results[rIdx])
            : KernelDurationS(report.results[rIdx]);
        if (pass0KernelS > 0.0 && meas.wallS > 0.0)
        {
            meas.durationS = pass0KernelS;
            meas.busyFraction = std::min(1.0, std::max(0.0, pass0KernelS / meas.wallS));
        }

        if (meas.IsValid())
        {
            report.results[rIdx].SetEnergyMeasurement(meas);
            ++report.verifiedCount;
        }
    }

    // Re-select final recommended index if any verified measurements succeeded
    if (report.verifiedCount > 0)
    {
        double fastestS = std::numeric_limits<double>::infinity();
        double cheapestMeasuredJ = std::numeric_limits<double>::infinity();
        for (const size_t rIdx : pricedIndices)
        {
            const double durS = (multiLaunch || report.results[rIdx].GetResults().size() > 1)
                ? EffectiveDurationS(report.results[rIdx])
                : KernelDurationS(report.results[rIdx]);
            fastestS = std::min(fastestS, durS);
            if (report.results[rIdx].HasEnergyMeasurement() && report.results[rIdx].GetEnergyMeasurement().IsValid())
            {
                cheapestMeasuredJ = std::min(cheapestMeasuredJ, report.results[rIdx].GetEnergyMeasurement().energyJ);
            }
        }

        size_t bestMeasuredIdx = report.recommendedIndex;
        double bestMeasuredScore = std::numeric_limits<double>::infinity();
        bool foundVerified = false;

        for (const size_t rIdx : verifyResultIndices)
        {
            if (!report.results[rIdx].HasEnergyMeasurement() || !report.results[rIdx].GetEnergyMeasurement().IsValid())
            {
                continue;
            }
            const double tS = (multiLaunch || report.results[rIdx].GetResults().size() > 1)
                ? EffectiveDurationS(report.results[rIdx])
                : KernelDurationS(report.results[rIdx]);
            const double eJ = report.results[rIdx].GetEnergyMeasurement().energyJ;
            const bool timeOk = std::isnan(params.policy.maxSlowdown)
                || tS <= fastestS * (1.0 + params.policy.maxSlowdown);
            const bool energyOk = std::isnan(params.policy.maxEnergyIncrease) || !std::isfinite(cheapestMeasuredJ)
                || eJ <= cheapestMeasuredJ * (1.0 + params.policy.maxEnergyIncrease);
            if (!timeOk || !energyOk)
            {
                continue;
            }

            const double score = EvaluateObjectiveScore(report.results[rIdx], params.policy);
            if (!foundVerified || score < bestMeasuredScore)
            {
                bestMeasuredScore = score;
                bestMeasuredIdx = rIdx;
                foundVerified = true;
            }
        }

        if (foundVerified)
        {
            report.recommendedIndex = bestMeasuredIdx;
            report.recommendation.index = bestMeasuredIdx;
        }

        for (auto& pt : report.paretoFront)
        {
            pt.verified = report.results[pt.resultIndex].HasEnergyMeasurement()
                && report.results[pt.resultIndex].GetEnergyMeasurement().IsValid();
        }
    }
}

EnergyReport EnergyTuningOrchestrator::SimulateEnergyTuning(const Kernel& kernel,
    const std::vector<KernelResult>& recordedResults, std::unique_ptr<StopCondition> stopCondition,
    const EnergyModel& model, const EnergyTuningParameters& params)
{
    if (!model.IsValid())
    {
        throw KttException("SimulateEnergyTuning requires a valid EnergyModel");
    }

    const KernelId id = kernel.GetId();
    if (!m_ConfigurationManager.HasData(id))
    {
        m_ConfigurationManager.InitializeData(kernel);
    }

    ScoreFunctionGuard scoreGuard(m_ConfigurationManager, id, params.policy);

    const uint64_t totalConfigs = m_ConfigurationManager.GetTotalConfigurationsCount(id);
    if (stopCondition != nullptr)
    {
        stopCondition->Initialize(totalConfigs);
    }

    const bool multiLaunch = kernel.IsComposite() || kernel.HasLauncher();
    const bool pureTime = (params.policy.objective == EnergyObjective::Time && std::isnan(params.policy.maxEnergyIncrease));
    Searcher* searcher = m_ConfigurationManager.GetSearcher(id);
    const auto* egSearcher = dynamic_cast<const EnergyGuidedSearcher*>(searcher);
    const bool onlineEnergy = (egSearcher != nullptr && egSearcher->IsOnlineEnergy())
        || m_ConfigurationManager.HasMultipleParameterGroups(id);
    const bool priceDuringSearch = !pureTime
        && (onlineEnergy || (params.pruningMode == CounterPruningMode::Off && params.counterBudget == 0));

    EnergyReport report;
    std::vector<DeviceTelemetrySnapshot> telemetries;
    std::vector<std::optional<EnergyPrediction>> precomputedPreds;

    while (!m_ConfigurationManager.IsDataProcessed(id))
    {
        if (stopCondition != nullptr && stopCondition->IsFulfilled())
        {
            break;
        }

        const KernelConfiguration config = m_ConfigurationManager.GetCurrentConfiguration(id);
        KernelResult current;
        DeviceTelemetrySnapshot snap;
        std::optional<EnergyPrediction> savedPred;

        const KernelResult* matched = FindMatchingResult(recordedResults, config);
        if (matched != nullptr)
        {
            current = KernelResult(kernel.GetName(), config, matched->GetResults(), matched->GetTimestamp());
            current.SetStatus(matched->GetStatus());
            current.SetExtraDuration(matched->GetExtraDuration());
            current.SetDataMovementOverhead(matched->GetDataMovementOverhead());
            current.SetValidationOverhead(matched->GetValidationOverhead());
            current.SetFailedKernelOverhead(matched->GetFailedKernelOverhead());
            current.SetProfilingRunsOverhead(matched->GetProfilingRunsOverhead());
            current.SetProfilingOverhead(matched->GetProfilingOverhead());
            current.SetPreciseMeasurementOverhead(matched->GetPreciseMeasurementOverhead());
            if (matched->HasEnergyPrediction())
            {
                current.SetEnergyPrediction(matched->GetEnergyPrediction());
            }
            if (matched->HasEnergyMeasurement())
            {
                current.SetEnergyMeasurement(matched->GetEnergyMeasurement());
            }
            current.SetOperatingPoint(matched->GetOperatingPoint());
            snap.temperatureC = MeanTemperatureC(current);
            snap.smClockMHz = MeanSmClockMHz(current, model.ClockMHz());
            snap.memoryClockMHz = MeanMemClockMHz(current);

            if (priceDuringSearch)
            {
                if (!current.HasEnergyPrediction())
                {
                    TryPriceResult(model, kernel.GetName(), multiLaunch, current, snap, params);
                }
            }
            else if (current.HasEnergyPrediction())
            {
                savedPred = current.GetEnergyPrediction();
                current.ClearEnergyPrediction();
            }
        }
        else
        {
            current = KernelResult(kernel.GetName(), config, "");
            current.SetStatus(ResultStatus::ComputationFailed);
        }

        const Nanoseconds searcherOverhead = RunScopeTimer([this, id, &current]()
        {
            m_ConfigurationManager.CalculateNextConfiguration(id, current);
        });
        current.SetSearcherOverhead(searcherOverhead);
        report.results.push_back(std::move(current));
        telemetries.push_back(snap);
        precomputedPreds.push_back(savedPred);

        if (stopCondition != nullptr)
        {
            stopCondition->Update(report.results.back());
        }
    }

    m_ConfigurationManager.ClearData(id);

    std::vector<size_t> validSorted;
    std::vector<double> durationsS(report.results.size(), std::numeric_limits<double>::infinity());

    for (size_t i = 0; i < report.results.size(); ++i)
    {
        if (report.results[i].IsValid())
        {
            durationsS[i] = multiLaunch ? EffectiveDurationS(report.results[i]) : KernelDurationS(report.results[i]);
            validSorted.push_back(i);
        }
    }

    if (validSorted.empty())
    {
        throw KttException("SimulateEnergyTuning found no valid results for kernel " + kernel.GetName());
    }

    std::sort(validSorted.begin(), validSorted.end(), [&durationsS](const size_t a, const size_t b)
    {
        return durationsS[a] < durationsS[b];
    });

    if (pureTime)
    {
        report.recommendedIndex = validSorted.front();
        report.recommendation.index = report.recommendedIndex;
        return report;
    }

    std::vector<size_t> pricedIndices;
    std::vector<EnergyPrediction> predictions;
    RunPass2Pruning(model, params, validSorted, durationsS, telemetries, report, pricedIndices, predictions,
        [&](const size_t idx) -> bool
    {
        if (precomputedPreds[idx].has_value())
        {
            report.results[idx].SetEnergyPrediction(*precomputedPreds[idx]);
            return true;
        }
        return TryPriceResult(model, kernel.GetName(), multiLaunch, report.results[idx], telemetries[idx], params);
    });

    if (predictions.empty())
    {
        throw KttException("SimulateEnergyTuning found no results with energy predictions or CUPTI counters");
    }

    std::vector<size_t> frontLocal;
    std::vector<size_t> stepsLocal;
    size_t unpricedFastestIdx = report.results.size();
    FinalizeReportSelection(model, params, pricedIndices, predictions, report, frontLocal, stepsLocal, unpricedFastestIdx);
    return report;
}

std::vector<ParetoPoint> EnergyTuningOrchestrator::BuildParetoFront(const EnergyModel* model,
    const std::vector<KernelResult>& results, const double z)
{
    std::vector<size_t> pricedIndices;
    std::vector<EnergyPrediction> predictions;
    for (size_t i = 0; i < results.size(); ++i)
    {
        if (!results[i].IsValid())
        {
            continue;
        }
        if (results[i].HasEnergyPrediction())
        {
            pricedIndices.push_back(i);
            predictions.push_back(results[i].GetEnergyPrediction());
        }
        else
        {
            const double eJ = results[i].GetEffectiveEnergyJ();
            const double tS = results[i].GetResults().size() <= 1 && results[i].GetKernelDuration() > 0
                ? KernelDurationS(results[i])
                : EffectiveDurationS(results[i]);
            if (std::isfinite(eJ) && tS > 0.0)
            {
                EnergyPrediction synthetic;
                synthetic.kernelS = tS;
                synthetic.energyJ = eJ;
                synthetic.sdJ = 0.0;
                pricedIndices.push_back(i);
                predictions.push_back(synthetic);
            }
        }
    }

    if (predictions.empty())
    {
        return {};
    }

    const auto frontLocal = ParetoFront(predictions);
    std::vector<ParetoPoint> front;
    front.reserve(frontLocal.size());
    (void)model;
    (void)z;
    for (const size_t fLocal : frontLocal)
    {
        const size_t rIdx = pricedIndices[fLocal];
        ParetoPoint pt;
        pt.resultIndex = rIdx;
        pt.durationS = predictions[fLocal].kernelS;
        pt.energyJ = predictions[fLocal].energyJ;
        pt.sdJ = predictions[fLocal].sdJ;
        pt.verified = results[rIdx].HasEnergyMeasurement() && results[rIdx].GetEnergyMeasurement().IsValid();
        pt.operatingPoint = results[rIdx].GetOperatingPoint();
        front.push_back(pt);
    }
    return front;
}

} // namespace ktt
