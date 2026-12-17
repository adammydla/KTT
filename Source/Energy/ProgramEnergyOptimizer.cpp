#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

#include <Api/KttException.h>
#include <Energy/EnergyTuningOrchestrator.h>
#include <Energy/ProgramEnergyOptimizer.h>

namespace ktt
{

namespace
{

constexpr size_t MaxExactDpKernels = 8;
constexpr size_t MaxExactDpStates = 25000;
constexpr size_t MaxExactDpRawExpand = 250000;
constexpr double SameClockTolerance = 0.01;

double CandidateEnergyJ(const ProgramKernelCandidate& cand)
{
    if (!cand.prediction.clockPriced && cand.measurement.IsValid() && std::isfinite(cand.measurement.energyJ))
    {
        return cand.measurement.energyJ;
    }
    return cand.prediction.energyJ;
}

double CandidateSdJ(const ProgramKernelCandidate& cand)
{
    if (!cand.prediction.clockPriced && cand.measurement.IsValid() && std::isfinite(cand.measurement.energyJ))
    {
        return 0.0;
    }
    return cand.prediction.sdJ;
}

double ClockDistance(const double pointMHz, const double calibrationMHz)
{
    if (pointMHz < 0.0)
    {
        return std::numeric_limits<double>::infinity();
    }
    if (pointMHz == 0.0 || std::isnan(calibrationMHz) || !(calibrationMHz > 0.0))
    {
        return 0.0;
    }
    const double distance = std::abs(pointMHz / calibrationMHz - 1.0);
    return distance <= SameClockTolerance ? 0.0 : distance;
}

struct DpState
{
    double timeS = 0.0;
    double energyJ = 0.0;
    double varJ = 0.0;
    std::vector<size_t> picks;
};

std::vector<size_t> UndominatedKernelFront(const std::vector<ProgramKernelCandidate>& candidates,
    const std::vector<size_t>& allowed)
{
    std::vector<size_t> order = allowed;
    std::sort(order.begin(), order.end(), [&candidates](const size_t a, const size_t b)
    {
        const double ta = candidates[a].prediction.kernelS;
        const double tb = candidates[b].prediction.kernelS;
        if (ta != tb)
        {
            return ta < tb;
        }
        return CandidateEnergyJ(candidates[a]) < CandidateEnergyJ(candidates[b]);
    });

    std::vector<size_t> front;
    for (const size_t idx : order)
    {
        if (front.empty() || CandidateEnergyJ(candidates[idx]) < CandidateEnergyJ(candidates[front.back()]))
        {
            front.push_back(idx);
        }
    }
    return front;
}

std::vector<size_t> LowerHullIndices(const std::vector<ProgramKernelCandidate>& candidates,
    const std::vector<size_t>& front)
{
    const auto t = [&candidates](const size_t i) { return candidates[i].prediction.kernelS; };
    const auto e = [&candidates](const size_t i) { return CandidateEnergyJ(candidates[i]); };

    std::vector<size_t> hull;
    for (const size_t i : front)
    {
        if (!hull.empty() && !(e(i) < e(hull.back())))
        {
            continue;
        }
        while (hull.size() >= 2)
        {
            const size_t o = hull[hull.size() - 2];
            const size_t a = hull.back();
            if ((t(a) - t(o)) * (e(i) - e(o)) - (e(a) - e(o)) * (t(i) - t(o)) > 0.0)
            {
                break;
            }
            hull.pop_back();
        }
        hull.push_back(i);
    }
    return hull;
}

std::vector<DpState> ParetoPruneStates(std::vector<DpState> states)
{
    std::sort(states.begin(), states.end(), [](const DpState& a, const DpState& b)
    {
        if (a.timeS != b.timeS)
        {
            return a.timeS < b.timeS;
        }
        return a.energyJ < b.energyJ;
    });

    std::vector<DpState> pruned;
    pruned.reserve(states.size());
    for (auto& st : states)
    {
        if (pruned.empty() || st.energyJ < pruned.back().energyJ)
        {
            pruned.push_back(std::move(st));
        }
    }
    return pruned;
}

std::vector<DpState> ComposeWithHull(const std::vector<ProgramKernelInput>& inputs,
    const std::vector<std::vector<size_t>>& kernelFronts)
{
    const size_t K = inputs.size();
    std::vector<std::vector<size_t>> hulls(K);
    std::vector<size_t> pos(K, 0);

    DpState cur;
    cur.picks.assign(K, 0);
    for (size_t k = 0; k < K; ++k)
    {
        hulls[k] = LowerHullIndices(inputs[k].candidates, kernelFronts[k]);
        if (hulls[k].empty())
        {
            return {};
        }
        const size_t cIdx = hulls[k].front();
        cur.picks[k] = cIdx;
        const double w = inputs[k].weight;
        cur.timeS += w * inputs[k].candidates[cIdx].prediction.kernelS;
        cur.energyJ += w * CandidateEnergyJ(inputs[k].candidates[cIdx]);
        const double s = w * CandidateSdJ(inputs[k].candidates[cIdx]);
        cur.varJ += s * s;
    }

    std::vector<DpState> points;
    points.push_back(cur);

    while (true)
    {
        size_t bestKernel = K;
        double bestSlope = -1.0;
        for (size_t k = 0; k < K; ++k)
        {
            if (pos[k] + 1 >= hulls[k].size())
            {
                continue;
            }
            const auto& fromCand = inputs[k].candidates[hulls[k][pos[k]]];
            const auto& toCand = inputs[k].candidates[hulls[k][pos[k] + 1]];
            const double dt = toCand.prediction.kernelS - fromCand.prediction.kernelS;
            const double dE = CandidateEnergyJ(fromCand) - CandidateEnergyJ(toCand);
            const double slope = dt > 0.0 ? (dE / dt) : std::numeric_limits<double>::infinity();
            if (bestKernel == K || slope > bestSlope)
            {
                bestKernel = k;
                bestSlope = slope;
            }
        }
        if (bestKernel == K)
        {
            break;
        }

        const size_t oldIdx = hulls[bestKernel][pos[bestKernel]];
        ++pos[bestKernel];
        const size_t newIdx = hulls[bestKernel][pos[bestKernel]];
        const double w = inputs[bestKernel].weight;
        const auto& fromCand = inputs[bestKernel].candidates[oldIdx];
        const auto& toCand = inputs[bestKernel].candidates[newIdx];

        cur.picks[bestKernel] = newIdx;
        cur.timeS += w * (toCand.prediction.kernelS - fromCand.prediction.kernelS);
        cur.energyJ += w * (CandidateEnergyJ(toCand) - CandidateEnergyJ(fromCand));
        const double oldSd = w * CandidateSdJ(fromCand);
        const double newSd = w * CandidateSdJ(toCand);
        cur.varJ = std::max(0.0, cur.varJ - oldSd * oldSd + newSd * newSd);
        points.push_back(cur);
    }

    return ParetoPruneStates(std::move(points));
}

bool TryComposeExactDp(const std::vector<ProgramKernelInput>& inputs,
    const std::vector<std::vector<size_t>>& kernelFronts, std::vector<DpState>& outStates)
{
    const size_t K = inputs.size();
    if (K == 0 || K > MaxExactDpKernels)
    {
        return false;
    }

    std::vector<DpState> states(1);
    states[0].picks.assign(K, 0);

    for (size_t k = 0; k < K; ++k)
    {
        const auto& front = kernelFronts[k];
        if (front.empty())
        {
            return false;
        }
        if (states.size() > MaxExactDpRawExpand / std::max<size_t>(1, front.size()))
        {
            return false;
        }

        std::vector<DpState> next;
        next.reserve(states.size() * front.size());
        const double w = inputs[k].weight;
        for (const auto& base : states)
        {
            for (const size_t cIdx : front)
            {
                const auto& cand = inputs[k].candidates[cIdx];
                DpState st = base;
                st.picks[k] = cIdx;
                st.timeS += w * cand.prediction.kernelS;
                st.energyJ += w * CandidateEnergyJ(cand);
                const double s = w * CandidateSdJ(cand);
                st.varJ += s * s;
                next.push_back(std::move(st));
            }
        }

        states = ParetoPruneStates(std::move(next));
        if (states.size() > MaxExactDpStates)
        {
            return false;
        }
    }

    outStates = std::move(states);
    return true;
}

std::vector<DpState> ComposeKernelSets(const std::vector<ProgramKernelInput>& inputs,
    const std::vector<std::vector<size_t>>& allowedPerKernel, bool& outUsedDp)
{
    const size_t K = inputs.size();
    std::vector<std::vector<size_t>> fronts(K);
    for (size_t k = 0; k < K; ++k)
    {
        fronts[k] = UndominatedKernelFront(inputs[k].candidates, allowedPerKernel[k]);
        if (fronts[k].empty())
        {
            outUsedDp = false;
            return {};
        }
    }

    std::vector<DpState> dpStates;
    if (TryComposeExactDp(inputs, fronts, dpStates))
    {
        outUsedDp = true;
        return dpStates;
    }

    outUsedDp = false;
    return ComposeWithHull(inputs, fronts);
}

double PortfolioPairSd(const std::vector<ProgramKernelInput>& inputs, const DpState& a, const DpState& b)
{
    double varSum = 0.0;
    for (size_t k = 0; k < inputs.size(); ++k)
    {
        if (a.picks[k] == b.picks[k])
        {
            continue;
        }
        const double w = inputs[k].weight;
        const double sa = w * CandidateSdJ(inputs[k].candidates[a.picks[k]]);
        const double sb = w * CandidateSdJ(inputs[k].candidates[b.picks[k]]);
        varSum += sa * sa + sb * sb;
    }
    return std::sqrt(varSum);
}

double PortfolioScore(const DpState& st, const EnergyObjective obj)
{
    switch (obj)
    {
    case EnergyObjective::Time:
    case EnergyObjective::BoundedEnergyIncrease:
        return st.timeS;
    case EnergyObjective::Edp:
    case EnergyObjective::Pareto:
        return st.energyJ * st.timeS;
    case EnergyObjective::Ed2p:
        return st.energyJ * st.timeS * st.timeS;
    case EnergyObjective::Energy:
    case EnergyObjective::BoundedSlowdown:
        return st.energyJ;
    }
    return st.energyJ;
}

size_t SelectPortfolioIndex(const std::vector<ProgramKernelInput>& inputs, const std::vector<DpState>& front,
    const EnergyTradeoffPolicy& policy)
{
    if (front.empty())
    {
        throw KttException("ComposeProgram produced an empty program Pareto front");
    }

    const double fastestS = front.front().timeS;
    const size_t cheapestIdx = front.size() - 1;
    const double cheapestJ = front[cheapestIdx].energyJ;

    if (policy.objective == EnergyObjective::BoundedSlowdown
        && (std::isnan(policy.maxSlowdown) || policy.maxSlowdown < 0.0))
    {
        throw KttException("ComposeProgram: BoundedSlowdown requires non-negative maxSlowdown");
    }
    if (policy.objective == EnergyObjective::BoundedEnergyIncrease
        && (std::isnan(policy.maxEnergyIncrease) || policy.maxEnergyIncrease < 0.0))
    {
        throw KttException("ComposeProgram: BoundedEnergyIncrease requires non-negative maxEnergyIncrease");
    }

    size_t bestIdx = front.size();
    double bestScore = std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < front.size(); ++i)
    {
        const auto& st = front[i];
        const bool timeOk = std::isnan(policy.maxSlowdown) || st.timeS <= fastestS * (1.0 + policy.maxSlowdown);
        bool energyOk = true;
        if (!std::isnan(policy.maxEnergyIncrease))
        {
            const double pairSd = (policy.slackZ > 0.0) ? PortfolioPairSd(inputs, st, front[cheapestIdx]) : 0.0;
            energyOk = st.energyJ <= cheapestJ * (1.0 + policy.maxEnergyIncrease) + policy.slackZ * pairSd;
        }
        if (!timeOk || !energyOk)
        {
            continue;
        }

        const double score = PortfolioScore(st, policy.objective);
        if (bestIdx == front.size() || score < bestScore)
        {
            bestScore = score;
            bestIdx = i;
        }
    }

    if (bestIdx == front.size())
    {
        throw KttException("No program portfolio satisfies the requested tradeoff constraints");
    }
    return bestIdx;
}

double EffectiveKernelDurationS(const KernelResult& result)
{
    if (result.GetResults().size() <= 1 && result.GetKernelDuration() > 0)
    {
        return static_cast<double>(result.GetKernelDuration()) * 1e-9;
    }
    const Nanoseconds total = result.GetTotalDuration();
    const Nanoseconds kernel = result.GetKernelDuration();
    const Nanoseconds chosen = total > 0 ? total : kernel;
    return static_cast<double>(chosen) * 1e-9;
}

bool NeedsControllerApply(const HardwareOperatingPoint& op)
{
    return op.smClockMHz.has_value() || op.memoryClockMHz.has_value() || op.powerLimitW.has_value();
}

void ValidateControllerSupport(const HardwareController* controller, const HardwareOperatingPoint& op)
{
    if (op.smClockMHz.has_value() && (controller == nullptr || !controller->SupportsClockLock()))
    {
        throw KttException("HardwareController does not support SM clock locking required by operating point: "
            + op.GetLabel());
    }
    if (op.memoryClockMHz.has_value() && (controller == nullptr || !controller->SupportsMemoryClockLock()))
    {
        throw KttException("HardwareController does not support memory clock locking required by operating point: "
            + op.GetLabel());
    }
    if (op.powerLimitW.has_value() && (controller == nullptr || !controller->SupportsPowerLimit()))
    {
        throw KttException("HardwareController does not support power limit control required by operating point: "
            + op.GetLabel());
    }
}

size_t PickCalibrationOpIndex(const EnergyModel& model, const std::vector<HardwareOperatingPoint>& opPoints)
{
    if (opPoints.empty())
    {
        return 0;
    }
    const double calSm = model.ClockMHz();
    const double calMem = model.MemoryClockMHz();
    double maxPowerLimitW = 0.0;
    for (const auto& op : opPoints)
    {
        if (op.powerLimitW.has_value())
        {
            maxPowerLimitW = std::max(maxPowerLimitW, *op.powerLimitW);
        }
    }

    auto scoreOp = [&](const HardwareOperatingPoint& op)
    {
        const double smVal = op.freeClock ? -1.0 : op.smClockMHz.value_or(0.0);
        const double memVal = op.memoryClockMHz.value_or(0.0);
        const int limitRank = (!op.powerLimitW.has_value() || *op.powerLimitW >= maxPowerLimitW - 0.5) ? 0 : 1;
        return std::make_tuple(ClockDistance(smVal, calSm), ClockDistance(memVal, calMem), limitRank);
    };

    size_t bestIdx = 0;
    auto bestScore = scoreOp(opPoints[0]);
    for (size_t i = 1; i < opPoints.size(); ++i)
    {
        const auto candidateScore = scoreOp(opPoints[i]);
        if (candidateScore < bestScore)
        {
            bestScore = candidateScore;
            bestIdx = i;
        }
    }
    return bestIdx;
}

} // namespace

ProgramEnergyOptimizer::ProgramEnergyOptimizer(ComputeEngine& engine, KernelRunner& kernelRunner,
    KernelManager& kernelManager, ConfigurationManager& configManager) :
    m_Engine(engine),
    m_KernelRunner(kernelRunner),
    m_KernelManager(kernelManager),
    m_ConfigurationManager(configManager)
{}

ProgramEnergyResult ProgramEnergyOptimizer::ComposeProgram(const EnergyModel& model,
    const std::vector<ProgramKernelInput>& kernelInputs, const EnergyTuningParameters& params, bool* outUsedExactDp)
{
    (void)model;
    if (kernelInputs.empty())
    {
        throw KttException("ComposeProgram requires at least one kernel");
    }

    const size_t K = kernelInputs.size();
    bool hasEligible = false;
    bool hasUnverifiedBeyond = false;
    const bool pureTime = (params.policy.objective == EnergyObjective::Time && std::isnan(params.policy.maxEnergyIncrease));
    const auto isVerifiedOrPriced = [](const ProgramKernelCandidate& c)
    {
        return c.prediction.clockPriced || c.measurement.IsValid();
    };

    for (size_t k = 0; k < K; ++k)
    {
        if (!(kernelInputs[k].weight > 0.0) || !std::isfinite(kernelInputs[k].weight))
        {
            throw KttException("Program kernel weight must be positive and finite");
        }
        if (kernelInputs[k].candidates.empty())
        {
            throw KttException("ComposeProgram kernel input has no candidates");
        }
        for (const auto& c : kernelInputs[k].candidates)
        {
            if (isVerifiedOrPriced(c))
            {
                hasEligible = true;
            }
            else
            {
                hasUnverifiedBeyond = true;
            }
        }
    }

    const bool filterBeyond = !pureTime && hasEligible && hasUnverifiedBeyond;
    const auto isAllowedCandidate = [filterBeyond, &isVerifiedOrPriced](const ProgramKernelCandidate& c)
    {
        return !filterBeyond || isVerifiedOrPriced(c);
    };

    std::vector<DpState> frontStates;
    bool usedDp = false;

    if (params.clockScope == ClockScope::Program)
    {
        // Discover operating points common to every kernel
        std::vector<HardwareOperatingPoint> sharedOps;
        for (const auto& cand : kernelInputs[0].candidates)
        {
            const HardwareOperatingPoint& op = cand.operatingPoint;
            if (std::find(sharedOps.cbegin(), sharedOps.cend(), op) != sharedOps.cend())
            {
                continue;
            }
            bool inAll = true;
            for (size_t k = 1; k < K; ++k)
            {
                const bool found = std::any_of(kernelInputs[k].candidates.cbegin(), kernelInputs[k].candidates.cend(),
                    [&op](const ProgramKernelCandidate& c) { return c.operatingPoint == op; });
                if (!found)
                {
                    inAll = false;
                    break;
                }
            }
            if (inAll)
            {
                sharedOps.push_back(op);
            }
        }

        if (sharedOps.empty())
        {
            throw KttException("ClockScope::Program found no HardwareOperatingPoint common to all kernels");
        }

        bool allDp = true;
        std::vector<DpState> combined;
        for (const auto& op : sharedOps)
        {
            std::vector<std::vector<size_t>> allowed(K);
            for (size_t k = 0; k < K; ++k)
            {
                for (size_t i = 0; i < kernelInputs[k].candidates.size(); ++i)
                {
                    const auto& cand = kernelInputs[k].candidates[i];
                    if (cand.operatingPoint == op && isAllowedCandidate(cand))
                    {
                        allowed[k].push_back(i);
                    }
                }
            }
            if (std::any_of(allowed.cbegin(), allowed.cend(), [](const auto& a) { return a.empty(); }))
            {
                continue;
            }
            bool localDp = false;
            auto localStates = ComposeKernelSets(kernelInputs, allowed, localDp);
            allDp = allDp && localDp;
            combined.insert(combined.end(), std::make_move_iterator(localStates.begin()),
                std::make_move_iterator(localStates.end()));
        }
        frontStates = ParetoPruneStates(std::move(combined));
        usedDp = allDp;
    }
    else
    {
        std::vector<std::vector<size_t>> allowed(K);
        for (size_t k = 0; k < K; ++k)
        {
            for (size_t i = 0; i < kernelInputs[k].candidates.size(); ++i)
            {
                if (isAllowedCandidate(kernelInputs[k].candidates[i]))
                {
                    allowed[k].push_back(i);
                }
            }
            if (allowed[k].empty())
            {
                allowed[k].resize(kernelInputs[k].candidates.size());
                std::iota(allowed[k].begin(), allowed[k].end(), size_t{0});
            }
        }
        frontStates = ComposeKernelSets(kernelInputs, allowed, usedDp);
    }

    if (outUsedExactDp != nullptr)
    {
        *outUsedExactDp = usedDp;
    }

    const size_t chosenIdx = SelectPortfolioIndex(kernelInputs, frontStates, params.policy);

    ProgramEnergyResult output;
    output.paretoPortfolios.reserve(frontStates.size());
    output.paretoFront.reserve(frontStates.size());

    for (size_t i = 0; i < frontStates.size(); ++i)
    {
        const auto& st = frontStates[i];
        std::vector<ProgramChoice> portfolio;
        portfolio.reserve(K);
        bool allVerified = true;
        for (size_t k = 0; k < K; ++k)
        {
            const auto& cand = kernelInputs[k].candidates[st.picks[k]];
            ProgramChoice choice;
            choice.kernelId = kernelInputs[k].kernelId != InvalidKernelId ? kernelInputs[k].kernelId : cand.kernelId;
            choice.configuration = cand.configuration;
            choice.operatingPoint = cand.operatingPoint;
            choice.prediction = cand.prediction;
            choice.measurement = cand.measurement;
            choice.weight = kernelInputs[k].weight;
            choice.result = cand.result;
            allVerified = allVerified && cand.measurement.IsValid();
            portfolio.push_back(std::move(choice));
        }

        ParetoPoint pt;
        pt.resultIndex = i;
        pt.durationS = st.timeS;
        pt.energyJ = st.energyJ;
        pt.sdJ = std::sqrt(st.varJ);
        pt.verified = allVerified && K > 0;
        if (K > 0)
        {
            bool sameOp = true;
            for (size_t k = 1; k < K; ++k)
            {
                if (portfolio[k].operatingPoint != portfolio[0].operatingPoint)
                {
                    sameOp = false;
                    break;
                }
            }
            if (sameOp)
            {
                pt.operatingPoint = portfolio[0].operatingPoint;
            }
        }
        output.paretoFront.push_back(std::move(pt));
        output.paretoPortfolios.push_back(std::move(portfolio));
    }

    // Build z-sigma significant Pareto steps
    std::vector<size_t> stepIndices;
    for (size_t i = 0; i < frontStates.size(); ++i)
    {
        if (stepIndices.empty())
        {
            stepIndices.push_back(i);
            continue;
        }
        const size_t prevIdx = stepIndices.back();
        const double dE = frontStates[prevIdx].energyJ - frontStates[i].energyJ;
        const double pairSd = PortfolioPairSd(kernelInputs, frontStates[i], frontStates[prevIdx]);
        if (dE > params.policy.z * pairSd)
        {
            stepIndices.push_back(i);
        }
    }
    for (size_t s = 1; s < stepIndices.size(); ++s)
    {
        const size_t fromIdx = stepIndices[s - 1];
        const size_t toIdx = stepIndices[s];
        const double dt = frontStates[toIdx].timeS - frontStates[fromIdx].timeS;
        const double dE = frontStates[fromIdx].energyJ - frontStates[toIdx].energyJ;
        const double pairSd = PortfolioPairSd(kernelInputs, frontStates[toIdx], frontStates[fromIdx]);

        ParetoTradeStep step;
        step.fromIndex = fromIdx;
        step.toIndex = toIdx;
        step.deltaTimeS = dt;
        step.deltaEnergyJ = dE;
        step.joulesPerSecond = dt > 0.0 ? dE / dt : std::numeric_limits<double>::infinity();
        step.zScore = pairSd > 0.0 ? dE / pairSd : std::numeric_limits<double>::infinity();
        output.paretoSteps.push_back(step);
    }

    output.choices = output.paretoPortfolios[chosenIdx];
    output.totalEnergyJ = frontStates[chosenIdx].energyJ;
    output.totalTimeS = frontStates[chosenIdx].timeS;
    output.totalSdJ = std::sqrt(frontStates[chosenIdx].varJ);
    return output;
}

ProgramEnergyResult ProgramEnergyOptimizer::TuneProgramEnergy(const std::vector<ProgramKernelSpec>& specs,
    const EnergyModel& model, const EnergyTuningParameters& params, HardwareController* controller)
{
    if (!model.IsValid())
    {
        throw KttException("TuneProgramEnergy requires a valid EnergyModel (call SetEnergyModel() first)");
    }
    if (specs.empty())
    {
        throw KttException("TuneProgramEnergy requires at least one ProgramKernelSpec");
    }
    for (const auto& spec : specs)
    {
        if (!(spec.weight > 0.0) || !std::isfinite(spec.weight))
        {
            throw KttException("TuneProgramEnergy kernel weight must be positive and finite");
        }
    }

    HardwareOperatingPoint freeDefault;
    freeDefault.freeClock = true;
    const std::vector<HardwareOperatingPoint> opPoints = params.hardwareSpace.IsEmpty()
        ? std::vector<HardwareOperatingPoint>{freeDefault}
        : params.hardwareSpace.Expand();

    for (const auto& op : opPoints)
    {
        if (NeedsControllerApply(op))
        {
            ValidateControllerSupport(controller, op);
        }
    }

    OperatingPointGuard guard(controller);
    const size_t calIdx = PickCalibrationOpIndex(model, opPoints);
    if (NeedsControllerApply(opPoints[calIdx]))
    {
        guard.Apply(opPoints[calIdx]);
    }

    // Step 1: Single-clock CUPTI counter collection for surviving configurations of each kernel
    struct CapturedConfig
    {
        KernelConfiguration config;
        KernelResult baseResultWithCounters;
        bool multiLaunch = false;
        std::vector<CounterValues> launchCounters;
        std::vector<std::string> launchNames;
    };

    std::vector<std::vector<CapturedConfig>> capturedByKernel(specs.size());
    EnergyTuningOrchestrator orchestrator(m_Engine, m_KernelRunner, m_ConfigurationManager);

    for (size_t k = 0; k < specs.size(); ++k)
    {
        const auto& spec = specs[k];
        const Kernel& kernel = m_KernelManager.GetKernel(spec.kernelId);
        const bool multiLaunch = kernel.IsComposite() || kernel.HasLauncher();

        auto recordResult = [&](const KernelResult& res)
        {
            const auto& comps = res.GetResults();
            if (!res.IsValid() || comps.empty())
            {
                return;
            }
            const bool hasCounters = std::all_of(comps.cbegin(), comps.cend(), [](const ComputationResult& c)
            {
                return c.HasProfilingData() && !c.GetProfilingData().GetCounters().empty();
            });
            if (!hasCounters)
            {
                return;
            }
            CapturedConfig cap;
            cap.config = res.GetConfiguration();
            cap.baseResultWithCounters = res;
            cap.multiLaunch = multiLaunch || comps.size() > 1;
            for (const auto& comp : comps)
            {
                cap.launchCounters.push_back(EnergyTuningOrchestrator::ExtractCounters(comp));
                cap.launchNames.push_back(comp.GetKernelFunction());
            }
            capturedByKernel[k].push_back(std::move(cap));
        };

        if (spec.fixedConfiguration.has_value())
        {
            m_Engine.SetPowerCollectionMode(PowerCollectionMode::OnDemand);
            m_Engine.SetProfiling(false);
            KernelResult timing = m_KernelRunner.RunKernel(kernel, *spec.fixedConfiguration, spec.dimensions,
                KernelRunMode::OfflineTuning, {}, true);
            m_KernelRunner.ClearReferenceResult(kernel);
            if (!timing.IsValid())
            {
                throw KttException("Fixed configuration failed for kernel " + kernel.GetName());
            }
            m_Engine.SetProfilingCounters(model.Counters());
            KernelResult profiled = m_KernelRunner.RunKernelWithLauncherProfiling(kernel, *spec.fixedConfiguration,
                spec.dimensions, KernelRunMode::OfflineTuning, {}, &timing);
            recordResult(profiled);
        }
        else
        {
            EnergyTuningParameters captureParams = params;
            captureParams.verifyContenders = false;
            // Capture cleanly even when clocks are unlocked or multiple clocks will be swept later
            if (opPoints.size() > 1 || opPoints[calIdx].freeClock)
            {
                captureParams.strictModel = false;
            }
            m_ConfigurationManager.ClearData(spec.kernelId, false);
            const auto report = orchestrator.TuneEnergy(kernel, spec.dimensions, nullptr, model, captureParams,
                std::nullopt, false, {});
            for (const auto& res : report.results)
            {
                if (res.IsValid() && res.HasEnergyPrediction())
                {
                    recordResult(res);
                }
            }
        }

        if (capturedByKernel[k].empty())
        {
            throw KttException("TuneProgramEnergy captured no valid CUPTI-profiled configurations for kernel "
                + kernel.GetName());
        }
    }

    // Step 2: Operating-point sweep (re-timing surviving configs + re-pricing single captured counter set)
    std::vector<ProgramKernelInput> inputs(specs.size());
    for (size_t k = 0; k < specs.size(); ++k)
    {
        inputs[k].kernelId = specs[k].kernelId;
        inputs[k].weight = specs[k].weight;
    }

    const uint64_t timedLaunches = std::max<uint64_t>(1, params.timedLaunches);

    for (size_t oIdx = 0; oIdx < opPoints.size(); ++oIdx)
    {
        const auto& op = opPoints[oIdx];
        if (NeedsControllerApply(op))
        {
            guard.Apply(op);
        }
        else
        {
            guard.ResetNow();
        }

        const bool sustainWarmup = (params.sustainDurationS > 0.0)
            && (op.freeClock || op.powerLimitW.has_value());

        for (size_t k = 0; k < specs.size(); ++k)
        {
            const auto& spec = specs[k];
            const Kernel& kernel = m_KernelManager.GetKernel(spec.kernelId);

            for (const auto& cap : capturedByKernel[k])
            {
                if (sustainWarmup)
                {
                    m_KernelRunner.SetupBuffers(kernel);
                    try
                    {
                        const auto startWarm = std::chrono::steady_clock::now();
                        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - startWarm).count()
                            < params.sustainDurationS)
                        {
                            m_KernelRunner.SetPreciseMeasurementParameters(std::nullopt);
                            m_KernelRunner.RunKernel(kernel, cap.config, spec.dimensions,
                                KernelRunMode::OfflineTuning, {}, false, false);
                        }
                    }
                    catch (...)
                    {
                        m_KernelRunner.CleanupBuffers(kernel);
                        throw;
                    }
                    m_KernelRunner.CleanupBuffers(kernel);
                }

                KernelResult timedRun;
                if (opPoints.size() == 1 && oIdx == calIdx && !sustainWarmup)
                {
                    timedRun = cap.baseResultWithCounters;
                }
                else
                {
                    std::vector<std::pair<Nanoseconds, KernelResult>> runs;
                    runs.reserve(static_cast<size_t>(timedLaunches));
                    for (uint64_t l = 0; l < timedLaunches; ++l)
                    {
                        m_KernelRunner.SetPreciseMeasurementParameters(std::nullopt);
                        KernelResult r = m_KernelRunner.RunKernel(kernel, cap.config, spec.dimensions,
                            KernelRunMode::OfflineTuning, {}, true, false);
                        if (r.IsValid())
                        {
                            runs.emplace_back(r.GetTotalDuration(), std::move(r));
                        }
                    }
                    if (runs.empty())
                    {
                        continue;
                    }
                    std::sort(runs.begin(), runs.end(), [](const auto& a, const auto& b)
                    {
                        return a.first < b.first;
                    });
                    timedRun = std::move(runs[runs.size() / 2].second);
                }

                const DeviceTelemetrySnapshot snap = m_Engine.QueryDeviceTelemetry();
                const double targetSmClock = op.smClockMHz.has_value()
                    ? *op.smClockMHz
                    : (!std::isnan(snap.smClockMHz) ? snap.smClockMHz : model.ClockMHz());
                const double targetMemClock = op.memoryClockMHz.has_value()
                    ? *op.memoryClockMHz
                    : snap.memoryClockMHz;
                const double targetLimitW = op.powerLimitW.has_value()
                    ? *op.powerLimitW
                    : model.PowerLimitW();

                EnergyPrediction pred;
                if (cap.multiLaunch && cap.launchCounters.size() > 1)
                {
                    const auto& comps = timedRun.GetResults();
                    std::vector<ComputationLaunch> launches;
                    launches.reserve(cap.launchCounters.size());
                    double sumS = 0.0;
                    for (size_t i = 0; i < cap.launchCounters.size(); ++i)
                    {
                        double ks = i < comps.size() ? static_cast<double>(comps[i].GetDuration()) * 1e-9 : 0.0;
                        if (!(ks > 0.0))
                        {
                            ks = EffectiveKernelDurationS(timedRun) / static_cast<double>(cap.launchCounters.size());
                        }
                        sumS += ks;
                        launches.push_back({cap.launchNames[i], 1.0, cap.launchCounters[i], ks,
                            targetSmClock, targetMemClock});
                    }
                    const double totalWallS = std::max(sumS, EffectiveKernelDurationS(timedRun));
                    pred = model.PredictComputation(launches, totalWallS, snap.temperatureC, targetSmClock,
                        params.gapBelowBaselineW, params.strictModel, kernel.GetName(), targetMemClock, targetLimitW);
                }
                else
                {
                    const double ks = EffectiveKernelDurationS(timedRun);
                    pred = model.Predict(cap.launchCounters[0], ks, snap.temperatureC, targetSmClock,
                        params.strictModel, kernel.GetName(), targetMemClock, targetLimitW);
                }

                timedRun.SetEnergyPrediction(pred);
                timedRun.SetOperatingPoint(op);

                ProgramKernelCandidate cand;
                cand.kernelId = spec.kernelId;
                cand.configuration = cap.config;
                cand.operatingPoint = op;
                cand.prediction = pred;
                cand.result = std::move(timedRun);
                inputs[k].candidates.push_back(std::move(cand));
            }
        }
    }

    guard.ResetNow();
    return ComposeProgram(model, inputs, params);
}

} // namespace ktt
