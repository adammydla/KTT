#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Api/Searcher/EnergyGuidedSearcher.h>
#include <Energy/ConfigurationModel.h>

namespace ktt
{

struct EnergyGuidedSearcher::Impl
{
    static constexpr size_t RenewEvery = 50;
    static constexpr double Length = 1.0;
    static constexpr double Cap = 1.4;
    static constexpr size_t ExploreEvery = 4;

    struct TimedObservation
    {
        uint64_t index = 0;
        double score = std::numeric_limits<double>::quiet_NaN();
    };

    uint64_t currentIndex = 0;
    size_t bootstrapCount = 24;
    size_t maxCandidates = 20000;
    double explorationWeight = 0.35;
    double exploreGain = 0.2;
    uint64_t seed = 0;
    bool onlineEnergy = true;
    std::mt19937_64 rng;
    std::vector<TimedObservation> timed;
    std::vector<uint64_t> candidates;
    size_t currentPlace = 0;
    std::unique_ptr<ConfigurationModel> model;
    ScoreFunction scoreFunction;

    Impl(const size_t bootstrap, const double exploreWeight, const uint64_t s, const size_t maxCand,
        const bool online) :
        bootstrapCount(std::max<size_t>(bootstrap, 2)),
        maxCandidates(std::max<size_t>(maxCand, 100)),
        explorationWeight(exploreWeight),
        exploreGain(std::clamp(exploreWeight * 0.57, 0.0, 0.5)),
        seed(s),
        onlineEnergy(online)
    {}

    double EvaluateResultScore(const KernelResult& result) const
    {
        if (!result.IsValid())
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double score = std::numeric_limits<double>::quiet_NaN();
        if (scoreFunction)
        {
            score = scoreFunction(result);
        }
        else
        {
            const double energyJ = result.GetEffectiveEnergyJ();
            score = std::isfinite(energyJ) ? energyJ : (1e-9 * static_cast<double>(result.GetTotalDuration()));
        }
        return (std::isfinite(score) && score > 0.0) ? score : std::numeric_limits<double>::quiet_NaN();
    }

    uint64_t RandomUnexploredIndex(const Searcher& searcher)
    {
        const uint64_t totalCount = searcher.GetConfigurationsCount();
        const auto& explored = searcher.GetExploredIndices();
        if (totalCount == 0 || explored.size() >= totalCount)
        {
            return 0;
        }
        std::uniform_int_distribution<uint64_t> dist(0, totalCount - 1);
        for (size_t attempt = 0; attempt < 64; ++attempt)
        {
            const uint64_t idx = dist(rng);
            if (explored.count(idx) == 0)
            {
                return idx;
            }
        }
        return searcher.GetIndex(searcher.GetRandomConfiguration());
    }

    void BuildModel(const Searcher& searcher)
    {
        const uint64_t count = searcher.GetConfigurationsCount();
        candidates.clear();
        if (count <= maxCandidates)
        {
            candidates.resize(static_cast<size_t>(count));
            std::iota(candidates.begin(), candidates.end(), uint64_t{0});
        }
        else
        {
            std::unordered_set<uint64_t> chosen;
            chosen.reserve(maxCandidates);
            const auto add = [&](const uint64_t index)
            {
                if (chosen.insert(index).second)
                {
                    candidates.push_back(index);
                }
            };

            std::vector<TimedObservation> validBest;
            validBest.reserve(timed.size());
            for (const auto& obs : timed)
            {
                add(obs.index);
                if (!std::isnan(obs.score))
                {
                    validBest.push_back(obs);
                }
            }
            std::sort(validBest.begin(), validBest.end(), [](const TimedObservation& a, const TimedObservation& b)
            {
                return a.score < b.score;
            });

            const size_t neighbourCap = std::max<size_t>(1, maxCandidates / 6);
            for (size_t i = 0; i < validBest.size() && i < 3; ++i)
            {
                for (const auto& neighbour : searcher.GetNeighbourConfigurations(
                    searcher.GetConfiguration(validBest[i].index), 2, neighbourCap))
                {
                    add(searcher.GetIndex(neighbour));
                    if (candidates.size() >= maxCandidates)
                    {
                        break;
                    }
                }
                if (candidates.size() >= maxCandidates)
                {
                    break;
                }
            }

            std::uniform_int_distribution<uint64_t> dist(0, count - 1);
            while (candidates.size() < maxCandidates)
            {
                add(dist(rng));
            }
        }

        std::vector<std::vector<std::pair<std::string, std::string>>> encodedInputs;
        encodedInputs.reserve(candidates.size());
        std::unordered_map<uint64_t, size_t> places;
        places.reserve(candidates.size());

        for (const uint64_t candIdx : candidates)
        {
            places.emplace(candIdx, encodedInputs.size());
            encodedInputs.emplace_back();
            const KernelConfiguration cfg = searcher.GetConfiguration(candIdx);
            for (const auto& pair : cfg.GetPairs())
            {
                encodedInputs.back().emplace_back(pair.GetName(), pair.GetValueString());
            }
        }

        model = std::make_unique<ConfigurationModel>(EncodeConfigurations(encodedInputs), Length, Cap);

        const size_t obsCount = std::min(timed.size(), ConfigurationModel::MaxObservations);
        for (size_t i = 0; i < obsCount; ++i)
        {
            const auto it = places.find(timed[i].index);
            if (it != places.cend())
            {
                model->Add(it->second, timed[i].score);
            }
        }
        for (size_t i = obsCount; i < timed.size(); ++i)
        {
            const auto it = places.find(timed[i].index);
            if (it != places.cend())
            {
                model->Skip(it->second);
            }
        }

        const auto& explored = searcher.GetExploredIndices();
        for (size_t p = 0; p < candidates.size(); ++p)
        {
            if (explored.count(candidates[p]) > 0 && !model->IsObserved(p))
            {
                model->Skip(p);
            }
        }
    }
};

EnergyGuidedSearcher::EnergyGuidedSearcher(const size_t bootstrapCount, const double explorationWeight,
    const uint64_t seed, const size_t maxCandidates, const bool onlineEnergy) :
    Searcher(),
    m_Impl(std::make_unique<Impl>(bootstrapCount, explorationWeight, seed, maxCandidates, onlineEnergy))
{}

EnergyGuidedSearcher::~EnergyGuidedSearcher() = default;

void EnergyGuidedSearcher::SetScoreFunction(ScoreFunction scoreFunction)
{
    m_Impl->scoreFunction = std::move(scoreFunction);
}

bool EnergyGuidedSearcher::HasScoreFunction() const
{
    return static_cast<bool>(m_Impl->scoreFunction);
}

void EnergyGuidedSearcher::SetOnlineEnergy(const bool enabled)
{
    m_Impl->onlineEnergy = enabled;
}

bool EnergyGuidedSearcher::IsOnlineEnergy() const
{
    return m_Impl->onlineEnergy;
}

void EnergyGuidedSearcher::SetMaxCandidates(const size_t maxCandidates)
{
    m_Impl->maxCandidates = std::max<size_t>(maxCandidates, 100);
}

size_t EnergyGuidedSearcher::GetMaxCandidates() const
{
    return m_Impl->maxCandidates;
}

void EnergyGuidedSearcher::OnInitialize()
{
    m_Impl->timed.clear();
    m_Impl->candidates.clear();
    m_Impl->currentPlace = 0;
    m_Impl->model.reset();

    const uint64_t effectiveSeed = m_Impl->seed != 0 ? m_Impl->seed
        : static_cast<uint64_t>(std::random_device{}());
    m_Impl->rng.seed(effectiveSeed);

    const uint64_t count = GetConfigurationsCount();
    m_Impl->currentIndex = count > 0
        ? std::uniform_int_distribution<uint64_t>(0, count - 1)(m_Impl->rng)
        : 0;
}

void EnergyGuidedSearcher::OnReset()
{
    m_Impl->currentIndex = 0;
    m_Impl->currentPlace = 0;
    m_Impl->timed.clear();
    m_Impl->candidates.clear();
    m_Impl->model.reset();
}

bool EnergyGuidedSearcher::CalculateNextConfiguration(const KernelResult& previousResult)
{
    const double score = m_Impl->EvaluateResultScore(previousResult);
    m_Impl->timed.push_back({m_Impl->currentIndex, score});

    const uint64_t totalCount = GetConfigurationsCount();
    if (totalCount == 0 || GetUnexploredConfigurationsCount() == 0)
    {
        return false;
    }

    const size_t effectiveBootstrap = static_cast<size_t>(std::min<uint64_t>(m_Impl->bootstrapCount, totalCount));
    if (m_Impl->timed.size() < effectiveBootstrap)
    {
        m_Impl->currentIndex = m_Impl->RandomUnexploredIndex(*this);
        return true;
    }

    const bool learning = m_Impl->timed.size() <= ConfigurationModel::MaxObservations;
    const bool partial = totalCount > m_Impl->maxCandidates;

    if (m_Impl->model == nullptr || (learning && partial && m_Impl->timed.size() % Impl::RenewEvery == 0))
    {
        m_Impl->BuildModel(*this);
    }
    else if (m_Impl->currentPlace < m_Impl->candidates.size())
    {
        if (learning && m_Impl->model->Observations() < ConfigurationModel::MaxObservations)
        {
            m_Impl->model->Add(m_Impl->currentPlace, score);
        }
        else
        {
            m_Impl->model->Skip(m_Impl->currentPlace);
        }
    }

    const double beyond = (m_Impl->timed.size() % Impl::ExploreEvery == 0 && m_Impl->exploreGain > 0.0)
        ? -std::log(1.0 - m_Impl->exploreGain)
        : 0.0;

    const auto& explored = GetExploredIndices();
    while (true)
    {
        const size_t nextPlace = m_Impl->model->Next({}, beyond);
        m_Impl->currentPlace = nextPlace;
        if (nextPlace >= m_Impl->candidates.size())
        {
            m_Impl->currentIndex = m_Impl->RandomUnexploredIndex(*this);
            break;
        }
        const uint64_t nextIdx = m_Impl->candidates[nextPlace];
        if (explored.count(nextIdx) == 0)
        {
            m_Impl->currentIndex = nextIdx;
            break;
        }
        m_Impl->model->Skip(nextPlace);
    }
    return true;
}

KernelConfiguration EnergyGuidedSearcher::GetCurrentConfiguration() const
{
    return GetConfiguration(m_Impl->currentIndex);
}

} // namespace ktt
