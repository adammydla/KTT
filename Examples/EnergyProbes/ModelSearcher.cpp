#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "ModelSearcher.h"

ModelSearcher::ModelSearcher(const size_t firstRandom, const size_t maxCandidates, const std::optional<uint32_t> seed) :
    m_FirstRandom(std::max<size_t>(firstRandom, 2)),
    m_MaxCandidates(std::max<size_t>(maxCandidates, 100)),
    m_Generator(seed.has_value() ? seed.value() : std::random_device{}())
{}

void ModelSearcher::OnInitialize()
{
    m_Timed.clear();
    m_Candidates.clear();
    m_Model.reset();
    m_Index = std::uniform_int_distribution<uint64_t>(0, GetConfigurationsCount() - 1)(m_Generator);
}

bool ModelSearcher::CalculateNextConfiguration(const ktt::KernelResult& previousResult)
{
    const double seconds = previousResult.IsValid() ? 1e-9 * static_cast<double>(previousResult.GetTotalDuration())
        : std::numeric_limits<double>::quiet_NaN();
    m_Timed.push_back({m_Index, seconds});
    if (GetUnexploredConfigurationsCount() == 0)
    {
        return false;
    }
    if (m_Timed.size() < m_FirstRandom)
    {
        m_Index = RandomIndex();
        return true;
    }

    const bool learning = m_Timed.size() <= ConfigurationModel::MaxObservations;
    const bool partial = GetConfigurationsCount() > m_MaxCandidates;
    if (m_Model == nullptr || (learning && partial && m_Timed.size() % RenewEvery == 0))
    {
        BuildModel();
    }
    else if (m_Current < m_Candidates.size())
    {
        learning ? m_Model->Add(m_Current, seconds) : m_Model->Skip(m_Current);
    }
    m_Current = m_Model->Next({}, m_Timed.size() % ExploreEvery == 0 ? -std::log(1.0 - ExploreGain) : 0.0);
    m_Index = m_Current < m_Candidates.size() ? m_Candidates[m_Current] : RandomIndex();  // the candidates can run out
    return true;
}

ktt::KernelConfiguration ModelSearcher::GetCurrentConfiguration() const
{
    return GetConfiguration(m_Index);
}

uint64_t ModelSearcher::RandomIndex()
{
    std::uniform_int_distribution<uint64_t> any(0, GetConfigurationsCount() - 1);
    uint64_t index = any(m_Generator);
    while (GetExploredIndices().count(index) > 0)
    {
        index = any(m_Generator);
    }
    return index;
}

void ModelSearcher::BuildModel()
{
    const uint64_t count = GetConfigurationsCount();
    m_Candidates.clear();
    if (count <= m_MaxCandidates)
    {
        m_Candidates.resize(count);
        std::iota(m_Candidates.begin(), m_Candidates.end(), uint64_t{0});
    }
    else
    {
        // what was timed, the neighbours of the fastest three, and random others
        std::unordered_set<uint64_t> chosen;
        const auto add = [this, &chosen](const uint64_t index)
        {
            if (chosen.insert(index).second)
            {
                m_Candidates.push_back(index);
            }
        };
        std::vector<Timed> fastest;
        for (const Timed& timed : m_Timed)
        {
            add(timed.index);
            if (!std::isnan(timed.seconds))
            {
                fastest.push_back(timed);
            }
        }
        std::sort(fastest.begin(), fastest.end(), [](const Timed& a, const Timed& b) { return a.seconds < b.seconds; });
        for (size_t i = 0; i < fastest.size() && i < 3; ++i)
        {
            for (const auto& neighbour : GetNeighbourConfigurations(GetConfiguration(fastest[i].index), 2, m_MaxCandidates / 6))
            {
                add(GetIndex(neighbour));
            }
        }
        std::uniform_int_distribution<uint64_t> any(0, count - 1);
        while (m_Candidates.size() < m_MaxCandidates)
        {
            add(any(m_Generator));
        }
    }

    std::vector<std::vector<std::pair<std::string, std::string>>> configurations;
    std::unordered_map<uint64_t, size_t> places;
    for (const uint64_t candidate : m_Candidates)
    {
        places.emplace(candidate, configurations.size());
        configurations.emplace_back();
        const ktt::KernelConfiguration configuration = GetConfiguration(candidate);
        for (const auto& pair : configuration.GetPairs())
        {
            configurations.back().emplace_back(pair.GetName(), pair.GetValueString());
        }
    }
    m_Model = std::make_unique<ConfigurationModel>(ParameterRanks(configurations), Length, Cap);

    for (const Timed& timed : m_Timed)
    {
        m_Model->Add(places.at(timed.index), timed.seconds);
    }
}
