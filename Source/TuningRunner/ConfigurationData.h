#pragma once

#include <functional>
#include <limits>
#include <set>
#include <utility>
#include <vector>

#include <Api/Configuration/KernelConfiguration.h>
#include <Api/Searcher/Searcher.h>
#include <Kernel/Kernel.h>
#include <TuningRunner/ConfigurationForest.h>
#include <Utility/RandomIntGenerator.h>
#include <KttTypes.h>

namespace ktt
{

class ConfigurationData
{
public:
    using ScoreFunction = std::function<double(const KernelResult&)>;

    explicit ConfigurationData(Searcher& searcher, const Kernel& kernel, const bool isSeparateOptionsGroup = false,
        const KernelConfiguration& baseConfiguration = KernelConfiguration(), ScoreFunction scoreFunction = {});
    ~ConfigurationData();

    void SetScoreFunction(ScoreFunction scoreFunction);

    bool CalculateNextConfiguration(const KernelResult& previousResult);
    void ListConfigurations() const;

    KernelConfiguration GetConfigurationForIndex(const uint64_t index) const;
    uint64_t GetIndexForConfiguration(const KernelConfiguration& configuration) const;
    KernelConfiguration GetRandomConfiguration() const;
    std::vector<KernelConfiguration> GetNeighbourConfigurations(const KernelConfiguration& configuration,
        const uint64_t maxDifferences, const size_t maxNeighbours = 3) const;

    uint64_t GetTotalConfigurationsCount() const;
    uint64_t GetExploredConfigurationsCount() const;
    const std::set<uint64_t>& GetExploredConfigurations() const;
    bool IsProcessed() const;
    KernelConfiguration GetCurrentConfiguration() const;
    KernelConfiguration GetBestConfiguration() const;
    size_t GetForestCount() const { return m_Forests.size(); }
    size_t GetTunedForestCount() const;

    bool IsSeparateOptionsGroup() const;

private:
    std::vector<std::unique_ptr<ConfigurationForest>> m_Forests;
    std::set<uint64_t> m_ExploredConfigurations;
    KernelConfiguration m_BestConfiguration;
    double m_BestScore;
    bool m_HasBestConfiguration;
    ScoreFunction m_ScoreFunction;
    mutable RandomIntGenerator<uint64_t> m_Generator;
    Searcher& m_Searcher;
    const Kernel& m_Kernel;
    bool m_SearcherActive;
    bool m_IsSeparateOptionsGroup;
    KernelConfiguration m_BaseConfiguration;

    void InitializeConfigurations();
    void UpdateBestConfiguration(const KernelResult& previousResult);
    const ConfigurationForest& GetLocalForest(const KernelConfiguration& configuration) const;
};

} // namespace ktt
