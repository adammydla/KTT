// A searcher for KTT's offline tuning that learns from every configuration it times (--tune-search model).
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include <Ktt.h>

#include "ConfigurationModel.h"

// A few random configurations first; then always the one with the largest expected improvement under a ConfigurationModel of the
// times so far (of the first ConfigurationModel::MaxObservations). Every ExploreEvery-th step asks for a large improvement, which
// only regions it knows little about can promise: the lowest energy need not be where the fastest configuration is. Like KTT's
// own searchers it minimises the duration KTT reports and never visits a configuration twice.
class ModelSearcher : public ktt::Searcher
{
public:
    // maxCandidates: a larger space is seen through this many configurations, renewed around the fastest ones every RenewEvery
    explicit ModelSearcher(size_t firstRandom = 30, size_t maxCandidates = 20000, std::optional<uint32_t> seed = {});

    void OnInitialize() override;
    bool CalculateNextConfiguration(const ktt::KernelResult& previousResult) override;
    ktt::KernelConfiguration GetCurrentConfiguration() const override;

private:
    static constexpr size_t RenewEvery = 50;
    static constexpr double Length = 1.0;  // of the model's correlation
    static constexpr double Cap = 1.4;     // slower than 1.4 x the fastest counts as just that slow
    static constexpr size_t ExploreEvery = 4;
    static constexpr double ExploreGain = 0.2;  // the improvement asked for then

    struct Timed
    {
        uint64_t index;
        double seconds;  // NaN: the configuration failed
    };

    size_t m_FirstRandom;
    size_t m_MaxCandidates;
    std::mt19937 m_Generator;
    uint64_t m_Index = 0;
    std::vector<Timed> m_Timed;
    std::vector<uint64_t> m_Candidates;  // KTT's index of every candidate of m_Model
    size_t m_Current = 0;                // m_Index's place in m_Candidates
    std::unique_ptr<ConfigurationModel> m_Model;

    uint64_t RandomIndex();
    void BuildModel();
};
