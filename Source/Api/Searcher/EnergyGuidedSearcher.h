/** @file EnergyGuidedSearcher.h
  * Surrogate-assisted energy-aware searcher for large tuning spaces.
  */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include <Api/Searcher/Searcher.h>
#include <KttPlatform.h>

namespace ktt
{

class KTT_API EnergyGuidedSearcher : public Searcher
{
public:
    using ScoreFunction = std::function<double(const KernelResult&)>;

    explicit EnergyGuidedSearcher(size_t bootstrapCount = 24, double explorationWeight = 0.35, uint64_t seed = 0,
        size_t maxCandidates = 20000, bool onlineEnergy = true);
    ~EnergyGuidedSearcher() override;

    void SetScoreFunction(ScoreFunction scoreFunction);
    bool HasScoreFunction() const;

    void SetOnlineEnergy(bool enabled);
    bool IsOnlineEnergy() const;

    void SetMaxCandidates(size_t maxCandidates);
    size_t GetMaxCandidates() const;

    void OnInitialize() override;
    void OnReset() override;

    bool CalculateNextConfiguration(const KernelResult& previousResult) override;
    KernelConfiguration GetCurrentConfiguration() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_Impl;
};

} // namespace ktt
