// KTT probe kernel registration, launcher orchestration (monitor-settle vs KTT precise vs profiling), and Row decoding.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include <Ktt.h>
#include "EnergyTuner.h"
#include "Hardware.h"
#include "NvmlMonitor.h"
#include "Options.h"
#include "ProbePlan.h"
#include "Rows.h"

using Configure = std::function<void(ktt::ComputeInterface&, const ktt::KernelConfiguration&)>;

std::optional<uint64_t> ParameterValue(const ktt::KernelConfiguration& configuration, const std::string& name);
std::string TraceLabel(const std::string& kernelName, const ktt::KernelConfiguration& configuration);
std::string KernelSource(const std::string& directory, const std::string& file);

struct BaselineKernels
{
    ktt::KernelDefinitionId sleep;
    ktt::KernelDefinitionId spin;
    ktt::ArgumentId sink;
    ktt::ArgumentId counts;
    ktt::ArgumentId activeSms;
    ktt::ArgumentId duration;
};

BaselineKernels AddBaselineKernels(ktt::Tuner& tuner, const Options& options, uint64_t blocks, uint32_t multiprocessors);

ktt::KernelId CreateProbeKernel(ktt::Tuner& tuner, const std::string& name, ktt::KernelDefinitionId definition,
    const Options& options, ktt::ArgumentId counts, uint64_t blocks, const Configure& configure,
    bool checkPlacement, StatsMap& stats, NvmlMonitor* monitor);

Row MakeRow(const ktt::KernelResult& result, const std::string& probe, const std::string& operation,
    const std::string& level, const StatsMap& stats, const Hardware& hardware, const Footprints& footprints);

std::vector<ktt::KernelResult> RunProbe(ktt::Tuner& tuner, ktt::KernelId kernel, const std::string& label,
    const std::string& outputPrefix, const std::optional<ktt::PreciseMeasurementParameters>& precise);

bool SettlesByMonitor(const Options& options, const NvmlMonitor* monitor);

constexpr double SettleTailS = 4.0;
constexpr double SettleWarmupS = 3.0;

class ProbeSet
{
public:
    ProbeSet(ktt::Tuner& tuner, const Options& options, const Footprints& footprints, const BaselineKernels& baseline,
        uint32_t multiprocessors);
    ~ProbeSet();
    ProbeSet(const ProbeSet&) = delete;
    ProbeSet& operator=(const ProbeSet&) = delete;

    ktt::KernelDefinitionId Definition(ProbeKernel kernel) const { return m_Definitions.at(kernel); }
    Configure Settings(ProbeKernel kernel) const { return m_Settings.at(kernel); }

private:
    std::vector<uint32_t> m_Payload;
    uint64_t m_OffsetBuffer = 0;
    std::map<ProbeKernel, ktt::KernelDefinitionId> m_Definitions;
    std::map<ProbeKernel, Configure> m_Settings;
};
