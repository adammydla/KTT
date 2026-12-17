#pragma once

#include <memory>
#include <optional>
#include <vector>

#include <Api/Energy/EnergyModel.h>
#include <Api/Energy/EnergyReport.h>
#include <Api/Energy/EnergyTuningParameters.h>
#include <Api/Output/KernelResult.h>
#include <Api/StopCondition/StopCondition.h>
#include <ComputeEngine/ComputeEngine.h>
#include <Kernel/Kernel.h>
#include <KernelRunner/KernelRunner.h>
#include <TuningRunner/ConfigurationManager.h>

namespace ktt
{

class EnergyTuningOrchestrator
{
public:
    EnergyTuningOrchestrator(ComputeEngine& engine, KernelRunner& kernelRunner, ConfigurationManager& configManager);

    EnergyReport TuneEnergy(const Kernel& kernel, const KernelDimensions& dimensions,
        std::unique_ptr<StopCondition> stopCondition, const EnergyModel& model,
        const EnergyTuningParameters& params, const std::optional<PreciseMeasurementParameters>& preciseParams,
        bool tuneOptions = false, const KernelConfiguration& baseConfiguration = {});

    EnergyReport SimulateEnergyTuning(const Kernel& kernel, const std::vector<KernelResult>& recordedResults,
        std::unique_ptr<StopCondition> stopCondition, const EnergyModel& model,
        const EnergyTuningParameters& params);

    static CounterValues ExtractCounters(const ComputationResult& computation);

    static std::vector<ParetoPoint> BuildParetoFront(const EnergyModel* model,
        const std::vector<KernelResult>& results, double z = 2.0);

private:
    ComputeEngine& m_Engine;
    KernelRunner& m_KernelRunner;
    ConfigurationManager& m_ConfigurationManager;

    void VerifyContenders(const Kernel& kernel, const KernelDimensions& dimensions, const EnergyModel& model,
        const EnergyTuningParameters& params, EnergyReport& report, const std::vector<size_t>& pricedIndices,
        const std::vector<EnergyPrediction>& predictions, const std::vector<size_t>& frontLocalIndices,
        const std::vector<size_t>& stepLocalIndices, size_t extraVerifyResultIdx);
};

} // namespace ktt
