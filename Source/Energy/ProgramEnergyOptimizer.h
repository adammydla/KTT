#pragma once

#include <vector>

#include <Api/Energy/EnergyModel.h>
#include <Api/Energy/EnergyTuningParameters.h>
#include <Api/Energy/HardwareController.h>
#include <Api/Energy/ProgramEnergyResult.h>
#include <ComputeEngine/ComputeEngine.h>
#include <Kernel/KernelManager.h>
#include <KernelRunner/KernelRunner.h>
#include <TuningRunner/ConfigurationManager.h>

namespace ktt
{

struct ProgramKernelCandidate
{
    KernelId kernelId = InvalidKernelId;
    KernelConfiguration configuration;
    HardwareOperatingPoint operatingPoint;
    EnergyPrediction prediction;
    EnergyMeasurement measurement;
    KernelResult result;
};

struct ProgramKernelInput
{
    KernelId kernelId = InvalidKernelId;
    double weight = 1.0;
    std::vector<ProgramKernelCandidate> candidates;
};

class ProgramEnergyOptimizer
{
public:
    ProgramEnergyOptimizer(ComputeEngine& engine, KernelRunner& kernelRunner, KernelManager& kernelManager,
        ConfigurationManager& configManager);

    ProgramEnergyResult TuneProgramEnergy(const std::vector<ProgramKernelSpec>& specs, const EnergyModel& model,
        const EnergyTuningParameters& params, HardwareController* controller);

    static ProgramEnergyResult ComposeProgram(const EnergyModel& model,
        const std::vector<ProgramKernelInput>& kernelInputs, const EnergyTuningParameters& params,
        bool* outUsedExactDp = nullptr);

private:
    ComputeEngine& m_Engine;
    KernelRunner& m_KernelRunner;
    KernelManager& m_KernelManager;
    ConfigurationManager& m_ConfigurationManager;
};

} // namespace ktt
