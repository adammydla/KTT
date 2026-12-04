// Benchmark kernels and tuning spaces from KTT examples, PolyBench, and Rodinia for --validate, --recount, and --tune.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include <Ktt.h>

struct ValidationKernel
{
    std::string name;
    ktt::KernelId kernel;
    ktt::KernelDefinitionId definition;
    std::string compilerOptions;
    // A computation (--tune only): several definitions run by its own launcher, as in KTT's composite kernels
    std::vector<ktt::KernelDefinitionId> definitions = {};
    ktt::KernelLauncher launcher = {};
};

const std::vector<std::pair<std::string, std::vector<std::string>>>& ValidationKernelSets();

inline const std::string LaunchGapKernel = "launchgap";

void SetValidationData(const std::string& mode);
bool SupportsDataMode(const std::string& name);
bool IsComputation(const std::string& name);

ValidationKernel AddValidationKernel(ktt::Tuner& tuner, const std::string& name, const std::string& examplesDirectory);
