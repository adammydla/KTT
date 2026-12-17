#include <catch.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Ktt.h>

#include <ComputeEngine/ComputeEngine.h>
#include <Energy/ConfigurationModel.h>
#include <Energy/EnergyTuningOrchestrator.h>
#include <Energy/ObjectiveComparator.h>
#include <Kernel/KernelManager.h>
#include <KernelArgument/KernelArgumentManager.h>
#include <KernelRunner/KernelRunner.h>
#include <TuningRunner/ConfigurationManager.h>

namespace
{

std::string ResolveRepoFile(const std::string& repoRelative)
{
    const std::vector<std::string> prefixes = {"", "../", "../../", "../../../", "../../../../"};
    for (const auto& prefix : prefixes)
    {
        const std::string candidate = prefix + repoRelative;
        std::ifstream input(candidate);
        if (input.good())
        {
            return candidate;
        }
    }
    return repoRelative;
}

class DummyComputeEngine final : public ktt::ComputeEngine
{
public:
    ktt::ComputeActionId RunKernelAsync(const ktt::KernelComputeData&, const ktt::QueueId, const bool,
        const std::optional<ktt::PreciseMeasurementParameters>&) override { return 0; }
    ktt::ComputationResult WaitForComputeAction(const ktt::ComputeActionId) override { return ktt::ComputationResult(); }
    void ClearData(const ktt::KernelComputeId&) override {}
    void ClearKernelData(const std::string&) override {}

    ktt::ComputationResult RunKernelWithProfiling(const ktt::KernelComputeData&, const ktt::QueueId,
        const std::optional<ktt::PreciseMeasurementParameters>&) override { return ktt::ComputationResult(); }
    void SetProfilingCounters(const std::vector<std::string>&) override {}
    bool IsProfilingSessionActive(const ktt::KernelComputeId&) override { return false; }
    uint64_t GetRemainingProfilingRuns(const ktt::KernelComputeId&) override { return 0; }
    bool HasAccurateRemainingProfilingRuns() const override { return true; }
    bool SupportsMultiInstanceProfiling() const override { return false; }
    bool IsProfilingActive() const override { return false; }
    void SetProfiling(const bool) override {}

    ktt::TransferActionId UploadArgument(ktt::KernelArgument&, const ktt::QueueId) override { return 0; }
    ktt::TransferActionId UpdateArgument(const ktt::ArgumentId&, const ktt::QueueId, const void*, const size_t) override { return 0; }
    ktt::TransferActionId DownloadArgument(const ktt::ArgumentId&, const ktt::QueueId, void*, const size_t) override { return 0; }
    ktt::TransferActionId CopyArgument(const ktt::ArgumentId&, const ktt::QueueId, const ktt::ArgumentId&, const size_t) override { return 0; }
    ktt::TransferResult WaitForTransferAction(const ktt::TransferActionId) override { return ktt::TransferResult(); }
    void ResizeArgument(const ktt::ArgumentId&, const size_t, const bool) override {}
    void GetUnifiedMemoryBufferHandle(const ktt::ArgumentId&, ktt::UnifiedBufferMemory&) override {}
    void AddCustomBuffer(ktt::KernelArgument&, ktt::ComputeBuffer) override {}
    void ClearBuffer(const ktt::ArgumentId&) override {}
    void ClearBuffers() override {}
    bool HasBuffer(const ktt::ArgumentId&) override { return false; }

    ktt::QueueId AddComputeQueue(ktt::ComputeQueue) override { return 0; }
    void RemoveComputeQueue(const ktt::QueueId) override {}
    ktt::QueueId GetDefaultQueue() const override { return 0; }
    std::vector<ktt::QueueId> GetAllQueues() const override { return {0}; }
    void SynchronizeQueue(const ktt::QueueId) override {}
    void SynchronizeQueues() override {}
    void SynchronizeDevice() override {}

    std::vector<ktt::PlatformInfo> GetPlatformInfo() const override { return {}; }
    std::vector<ktt::DeviceInfo> GetDeviceInfo(const ktt::PlatformIndex) const override { return {}; }
    ktt::PlatformInfo GetCurrentPlatformInfo() const override { return ktt::PlatformInfo(0, "Dummy"); }
    ktt::DeviceInfo GetCurrentDeviceInfo() const override { return ktt::DeviceInfo(0, "DummyDevice"); }
    ktt::ComputeApi GetComputeApi() const override { return ktt::ComputeApi::CUDA; }
    ktt::GlobalSizeType GetGlobalSizeType() const override { return ktt::GlobalSizeType::CUDA; }

    void SetCompilerOptions(const std::string&, const bool) override {}
    void SetGlobalSizeType(const ktt::GlobalSizeType) override {}
    void SetAutomaticGlobalSizeCorrection(const bool) override {}
    void SetKernelCacheCapacity(const uint64_t) override {}
    void ClearKernelCache() override {}
    void EnsureThreadContext() override {}
    void SetCompiler(const std::string&) override {}
};

std::vector<ktt::KernelProfilingCounter> BuildScaledCounters(const ktt::EnergyModel& model, const double scale)
{
    ktt::CounterValues values;
    for (const auto& name : model.Counters())
    {
        values[name] = 0.0;
    }
    values["smsp__inst_executed.sum"] = 1.0e8 * scale;
    values["smsp__inst_executed_pipe_fma.sum"] = 6.0e7 * scale;
    values["smsp__inst_executed_pipe_alu.sum"] = 2.0e7 * scale;
    values["smsp__inst_executed_pipe_lsu.sum"] = 2.0e7 * scale;
    values["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"] = 4.0e6 * scale;
    values["lts__t_sectors_srcunit_tex_op_read.sum"] = 3.0e6 * scale;
    values["lts__t_sectors_srcunit_tex_op_write.sum"] = 1.0e6 * scale;
    values["dram__sectors_read.sum"] = 1.5e6 * scale;
    values["dram__sectors_write.sum"] = 5.0e5 * scale;
    values["smsp__inst_executed_op_global_ld.sum"] = 1.2e7 * scale;
    values["smsp__inst_executed_op_shared_ld.sum"] = 8.0e6 * scale;

    std::vector<ktt::KernelProfilingCounter> out;
    out.reserve(values.size());
    for (const auto& [name, val] : values)
    {
        out.emplace_back(name, ktt::ProfilingCounterType::Double, val);
    }
    return out;
}

ktt::KernelResult MakeSimulatedResult(const std::string& kernelName, const ktt::KernelConfiguration& cfg,
    const ktt::Nanoseconds durationNs, const ktt::EnergyModel& model, const double counterScale,
    const double tempC = 55.0, const uint32_t smMHz = 1200)
{
    ktt::ComputationResult comp("k");
    comp.SetDurationData(durationNs, 0, 0);
    comp.SetTemperature(tempC);
    comp.SetSMFrequency(smMHz);
    comp.SetMemoryFrequency(9501);
    comp.SetProfilingData(std::make_unique<ktt::KernelProfilingData>(BuildScaledCounters(model, counterScale)));

    ktt::KernelResult res(kernelName, cfg, std::vector<ktt::ComputationResult>{comp}, "");
    res.SetStatus(ktt::ResultStatus::Ok);
    return res;
}

uint64_t ParamUint(const ktt::KernelConfiguration& cfg, const std::string& name)
{
    for (const auto& pair : cfg.GetPairs())
    {
        if (pair.GetName() == name)
        {
            return pair.GetValueUint();
        }
    }
    return 0;
}

} // namespace

TEST_CASE("SimulateEnergyTuning supports all tradeoff policies and Pareto comparison", "[EnergyTuning]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));
    REQUIRE(model.IsValid());

    DummyComputeEngine engine;
    ktt::KernelArgumentManager argMgr;
    ktt::KernelManager kernelMgr(argMgr);
    ktt::KernelRunner runner(engine, argMgr);
    ktt::ConfigurationManager cfgMgr;
    ktt::EnergyTuningOrchestrator orchestrator(engine, runner, cfgMgr);

    const ktt::KernelDefinitionId defId = kernelMgr.AddKernelDefinition("k", "kernel",
        ktt::DimensionVector(256), ktt::DimensionVector(64));
    const ktt::KernelId kernelId = kernelMgr.CreateKernel("testK", {defId});
    kernelMgr.AddParameter(kernelId, "CFG",
        std::vector<ktt::ParameterValue>{uint64_t(0), uint64_t(1), uint64_t(2), uint64_t(3)}, "", false);
    const ktt::Kernel& kernel = kernelMgr.GetKernel(kernelId);

    // Build 4 configs separating Time (0), Ed2p/BoundedSlowdown/BoundedEnergyIncrease (1), MinEnergy/Edp (2), dominated (3)
    const struct Spec { uint64_t param; ktt::Nanoseconds ns; double scale; } specs[] = {
        {0, 5'000'000ULL, 80.0},   // 5 ms, ~3.46 J
        {1, 6'000'000ULL, 36.0},   // 6 ms, ~1.98 J (Ed2p winner)
        {2, 9'000'000ULL, 2.0},    // 9 ms, ~1.08 J (Energy & Edp winner)
        {3, 11'000'000ULL, 0.5}    // 11 ms, ~1.25 J (dominated by 2)
    };

    std::vector<ktt::KernelResult> recorded;
    for (const auto& s : specs)
    {
        const ktt::KernelConfiguration cfg({ktt::ParameterPair("CFG", s.param)});
        recorded.push_back(MakeSimulatedResult("testK", cfg, s.ns, model, s.scale));
    }

    auto runPolicy = [&](const ktt::EnergyTradeoffPolicy& policy)
    {
        ktt::EnergyTuningParameters params;
        params.policy = policy;
        params.pruningMode = ktt::CounterPruningMode::Off;
        params.counterBudget = 0;
        return orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, params);
    };

    const auto repTime = runPolicy(ktt::EnergyTradeoffPolicy::MinTime());
    REQUIRE(ParamUint(repTime.results[repTime.recommendedIndex].GetConfiguration(), "CFG") == 0);

    const auto repEnergy = runPolicy(ktt::EnergyTradeoffPolicy::MinEnergy());
    REQUIRE(ParamUint(repEnergy.results[repEnergy.recommendedIndex].GetConfiguration(), "CFG") == 2);
    REQUIRE(repEnergy.paretoFront.size() == 3);
    REQUIRE(repEnergy.paretoSteps.size() == 2);

    const auto repEdp = runPolicy(ktt::EnergyTradeoffPolicy::MinEdp());
    REQUIRE(ParamUint(repEdp.results[repEdp.recommendedIndex].GetConfiguration(), "CFG") == 2);

    const auto repEd2p = runPolicy(ktt::EnergyTradeoffPolicy::MinEd2p());
    REQUIRE(ParamUint(repEd2p.results[repEd2p.recommendedIndex].GetConfiguration(), "CFG") == 1);

    const auto repSlow = runPolicy(ktt::EnergyTradeoffPolicy::BoundedSlowdown(0.25, 2.0));
    REQUIRE(ParamUint(repSlow.results[repSlow.recommendedIndex].GetConfiguration(), "CFG") == 1);

    const auto repEinc = runPolicy(ktt::EnergyTradeoffPolicy::BoundedEnergyIncrease(0.95, 0.0));
    REQUIRE(ParamUint(repEinc.results[repEinc.recommendedIndex].GetConfiguration(), "CFG") == 1);

    const auto repPareto = runPolicy(ktt::EnergyTradeoffPolicy::ParetoFront(2.0));
    REQUIRE(ParamUint(repPareto.results[repPareto.recommendedIndex].GetConfiguration(), "CFG") == 2);
    REQUIRE(repPareto.paretoFront.size() == 3);

    // ObjectiveComparator & BuildParetoFront parity
    const auto bestDirect = ktt::SelectBestResult(repEnergy.results, ktt::EnergyTradeoffPolicy::BoundedSlowdown(0.25, 2.0), &model);
    REQUIRE(ParamUint(bestDirect.GetConfiguration(), "CFG") == 1);
    const auto frontDirect = ktt::EnergyTuningOrchestrator::BuildParetoFront(&model, repEnergy.results, 2.0);
    REQUIRE(frontDirect.size() == 3);
}

TEST_CASE("Parameter group merging uses objective-best configuration rather than fastest", "[EnergyTuning]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));
    DummyComputeEngine engine;
    ktt::KernelArgumentManager argMgr;
    ktt::KernelManager kernelMgr(argMgr);
    ktt::KernelRunner runner(engine, argMgr);
    ktt::ConfigurationManager cfgMgr;
    ktt::EnergyTuningOrchestrator orchestrator(engine, runner, cfgMgr);

    const ktt::KernelDefinitionId defId = kernelMgr.AddKernelDefinition("k", "kernel",
        ktt::DimensionVector(256), ktt::DimensionVector(64));
    const ktt::KernelId kernelId = kernelMgr.CreateKernel("grpK", {defId});
    kernelMgr.AddParameter(kernelId, "A", std::vector<ktt::ParameterValue>{uint64_t(1), uint64_t(2)}, "groupA", false);
    kernelMgr.AddParameter(kernelId, "B", std::vector<ktt::ParameterValue>{uint64_t(10), uint64_t(20)}, "groupB", false);
    const ktt::Kernel& kernel = kernelMgr.GetKernel(kernelId);

    // All combinations of A x B:
    // A=1 is slightly faster (5 ms) but very high energy (~4.5 J)
    // A=2 is slower (6 ms) but low energy (~0.75 J)
    std::vector<ktt::KernelResult> recorded;
    for (const uint64_t a : {uint64_t(1), uint64_t(2)})
    {
        for (const uint64_t b : {uint64_t(10), uint64_t(20)})
        {
            ktt::KernelConfiguration cfg({ktt::ParameterPair("A", a), ktt::ParameterPair("B", b)});
            const ktt::Nanoseconds ns = (a == 1 ? 5'000'000ULL : 6'000'000ULL) + (b == 10 ? 200'000ULL : 0ULL);
            const double scale = (a == 1 ? 105.0 : 2.0) + (b == 10 ? 0.5 : 0.0);
            recorded.push_back(MakeSimulatedResult("grpK", cfg, ns, model, scale));
        }
    }

    ktt::EnergyTuningParameters paramsEnergy;
    paramsEnergy.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    const auto repEnergy = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, paramsEnergy);
    REQUIRE(ParamUint(repEnergy.results[repEnergy.recommendedIndex].GetConfiguration(), "A") == 2);
    REQUIRE(ParamUint(repEnergy.results[repEnergy.recommendedIndex].GetConfiguration(), "B") == 20);
    // When exploring Group B, merged prefix A must equal 2 (energy-best of Group A)
    bool sawB20WithA2 = false;
    for (const auto& res : repEnergy.results)
    {
        if (ParamUint(res.GetConfiguration(), "B") == 20 && ParamUint(res.GetConfiguration(), "A") == 2)
        {
            sawB20WithA2 = true;
        }
    }
    REQUIRE(sawB20WithA2);

    ktt::EnergyTuningParameters paramsTime;
    paramsTime.policy = ktt::EnergyTradeoffPolicy::MinTime();
    const auto repTime = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, paramsTime);
    REQUIRE(ParamUint(repTime.results[repTime.recommendedIndex].GetConfiguration(), "A") == 1);
}

TEST_CASE("Counter pruning: Power pruning vs ParetoSafe and BoundedEnergyIncrease", "[EnergyTuning]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));
    DummyComputeEngine engine;
    ktt::KernelArgumentManager argMgr;
    ktt::KernelManager kernelMgr(argMgr);
    ktt::KernelRunner runner(engine, argMgr);
    ktt::ConfigurationManager cfgMgr;
    ktt::EnergyTuningOrchestrator orchestrator(engine, runner, cfgMgr);

    const ktt::KernelDefinitionId defId = kernelMgr.AddKernelDefinition("k", "kernel",
        ktt::DimensionVector(256), ktt::DimensionVector(64));
    const ktt::KernelId kernelId = kernelMgr.CreateKernel("pruneK", {defId});
    kernelMgr.AddParameter(kernelId, "CFG",
        std::vector<ktt::ParameterValue>{uint64_t(0), uint64_t(1), uint64_t(2), uint64_t(3)}, "", false);
    const ktt::Kernel& kernel = kernelMgr.GetKernel(kernelId);

    // 0: 5 ms, huge dynamic energy (~400 W -> 2.0 J)
    // 1: 7 ms, high power (~280 W -> 1.96 J) -> sets tight minObsPowerW=280W for Power pruning
    // 2: 9 ms, low power (~115 W -> 1.035 J) -> ParetoSafe MUST keep it!
    // 3: 30 ms, huge baseline (~3.37 J) -> pruned even by ParetoSafe!
    const struct Spec { uint64_t param; ktt::Nanoseconds ns; double scale; } specs[] = {
        {0, 5'000'000ULL, 40.0},
        {1, 7'000'000ULL, 32.5},
        {2, 9'000'000ULL, 0.7},
        {3, 30'000'000ULL, 1.0}
    };

    std::vector<ktt::KernelResult> recorded;
    for (const auto& s : specs)
    {
        recorded.push_back(MakeSimulatedResult("pruneK",
            ktt::KernelConfiguration({ktt::ParameterPair("CFG", s.param)}), s.ns, model, s.scale));
    }

    // Power pruning with tiny powerDrop=0.05 thinks lower bound at 9ms is ~280*0.95*0.009=2.394 > best(1.96)*1.19
    // wait: 1.96 * 1.19 = 2.3324 < 2.394 -> config 2 gets pruned under Power(z=1.0, powerDrop=0.02)!
    ktt::EnergyTuningParameters powerParams;
    powerParams.policy = ktt::EnergyTradeoffPolicy::MinEnergy(1.0);
    powerParams.pruningMode = ktt::CounterPruningMode::Power;
    powerParams.powerDrop = 0.02;
    powerParams.counterBudget = 0;
    const auto repPower = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, powerParams);
    REQUIRE(repPower.prunedCount >= 1);

    // ParetoSafe preserves config 2 (because 112W * 9ms = 1.008 J < bestEnergyAtOrFaster * margin)
    // while still pruning config 3 (112W * 30ms = 3.36 J > 1.035 * margin)
    ktt::EnergyTuningParameters paretoParams;
    paretoParams.policy = ktt::EnergyTradeoffPolicy::ParetoFront(1.0);
    paretoParams.pruningMode = ktt::CounterPruningMode::Auto;
    paretoParams.counterBudget = 0;
    const auto repPareto = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, paretoParams);
    REQUIRE(repPareto.prunedCount == 1);
    bool cfg2OnParetoFront = false;
    bool cfg2PrunedInPower = true;
    for (const auto& pt : repPareto.paretoFront)
    {
        if (ParamUint(repPareto.results[pt.resultIndex].GetConfiguration(), "CFG") == 2)
        {
            cfg2OnParetoFront = true;
        }
    }
    for (const auto& res : repPower.results)
    {
        if (ParamUint(res.GetConfiguration(), "CFG") == 2 && res.HasEnergyPrediction())
        {
            cfg2PrunedInPower = false;
        }
    }
    REQUIRE(cfg2OnParetoFront);
    REQUIRE(cfg2PrunedInPower);

    // BoundedEnergyIncrease with Auto maps to ParetoSafe + Energy base, preserving E_min (config 2)
    ktt::EnergyTuningParameters eincParams;
    eincParams.policy = ktt::EnergyTradeoffPolicy::BoundedEnergyIncrease(0.20, 0.0, 1.0);
    eincParams.pruningMode = ktt::CounterPruningMode::Auto;
    eincParams.counterBudget = 0;
    const auto repEinc = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, eincParams);
    REQUIRE(ParamUint(repEinc.results[repEinc.recommendedIndex].GetConfiguration(), "CFG") == 2);
}

TEST_CASE("EnergyGuidedSearcher escapes fast high-energy local optima on 256-config space", "[EnergyTuning]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));
    DummyComputeEngine engine;
    ktt::KernelArgumentManager argMgr;
    ktt::KernelManager kernelMgr(argMgr);
    ktt::KernelRunner runner(engine, argMgr);
    ktt::ConfigurationManager cfgMgr;
    ktt::EnergyTuningOrchestrator orchestrator(engine, runner, cfgMgr);

    const ktt::KernelDefinitionId defId = kernelMgr.AddKernelDefinition("k", "kernel",
        ktt::DimensionVector(256), ktt::DimensionVector(64));
    const ktt::KernelId kernelId = kernelMgr.CreateKernel("grid256", {defId});
    const std::vector<ktt::ParameterValue> vals = {uint64_t(0), uint64_t(1), uint64_t(2), uint64_t(3)};
    kernelMgr.AddParameter(kernelId, "P0", vals, "", false);
    kernelMgr.AddParameter(kernelId, "P1", vals, "", false);
    kernelMgr.AddParameter(kernelId, "P2", vals, "", false);
    kernelMgr.AddParameter(kernelId, "P3", vals, "", false);
    const ktt::Kernel& kernel = kernelMgr.GetKernel(kernelId);

    // Deceptive 4x4x4x4 landscape:
    // Fast basin near (0,0,0,0): duration 4-5 ms, high counter scale -> E > 2.2 J
    // Energy minimum near (3,3,3,3): duration 7 ms, very low counter scale -> E ~ 0.85 J
    std::vector<ktt::KernelResult> recorded;
    recorded.reserve(256);
    for (uint64_t p0 = 0; p0 < 4; ++p0)
        for (uint64_t p1 = 0; p1 < 4; ++p1)
            for (uint64_t p2 = 0; p2 < 4; ++p2)
                for (uint64_t p3 = 0; p3 < 4; ++p3)
                {
                    ktt::KernelConfiguration cfg({
                        ktt::ParameterPair("P0", p0),
                        ktt::ParameterPair("P1", p1),
                        ktt::ParameterPair("P2", p2),
                        ktt::ParameterPair("P3", p3)
                    });
                    const double distFast = static_cast<double>(p0 + p1 + p2 + p3);
                    const double distOpt = static_cast<double>((3 - p0) + (3 - p1) + (3 - p2) + (3 - p3));
                    const ktt::Nanoseconds ns = static_cast<ktt::Nanoseconds>(4'000'000.0 + 300'000.0 * distFast);
                    const double scale = 2.0 + 4.0 * distOpt * distOpt;
                    recorded.push_back(MakeSimulatedResult("grid256", cfg, ns, model, scale));
                }

    // Time-blind deterministic exploration of 48 configs stays around P0=0 (fast) with high energy
    ktt::EnergyTuningParameters params;
    params.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    params.counterBudget = 0;
    const auto repDet = orchestrator.SimulateEnergyTuning(kernel, recorded,
        std::make_unique<ktt::ConfigurationCount>(48), model, params);

    cfgMgr.SetSearcher(kernelId, std::make_unique<ktt::EnergyGuidedSearcher>(16, 0.20, 42));
    const auto repGuided = orchestrator.SimulateEnergyTuning(kernel, recorded,
        std::make_unique<ktt::ConfigurationCount>(48), model, params);

    const double eDet = repDet.results[repDet.recommendedIndex].GetEnergyPrediction().energyJ;
    const double eGuided = repGuided.results[repGuided.recommendedIndex].GetEnergyPrediction().energyJ;
    REQUIRE(eGuided < eDet * 0.70);
}

TEST_CASE("GP-EI timing-only mode with CounterOrdering::Guided finds low-energy basin without Pass-1 CUPTI", "[EnergyTuning]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));
    DummyComputeEngine engine;
    ktt::KernelArgumentManager argMgr;
    ktt::KernelManager kernelMgr(argMgr);
    ktt::KernelRunner runner(engine, argMgr);
    ktt::ConfigurationManager cfgMgr;
    ktt::EnergyTuningOrchestrator orchestrator(engine, runner, cfgMgr);

    const ktt::KernelDefinitionId defId = kernelMgr.AddKernelDefinition("k", "kernel",
        ktt::DimensionVector(256), ktt::DimensionVector(64));
    const ktt::KernelId kernelId = kernelMgr.CreateKernel("guided64", {defId});
    const std::vector<ktt::ParameterValue> vals = {uint64_t(0), uint64_t(1), uint64_t(2), uint64_t(3)};
    kernelMgr.AddParameter(kernelId, "P0", vals, "", false);
    kernelMgr.AddParameter(kernelId, "P1", vals, "", false);
    kernelMgr.AddParameter(kernelId, "P2", vals, "", false);
    const ktt::Kernel& kernel = kernelMgr.GetKernel(kernelId);

    std::vector<ktt::KernelResult> recorded;
    for (uint64_t p0 = 0; p0 < 4; ++p0)
        for (uint64_t p1 = 0; p1 < 4; ++p1)
            for (uint64_t p2 = 0; p2 < 4; ++p2)
            {
                ktt::KernelConfiguration cfg({
                    ktt::ParameterPair("P0", p0),
                    ktt::ParameterPair("P1", p1),
                    ktt::ParameterPair("P2", p2)
                });
                const double distOpt = static_cast<double>((3 - p0) + (3 - p1) + (3 - p2));
                const ktt::Nanoseconds ns = 5'000'000ULL + 80'000ULL * (p0 + p1 + p2);
                const double scale = 1.5 + 15.0 * distOpt * distOpt;
                recorded.push_back(MakeSimulatedResult("guided64", cfg, ns, model, scale));
            }

    ktt::EnergyTuningParameters fastestParams;
    fastestParams.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    fastestParams.counterBudget = 16;
    fastestParams.counterOrdering = ktt::CounterOrdering::Fastest;
    const auto repFastest = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, fastestParams);

    ktt::EnergyTuningParameters guidedParams;
    guidedParams.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    guidedParams.counterBudget = 16;
    guidedParams.counterOrdering = ktt::CounterOrdering::Guided;
    cfgMgr.SetSearcher(kernelId, std::make_unique<ktt::EnergyGuidedSearcher>(12, 0.35, 7, 20000, false));
    const auto repGuided = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, guidedParams);

    REQUIRE(repGuided.profiledCount <= 16);
    const double eFastest = repFastest.results[repFastest.recommendedIndex].GetEnergyPrediction().energyJ;
    const double eGuided = repGuided.results[repGuided.recommendedIndex].GetEnergyPrediction().energyJ;
    REQUIRE(eGuided < eFastest * 0.85);
}

TEST_CASE("ConfigurationModel handles NaN strings, missing keys, categorical values, and zero columns safely", "[EnergyTuning]")
{
    // Edge case 1: zero varying columns must still initialize m_Observed / m_Variance cleanly
    const std::vector<std::vector<std::pair<std::string, std::string>>> constantCfgs = {
        {{"CONST", "16"}},
        {{"CONST", "16"}}
    };
    const auto emptyEnc = ktt::EncodeConfigurations(constantCfgs);
    REQUIRE(emptyEnc.candidateCount == 2);
    REQUIRE(emptyEnc.columns.empty());
    ktt::ConfigurationModel emptyModel(emptyEnc, 1.0);
    REQUIRE(emptyModel.Candidates() == 2);
    REQUIRE_NOTHROW(emptyModel.Add(0, 1.5));
    REQUIRE(emptyModel.Next() == 1);
    REQUIRE_NOTHROW(emptyModel.Add(999, 1.0)); // Out-of-bounds guard

    // Edge case 2: "nan"/"inf" text, missing conditional params vs numeric "0", categorical text
    const std::vector<std::vector<std::pair<std::string, std::string>>> mixedCfgs = {
        {{"MODE", "nan"}, {"COND", "0"}},
        {{"MODE", "inf"}},
        {{"MODE", "fast"}, {"COND", "1"}},
        {{"MODE", "128"}, {"COND", "2"}}
    };
    const auto mixedEnc = ktt::EncodeConfigurations(mixedCfgs);
    REQUIRE(mixedEnc.candidateCount == 4);
    REQUIRE(mixedEnc.columns.size() == 2);
    REQUIRE(mixedEnc.columns[0].categorical);
    REQUIRE(mixedEnc.columns[1].categorical); // Missing + numbers treated as categorical safely

    ktt::ConfigurationModel mixedModel(mixedEnc, 1.0);
    mixedModel.Add(0, 2.0);
    mixedModel.Add(1, std::numeric_limits<double>::quiet_NaN()); // Failed run handled cleanly
    const size_t next = mixedModel.Next();
    REQUIRE((next == 2 || next == 3));
}

TEST_CASE("Mixed clockPriced results exclude unpriced clock without measurement", "[EnergyTuning]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx5050.model.json"));
    DummyComputeEngine engine;
    ktt::KernelArgumentManager argMgr;
    ktt::KernelManager kernelMgr(argMgr);
    ktt::KernelRunner runner(engine, argMgr);
    ktt::ConfigurationManager cfgMgr;
    ktt::EnergyTuningOrchestrator orchestrator(engine, runner, cfgMgr);

    const ktt::KernelDefinitionId defId = kernelMgr.AddKernelDefinition("k", "kernel",
        ktt::DimensionVector(256), ktt::DimensionVector(64));
    const ktt::KernelId kernelId = kernelMgr.CreateKernel("clkMixK", {defId});
    kernelMgr.AddParameter(kernelId, "CFG", std::vector<ktt::ParameterValue>{uint64_t(0), uint64_t(1)}, "", false);
    const ktt::Kernel& kernel = kernelMgr.GetKernel(kernelId);

    // CFG=0 runs at 1800 MHz (clockPriced=true), higher duration 10 ms
    // CFG=1 runs at 2850 MHz (clockPriced=false), shorter duration 4 ms -> artificially lower unpriced prediction
    std::vector<ktt::KernelResult> recorded = {
        MakeSimulatedResult("clkMixK", ktt::KernelConfiguration({ktt::ParameterPair("CFG", uint64_t(0))}),
            10'000'000ULL, model, 2.0, 52.0, 1800),
        MakeSimulatedResult("clkMixK", ktt::KernelConfiguration({ktt::ParameterPair("CFG", uint64_t(1))}),
            4'000'000ULL, model, 1.0, 52.0, 2850)
    };

    ktt::EnergyTuningParameters params;
    params.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    params.strictModel = false;
    params.counterBudget = 0;
    params.pruningMode = ktt::CounterPruningMode::Off;
    const auto report = orchestrator.SimulateEnergyTuning(kernel, recorded, nullptr, model, params);

    REQUIRE(ParamUint(report.results[report.recommendedIndex].GetConfiguration(), "CFG") == 0);
    REQUIRE(report.results[report.recommendedIndex].GetEnergyPrediction().clockPriced);
}

#if defined(KTT_API_CUDA) && defined(KTT_PROFILING_CUPTI)

TEST_CASE("Live GPU 1 Tuner::TuneEnergy, TuneEnergyOptions, and composite PredictComputation", "[EnergyTuning][CUDA]")
{
    const std::string modelPath = ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json");

    ktt::Tuner tuner(0, 1, ktt::ComputeApi::CUDA);
    tuner.SetLoggingLevel(ktt::LoggingLevel::Warning);
    tuner.SetEnergyModel(modelPath);
    REQUIRE(tuner.HasEnergyModel());

    const size_t n = 1u << 19; // 524,288 floats
    std::vector<float> a(n, 1.25f);
    std::vector<float> b(n, 0.75f);
    std::vector<float> c(n, 0.0f);

    const ktt::ArgumentId argA = tuner.AddArgumentVector(a, ktt::ArgumentAccessType::ReadOnly,
        ktt::ArgumentMemoryLocation::Device, ktt::ArgumentManagementType::Framework, true);
    const ktt::ArgumentId argB = tuner.AddArgumentVector(b, ktt::ArgumentAccessType::ReadOnly,
        ktt::ArgumentMemoryLocation::Device, ktt::ArgumentManagementType::Framework, true);
    const ktt::ArgumentId argC = tuner.AddArgumentVector(c, ktt::ArgumentAccessType::ReadWrite,
        ktt::ArgumentMemoryLocation::Device, ktt::ArgumentManagementType::Framework, true);
    const ktt::ArgumentId argN = tuner.AddArgumentScalar(static_cast<int>(n));

    SECTION("TuneEnergy with parameters, constraints, thread modifier, and contender verification")
    {
        const std::string source = R"(
extern "C" __global__ void energyTransform(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float x = a[idx];
        float y = b[idx];
        #pragma unroll UNROLL_F
        for (int k = 0; k < 64; ++k)
        {
            x = x * 1.0001f + y * 0.9999f;
            y = y * 0.9998f - x * 0.0001f;
        }
        c[idx] = x + y;
    }
}
)";

        const ktt::KernelDefinitionId defId = tuner.AddKernelDefinition("energyTransform", source,
            ktt::DimensionVector(n), ktt::DimensionVector(1));
        tuner.SetArguments(defId, {argA, argB, argC, argN});
        const ktt::KernelId kernelId = tuner.CreateSimpleKernel("energyTransformK", defId);

        tuner.AddParameter(kernelId, "BLOCK_SIZE", std::vector<uint64_t>{64, 128, 256});
        tuner.AddParameter(kernelId, "UNROLL_F", std::vector<uint64_t>{1, 4});
        tuner.AddConstraint(kernelId, {"BLOCK_SIZE", "UNROLL_F"}, [](const std::vector<uint64_t>& v)
        {
            return !(v[0] == 64 && v[1] == 4);
        });
        tuner.AddThreadModifier(kernelId, {defId}, ktt::ModifierType::Local, ktt::ModifierDimension::X,
            "BLOCK_SIZE", ktt::ModifierAction::Multiply);
        tuner.AddThreadModifier(kernelId, {defId}, ktt::ModifierType::Global, ktt::ModifierDimension::X,
            {"BLOCK_SIZE"}, [](const uint64_t size, const std::vector<uint64_t>& v)
        {
            const uint64_t bs = v[0];
            return ((size + bs - 1) / bs) * bs;
        });
        tuner.AddSeparateCompilerParameter(kernelId, "--use_fast_math");

        ktt::EnergyTuningParameters params;
        params.policy = ktt::EnergyTradeoffPolicy::BoundedSlowdown(0.30, 2.0);
        params.strictModel = false; // GPU 1 clocks unlocked
        params.verifyContenders = true;
        params.verifyParetoFront = true;
        params.verifyDurationS = 0.45;
        params.timedLaunches = 2;

        const auto report = tuner.TuneEnergy(kernelId, nullptr, params);
        REQUIRE(report.results.size() == tuner.GetConfigurationsCount(kernelId));
        REQUIRE(report.results.size() == 6);
        REQUIRE(report.profiledCount >= 1);
        REQUIRE(report.recommendedIndex < report.results.size());
        REQUIRE(report.results[report.recommendedIndex].IsValid());
        REQUIRE(report.results[report.recommendedIndex].HasEnergyPrediction());
        REQUIRE(report.results[report.recommendedIndex].GetEnergyPrediction().energyJ > 0.0);
        REQUIRE(!report.paretoFront.empty());

        if (!report.paretoSteps.empty() || !report.recommendation.contenders.empty())
        {
            REQUIRE(report.verifiedCount >= 1);
            REQUIRE(report.results[report.recommendedIndex].HasEnergyMeasurement());
            REQUIRE(report.results[report.recommendedIndex].GetEnergyMeasurement().energyJ > 0.0);
        }

        // Now test TuneEnergyOptions keeping the best base config
        const auto baseCfg = report.results[report.recommendedIndex].GetConfiguration();
        ktt::EnergyTuningParameters optParams;
        optParams.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
        optParams.strictModel = false;
        optParams.verifyContenders = false;
        optParams.timedLaunches = 2;

        const auto optReport = tuner.TuneEnergyOptions(kernelId, baseCfg, nullptr, optParams);
        REQUIRE(optReport.results.size() == 2);
        REQUIRE(optReport.profiledCount >= 1);
        REQUIRE(optReport.results[optReport.recommendedIndex].HasEnergyPrediction());
        REQUIRE(optReport.results[optReport.recommendedIndex].GetEnergyPrediction().energyJ > 0.0);
    }

    SECTION("Composite multi-launch TuneEnergy exercises PredictComputation")
    {
        const std::string srcA = R"(
extern "C" __global__ void phaseA(const float* __restrict__ a, float* __restrict__ c, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float x = a[idx];
        for (int k = 0; k < 24; ++k) { x = x * 1.0001f + 0.001f; }
        c[idx] = x;
    }
}
)";
        const std::string srcB = R"(
extern "C" __global__ void phaseB(const float* __restrict__ b, float* __restrict__ c, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float y = c[idx] + b[idx];
        for (int k = 0; k < 24; ++k) { y = y * 0.9999f + 0.0005f; }
        c[idx] = y;
    }
}
)";

        const ktt::DimensionVector grid((n + 255) / 256 * 256);
        const ktt::DimensionVector block(256);
        const ktt::KernelDefinitionId defA = tuner.AddKernelDefinition("phaseA", srcA, grid, block);
        const ktt::KernelDefinitionId defB = tuner.AddKernelDefinition("phaseB", srcB, grid, block);
        tuner.SetArguments(defA, {argA, argC, argN});
        tuner.SetArguments(defB, {argB, argC, argN});

        const ktt::KernelId compId = tuner.CreateCompositeKernel("compositeAB", {defA, defB},
            [defA, defB](ktt::ComputeInterface& iface)
        {
            iface.RunKernel(defA);
            iface.RunKernel(defB);
        });
        tuner.AddParameter(compId, "DUMMY_P", std::vector<uint64_t>{1, 2});

        ktt::EnergyTuningParameters params;
        params.policy = ktt::EnergyTradeoffPolicy::MinEdp();
        params.strictModel = false;
        params.verifyContenders = true;
        params.verifyDurationS = 0.45;
        params.timedLaunches = 2;

        const auto report = tuner.TuneEnergy(compId, nullptr, params);
        REQUIRE(report.results.size() == 2);
        const auto& best = report.results[report.recommendedIndex];
        REQUIRE(best.IsValid());
        REQUIRE(best.GetResults().size() == 2);
        REQUIRE(best.HasEnergyPrediction());
        const auto& pred = best.GetEnergyPrediction();
        REQUIRE(pred.launchJ.size() == 2);
        REQUIRE(pred.launchJ[0].second > 0.0);
        REQUIRE(pred.launchJ[1].second > 0.0);
        REQUIRE(pred.gapJ >= 0.0);
        REQUIRE(std::abs(pred.energyJ - (pred.launchJ[0].second + pred.launchJ[1].second + pred.gapJ)) <= 1e-6 * pred.energyJ);
    }
}

#endif
