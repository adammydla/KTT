#include <catch.hpp>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Ktt.h>

#include <ComputeEngine/ComputeEngine.h>
#include <Energy/EnergyTuningOrchestrator.h>
#include <Kernel/KernelManager.h>
#include <KernelArgument/KernelArgumentManager.h>
#include <KernelRunner/KernelRunner.h>
#include <Output/Deserializer/JsonDeserializer.h>
#include <Output/Deserializer/JsonT4Deserializer.h>
#include <Output/Deserializer/XmlDeserializer.h>
#include <Output/Serializer/JsonSerializer.h>
#include <Output/Serializer/JsonT4Serializer.h>
#include <Output/Serializer/XmlSerializer.h>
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

class DummySerComputeEngine final : public ktt::ComputeEngine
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

ktt::TunerMetadata MakeSampleMetadata()
{
    ktt::TunerMetadata meta;
    meta.SetComputeApi(ktt::ComputeApi::CUDA);
    meta.SetGlobalSizeType(ktt::GlobalSizeType::CUDA);
    meta.SetPlatformName("NVIDIA CUDA");
    meta.SetDeviceName("NVIDIA GeForce RTX 3090");
    meta.SetKttVersion("2.2.0");
    meta.SetTimestamp("2026-12-09 19:00:00 UTC");
    meta.SetTimeUnit(ktt::TimeUnit::Microseconds);
    meta.SetPciBusId("0000:82:00.0");
    return meta;
}

ktt::KernelResult MakeRichEnergyResult()
{
    ktt::ComputationResult comp("richKernel");
    comp.SetDurationData(5'000'000ULL, 100'000ULL, 50'000ULL);
    comp.SetSizeData(ktt::DimensionVector(1024), ktt::DimensionVector(128));
    comp.SetTemperature(57.5);
    comp.SetSMFrequency(1500);
    comp.SetMemoryFrequency(9501);
    comp.SetMeasuredEnergyJ(0.012345678901234);

    std::vector<ktt::KernelProfilingCounter> counters = {
        ktt::KernelProfilingCounter("smsp__inst_executed.sum", ktt::ProfilingCounterType::Double, 1.5e7),
        ktt::KernelProfilingCounter("dram__sectors_read.sum", ktt::ProfilingCounterType::UnsignedInt, uint64_t(42000))
    };
    comp.SetProfilingData(std::make_unique<ktt::KernelProfilingData>(counters));

    ktt::KernelConfiguration cfg({ktt::ParameterPair("BS", uint64_t(128))});
    ktt::KernelResult res("richKernel", cfg, std::vector<ktt::ComputationResult>{comp}, "2026-12-09T19:00:00");
    res.SetStatus(ktt::ResultStatus::Ok);

    ktt::EnergyPrediction pred;
    pred.label = "richKernel";
    pred.energyJ = 0.87654321098765;
    pred.sdJ = 0.012345678901;
    pred.dynamicJ = 0.321098765432;
    pred.baselineJ = 0.555444445555;
    pred.kernelS = 0.005;
    pred.events = {{"inst_fma", 0.2}, {"dram_read", 0.121098765432}};
    pred.warnings = {"minor_gap_clamped"};
    pred.dynamicSdJ = 0.009;
    pred.baselineWeight = 1.0;
    pred.clamped = false;
    pred.group = "compute";
    pred.unscaledDynamicJ = 0.321098765432;
    pred.pricedClockMHz = 1500.0;
    pred.pricedMemoryClockMHz = std::numeric_limits<double>::quiet_NaN(); // Verify NaN preservation
    pred.clockPriced = false;
    pred.temperatureKnown = true;
    pred.busyS = 0.0049;
    pred.gapJ = 0.0011;
    pred.launchJ = {{"phase0", 0.45}, {"phase1", 0.42544321098765}};
    pred.effectiveClockMHz = 1495.5;
    pred.relativeSd = 0.024;
    pred.clampedDynamicSdJ = 0.008;
    pred.unclampedDynamicJ = 0.321098765432;
    pred.gapSdJ = 0.0002;
    pred.subsystemJ = {0.1, 0.2, 0.3, 0.05, 0.04, 0.18654321098765};
    res.SetEnergyPrediction(pred);

    ktt::EnergyMeasurement meas;
    meas.powerW = 175.25;
    meas.durationS = 0.005;
    meas.wallS = 0.0051;
    meas.busyFraction = 0.980392156862745;
    meas.energyJ = 0.87625;
    meas.temperatureC = 57.5;
    meas.smClockMHz = 1500.0;
    meas.memoryClockMHz = std::numeric_limits<double>::quiet_NaN();
    meas.sampleCount = 42;
    meas.method = "nvml_buffer";
    res.SetEnergyMeasurement(meas);

    ktt::HardwareOperatingPoint op;
    op.smClockMHz = 1500.0;
    op.powerLimitW = 280.0;
    op.freeClock = false;
    res.SetOperatingPoint(op);

    return res;
}

void VerifyRichRoundTrip(const ktt::TunerMetadata& meta, const ktt::KernelResult& res, const double relTol = 1e-9)
{
    REQUIRE(meta.GetPciBusId() == "0000:82:00.0");
    REQUIRE(res.IsValid());
    REQUIRE(res.GetResults().size() == 1);
    REQUIRE(res.GetResults()[0].HasTemperatureData());
    REQUIRE(res.GetResults()[0].GetTemperature() == Approx(57.5).epsilon(relTol));
    REQUIRE(res.GetResults()[0].HasMeasuredEnergyData());
    REQUIRE(res.GetResults()[0].GetMeasuredEnergyJ() == Approx(0.012345678901234).epsilon(relTol));
    REQUIRE(res.GetResults()[0].HasProfilingData());
    REQUIRE(res.GetResults()[0].GetProfilingData().HasCounter("smsp__inst_executed.sum"));

    REQUIRE(res.HasEnergyPrediction());
    const auto& pred = res.GetEnergyPrediction();
    REQUIRE(pred.label == "richKernel");
    REQUIRE(pred.energyJ == Approx(0.87654321098765).epsilon(relTol));
    REQUIRE(pred.sdJ == Approx(0.012345678901).epsilon(relTol));
    REQUIRE(pred.dynamicJ == Approx(0.321098765432).epsilon(relTol));
    REQUIRE(pred.baselineJ == Approx(0.555444445555).epsilon(relTol));
    REQUIRE(pred.kernelS == Approx(0.005).epsilon(relTol));
    REQUIRE(pred.pricedClockMHz == Approx(1500.0).epsilon(relTol));
    REQUIRE(std::isnan(pred.pricedMemoryClockMHz));
    REQUIRE_FALSE(pred.clockPriced);
    REQUIRE(pred.temperatureKnown);
    REQUIRE(pred.events.size() == 2);
    REQUIRE(pred.warnings.size() == 1);
    REQUIRE(pred.launchJ.size() == 2);
    REQUIRE(pred.subsystemJ[5] == Approx(0.18654321098765).epsilon(relTol));

    REQUIRE(res.HasEnergyMeasurement());
    const auto& meas = res.GetEnergyMeasurement();
    REQUIRE(meas.IsValid());
    REQUIRE(meas.powerW == Approx(175.25).epsilon(relTol));
    REQUIRE(meas.energyJ == Approx(0.87625).epsilon(relTol));
    REQUIRE(meas.sampleCount == 42);
    REQUIRE(meas.method == "nvml_buffer");
    REQUIRE(std::isnan(meas.memoryClockMHz));

    const auto& op = res.GetOperatingPoint();
    REQUIRE(op.smClockMHz.has_value());
    REQUIRE(*op.smClockMHz == Approx(1500.0).epsilon(relTol));
    REQUIRE(op.powerLimitW.has_value());
    REQUIRE(*op.powerLimitW == Approx(280.0).epsilon(relTol));
    REQUIRE_FALSE(op.memoryClockMHz.has_value());
}

} // namespace

TEST_CASE("JSON serialization round-trip and legacy compatibility", "[EnergySerialization]")
{
    ktt::TunerMetadata meta = MakeSampleMetadata();
    ktt::KernelResult rich = MakeRichEnergyResult();

    std::stringstream ss;
    ktt::JsonSerializer ser;
    ser.SerializeResults(meta, {rich}, {{"tag", "energy"}}, ss);

    ktt::UserData loadedData;
    ktt::JsonDeserializer deser;
    const auto [outMeta, outResults] = deser.DeserializeResults(loadedData, ss);

    REQUIRE(loadedData["tag"] == "energy");
    REQUIRE(outResults.size() == 1);
    VerifyRichRoundTrip(outMeta, outResults[0]);

    // Legacy JSON without PciBusId, EnergyPrediction, EnergyMeasurement, OperatingPoint
    const std::string legacyJson = R"({
        "Metadata": {
            "ComputeApi": "CUDA",
            "Device": "RTX",
            "GlobalSizeType": "CUDA",
            "KttVersion": "2.1.0",
            "Platform": "NVIDIA",
            "TimeUnit": "Microseconds",
            "Timestamp": "2024-01-01"
        },
        "Results": [{
            "KernelName": "legacyK",
            "Status": "Ok",
            "TotalDuration": 100.0,
            "TotalOverhead": 1.0,
            "ExtraDuration": 0.0,
            "DataMovementOverhead": 0.0,
            "ValidationOverhead": 0.0,
            "SearcherOverhead": 0.0,
            "CompilationOverhead": 0.0,
            "ProfilingOverhead": 0.0,
            "Configuration": [{"Name": "X", "Value": 32, "ValueType": "UnsignedInt"}],
            "ComputationResults": [{
                "KernelFunction": "legacyK",
                "Duration": 100.0,
                "Overhead": 0.0,
                "CompilationOverhead": 0.0,
                "GlobalSize": {"X": 256, "Y": 1, "Z": 1},
                "LocalSize": {"X": 32, "Y": 1, "Z": 1}
            }],
            "Timestamp": "t0"
        }],
        "UserData": {}
    })";
    std::istringstream legacyIn(legacyJson);
    ktt::UserData legacyData;
    const auto [lMeta, lRes] = deser.DeserializeResults(legacyData, legacyIn);
    REQUIRE(lMeta.GetPciBusId().empty());
    REQUIRE(lRes.size() == 1);
    REQUIRE(lRes[0].IsValid());
    REQUIRE_FALSE(lRes[0].HasEnergyPrediction());
    REQUIRE_FALSE(lRes[0].HasEnergyMeasurement());
}

TEST_CASE("XML serialization round-trip and legacy compatibility", "[EnergySerialization]")
{
    ktt::TunerMetadata meta = MakeSampleMetadata();
    ktt::KernelResult rich = MakeRichEnergyResult();

    std::stringstream ss;
    ktt::XmlSerializer ser;
    ser.SerializeResults(meta, {rich}, {{"tag", "xmlEnergy"}}, ss);

    ktt::UserData loadedData;
    ktt::XmlDeserializer deser;
    const auto [outMeta, outResults] = deser.DeserializeResults(loadedData, ss);

    REQUIRE(loadedData["tag"] == "xmlEnergy");
    REQUIRE(outResults.size() == 1);
    VerifyRichRoundTrip(outMeta, outResults[0]);

    // Legacy XML without energy attributes/elements
    const std::string legacyXml = R"(<?xml version="1.0"?>
<TuningData>
  <Metadata ComputeApi="CUDA" GlobalSizeType="CUDA" Platform="NVIDIA" Device="RTX" KttVersion="2.1.0" Timestamp="2024" TimeUnit="Microseconds" />
  <Results>
    <KernelResult KernelName="legacyK" Timestamp="t0" Status="Ok" TotalDuration="50" TotalOverhead="0" ExtraDuration="0" DataMovementOverhead="0" ValidationOverhead="0" SearcherOverhead="0" CompilationOverhead="0" ProfilingOverhead="0" PreciseMeasurementOverhead="0">
      <Configuration>
        <Pair ValueType="UnsignedInt" Name="X" Value="64" />
      </Configuration>
      <ComputationResults>
        <ComputationResult KernelFunction="legacyK" Duration="50" Overhead="0" CompilationOverhead="0">
          <GlobalSize X="256" Y="1" Z="1" />
          <LocalSize X="64" Y="1" Z="1" />
        </ComputationResult>
      </ComputationResults>
    </KernelResult>
  </Results>
  <UserData />
</TuningData>)";
    std::istringstream legacyIn(legacyXml);
    ktt::UserData legacyData;
    const auto [lMeta, lRes] = deser.DeserializeResults(legacyData, legacyIn);
    REQUIRE(lMeta.GetPciBusId().empty());
    REQUIRE(lRes.size() == 1);
    REQUIRE(lRes[0].IsValid());
    REQUIRE_FALSE(lRes[0].HasEnergyPrediction());
    REQUIRE_FALSE(lRes[0].HasEnergyMeasurement());
}

TEST_CASE("JSON_T4 serialization emits energy objectives/measurements and preserves counters", "[EnergySerialization]")
{
    ktt::TunerMetadata meta = MakeSampleMetadata();
    ktt::KernelResult rich = MakeRichEnergyResult();

    std::stringstream ss;
    ktt::JsonT4Serializer ser;
    ser.SerializeResults(meta, {rich}, {}, ss);

    const std::string rawJson = ss.str();
    REQUIRE(rawJson.find("\"energy\"") != std::string::npos);

    std::istringstream in(rawJson);
    ktt::UserData dummyData;
    ktt::JsonT4Deserializer deser;
    const auto [outMeta, outResults] = deser.DeserializeResults(dummyData, in);

    REQUIRE(outMeta.GetPciBusId() == "0000:82:00.0");
    REQUIRE(outResults.size() == 1);
    REQUIRE(outResults[0].IsValid());
    REQUIRE(outResults[0].GetResults().size() == 1);
    REQUIRE(outResults[0].GetResults()[0].HasProfilingData());
    const auto& counters = outResults[0].GetResults()[0].GetProfilingData().GetCounters();
    REQUIRE(counters.size() == 2);
    REQUIRE(outResults[0].HasEnergyPrediction());
    REQUIRE(outResults[0].GetEnergyPrediction().energyJ == Approx(0.87654321098765).epsilon(1e-9));
    REQUIRE(outResults[0].HasEnergyMeasurement());
    REQUIRE(outResults[0].GetEnergyMeasurement().energyJ == Approx(0.87625).epsilon(1e-9));
}

TEST_CASE("Offline SimulateEnergyTuning works end-to-end on deserialized JSON results", "[EnergySerialization]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));
    REQUIRE(model.IsValid());

    DummySerComputeEngine engine;
    ktt::KernelArgumentManager argMgr;
    ktt::KernelManager kernelMgr(argMgr);
    ktt::KernelRunner runner(engine, argMgr);
    ktt::ConfigurationManager cfgMgr;
    ktt::EnergyTuningOrchestrator orchestrator(engine, runner, cfgMgr);

    const ktt::KernelDefinitionId defId = kernelMgr.AddKernelDefinition("k", "kernel",
        ktt::DimensionVector(256), ktt::DimensionVector(64));
    const ktt::KernelId kernelId = kernelMgr.CreateKernel("serK", {defId});
    kernelMgr.AddParameter(kernelId, "CFG", std::vector<ktt::ParameterValue>{uint64_t(0), uint64_t(1)}, "", false);
    const ktt::Kernel& kernel = kernelMgr.GetKernel(kernelId);

    auto makeRecorded = [&](const uint64_t param, const ktt::Nanoseconds durNs, const double scale)
    {
        ktt::CounterValues vals;
        for (const auto& name : model.Counters())
        {
            vals[name] = 0.0;
        }
        vals["smsp__inst_executed.sum"] = 1.0e8 * scale;
        vals["dram__sectors_read.sum"] = 1.5e6 * scale;
        std::vector<ktt::KernelProfilingCounter> ctrs;
        for (const auto& [name, val] : vals)
        {
            ctrs.emplace_back(name, ktt::ProfilingCounterType::Double, val);
        }
        ktt::ComputationResult comp("k");
        comp.SetDurationData(durNs, 0, 0);
        comp.SetTemperature(55.0);
        comp.SetSMFrequency(1200);
        comp.SetProfilingData(std::make_unique<ktt::KernelProfilingData>(ctrs));
        ktt::KernelResult r("serK", ktt::KernelConfiguration({ktt::ParameterPair("CFG", param)}),
            std::vector<ktt::ComputationResult>{comp}, "t");
        r.SetStatus(ktt::ResultStatus::Ok);
        return r;
    };

    const std::vector<ktt::KernelResult> original = {
        makeRecorded(0, 5'000'000ULL, 80.0),
        makeRecorded(1, 8'000'000ULL, 2.0)
    };

    ktt::EnergyTuningParameters params;
    params.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    params.counterBudget = 0;

    const auto directReport = orchestrator.SimulateEnergyTuning(kernel, original, nullptr, model, params);

    // Serialize direct results (or original counters) to JSON and reload
    std::stringstream ss;
    ktt::JsonSerializer ser;
    ser.SerializeResults(MakeSampleMetadata(), original, {}, ss);
    ktt::UserData dummyData;
    ktt::JsonDeserializer deser;
    const auto [meta, reloaded] = deser.DeserializeResults(dummyData, ss);
    (void)meta;

    const auto reloadedReport = orchestrator.SimulateEnergyTuning(kernel, reloaded, nullptr, model, params);
    REQUIRE(reloadedReport.recommendedIndex == directReport.recommendedIndex);
    REQUIRE(reloadedReport.paretoFront.size() == directReport.paretoFront.size());
    REQUIRE(reloadedReport.results[reloadedReport.recommendedIndex].GetEnergyPrediction().energyJ
        == Approx(directReport.results[directReport.recommendedIndex].GetEnergyPrediction().energyJ).epsilon(1e-9));
}
