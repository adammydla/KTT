#include <catch.hpp>

#include <chrono>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include <Ktt.h>
#include <Output/Deserializer/JsonDeserializer.h>
#include <Output/Deserializer/XmlDeserializer.h>
#include <Output/Serializer/JsonSerializer.h>
#include <Output/Serializer/XmlSerializer.h>
#include <Output/TunerMetadata.h>

#if defined(KTT_API_CUDA) && defined(KTT_POWER_USAGE_NVML)
#include <ComputeEngine/Cuda/CudaEngine.h>
#include <ComputeEngine/KernelComputeData.h>
#include <Kernel/KernelManager.h>
#include <KernelArgument/KernelArgumentManager.h>
#endif // KTT_API_CUDA && KTT_POWER_USAGE_NVML

namespace
{

ktt::TunerMetadata MakeMetadata()
{
    ktt::TunerMetadata metadata;
    metadata.SetComputeApi(ktt::ComputeApi::CUDA);
    metadata.SetGlobalSizeType(ktt::GlobalSizeType::CUDA);
    metadata.SetPlatformName("NVIDIA CUDA");
    metadata.SetDeviceName("NVIDIA GeForce RTX 3090");
    metadata.SetKttVersion(ktt::GetKttVersionString());
    metadata.SetTimestamp("2026-12-09T18:50:00");
    metadata.SetTimeUnit(ktt::TimeUnit::Microseconds);
    return metadata;
}

ktt::KernelResult MakeEnergySampleResult()
{
    ktt::ComputationResult comp("testKernel");
    comp.SetDurationData(1'500'000, 100'000, 50'000);
    comp.SetSizeData(ktt::DimensionVector(256, 1, 1), ktt::DimensionVector(128, 1, 1));
    comp.SetPowerUsage(215'000);
    comp.SetTemperature(62.75);
    comp.SetSMFrequency(1500);
    comp.SetMemoryFrequency(9501);
    comp.SetFanSpeed(45);
    comp.SetMeasuredEnergyJ(0.0425);

    const ktt::KernelConfiguration config({ktt::ParameterPair("BLOCK_SIZE", static_cast<uint64_t>(128))});
    ktt::KernelResult result("testKernel", config, {comp}, "2026-12-09T18:50:00");
    result.SetStatus(ktt::ResultStatus::Ok);
    return result;
}

} // namespace

TEST_CASE("Serialization preserves fractional temperature and measured energy", "EnergySerialization")
{
    const auto metadata = MakeMetadata();
    const auto inputResult = MakeEnergySampleResult();
    const ktt::UserData userData = {{"note", "phase2b"}};

    SECTION("JSON round-trip preserves double temperature and MeasuredEnergyJ")
    {
        ktt::JsonSerializer serializer;
        std::stringstream stream;
        serializer.SerializeResults(metadata, {inputResult}, userData, stream);

        ktt::JsonDeserializer deserializer;
        ktt::UserData loadedData;
        const auto [loadedMeta, loadedResults] = deserializer.DeserializeResults(loadedData, stream);
        (void)loadedMeta;
        REQUIRE(loadedResults.size() == 1);
        const auto& comp = loadedResults[0].GetResults().at(0);
        REQUIRE(comp.HasTemperatureData());
        REQUIRE(std::abs(comp.GetTemperature() - 62.75) < 1e-6);
        REQUIRE(comp.HasMeasuredEnergyData());
        REQUIRE(std::abs(comp.GetMeasuredEnergyJ() - 0.0425) < 1e-9);
    }

    SECTION("XML round-trip preserves double temperature and MeasuredEnergyJ")
    {
        ktt::XmlSerializer serializer;
        std::stringstream stream;
        serializer.SerializeResults(metadata, {inputResult}, userData, stream);

        ktt::XmlDeserializer deserializer;
        ktt::UserData loadedData;
        const auto [loadedMeta, loadedResults] = deserializer.DeserializeResults(loadedData, stream);
        (void)loadedMeta;
        REQUIRE(loadedResults.size() == 1);
        const auto& comp = loadedResults[0].GetResults().at(0);
        REQUIRE(comp.HasTemperatureData());
        REQUIRE(std::abs(comp.GetTemperature() - 62.75) < 1e-4);
        REQUIRE(comp.HasMeasuredEnergyData());
        REQUIRE(std::abs(comp.GetMeasuredEnergyJ() - 0.0425) < 1e-6);
    }
}

#if defined(KTT_API_CUDA) && defined(KTT_POWER_USAGE_NVML)

TEST_CASE("NVML PCI bus matching, OnDemand mode, and sample buffer window on GPU", "NvmlModernization")
{
    constexpr ktt::DeviceIndex gpuIndex = 1;
    ktt::Tuner tuner(0, gpuIndex, ktt::ComputeApi::CUDA);
    tuner.SetLoggingLevel(ktt::LoggingLevel::Warning);
    tuner.SetTimeUnit(ktt::TimeUnit::Microseconds);

    const ktt::DeviceInfo devInfo = tuner.GetCurrentDeviceInfo();
    REQUIRE_FALSE(devInfo.GetPciBusId().empty());
    REQUIRE(tuner.GetPowerCollectionMode() == ktt::PowerCollectionMode::PerLaunch);

    const std::string source = R"(
__global__ void busyFma(const float* inData, float* outData, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float x = inData[idx];
        #pragma unroll 16
        for (int i = 0; i < 64; ++i)
        {
            x = x * 1.0001f + 0.0003f;
        }
        outData[idx] = x;
    }
}
)";

    const int n = 1 << 20;
    std::vector<float> inputHost(static_cast<size_t>(n), 1.0f);
    std::vector<float> outputHost(static_cast<size_t>(n), 0.0f);
    const ktt::ArgumentId inId = tuner.AddArgumentVector(inputHost, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId outId = tuner.AddArgumentVector(outputHost, ktt::ArgumentAccessType::WriteOnly);
    const ktt::ArgumentId nId = tuner.AddArgumentScalar(n);

    const ktt::DimensionVector grid(static_cast<size_t>(n / 256), 1, 1);
    const ktt::DimensionVector block(256, 1, 1);
    const ktt::KernelDefinitionId defId = tuner.AddKernelDefinition("busyFma", source, grid, block);
    tuner.SetArguments(defId, {inId, outId, nId});
    const ktt::KernelId kernelId = tuner.CreateSimpleKernel("busyFma", defId);

    const auto config = tuner.CreateConfiguration(kernelId, {});
    const ktt::KernelResult legacyResult = tuner.Run(kernelId, config, {});
    REQUIRE(legacyResult.IsValid());
    REQUIRE(legacyResult.GetResults().at(0).HasPowerData());

    tuner.SetPowerCollectionMode(ktt::PowerCollectionMode::OnDemand);
    REQUIRE(tuner.GetPowerCollectionMode() == ktt::PowerCollectionMode::OnDemand);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i)
    {
        const ktt::KernelResult r = tuner.Run(kernelId, config, {});
        REQUIRE(r.IsValid());
        REQUIRE_FALSE(r.GetResults().at(0).HasPowerData());
    }
    const double onDemandElapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(onDemandElapsedMs > 0.0);

    SECTION("CudaEngine MeasurePowerWindow reads NVML sample buffer on matched GPU")
    {
        ktt::CudaEngine engine(gpuIndex, 1);
        engine.SetPowerCollectionMode(ktt::PowerCollectionMode::OnDemand);
        REQUIRE(engine.SupportsPowerWindowMeasurement());
        REQUIRE(engine.GetCurrentDeviceInfo().GetPciBusId() == devInfo.GetPciBusId());

        ktt::KernelArgumentManager argMgr;
        struct BufferGuard { ktt::ComputeEngine& eng; ~BufferGuard() { eng.ClearBuffers(); } } bufGuard{engine};
        const auto aIn = argMgr.AddArgumentWithReferencedData(sizeof(float), ktt::ArgumentDataType::Float,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, inputHost.data(), inputHost.size() * sizeof(float));
        const auto aOut = argMgr.AddArgumentWithReferencedData(sizeof(float), ktt::ArgumentDataType::Float,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::WriteOnly, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, outputHost.data(), outputHost.size() * sizeof(float));
        const auto aN = argMgr.AddArgumentWithOwnedData(sizeof(int), ktt::ArgumentDataType::Int,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &n, sizeof(int));

        ktt::KernelManager kernelMgr(argMgr);
        const auto kDef = kernelMgr.AddKernelDefinition("busyFma", source, grid, block);
        kernelMgr.SetArguments(kDef, {aIn, aOut, aN});
        const auto kId = kernelMgr.CreateKernel("busyFma", {kDef});
        const auto& kernel = kernelMgr.GetKernel(kId);

        engine.WaitForTransferAction(engine.UploadArgument(argMgr.GetArgument(aIn), engine.GetDefaultQueue()));
        engine.WaitForTransferAction(engine.UploadArgument(argMgr.GetArgument(aOut), engine.GetDefaultQueue()));

        const ktt::KernelConfiguration emptyCfg;
        const ktt::KernelComputeData computeData(kernel, kernel.GetPrimaryDefinition(), emptyCfg, {});

        const ktt::EnergyMeasurement meas = engine.MeasurePowerWindow([&]() -> uint64_t
        {
            const auto actionId = engine.RunKernelAsync(computeData, engine.GetDefaultQueue(), false, std::nullopt);
            engine.WaitForComputeAction(actionId);
            return 1;
        }, 1.0);

        REQUIRE(meas.IsValid());
        REQUIRE(meas.powerW > 10.0);
        REQUIRE(meas.energyJ > 0.0);
        REQUIRE(meas.sampleCount >= 5);
        REQUIRE((meas.method == "nvml_buffer" || meas.method == "nvml_energy_counter"));
        REQUIRE(std::isfinite(meas.temperatureC));
        REQUIRE(std::isfinite(meas.smClockMHz));
    }
}

#endif // KTT_API_CUDA && KTT_POWER_USAGE_NVML
