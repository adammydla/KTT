#include <catch.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <Ktt.h>

#if defined(KTT_API_CUDA) && defined(KTT_PROFILING_CUPTI)
#include <ComputeEngine/Cuda/CudaEngine.h>
#include <Kernel/KernelManager.h>
#include <KernelArgument/KernelArgumentManager.h>
#include <KernelRunner/KernelRunner.h>

namespace
{

std::string ResolveRepoPath(const std::string& repoRelative)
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

ktt::CounterValues ExtractCountersMap(const ktt::ComputationResult& comp)
{
    ktt::CounterValues result;
    if (!comp.HasProfilingData())
    {
        return result;
    }
    for (const auto& counter : comp.GetProfilingData().GetCounters())
    {
        switch (counter.GetType())
        {
        case ktt::ProfilingCounterType::Int:
            result[counter.GetName()] = static_cast<double>(counter.GetValueInt());
            break;
        case ktt::ProfilingCounterType::Double:
        case ktt::ProfilingCounterType::Percent:
            result[counter.GetName()] = counter.GetValueDouble();
            break;
        default:
            result[counter.GetName()] = static_cast<double>(counter.GetValueUint());
            break;
        }
    }
    return result;
}

void ScanArrayRecursiveTest(ktt::ComputeInterface& interface, const std::vector<ktt::KernelDefinitionId>& definitionIds,
    const ktt::ArgumentId& numElementsId, const ktt::ArgumentId& fullBlockId, const ktt::ArgumentId& storeSumId,
    const ktt::ArgumentId& scanInDataId, const ktt::ArgumentId& scanOutDataId, const ktt::ArgumentId& scanOneBlockSumId,
    std::vector<unsigned int>& outArray, std::vector<unsigned int>& inArray, unsigned int numElements, int level,
    std::vector<std::vector<unsigned int>>& blockSums)
{
    const unsigned int scanBlockSize = 128;
    const unsigned int sortVectorSize = 4;
    const ktt::DimensionVector workGroupDimensions(scanBlockSize, 1, 1);
    const unsigned int numBlocks = std::max(1u, static_cast<unsigned int>(std::ceil(
        static_cast<float>(numElements) / static_cast<float>(sortVectorSize * scanBlockSize))));
    const ktt::DimensionVector ndRangeDimensions(numBlocks * scanBlockSize, 1, 1);

    interface.UpdateScalarArgument(numElementsId, &numElements);
    interface.UpdateBuffer(scanOutDataId, outArray.data(), outArray.size() * sizeof(unsigned int));
    interface.UpdateBuffer(scanInDataId, inArray.data(), inArray.size() * sizeof(unsigned int));
    interface.UpdateBuffer(scanOneBlockSumId, blockSums.at(level).data(), blockSums.at(level).size() * sizeof(unsigned int));
    bool fullBlock = (numElements == numBlocks * sortVectorSize * scanBlockSize);
    interface.UpdateScalarArgument(fullBlockId, &fullBlock);
    bool storeSum = false;

    if (numBlocks > 1)
    {
        storeSum = true;
        interface.UpdateScalarArgument(storeSumId, &storeSum);
        interface.RunKernel(definitionIds[4], ndRangeDimensions, workGroupDimensions);
        interface.DownloadBuffer(scanOneBlockSumId, blockSums.at(level).data(), blockSums.at(level).size() * sizeof(unsigned int));
        interface.DownloadBuffer(scanOutDataId, outArray.data(), outArray.size() * sizeof(unsigned int));

        ScanArrayRecursiveTest(interface, definitionIds, numElementsId, fullBlockId, storeSumId, scanInDataId, scanOutDataId,
            scanOneBlockSumId, blockSums[level], blockSums[level], numBlocks, level + 1, blockSums);

        interface.UpdateScalarArgument(numElementsId, &numElements);
        interface.UpdateBuffer(scanOutDataId, outArray.data(), outArray.size() * sizeof(unsigned int));
        interface.UpdateBuffer(scanOneBlockSumId, blockSums.at(level).data(), blockSums.at(level).size() * sizeof(unsigned int));
        interface.RunKernel(definitionIds[3], ndRangeDimensions, workGroupDimensions);
        interface.DownloadBuffer(scanOutDataId, outArray.data(), outArray.size() * sizeof(unsigned int));
    }
    else
    {
        storeSum = false;
        interface.UpdateScalarArgument(storeSumId, &storeSum);
        interface.RunKernel(definitionIds[4], ndRangeDimensions, workGroupDimensions);
        interface.DownloadBuffer(scanOutDataId, outArray.data(), outArray.size() * sizeof(unsigned int));
    }
}

} // namespace

TEST_CASE("Whole-launcher multi-range CUPTI profiling", "CuptiLauncherProfiling")
{
    constexpr ktt::DeviceIndex gpuIndex = 1;
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoPath("Examples/EnergyProbes/models/rtx3090.model.json"));

    ktt::CudaEngine engine(gpuIndex, 1);
    engine.SetPowerCollectionMode(ktt::PowerCollectionMode::OnDemand);
    engine.SetProfilingCounters(model.Counters());
    REQUIRE(engine.SupportsLauncherProfiling());

    SECTION("Single kernel collects full EnergyModel counters and produces valid prediction")
    {
        const std::string source = R"(
__global__ void busyFmaSingle(const float* inData, float* outData, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float x = inData[idx];
        for (int i = 0; i < 32; ++i)
        {
            x = x * 1.0001f + 0.0002f;
        }
        outData[idx] = x;
    }
}
)";
        const int n = 1 << 18;
        std::vector<float> inHost(static_cast<size_t>(n), 1.0f);
        std::vector<float> outHost(static_cast<size_t>(n), 0.0f);

        ktt::KernelArgumentManager argMgr;
        struct BufferGuard { ktt::ComputeEngine& eng; ~BufferGuard() { eng.ClearBuffers(); } } bufGuard{engine};
        const auto inId = argMgr.AddArgumentWithReferencedData(sizeof(float), ktt::ArgumentDataType::Float,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, inHost.data(), inHost.size() * sizeof(float));
        const auto outId = argMgr.AddArgumentWithReferencedData(sizeof(float), ktt::ArgumentDataType::Float,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::WriteOnly, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, outHost.data(), outHost.size() * sizeof(float));
        const auto nId = argMgr.AddArgumentWithOwnedData(sizeof(int), ktt::ArgumentDataType::Int,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &n, sizeof(int));

        ktt::KernelManager kernelMgr(argMgr);
        const auto defId = kernelMgr.AddKernelDefinition("busyFmaSingle", source,
            ktt::DimensionVector(static_cast<size_t>(n / 256), 1, 1), ktt::DimensionVector(256, 1, 1));
        kernelMgr.SetArguments(defId, {inId, outId, nId});
        const auto kernelId = kernelMgr.CreateKernel("busyFmaSingle", {defId});
        const auto& kernel = kernelMgr.GetKernel(kernelId);

        ktt::KernelRunner runner(engine, argMgr);
        const ktt::KernelConfiguration config = kernel.CreateConfiguration({});
        const auto res = runner.RunKernelWithLauncherProfiling(kernel, config, {}, ktt::KernelRunMode::OfflineTuning, {});
        REQUIRE(res.IsValid());
        REQUIRE(res.GetResults().size() == 1);
        REQUIRE(res.GetResults()[0].HasProfilingData());

        const auto counters = ExtractCountersMap(res.GetResults()[0]);
        REQUIRE(model.MissingCounters(counters).empty());
        const double kernelS = static_cast<double>(res.GetResults()[0].GetDuration()) * 1e-9;
        const auto pred = model.Predict(counters, kernelS, std::numeric_limits<double>::quiet_NaN(),
            model.ClockMHz(), true, "busyFmaSingle");
        REQUIRE(pred.energyJ > 0.0);
        REQUIRE(pred.dynamicJ > 0.0);
    }

    SECTION("Composite launcher profiles all distinct definitions and grid sizes in one session")
    {
        const std::string source = R"(
__global__ void scaleBuf(float* buf, int n, float factor)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        buf[idx] *= factor;
    }
}

__global__ void fmaBuf(float* buf, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float x = buf[idx];
        for (int i = 0; i < 16; ++i)
        {
            x = x * 1.001f + 0.002f;
        }
        buf[idx] = x;
    }
}
)";
        const int n = 1024 * 256;
        std::vector<float> bufHost(static_cast<size_t>(n), 1.5f);
        const float factor = 2.0f;

        ktt::KernelArgumentManager argMgr;
        struct BufferGuard { ktt::ComputeEngine& eng; ~BufferGuard() { eng.ClearBuffers(); } } bufGuard{engine};
        const auto bufId = argMgr.AddArgumentWithReferencedData(sizeof(float), ktt::ArgumentDataType::Float,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, bufHost.data(), bufHost.size() * sizeof(float));
        const auto nId = argMgr.AddArgumentWithOwnedData(sizeof(int), ktt::ArgumentDataType::Int,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &n, sizeof(int));
        const auto factorId = argMgr.AddArgumentWithOwnedData(sizeof(float), ktt::ArgumentDataType::Float,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &factor, sizeof(float));

        ktt::KernelManager kernelMgr(argMgr);
        const ktt::DimensionVector emptyVec;
        const auto scaleDef = kernelMgr.AddKernelDefinition("scaleBuf", source, emptyVec, emptyVec);
        const auto fmaDef = kernelMgr.AddKernelDefinition("fmaBuf", source, emptyVec, emptyVec);
        kernelMgr.SetArguments(scaleDef, {bufId, nId, factorId});
        kernelMgr.SetArguments(fmaDef, {bufId, nId});

        const auto compId = kernelMgr.CreateKernel("compositeMultiRange", {scaleDef, fmaDef});
        kernelMgr.SetLauncher(compId, [scaleDef, fmaDef](ktt::ComputeInterface& iface)
        {
            const ktt::DimensionVector block(256, 1, 1);
            iface.RunKernel(scaleDef, ktt::DimensionVector(256, 1, 1), block);
            iface.RunKernel(fmaDef, ktt::DimensionVector(512, 1, 1), block);
            iface.RunKernel(scaleDef, ktt::DimensionVector(1024, 1, 1), block);
        });
        const auto& kernel = kernelMgr.GetKernel(compId);

        ktt::KernelRunner runner(engine, argMgr);
        const ktt::KernelConfiguration config = kernel.CreateConfiguration({});
        const auto res = runner.RunKernelWithLauncherProfiling(kernel, config, {}, ktt::KernelRunMode::OfflineTuning, {});
        REQUIRE(res.IsValid());
        REQUIRE(res.GetResults().size() == 3);

        std::vector<ktt::ComputationLaunch> launches;
        for (size_t i = 0; i < 3; ++i)
        {
            REQUIRE(res.GetResults()[i].HasProfilingData());
            const auto c = ExtractCountersMap(res.GetResults()[i]);
            REQUIRE(model.MissingCounters(c).empty());
            const double ks = static_cast<double>(res.GetResults()[i].GetDuration()) * 1e-9;
            launches.push_back({res.GetResults()[i].GetKernelFunction(), 1.0, c, ks,
                std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()});
        }

        const double instGrid256 = launches[0].counters.at("smsp__inst_executed.sum");
        const double instGrid1024 = launches[2].counters.at("smsp__inst_executed.sum");
        REQUIRE(instGrid256 > 0.0);
        const double ratio = instGrid1024 / instGrid256;
        REQUIRE(ratio > 3.5);
        REQUIRE(ratio < 4.5);

        const double wallS = static_cast<double>(res.GetTotalDuration()) * 1e-9;
        const auto pred = model.PredictComputation(launches, wallS, std::numeric_limits<double>::quiet_NaN(),
            model.ClockMHz(), 0.0, true, "compositeMultiRange");
        REQUIRE(pred.energyJ > 0.0);
        REQUIRE(pred.launchJ.size() == 3);
    }

    SECTION("Real Sort2 composite CUDA kernel collects counters for all launches in one replay session")
    {
        engine.SetGlobalSizeType(ktt::GlobalSizeType::OpenCL);
        const std::string sort2File = ResolveRepoPath("Examples/Sort2/Sort2.cu");
        const int size = 16384; // 64 KiB for fast unit test
        const unsigned int sortBits = 32;
        const unsigned int nbits = 4;

        std::vector<unsigned int> keysIn(size);
        std::vector<unsigned int> keysOut(size, 0);
        std::vector<unsigned int> valuesIn(size);
        std::vector<unsigned int> valuesOut(size, 0);
        for (int i = 0; i < size; ++i)
        {
            keysIn[i] = static_cast<unsigned int>((size - i) % 1024);
            valuesIn[i] = keysIn[i];
        }

        ktt::KernelArgumentManager argMgr;
        struct BufferGuard { ktt::ComputeEngine& eng; ~BufferGuard() { eng.ClearBuffers(); } } bufGuard{engine};
        const auto nbitsId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &nbits, sizeof(unsigned int));
        const unsigned int zero = 0;
        const auto startBitId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &zero, sizeof(unsigned int));
        const auto sizeId = argMgr.AddArgumentWithOwnedData(sizeof(int), ktt::ArgumentDataType::Int,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &size, sizeof(int));

        const auto keysOutId = argMgr.AddArgumentWithReferencedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, keysOut.data(), keysOut.size() * sizeof(unsigned int));
        const auto valuesOutId = argMgr.AddArgumentWithReferencedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, valuesOut.data(), valuesOut.size() * sizeof(unsigned int));
        const auto keysInId = argMgr.AddArgumentWithReferencedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, keysIn.data(), keysIn.size() * sizeof(unsigned int));
        const auto valuesInId = argMgr.AddArgumentWithReferencedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, valuesIn.data(), valuesIn.size() * sizeof(unsigned int));

        std::vector<unsigned int> singleInit(1, 0);
        const auto countersId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, singleInit.data(), sizeof(unsigned int));
        const auto counterSumsId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, singleInit.data(), sizeof(unsigned int));
        const auto blockOffsetsId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, singleInit.data(), sizeof(unsigned int));

        const unsigned int one = 1;
        const auto scanNumBlocksId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &one, sizeof(unsigned int));
        const auto numElementsId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &one, sizeof(unsigned int));

        const auto scanOutDataId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, singleInit.data(), sizeof(unsigned int));
        const auto scanInDataId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, singleInit.data(), sizeof(unsigned int));
        const auto scanOneBlockSumId = argMgr.AddArgumentWithOwnedData(sizeof(unsigned int), ktt::ArgumentDataType::UnsignedInt,
            ktt::ArgumentMemoryLocation::Device, ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryType::Vector,
            ktt::ArgumentManagementType::Framework, singleInit.data(), sizeof(unsigned int));
        const bool fullBlockVal = true;
        const auto fullBlockId = argMgr.AddArgumentWithOwnedData(sizeof(bool), ktt::ArgumentDataType::UnsignedChar,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &fullBlockVal, sizeof(bool));
        const bool storeSumVal = true;
        const auto storeSumId = argMgr.AddArgumentWithOwnedData(sizeof(bool), ktt::ArgumentDataType::UnsignedChar,
            ktt::ArgumentMemoryLocation::Undefined, ktt::ArgumentAccessType::ReadOnly, ktt::ArgumentMemoryType::Scalar,
            ktt::ArgumentManagementType::Framework, &storeSumVal, sizeof(bool));

        ktt::KernelManager kernelMgr(argMgr);
        const ktt::DimensionVector emptyVec;
        std::vector<ktt::KernelDefinitionId> defs(5);
        defs[0] = kernelMgr.AddKernelDefinitionFromFile("radixSortBlocks", sort2File, emptyVec, emptyVec);
        defs[1] = kernelMgr.AddKernelDefinitionFromFile("findRadixOffsets", sort2File, emptyVec, emptyVec);
        defs[2] = kernelMgr.AddKernelDefinitionFromFile("reorderData", sort2File, emptyVec, emptyVec);
        defs[3] = kernelMgr.AddKernelDefinitionFromFile("vectorAddUniform4", sort2File, emptyVec, emptyVec);
        defs[4] = kernelMgr.AddKernelDefinitionFromFile("scan", sort2File, emptyVec, emptyVec);

        kernelMgr.SetArguments(defs[0], {nbitsId, startBitId, keysOutId, valuesOutId, keysInId, valuesInId});
        kernelMgr.SetArguments(defs[1], {keysOutId, countersId, blockOffsetsId, startBitId, sizeId, scanNumBlocksId});
        kernelMgr.SetArguments(defs[2], {startBitId, keysOutId, valuesOutId, keysInId, valuesInId, blockOffsetsId,
            counterSumsId, countersId, scanNumBlocksId});
        kernelMgr.SetArguments(defs[3], {scanOutDataId, scanOneBlockSumId, numElementsId});
        kernelMgr.SetArguments(defs[4], {scanOutDataId, scanInDataId, scanOneBlockSumId, numElementsId, fullBlockId, storeSumId});

        const auto sortKernelId = kernelMgr.CreateKernel("Sort2Test", defs);
        kernelMgr.AddParameter(sortKernelId, "SORT_BLOCK_SIZE", {static_cast<uint64_t>(128)}, "", false);
        kernelMgr.AddParameter(sortKernelId, "SCAN_BLOCK_SIZE", {static_cast<uint64_t>(128)}, "", false);
        kernelMgr.AddParameter(sortKernelId, "SORT_VECTOR", {static_cast<uint64_t>(4)}, "", false);
        kernelMgr.AddParameter(sortKernelId, "SCAN_VECTOR", {static_cast<uint64_t>(4)}, "", false);

        kernelMgr.SetLauncher(sortKernelId, [=](ktt::ComputeInterface& iface)
        {
            const ktt::DimensionVector block(128, 1, 1);
            const ktt::DimensionVector grid(static_cast<size_t>(size / 4), 1, 1);
            const unsigned int scanNumBlocks = static_cast<unsigned int>(grid.GetSizeX() / 128);
            iface.UpdateScalarArgument(scanNumBlocksId, &scanNumBlocks);

            const unsigned int countersSize = 16 * scanNumBlocks;
            std::vector<unsigned int> counters(countersSize, 0);
            std::vector<unsigned int> counterSums(countersSize, 0);
            std::vector<unsigned int> blockOffsets(countersSize, 0);
            iface.ResizeBuffer(countersId, countersSize * sizeof(unsigned int), false);
            iface.ResizeBuffer(scanInDataId, countersSize * sizeof(unsigned int), false);
            iface.UpdateBuffer(countersId, counters.data());
            iface.ResizeBuffer(counterSumsId, countersSize * sizeof(unsigned int), false);
            iface.ResizeBuffer(scanOutDataId, countersSize * sizeof(unsigned int), false);
            iface.UpdateBuffer(counterSumsId, counterSums.data());
            iface.ResizeBuffer(blockOffsetsId, countersSize * sizeof(unsigned int), false);
            iface.UpdateBuffer(blockOffsetsId, blockOffsets.data());

            std::vector<std::vector<unsigned int>> scanBlockSums;
            unsigned int numScanElts = static_cast<unsigned int>(size);
            do
            {
                const unsigned int numBlocks = std::max(1u, static_cast<unsigned int>(std::ceil(
                    static_cast<float>(numScanElts) / static_cast<float>(4 * 128))));
                if (numBlocks > 1)
                {
                    scanBlockSums.push_back(std::vector<unsigned int>(numBlocks));
                }
                numScanElts = numBlocks;
            }
            while (numScanElts > 1);
            scanBlockSums.push_back(std::vector<unsigned int>(1));
            iface.ResizeBuffer(scanOneBlockSumId, scanBlockSums[0].size() * sizeof(unsigned int), false);

            bool swap = true;
            for (unsigned int startbit = 0; startbit < sortBits; startbit += nbits)
            {
                iface.UpdateScalarArgument(startBitId, &startbit);
                iface.RunKernel(defs[0], grid, block);
                iface.RunKernel(defs[1], grid, block);
                iface.DownloadBuffer(countersId, counters.data());

                ScanArrayRecursiveTest(iface, defs, numElementsId, fullBlockId, storeSumId, scanInDataId, scanOutDataId,
                    scanOneBlockSumId, counterSums, counters, 16 * scanNumBlocks, 0, scanBlockSums);

                iface.UpdateBuffer(counterSumsId, counterSums.data(), counterSums.size() * sizeof(unsigned int));
                iface.UpdateBuffer(countersId, counters.data(), counters.size() * sizeof(unsigned int));
                if (swap)
                {
                    iface.SwapArguments(defs[2], keysOutId, keysInId);
                    iface.SwapArguments(defs[2], valuesOutId, valuesInId);
                    swap = !swap;
                }
                iface.RunKernel(defs[2], grid, block);
            }
        });

        const auto& kernel = kernelMgr.GetKernel(sortKernelId);
        ktt::KernelRunner runner(engine, argMgr);
        const ktt::KernelConfiguration config = kernel.CreateConfiguration({});
        const auto res = runner.RunKernelWithLauncherProfiling(kernel, config, {}, ktt::KernelRunMode::OfflineTuning, {});
        REQUIRE(res.IsValid());
        REQUIRE(res.GetResults().size() >= 32);

        for (const auto& comp : res.GetResults())
        {
            REQUIRE(comp.HasProfilingData());
            const auto c = ExtractCountersMap(comp);
            REQUIRE(c.at("smsp__inst_executed.sum") > 0.0);
        }
    }
}

#endif // KTT_API_CUDA && KTT_PROFILING_CUPTI
