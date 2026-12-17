#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

#include <cuda.h>

#include "CounterTable.h"
#include "ProbeKernels.h"

namespace
{

std::string CheckPlacement(const std::vector<uint64_t>& counts, const uint64_t blocks, const uint64_t blocksPerSm)
{
    std::map<uint32_t, uint64_t> blocksOnSm;
    std::map<uint32_t, std::set<uint32_t>> slotsOnSm;
    for (uint64_t i = 0; i < blocks; ++i)
    {
        const uint64_t entry = counts[2 * blocks + i];
        const uint32_t sm = static_cast<uint32_t>(entry >> 32);
        ++blocksOnSm[sm];
        slotsOnSm[sm].insert(static_cast<uint32_t>(entry));
    }

    size_t uneven = 0;
    size_t sharedStripes = 0;
    for (const auto& [sm, count] : blocksOnSm)
    {
        uneven += count != blocksPerSm ? 1 : 0;
        sharedStripes += slotsOnSm[sm].size() != count ? 1 : 0;
    }

    if (uneven == 0 && sharedStripes == 0)
    {
        return "ok";
    }
    return std::to_string(uneven) + " of " + std::to_string(blocksOnSm.size()) + " SMs without " + std::to_string(blocksPerSm)
        + " blocks and " + std::to_string(sharedStripes) + " with blocks sharing a stripe";
}

void CheckCuda(const CUresult result, const std::string& call)
{
    if (result != CUDA_SUCCESS)
    {
        const char* text = nullptr;
        cuGetErrorString(result, &text);
        throw std::runtime_error(call + " failed: " + (text != nullptr ? std::string(text) : std::to_string(result)));
    }
}

uint32_t IdleRatio(const uint64_t duty)
{
    return static_cast<uint32_t>(((100 - duty) * 65536 + duty / 2) / duty);
}

std::vector<uint32_t> RandomPayload(const uint64_t bytes)
{
    std::vector<uint32_t> payload(bytes / sizeof(uint32_t));
    std::mt19937_64 generator(12345);
    for (size_t i = 0; i + 1 < payload.size(); i += 2)
    {
        const uint64_t value = generator();
        payload[i] = static_cast<uint32_t>(value);
        payload[i + 1] = static_cast<uint32_t>(value >> 32);
    }
    return payload;
}

std::pair<uint32_t, uint32_t> ComputeOperands(const uint64_t operation)
{
    switch (operation)
    {
    case ComputeImad: return {1664525u, 1013904223u};
    case ComputeHfma2: return {0u, 0xbf9abf9au};
    case ComputeMufu: return {FloatBits(-1.0f), FloatBits(1.5f)};
    case ComputeFfma: case ComputeDfma: case ComputeDynamicIndex: case ComputeFfma3: case ComputeFfmaLoop:
        return {0u, FloatBits(-1.9f)};
    case ComputeOpcode: return {1664525u, FloatBits(-1.9f)};
    default: return {0u, 0u};
    }
}

} // namespace

std::optional<uint64_t> ParameterValue(const ktt::KernelConfiguration& configuration, const std::string& name)
{
    for (const auto& pair : configuration.GetPairs())
    {
        if (pair.GetName() == name)
        {
            return ktt::ParameterPair::GetParameterValue<uint64_t>(configuration.GetPairs(), name);
        }
    }
    return std::nullopt;
}

std::string TraceLabel(const std::string& kernelName, const ktt::KernelConfiguration& configuration)
{
    static const std::set<std::string> common = {"BLOCK_SIZE", "BLOCKS_PER_SM", "UNROLL", "BURST_ACCESSES", "GRID_STRIPES"};
    std::string label = kernelName;
    for (const auto& pair : configuration.GetPairs())
    {
        if (common.count(pair.GetName()) == 0)
        {
            label += " " + pair.GetName() + "=" + pair.GetValueString();
        }
    }
    return label;
}

std::string KernelSource(const std::string& directory, const std::string& file)
{
    const auto read = [&directory](const std::string& name)
    {
        std::ifstream input(directory + name);
        if (!input)
        {
            throw std::runtime_error("Unable to open kernel file " + directory + name + " (see --kernel-dir)");
        }
        std::stringstream text;
        text << input.rdbuf();
        return text.str();
    };
    return "#line 1 \"Common.cuh\"\n" + read("Common.cuh") + "\n#line 1 \"" + file + "\"\n" + read(file);
}

BaselineKernels AddBaselineKernels(ktt::Tuner& tuner, const Options& options, const uint64_t blocks,
    const uint32_t multiprocessors)
{
    const std::string source = KernelSource(options.kernelDirectory, "Baseline.cu");
    const ktt::DimensionVector grid(multiprocessors);
    const ktt::DimensionVector block(1);

    BaselineKernels kernels;
    kernels.sink = tuner.AddArgumentVector(std::vector<uint32_t>(blocks * options.blockSize, 0),
        ktt::ArgumentAccessType::WriteOnly);
    kernels.counts = tuner.AddArgumentVector(std::vector<uint64_t>(3 * blocks + 1, 0), ktt::ArgumentAccessType::ReadWrite);
    kernels.activeSms = tuner.AddArgumentScalar(AllSms);
    kernels.duration = tuner.AddArgumentScalar(static_cast<uint64_t>(options.launchMs * 1'000'000));
    kernels.sleep = tuner.AddKernelDefinition("probeSleep", source, grid, block);
    kernels.spin = tuner.AddKernelDefinition("probeSpin", source, grid, block);
    tuner.SetArguments(kernels.sleep, {kernels.sink, kernels.counts, kernels.activeSms, kernels.duration});
    tuner.SetArguments(kernels.spin, {kernels.sink, kernels.counts, kernels.duration});
    return kernels;
}

ktt::KernelId CreateProbeKernel(ktt::Tuner& tuner, const std::string& name, const ktt::KernelDefinitionId definition,
    const Options& options, const ktt::ArgumentId countsId, const uint64_t blocks, const Configure& configure,
    const bool checkPlacement, StatsMap& stats, NvmlMonitor* monitor)
{
    const ktt::KernelId kernel = tuner.CreateSimpleKernel(name, definition);
    for (const auto& [param, value] : {std::pair{"BLOCK_SIZE", options.blockSize}, {"BLOCKS_PER_SM", options.blocksPerSm},
        {"UNROLL", options.unroll}, {"BURST_ACCESSES", options.burstAccesses}})
    {
        tuner.AddParameter(kernel, param, std::vector<uint64_t>{value});
    }
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, ktt::ModifierDimension::X, "BLOCK_SIZE",
        ktt::ModifierAction::Multiply);
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Global, ktt::ModifierDimension::X, "BLOCKS_PER_SM",
        ktt::ModifierAction::Multiply);
    if (options.randomOrder)
    {
        tuner.SetSearcher(kernel, std::make_unique<ktt::RandomSearcher>());
    }
    else
    {
        tuner.SetSearcher(kernel, std::make_unique<ktt::DeterministicSearcher>());
    }

    const uint64_t traceIntervalMs = options.traceIntervalMs;
    const uint64_t blocksPerSm = options.blocksPerSm;
    const double minTimeS = static_cast<double>(options.minTimeMs) / 1000.0;
    const double maxTimeS = static_cast<double>(options.maxTimeMs) / 1000.0;
    const bool settleByMonitor = SettlesByMonitor(options, monitor) && name != "warmup";
    const double settleRelative = options.settleSemPct / 100.0;

    tuner.SetLauncher(kernel, [&stats, name, definition, countsId, blocks, configure, checkPlacement, blocksPerSm, monitor,
        traceIntervalMs, minTimeS, maxTimeS, settleByMonitor, settleRelative](ktt::ComputeInterface& interface)
    {
        const auto& configuration = interface.GetCurrentConfiguration();
        const std::string key = name + "|" + configuration.GetString();

        if (configure)
        {
            configure(interface, configuration);
        }

        std::vector<uint64_t> counts(3 * blocks + 1, 0);
        interface.UpdateBuffer(countsId, counts.data(), counts.size() * sizeof(uint64_t));
        const bool firstPass = stats.count(key) == 0;

        if (firstPass && monitor != nullptr)
        {
            monitor->Start(TraceLabel(name, configuration), traceIntervalMs);
        }

        const auto begin = std::chrono::steady_clock::now();
        const auto elapsed = [&begin]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };
        LaunchStats launch;

        if (interface.GetProfiling(definition))
        {
            interface.RunKernelWithProfiling(definition);
        }
        else if (settleByMonitor && firstPass)
        {
            bool settled = false;
            do
            {
                interface.RunKernel(definition);
                settled = elapsed() >= minTimeS && monitor->HasSettled(SettleWarmupS, SettleTailS, settleRelative);
            }
            while (!settled && elapsed() < maxTimeS);

            launch.monitorSettle = true;
            launch.powerSettled = settled ? 1 : 0;
        }
        else
        {
            interface.RunKernel(definition);
        }

        launch.measureS = elapsed();
        if (firstPass && monitor != nullptr)
        {
            launch.trace = monitor->Stop(launch.monitorSettle ? SettleTailS : 0.9 * minTimeS);
        }
        if (firstPass && !launch.monitorSettle && minTimeS > 0.0 && maxTimeS > minTimeS)
        {
            launch.powerSettled = launch.measureS < maxTimeS ? 1 : 0;
        }

        interface.DownloadBuffer(countsId, counts.data(), counts.size() * sizeof(uint64_t));
        launch.launches = counts[3 * blocks];
        const double launches = static_cast<double>(std::max<uint64_t>(launch.launches, 1));
        uint64_t accesses = 0;
        uint64_t workingBlocks = 0;
        double activeNs = 0.0;

        for (uint64_t i = 0; i < blocks; ++i)
        {
            accesses += counts[i];
            activeNs += static_cast<double>(counts[blocks + i]);
            workingBlocks += counts[i] > 0 ? 1 : 0;
        }
        launch.accesses = static_cast<uint64_t>(std::llround(static_cast<double>(accesses) / launches));
        launch.meanActiveSeconds = workingBlocks > 0 ? activeNs / static_cast<double>(workingBlocks) / launches * 1e-9 : 0.0;
        if (checkPlacement)
        {
            launch.placement = CheckPlacement(counts, blocks, blocksPerSm);
        }
        stats.emplace(key, std::move(launch));
    });

    return kernel;
}

Row MakeRow(const ktt::KernelResult& result, const std::string& probe, const std::string& operation,
    const std::string& level, const StatsMap& stats, const Hardware& hardware, const Footprints& footprints)
{
    Row row;
    row.probe = probe;
    row.operation = operation;
    row.level = level;
    row.valid = result.IsValid();

    const auto& configuration = result.GetConfiguration();
    const auto parameter = [&configuration](const std::string& name) { return ParameterValue(configuration, name); };
    const auto loadOp = parameter("LOAD_OP");

    if (loadOp.has_value())
    {
        row.operation = OperationName(loadOp.value());
    }
    if (const auto run = parameter("RUN_BYTES"))
    {
        row.operation += run.value() == 0 ? "-stream" : "-run" + std::to_string(run.value());
    }
    if (const auto offset = parameter("OFFSET_BYTES"))
    {
        row.operation += "-off" + std::to_string(offset.value());
    }
    if (const auto spread = parameter("SPREAD"))
    {
        row.operation += spread.value() == 2 ? "-sub-pairs" : spread.value() != 0 ? "-sub-scattered" : "-sub-adjacent";
    }
    if (const auto words = parameter("PARTIAL_WORDS"))
    {
        row.operation += "-" + std::to_string(words.value()) + "words";
    }
    if (const auto group = parameter("GLOBAL_GROUP"); group.has_value() && group.value() > 1)
    {
        row.operation += "-bcast" + std::to_string(group.value());
    }
    if (const auto stride = parameter("LANE_STRIDE"); stride.has_value()
        && stride.value() != parameter("WIDTH").value_or(DefaultWidth))
    {
        row.operation += "-lane" + std::to_string(stride.value());
    }
    for (const auto& [name, tag] : {std::pair{"MIX_FFMA", "+ffma"}, {"MIX_L1", "+l1x"}, {"MIX_SHARED", "+shx"}})
    {
        if (const auto extra = parameter(name); extra.has_value() && extra.value() > 0)
        {
            row.operation += std::string(tag) + std::to_string(extra.value());
        }
    }

    if (const auto footprint = parameter("FOOTPRINT"))
    {
        row.footprint = footprint.value();
        row.width = parameter("WIDTH").value_or(DefaultWidth);
        row.level = ExpectedLevel(loadOp.value_or(LoadDefault), row.footprint, hardware, footprints);
    }
    else if (const auto sharedBytes = parameter("SMEM_BYTES"))
    {
        const uint64_t sharedOp = parameter("SHARED_OP").value_or(SharedLoad);
        row.footprint = sharedBytes.value();
        row.width = sharedOp == SharedRed ? AtomicWidth : parameter("SHARED_WIDTH").value_or(DefaultWidth);
        row.operation = sharedOp == SharedRed ? "red.shared" : (sharedOp == SharedStore ? "st.shared" : "ld.shared");
        row.level = "shared";
        if (const auto ways = parameter("BANK_WAYS"))
        {
            row.operation += "-" + std::to_string(ways.value()) + "way";
        }
        if (const auto group = parameter("SHARED_GROUP"))
        {
            row.operation += "-bcast" + std::to_string(group.value());
        }
    }
    else if (const auto constantBytes = parameter("CONST_BYTES"))
    {
        row.footprint = constantBytes.value();
        row.operation = "ld.const";
        row.level = ExpectedConstantLevel(row.footprint, hardware, footprints);
    }
    else if (const auto computeOp = parameter("COMPUTE_OP"))
    {
        row.operation = ComputeName(computeOp.value());
        row.level = "compute";
        if (const auto lanes = parameter("COMPUTE_LANES"))
        {
            row.operation += "-lanes" + std::to_string(lanes.value());
        }
        if (const auto opcode = parameter("COMPUTE_OPCODE"))
        {
            row.operation += "-" + OpcodeName(opcode.value()) + (parameter("COMPUTE_CONSTANT").value_or(0) != 0 ? "-const" : "");
        }
    }

    if (const auto chains = parameter("CHAINS"))
    {
        row.operation = (parameter("ROWS").value_or(0) != 0 ? "rows-w" : "chase-c" + std::to_string(chains.value()) + "-w")
            + std::to_string(parameter("ACTIVE_WARPS").value_or(1) * parameter("BLOCKS_PER_SM").value_or(1));
    }
    if (const auto write = parameter("WRITE_OP"))
    {
        row.operation = write.value() == WriteCopy ? "copy" : write.value() == WriteUpdate ? "update" : "local";
        if (write.value() == WriteLocal)
        {
            row.level = row.footprint <= footprints.l1 ? "L1" : "DRAM";
        }
    }

    row.duty = parameter("DUTY").value_or(100);
    const auto statsIterator = stats.find(result.GetKernelName() + "|" + configuration.GetString());
    if (statsIterator != stats.cend())
    {
        const LaunchStats& launch = statsIterator->second;
        row.accesses = launch.accesses;
        row.launches = launch.launches;
        row.activeS = launch.meanActiveSeconds;
        row.measureS = launch.measureS;
        row.powerSettled = launch.powerSettled;

        if (!launch.placement.empty() && launch.placement != "ok")
        {
            AppendNote(row.note, "placement: " + launch.placement);
        }
        if (launch.trace.has_value())
        {
            ApplyTraceToRow(row, launch.trace.value(), false);
            row.powerSpreadPct = launch.trace->tailSpreadPct;
            row.limiters = DescribeReasons(launch.trace->reasons, true);

            if (launch.trace->limitedMs > 0.0)
            {
                const double low = launch.trace->minClockMHz;
                const double high = launch.trace->maxClockMHz;
                const bool moved = !row.limiters.empty() || (high > 0.0 && (high - low) / high > ClockTolerance / 2.0);
                AppendNote(row.note, (moved ? "clock limited " : "NVML clock policy active ") + Fixed(launch.trace->limitedMs, 1)
                    + " ms (" + launch.trace->limitedBy + (moved ? ")" : "; the sampled clock did not move)"));
            }
        }
    }

    if (!row.valid || result.GetResults().empty())
    {
        AppendNote(row.note, "run failed");
        return row;
    }

    const auto& computation = result.GetResults()[0];
    row.durationS = static_cast<double>(computation.GetDuration()) * 1e-9;
    const bool monitorSettle = statsIterator != stats.cend() && statsIterator->second.monitorSettle;

    if (monitorSettle)
    {
        double sum = 0.0;
        for (const auto& launchResult : result.GetResults())
        {
            sum += static_cast<double>(launchResult.GetDuration()) * 1e-9;
        }
        row.durationS = sum / static_cast<double>(result.GetResults().size());
    }

    if (computation.HasCompilationData())
    {
        row.registers = computation.GetCompilationData().m_RegistersCount;
    }
    if (computation.HasPowerData())
    {
        row.hasPower = true;
        row.powerW = static_cast<double>(computation.GetPowerUsage()) / 1000.0;
        row.energyJ = row.powerW * row.durationS;
    }
    if (computation.HasSMFrequencyData())
    {
        row.smClockMHz = computation.GetSMFrequency();
    }
    if (computation.HasMemoryFrequencyData())
    {
        row.memoryClockMHz = computation.GetMemoryFrequency();
    }
    if (computation.HasTemperatureData())
    {
        row.temperatureC = computation.GetTemperature();
    }

    // the monitor's reading, also where KTT has none (built without --power-usage)
    if ((monitorSettle || !computation.HasPowerData()) && statsIterator != stats.cend() && statsIterator->second.trace.has_value())
    {
        ApplyTraceToRow(row, statsIterator->second.trace.value(), true);
    }
    if (row.accesses > 0 && row.width > 0 && IsProbeRow(row))
    {
        row.bandwidthGBs = static_cast<double>(row.accesses * row.width) / row.durationS * 1e-9;
    }
    if (computation.HasProfilingData())
    {
        for (const auto& counter : computation.GetProfilingData().GetCounters())
        {
            row.counters[CanonicalCounter(counter.GetName())] = CounterValue(counter);
        }
    }
    return row;
}

bool SettlesByMonitor(const Options& options, const NvmlMonitor* monitor)
{
    return options.settle == "monitor" && monitor != nullptr && !options.profile;
}

std::vector<ktt::KernelResult> RunProbe(ktt::Tuner& tuner, const ktt::KernelId kernel, const std::string& label,
    const std::string& outputPrefix, const std::optional<ktt::PreciseMeasurementParameters>& precise)
{
    std::cout << "\n=== Probe " << label << " ===" << std::endl;
    const auto results = tuner.Tune(kernel, nullptr, precise);
    tuner.SaveResults(results, outputPrefix + "_" + label, ktt::OutputFormat::JSON);
    return results;
}

ProbeSet::ProbeSet(ktt::Tuner& tuner, const Options& options, const Footprints& footprints, const BaselineKernels& baseline,
    const uint32_t multiprocessors) :
    m_Payload(RandomPayload(std::max(footprints.dram, footprints.dramSharedWalk)))
{
    const size_t payloadBytes = footprints.dram;  // of the copy that the misaligned probes shift
    const auto scalar = [&tuner](const uint32_t value) { return tuner.AddArgumentScalar(value); };

    const ktt::ArgumentId data = tuner.AddArgumentVector(m_Payload, ktt::ArgumentAccessType::ReadWrite,
        ktt::ArgumentMemoryLocation::Device, ktt::ArgumentManagementType::Framework, true);
    const ktt::ArgumentId smCounters = tuner.AddArgumentVector(std::vector<uint32_t>(SmCounterEntries, 0),
        ktt::ArgumentAccessType::ReadWrite);
    const ktt::ArgumentId gridSplit = scalar(0);
    const ktt::ArgumentId idleRatio = scalar(0);
    const ktt::ArgumentId payloadMask = scalar(0xffffffffu);
    const ktt::ArgumentId operandA = scalar(0);
    const ktt::ArgumentId operandC = scalar(0);
    const ktt::ArgumentId constantBytes = scalar(0);
    const ktt::ArgumentId sectorMask = scalar(0);
    const ktt::ArgumentId runBits = scalar(0);
    const ktt::ArgumentId stride = scalar(1);
    const ktt::ArgumentId bankWays = scalar(1);
    const ktt::ArgumentId activeWarps = scalar(0);
    const ktt::ArgumentId lineMask = scalar(0);
    const ktt::ArgumentId zero = scalar(0);

    auto constantPayload = std::make_unique<std::array<uint32_t, ConstantWords>>();
    std::copy_n(m_Payload.cbegin(), ConstantWords, constantPayload->begin());
    const ktt::ArgumentId constantData = tuner.AddArgumentSymbol(*constantPayload, "", "constantData");

    CUdeviceptr buffer = 0;
    CheckCuda(cuMemAlloc(&buffer, payloadBytes + LineBytes), "cuMemAlloc");
    m_OffsetBuffer = static_cast<uint64_t>(buffer);
    CheckCuda(cuMemcpyHtoD(buffer, m_Payload.data(), payloadBytes), "cuMemcpyHtoD");
    CheckCuda(cuMemcpyHtoD(buffer + payloadBytes, m_Payload.data(), LineBytes), "cuMemcpyHtoD");
    std::map<uint64_t, ktt::ArgumentId> offsetData;
    for (uint64_t offset = 16; offset < LineBytes; offset += 16)
    {
        offsetData[offset] = tuner.AddArgumentVector(reinterpret_cast<ktt::ComputeBuffer>(buffer + offset), payloadBytes,
            sizeof(uint32_t), ktt::ArgumentAccessType::ReadWrite, ktt::ArgumentMemoryLocation::Device);
    }

    const ktt::DimensionVector grid(multiprocessors);
    const ktt::DimensionVector block(1);
    const std::vector<ktt::ArgumentId> globalArguments = {data, baseline.sink, baseline.counts, smCounters, gridSplit,
        baseline.activeSms, idleRatio, baseline.duration};

    const struct KernelSpec
    {
        ProbeKernel id;
        const char* function;
        const char* file;
        std::vector<ktt::ArgumentId> arguments;
    } specs[] = {
        {ProbeKernel::Global, "probeGlobal", "Global.cu", globalArguments},
        {ProbeKernel::Compute, "probeCompute", "Compute.cu", {baseline.sink, baseline.counts, baseline.activeSms, idleRatio,
            payloadMask, operandA, operandC, baseline.duration}},
        {ProbeKernel::Shared, "probeShared", "Shared.cu", {baseline.sink, baseline.counts, baseline.activeSms, idleRatio,
            payloadMask, baseline.duration}},
        {ProbeKernel::Banks, "probeSharedBanks", "Shared.cu", {baseline.sink, baseline.counts, bankWays, baseline.activeSms,
            idleRatio, payloadMask, baseline.duration}},
        {ProbeKernel::Constant, "probeConstant", "Constant.cu", {baseline.sink, baseline.counts, smCounters, constantBytes,
            baseline.activeSms, idleRatio, baseline.duration, constantData}},
        {ProbeKernel::Scatter, "probeScatter", "Scatter.cu", {data, baseline.sink, baseline.counts, sectorMask, runBits, stride,
            baseline.activeSms, idleRatio, baseline.duration}},
        {ProbeKernel::Partial, "probePartial", "Partial.cu", {data, baseline.sink, baseline.counts, sectorMask, stride,
            baseline.activeSms, idleRatio, baseline.duration}},
        {ProbeKernel::Write, "probeWrite", "Write.cu", globalArguments},
        {ProbeKernel::Latency, "probeLatency", "Latency.cu", {data, baseline.sink, baseline.counts, baseline.activeSms,
            activeWarps, lineMask, zero, idleRatio, baseline.duration}},
    };

    for (const auto& spec : specs)
    {
        m_Definitions[spec.id] = tuner.AddKernelDefinition(spec.function, KernelSource(options.kernelDirectory, spec.file),
            grid, block);
        tuner.SetArguments(m_Definitions[spec.id], spec.arguments);
    }

    using Interface = ktt::ComputeInterface&;
    using Configuration = const ktt::KernelConfiguration&;
    const auto get = [](Configuration c, const std::string& name) { return ParameterValue(c, name).value_or(0); };
    const auto set = [](Interface interface, const ktt::ArgumentId argument, const uint32_t value)
        { interface.UpdateScalarArgument(argument, &value); };
    const auto withDuty = [set, idleRatio](Configure body) -> Configure
    {
        return [=](Interface interface, Configuration configuration)
        {
            set(interface, idleRatio, IdleRatio(ParameterValue(configuration, "DUTY").value_or(100)));
            if (body)
            {
                body(interface, configuration);
            }
        };
    };

    const uint64_t disjointFrom = footprints.disjointFrom;
    const ktt::KernelDefinitionId global = m_Definitions[ProbeKernel::Global];
    m_Settings[ProbeKernel::Shared] = withDuty({});
    m_Settings[ProbeKernel::Write] = withDuty([=](Interface i, Configuration c)
        { set(i, gridSplit, get(c, "FOOTPRINT") >= disjointFrom ? 1 : 0); });
    m_Settings[ProbeKernel::Global] = withDuty([=](Interface i, Configuration c)
    {
        set(i, gridSplit, get(c, "FOOTPRINT") >= disjointFrom ? 1 : 0);
        ktt::ArgumentId source = data;
        if (const auto offset = ParameterValue(c, "OFFSET_BYTES"))
        {
            source = offsetData.at(offset.value());
            if (!i.HasBuffer(source))
            {
                i.UploadBuffer(source);
            }
        }
        std::vector<ktt::ArgumentId> arguments = globalArguments;
        arguments.front() = source;
        i.ChangeArguments(global, arguments);
    });
    m_Settings[ProbeKernel::Compute] = withDuty([=](Interface i, Configuration c)
    {
        const auto [a, opC] = ComputeOperands(get(c, "COMPUTE_OP"));
        set(i, operandA, a);
        set(i, operandC, opC);
    });
    m_Settings[ProbeKernel::Banks] = withDuty([=](Interface i, Configuration c)
        { set(i, bankWays, static_cast<uint32_t>(get(c, "BANK_WAYS"))); });
    m_Settings[ProbeKernel::Constant] = withDuty([=](Interface i, Configuration c)
        { set(i, constantBytes, static_cast<uint32_t>(get(c, "CONST_BYTES"))); });
    m_Settings[ProbeKernel::Scatter] = withDuty([=](Interface i, Configuration c)
    {
        const uint64_t run = get(c, "RUN_BYTES");
        set(i, sectorMask, static_cast<uint32_t>(get(c, "FOOTPRINT") / SectorBytes - 1));
        set(i, runBits, run == 0 ? 0 : static_cast<uint32_t>(std::log2(static_cast<double>(run / SectorBytes))));
        set(i, stride, run == 0 ? 1u : ScatterStride);
    });
    m_Settings[ProbeKernel::Partial] = withDuty([=](Interface i, Configuration c)
    {
        const uint64_t spread = get(c, "SPREAD");
        set(i, sectorMask, static_cast<uint32_t>(get(c, "FOOTPRINT") / SectorBytes - 1));
        set(i, stride, spread == 2 ? 2u : spread != 0 ? ScatterStride : 1u);
    });
    m_Settings[ProbeKernel::Latency] = withDuty([=](Interface i, Configuration c)
    {
        set(i, activeWarps, static_cast<uint32_t>(ParameterValue(c, "ACTIVE_WARPS").value_or(1)));
        set(i, lineMask, static_cast<uint32_t>(get(c, "FOOTPRINT") / LineBytes - 1));
    });
}

ProbeSet::~ProbeSet()
{
    if (m_OffsetBuffer != 0)
    {
        cuMemFree(static_cast<CUdeviceptr>(m_OffsetBuffer));
    }
}
