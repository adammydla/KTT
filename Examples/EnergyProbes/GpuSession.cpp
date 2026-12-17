#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>

#include <cuda.h>

#include "GpuSession.h"
#include "ValidationKernels.h"

#if !KTT_CUDA_EXAMPLE
#error "EnergyProbes requires the CUDA backend, power data comes from NVML"
#endif

namespace
{

Row IdleRow(NvmlMonitor& monitor, const std::string& label, const uint64_t seconds, const uint64_t traceIntervalMs)
{
    std::cout << "\n=== Idle " << label << ": " << seconds << " s without a kernel ===" << std::endl;
    monitor.Start(label, traceIntervalMs);
    std::this_thread::sleep_for(std::chrono::seconds(seconds));
    const TraceSummary summary = monitor.Stop();

    Row row;
    row.probe = label;
    row.operation = "idle";
    row.level = "idle";
    row.valid = true;
    row.durationS = static_cast<double>(seconds);
    ApplyTraceToRow(row, summary, true);
    return row;
}

std::vector<Row> IdleRowsWithoutContext(const Options& options)
{
    if (!options.monitor || options.idleS == 0)
    {
        return {};
    }

    try
    {
        if (cuInit(0) != CUDA_SUCCESS)
        {
            throw std::runtime_error("cuInit failed");
        }
        NvmlMonitor monitor(options.device);
        return {IdleRow(monitor, "idle-noctx", options.idleS, options.traceIntervalMs)};
    }
    catch (const std::exception& error)
    {
        std::cout << "WARNING: no idle reading without a CUDA context: " << error.what() << "\n";
        return {};
    }
}

} // namespace

void ConfigureTuner(ktt::Tuner& tuner, const ktt::LoggingLevel level)
{
    tuner.SetGlobalSizeType(ktt::GlobalSizeType::CUDA);
    tuner.SetTimeUnit(ktt::TimeUnit::Microseconds);
    tuner.SetLoggingLevel(level);
}

std::unique_ptr<NvmlMonitor> OpenOptionalMonitor(const Options& options)
{
    if (!options.monitor)
    {
        return nullptr;
    }
    try
    {
        return std::make_unique<NvmlMonitor>(options.device);
    }
    catch (const std::exception& error)
    {
        std::cout << "WARNING: NVML monitor disabled: " << error.what() << "\n";
        return nullptr;
    }
}

std::pair<bool, uint64_t> PreparePowerMeasurement(const Options& options, const NvmlMonitor* monitor, const bool tuneMeasure,
    const std::string& requiringFlag)
{
    if (monitor == nullptr)
    {
        throw std::runtime_error(requiringFlag + " needs the NVML monitor");
    }
    if (options.powerReading == "buffer" && !monitor->HasSampleBuffer())
    {
        std::cout << "WARNING: this GPU keeps no NVML power sample buffer; the measurements use nvmlDeviceGetPowerUsage\n";
    }
    const bool buffer = UseSampleBuffer(options, tuneMeasure, monitor->HasSampleBuffer());
    return {buffer, MeasureMs(options, tuneMeasure, buffer)};
}

PowerMeter MonitorMeter(NvmlMonitor& monitor, std::function<std::string()> label, const uint64_t intervalMs)
{
    PowerMeter meter;
    meter.start = [&monitor, label = std::move(label), intervalMs]() { monitor.Start(label(), intervalMs); };
    meter.mark = [&monitor]() { monitor.Mark(); };
    meter.now = [&monitor]()
    {
        const auto [temperatureC, smClockMHz] = monitor.TemperatureAndSmClock();
        return MeterReading{NaN, temperatureC, smClockMHz};
    };
    return meter;
}

double MeasureKttOverhead(ktt::Tuner& tuner, EnergyTuner& energy)
{
    const ValidationKernel empty = AddValidationKernel(tuner, LaunchGapKernel, kernelPrefix + "../Examples/");
    energy.AddKernel(LaunchGapKernel, empty.kernel, empty.definition, empty.compilerOptions);
    energy.TimeConfigurations(LaunchGapKernel, 1);
    const double overheadS = energy.FastestKttS(LaunchGapKernel);
    std::cout << "KTT's launch time of an empty kernel: " << Fixed(1e3 * overheadS, 3) << " ms\n";
    if (overheadS > HostBoundS)
    {
        std::cout << "WARNING: KTT reads NVML during every launch and waits for the readings (it was built with "
            << "--power-usage): a kernel shorter than " << Fixed(1e3 * overheadS, 1) << " ms is timed as if it took that long, "
            << "and the GPU idles between launches. The timing pass can then miss fast configurations. EnergyProbes does not need KTT's readings: build "
            << "KTT without --power-usage (README, Build).\n";
    }
    return overheadS;
}

GpuSession::GpuSession(const Options& options) :
    m_Options(options),
    m_Rows(IdleRowsWithoutContext(options)),
    m_Tuner(options.platform, options.device, ktt::ComputeApi::CUDA)
{
    ConfigureTuner(m_Tuner, ktt::LoggingLevel::Info);

    const ktt::DeviceInfo deviceInfo = m_Tuner.GetCurrentDeviceInfo();
    m_Hardware.name = deviceInfo.GetName();
    m_Hardware.multiprocessors = deviceInfo.GetMaxComputeUnits();
    m_Hardware.globalMemory = deviceInfo.GetGlobalMemorySize();
    m_Hardware.sharedPerBlock = deviceInfo.GetLocalMemorySize();
    m_Hardware.computeCapabilityMajor = deviceInfo.GetCudaComputeCapabilityMajor();
    m_Hardware.computeCapabilityMinor = deviceInfo.GetCudaComputeCapabilityMinor();

    CUdevice device;
    if (cuDeviceGet(&device, static_cast<int>(options.device)) == CUDA_SUCCESS)
    {
        int threads = 0;
        int registers = 0;
        if (cuDeviceGetAttribute(&threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device) == CUDA_SUCCESS && threads > 0)
        {
            m_Hardware.maxThreadsPerMultiprocessor = static_cast<uint64_t>(threads);
        }
        if (cuDeviceGetAttribute(&registers, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, device) == CUDA_SUCCESS
            && registers > 0)
        {
            m_Hardware.registersPerMultiprocessor = static_cast<uint64_t>(registers);
        }
    }

    ApplyOverrides(m_Hardware, options);
    m_Footprints = ChooseFootprints(m_Hardware, options);
}

void GpuSession::OpenMonitor()
{
    m_Monitor = OpenOptionalMonitor(m_Options);

    if (m_Monitor != nullptr)
    {
        const auto nvmlIndex = m_Monitor->GetNvmlIndex();
        const std::string smiIndex = nvmlIndex.has_value() ? std::to_string(nvmlIndex.value()) : std::string("?");
        std::cout << "GPU: CUDA device " << m_Options.device << " = nvidia-smi GPU " << smiIndex << " (PCI "
            << m_Monitor->GetBusId() << "), power limit " << Fixed(m_Monitor->GetPowerLimitW(), 0) << " W, "
            << (m_Monitor->HasEnergyCounter() ? "energy counter available" : "no energy counter") << "\n";

        const nlohmann::json board = m_Monitor->GetBoard();
        const nlohmann::json context = DescribeCudaContext();
        const auto text = [](const nlohmann::json& value, const std::string& yes, const std::string& no)
        {
            return value.is_boolean() ? (value.get<bool>() ? yes : no) : std::string("not reported");
        };
        std::cout << "Board: ECC " << text(board["ecc_enabled"], "on", "off") << ", power smoothing "
            << text(board["power_smoothing_enabled"], "on", "off") << ", memory power "
            << (board["memory_power_w"].is_number() ? Fixed(board["memory_power_w"].get<double>(), 1) + " W" : "not reported")
            << ", power profile " << ProfileText(board["power_profiles_enforced"])
            << ", compressible memory " << text(context["generic_compression_supported"], "supported", "not supported")
            << ", L2 fetch granularity " << (context["l2_fetch_granularity_bytes"].is_number()
                ? std::to_string(context["l2_fetch_granularity_bytes"].get<size_t>()) + " B" : "not reported") << "\n";

        if (board["power_smoothing_enabled"] == true)
        {
            std::cout << "WARNING: power smoothing is on: the GPU holds power up after work stops, so the sleep baseline "
                << "and the low duties are wrong. Ask the administrator to turn it off for the calibration.\n";
        }

        if (m_Monitor->KttReadsSameGpu() == false)
        {
            const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
            throw std::runtime_error("CUDA device " + std::to_string(m_Options.device) + " is nvidia-smi GPU " + smiIndex
                + ", but KTT would read the power of nvidia-smi GPU " + std::to_string(m_Options.device) + ". "
                + (visible != nullptr ? "Do not select the GPU with CUDA_VISIBLE_DEVICES (NVML ignores it). " : "")
                + "Run with CUDA_DEVICE_ORDER=PCI_BUS_ID and --device <nvidia-smi index>.");
        }
    }
    else
    {
        std::cout << "WARNING: without the NVML monitor the GPU cannot be checked. On machines with several GPUs, run with "
            << "CUDA_DEVICE_ORDER=PCI_BUS_ID so that KTT reads the power of the GPU it runs on.\n";
    }

    if (m_Options.clockLockedExternally)
    {
        std::cout << "SM clock declared as locked (--clock-locked): rows at another clock than the baseline are withheld.\n";
    }

    if (m_Options.lockClockMHz.has_value())
    {
        if (m_Monitor == nullptr)
        {
            throw std::runtime_error("--lock-clock needs NVML, which is not available");
        }
        m_Monitor->LockClocks(m_Options.lockClockMHz.value());
        std::cout << "Locked the SM clock at " << m_Options.lockClockMHz.value() << " MHz (reset at exit; if the program is "
            << "killed, run: sudo nvidia-smi -rgc)\n";
    }
}

ktt::KernelId GpuSession::CreateKernel(const std::string& name, const ktt::KernelDefinitionId definition,
    const Configure& configure, const bool checkPlacement, const ktt::ArgumentId counts)
{
    return CreateProbeKernel(m_Tuner, name, definition, m_Options, counts, GetBlocks(), configure, checkPlacement, m_Stats,
        m_Monitor.get());
}

void GpuSession::MeasureIdle(const std::string& label)
{
    if (m_Monitor != nullptr && m_Options.idleS > 0)
    {
        m_Rows.push_back(IdleRow(*m_Monitor, label, m_Options.idleS, m_Options.traceIntervalMs));
    }
}

void GpuSession::WarmUp(const ktt::KernelId kernel)
{
    if (m_Options.warmupS > 0)
    {
        const ktt::PreciseMeasurementParameters warmup(m_Options.warmupS * 1000, m_Options.warmupS * 1000, 1.0,
            ktt::DurationCalculationMethod::Average);
        RunProbe(m_Tuner, kernel, "warmup", m_Options.outputPrefix, warmup);
        CheckClocks();
    }
}

void GpuSession::CheckClocks() const
{
    if (m_Monitor == nullptr)
    {
        return;
    }

    const TraceSummary* trace = nullptr;
    for (const auto& [key, launch] : m_Stats)
    {
        if (key.rfind("warmup|", 0) == 0 && launch.trace.has_value())
        {
            trace = &launch.trace.value();
        }
    }
    if (trace == nullptr || std::isnan(trace->meanClockMHz))
    {
        return;
    }

    const double expectedSm = m_Options.lockClockMHz.has_value() ? static_cast<double>(m_Options.lockClockMHz.value())
        : m_Options.expectedSmClockMHz;
    std::cout << "Clock check (warm-up, under load): SM " << Fixed(trace->meanClockMHz, 0) << " MHz, memory "
        << Fixed(trace->meanMemoryClockMHz, 0) << " MHz";

    if (std::isnan(expectedSm) && std::isnan(m_Options.expectedMemoryClockMHz))
    {
        std::cout << " (no expected clock; --expect-clock SM[:MEM] compares them)\n";
        return;
    }

    std::cout << "; expected SM " << (std::isnan(expectedSm) ? std::string("-") : Fixed(expectedSm, 0)) << ", memory "
        << (std::isnan(m_Options.expectedMemoryClockMHz) ? std::string("-") : Fixed(m_Options.expectedMemoryClockMHz, 0))
        << " MHz\n";
    const std::string sm = ClockMismatch("SM", expectedSm, trace->meanClockMHz,
        m_Monitor->SupportedSmClocks(trace->meanMemoryClockMHz), 15.0);
    const std::string memory = ClockMismatch("memory", m_Options.expectedMemoryClockMHz, trace->meanMemoryClockMHz,
        m_Monitor->SupportedMemoryClocks(), 0.01 * m_Options.expectedMemoryClockMHz);

    for (const std::string& warning : {sm, memory})
    {
        if (!warning.empty())
        {
            std::cout << warning << "\n";
        }
    }
    if (!sm.empty() && std::abs(trace->meanClockMHz / expectedSm - 1.0) > IgnoredClock)
    {
        throw std::runtime_error("the GPU ignores the clock lock: " + Fixed(trace->meanClockMHz, 0) + " MHz under load, not "
            + Fixed(expectedSm, 0) + " MHz. Lock it again (nvidia-smi -lgc); if the GPU accepts the lock and still ignores it, only a "
            "reboot helps (RTX 5050 after 70 days without one). Without --expect-clock the run goes on at whatever clock it gets");
    }
}

void GpuSession::Run(const ktt::KernelId kernel, const std::string& label, const std::string& probe,
    const std::string& operation, const std::string& level)
{
    std::optional<ktt::PreciseMeasurementParameters> precise;
    if (!SettlesByMonitor(m_Options, m_Monitor.get()) && !m_Options.ncuPass)
    {
        precise.emplace(m_Options.minTimeMs, m_Options.maxTimeMs, m_Options.maxPowerDiff,
            ktt::DurationCalculationMethod::Average);
    }

    for (const auto& result : RunProbe(m_Tuner, kernel, label, m_Options.outputPrefix, precise))
    {
        if (m_Options.settle == "ktt" && !m_Options.profile && result.IsValid() && !result.GetResults().empty()
            && !result.GetResults().front().HasPowerData())
        {
            throw std::runtime_error("--settle ktt judges KTT's own power readings, which need a KTT built with --power-usage; "
                "use --settle monitor (the default)");
        }
        Row row = MakeRow(result, probe, operation, level, m_Stats, m_Hardware, m_Footprints);
        row.blocksPerSmFit = ResidentBlocks(row.registers, m_Options.blockSize, m_Hardware);
        if (row.blocksPerSmFit > 0 && row.blocksPerSmFit < m_Options.blocksPerSm)
        {
            AppendNote(row.note, "registers: " + std::to_string(row.registers) + " per thread ("
                + std::to_string(row.blocksPerSmFit) + " of " + std::to_string(m_Options.blocksPerSm) + " blocks fit per SM)");
        }
        m_Rows.push_back(std::move(row));
    }
}

void GpuSession::WriteTrace() const
{
    if (m_Monitor != nullptr)
    {
        m_Monitor->WriteTraces(m_Options.outputPrefix + "_trace.csv");
        m_Monitor->WriteBufferSamples(m_Options.outputPrefix + "_buffer.csv");
    }
}

SleepBaselines::SleepBaselines(GpuSession& session, const ktt::KernelDefinitionId sleep, const ktt::ArgumentId counts,
    const size_t count) :
    m_Session(session),
    m_Sleep(sleep),
    m_Counts(counts)
{
    for (size_t i = 0; i < count; ++i)
    {
        m_Kernels.push_back(session.CreateKernel("sleep" + std::to_string(i), sleep, Configure{}, false, counts));
    }
}

void SleepBaselines::RunNext()
{
    const std::string number = std::to_string(m_Next);
    if (m_Next >= m_Kernels.size())
    {
        m_Kernels.push_back(m_Session.CreateKernel("sleep" + number, m_Sleep, Configure{}, false, m_Counts));
    }
    m_Session.Run(m_Kernels.at(m_Next), "sleep_" + number, "sleep-" + number, "sleep", "baseline");
    ++m_Next;
}
