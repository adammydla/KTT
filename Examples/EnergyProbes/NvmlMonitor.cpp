#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

#include <cuda.h>

#include "NvmlMonitor.h"

#if defined(nvmlWorkloadPowerProfileCurrentProfiles_v1)
#pragma weak nvmlDeviceWorkloadPowerProfileGetCurrentProfiles
#endif

namespace
{

// How often the sampling thread drains NVML's power sample buffer (s).
constexpr double BufferDrainS = 0.25;
constexpr double Inf = std::numeric_limits<double>::infinity();

const std::vector<ClockReason> ClockReasons =
{
    {0x1ULL, "idle", false},
    {0x2ULL, "app-clocks", false},
    {0x4ULL, "sw-power-cap", true},
    {0x8ULL, "hw-slowdown", true},
    {0x10ULL, "sync-boost", false},
    {0x20ULL, "sw-thermal", true},
    {0x40ULL, "hw-thermal", true},
    {0x80ULL, "hw-power-brake", true},
    {0x100ULL, "display", false}
};

// NVML's cumulative clock-limited time per reason, in ns (field values; GPUs and drivers that lack one report an error).
const std::vector<std::pair<unsigned int, const char*>>& LimitReasons()
{
    static const std::vector<std::pair<unsigned int, const char*>> reasons = {
        {NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP, "sw-power-cap"},
        {NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN, "sw-thermal"},
        {NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN, "hw-thermal"},
        {NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN, "hw-power-brake"},
        {NVML_FI_DEV_PERF_POLICY_BOARD_LIMIT, "board-limit"},
        {NVML_FI_DEV_PERF_POLICY_RELIABILITY, "reliability"}};
    return reasons;
}

double FieldNumber(const nvmlFieldValue_t& field)
{
    if (field.nvmlReturn != NVML_SUCCESS)
    {
        return NaN;
    }

    switch (field.valueType)
    {
    case NVML_VALUE_TYPE_DOUBLE: return field.value.dVal;
    case NVML_VALUE_TYPE_UNSIGNED_INT: return static_cast<double>(field.value.uiVal);
    case NVML_VALUE_TYPE_UNSIGNED_LONG: return static_cast<double>(field.value.ulVal);
    case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: return static_cast<double>(field.value.ullVal);
    case NVML_VALUE_TYPE_SIGNED_LONG_LONG: return static_cast<double>(field.value.sllVal);
    case NVML_VALUE_TYPE_SIGNED_INT: return static_cast<double>(field.value.siVal);
    default: return NaN;
    }
}

// Field values by (field id, scope id); NaN for each one the GPU or driver does not report.
std::vector<double> ReadFields(nvmlDevice_t device, const std::vector<std::pair<unsigned int, unsigned int>>& ids)
{
    std::vector<nvmlFieldValue_t> fields(ids.size());

    for (size_t i = 0; i < ids.size(); ++i)
    {
        fields[i].fieldId = ids[i].first;
        fields[i].scopeId = ids[i].second;
    }

    std::vector<double> values(ids.size(), NaN);

    if (!fields.empty() && nvmlDeviceGetFieldValues(device, static_cast<int>(fields.size()), fields.data()) == NVML_SUCCESS)
    {
        for (size_t i = 0; i < ids.size(); ++i)
        {
            values[i] = FieldNumber(fields[i]);
        }
    }

    return values;
}

std::vector<double> LimitedNs(nvmlDevice_t device)
{
    std::vector<std::pair<unsigned int, unsigned int>> ids;

    for (const auto& reason : LimitReasons())
    {
        ids.emplace_back(reason.first, 0u);
    }

    return ReadFields(device, ids);
}

// The workload power profiles (Blackwell data-centre GPUs: Max-P, Max-Q, Compute, Memory-bound, ...; NVIDIA, arXiv
// 2510.03872) change TGP, memory clock, the XBAR:GPC clock ratio and Fmax: a model is valid for the profile it was
// calibrated under (NEWER_ARCHITECTURES_UPDATE §3.5). Names by nvmlPowerProfileType_t (CUDA 12.9 nvml.h).
const std::vector<std::string> PowerProfileNames = {"max-p", "max-q", "compute", "memory-bound", "network", "balanced",
    "llm-inference", "llm-training", "rbm", "dcpcie", "hmma-sparse", "hmma-dense", "sync-balanced", "hpc", "mig"};

// The enforced and requested profiles as names, or null where the driver or GPU does not report them. The call is a weak
// symbol (null where the driver's NVML lacks it, older than R570), so that the program still loads with such drivers.
std::pair<nlohmann::json, nlohmann::json> PowerProfiles(nvmlDevice_t device)
{
#if defined(nvmlWorkloadPowerProfileCurrentProfiles_v1)
    const auto function = &nvmlDeviceWorkloadPowerProfileGetCurrentProfiles;
    nvmlWorkloadPowerProfileCurrentProfiles_t profiles{};
    profiles.version = nvmlWorkloadPowerProfileCurrentProfiles_v1;

    if (function != nullptr && function(device, &profiles) == NVML_SUCCESS)
    {
        const auto names = [](const nvmlMask255_t& mask)
        {
            nlohmann::json list = nlohmann::json::array();

            for (size_t bit = 0; bit < 32 * NVML_255_MASK_NUM_ELEMS; ++bit)
            {
                if ((mask.mask[bit / 32] >> (bit % 32)) & 1u)
                {
                    list.push_back(bit < PowerProfileNames.size() ? PowerProfileNames[bit] : "profile-" + std::to_string(bit));
                }
            }

            return list;
        };
        return {names(profiles.enforcedProfilesMask), names(profiles.requestedProfilesMask)};
    }
#else
    (void)device;
#endif
    return {nlohmann::json(), nlohmann::json()};
}

} // namespace

nlohmann::json DescribeBoard(nvmlDevice_t device)
{
    const auto number = [](const double value) { return std::isnan(value) ? nlohmann::json() : nlohmann::json(value); };
    const auto flag = [](const double value) { return std::isnan(value) ? nlohmann::json() : nlohmann::json(value != 0.0); };
    nlohmann::json board;
    nvmlEnableState_t current{};
    nvmlEnableState_t pending{};
    board["ecc_enabled"] = nvmlDeviceGetEccMode(device, &current, &pending) == NVML_SUCCESS
        ? nlohmann::json(current == NVML_FEATURE_ENABLED) : nlohmann::json();
    // Power smoothing (Blackwell) holds power up when work stops: with it on, the sleep baseline and low duties are wrong.
    // The memory power scope, where a board reports it, is a direct reading of DRAM power; NVLink links in their
    // low-power state shift the idle and sleep baselines.
    const std::vector<double> values = ReadFields(device, {{NVML_FI_PWR_SMOOTHING_ENABLED, 0u},
        {NVML_FI_DEV_MEMORY_TEMP, 0u}, {NVML_FI_DEV_POWER_INSTANT, NVML_POWER_SCOPE_MEMORY},
        {NVML_FI_DEV_NVLINK_GET_POWER_STATE, 0u}});
    board["power_smoothing_enabled"] = flag(values[0]);
    board["memory_temperature_c"] = number(values[1]);
    board["memory_power_w"] = std::isnan(values[2]) ? nlohmann::json() : nlohmann::json(values[2] / 1000.0);
    board["nvlink_low_power"] = flag(values[3]);
    const auto [enforced, requested] = PowerProfiles(device);
    board["power_profiles_enforced"] = enforced;
    board["power_profiles_requested"] = requested;
    return board;
}

std::string ProfileText(const nlohmann::json& profiles)
{
    if (!profiles.is_array())
    {
        return "not reported";
    }

    std::string text;

    for (const auto& name : profiles)
    {
        text += (text.empty() ? "" : "+") + name.get<std::string>();
    }

    return text.empty() ? "none" : text;
}

std::string ProfileMismatch(const nlohmann::json& model, const nlohmann::json& running)
{
    if (!model.is_array() || !running.is_array() || model == running)
    {
        return "";
    }

    return "the model was calibrated under the power profile " + ProfileText(model) + ", the GPU runs " + ProfileText(running)
        + ": a profile changes the power limit, the memory clock and the L2 clock, so the energies per event are not this "
        "profile's (calibrate under it, or request the model's profile)";
}

nlohmann::json DescribeCudaContext()
{
    nlohmann::json context;
    CUdevice device = 0;
    int compression = 0;
    size_t fetch = 0;
    size_t persisting = 0;
    const bool haveDevice = cuCtxGetDevice(&device) == CUDA_SUCCESS;
    context["generic_compression_supported"] = haveDevice
        && cuDeviceGetAttribute(&compression, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, device) == CUDA_SUCCESS
        ? nlohmann::json(compression != 0) : nlohmann::json();
    context["l2_fetch_granularity_bytes"] = haveDevice && cuCtxGetLimit(&fetch, CU_LIMIT_MAX_L2_FETCH_GRANULARITY) == CUDA_SUCCESS
        ? nlohmann::json(fetch) : nlohmann::json();
    context["l2_persisting_set_aside_bytes"] = haveDevice
        && cuCtxGetLimit(&persisting, CU_LIMIT_PERSISTING_L2_CACHE_SIZE) == CUDA_SUCCESS
        ? nlohmann::json(persisting) : nlohmann::json();
    return context;
}

std::string DescribeReasons(const unsigned long long reasons, const bool limitersOnly)
{
    std::string result;

    for (const auto& reason : ClockReasons)
    {
        if ((reasons & reason.bit) == 0 || (limitersOnly && !reason.limiter))
        {
            continue;
        }

        result += (result.empty() ? "" : "+") + std::string(reason.name);
    }

    return result;
}

double MeasuredPowerW(const TraceSummary& trace, const bool buffer)
{
    return buffer && trace.bufferSamples >= MinBufferSamples ? trace.bufferPowerW : trace.sampledPowerW;
}

NvmlMonitor::NvmlMonitor(const ktt::DeviceIndex cudaOrdinal)
{
    nvmlReturn_t status = nvmlInit_v2();

    if (status != NVML_SUCCESS)
    {
        throw std::runtime_error(std::string("nvmlInit failed: ") + nvmlErrorString(status));
    }

    m_Initialized = true;

    // Everything after nvmlInit: an exception here would leave NVML initialised (the destructor of a half-built object
    // does not run), so it is shut down before the exception goes on.
    try
    {
        // KTT has initialized CUDA already. NVML numbers GPUs in PCI order while CUDA (by default) does not, so the
        // matching NVML device is found through the PCI bus id of the CUDA device.
        CUdevice device;
        char busId[64] = {};

        if (cuDeviceGet(&device, static_cast<int>(cudaOrdinal)) != CUDA_SUCCESS
            || cuDeviceGetPCIBusId(busId, static_cast<int>(sizeof(busId)), device) != CUDA_SUCCESS)
        {
            throw std::runtime_error("could not query the PCI bus id of CUDA device " + std::to_string(cudaOrdinal));
        }

        status = nvmlDeviceGetHandleByPciBusId_v2(busId, &m_Device);

        if (status != NVML_SUCCESS)
        {
            throw std::runtime_error(std::string("NVML does not know GPU ") + busId + ": " + nvmlErrorString(status));
        }

        m_BusId = busId;

        unsigned int index = 0;
        unsigned int count = 0;

        if (nvmlDeviceGetIndex(m_Device, &index) == NVML_SUCCESS)
        {
            m_NvmlIndex = index;
        }

        if (nvmlDeviceGetCount_v2(&count) == NVML_SUCCESS)
        {
            m_GpuCount = count;
        }

        // KTT's power measurement opens NVML device number <CUDA ordinal>. Check that it is the same GPU.
        nvmlDevice_t indexDevice;

        if (nvmlDeviceGetHandleByIndex_v2(static_cast<unsigned int>(cudaOrdinal), &indexDevice) == NVML_SUCCESS)
        {
            nvmlPciInfo_t ours{};
            nvmlPciInfo_t ktts{};

            if (nvmlDeviceGetPciInfo_v3(m_Device, &ours) == NVML_SUCCESS
                && nvmlDeviceGetPciInfo_v3(indexDevice, &ktts) == NVML_SUCCESS)
            {
                m_KttReadsSameGpu = std::string(ours.busId) == std::string(ktts.busId);
            }
        }

        unsigned int limit = 0;

        if (nvmlDeviceGetEnforcedPowerLimit(m_Device, &limit) == NVML_SUCCESS)
        {
            m_PowerLimitW = static_cast<double>(limit) / 1000.0;
        }

        unsigned long long energy = 0;
        m_HasEnergyCounter = nvmlDeviceGetTotalEnergyConsumption(m_Device, &energy) == NVML_SUCCESS;
        m_LimitedNsAtCreation = LimitedNs(m_Device);

        // NOT_FOUND: a buffer that holds no sample yet.
        nvmlValueType_t type{};
        unsigned int available = 0;
        const nvmlReturn_t buffer = nvmlDeviceGetSamples(m_Device, NVML_TOTAL_POWER_SAMPLES, 0, &type, &available, nullptr);
        m_HasSampleBuffer = buffer == NVML_SUCCESS || buffer == NVML_ERROR_NOT_FOUND;
    }
    catch (...)
    {
        nvmlShutdown();
        m_Initialized = false;
        throw;
    }
}

std::vector<double> NvmlMonitor::SupportedMemoryClocks() const
{
    unsigned int count = 0;
    std::vector<unsigned int> clocks;

    if (nvmlDeviceGetSupportedMemoryClocks(m_Device, &count, nullptr) == NVML_ERROR_INSUFFICIENT_SIZE && count > 0)
    {
        clocks.resize(count);

        if (nvmlDeviceGetSupportedMemoryClocks(m_Device, &count, clocks.data()) != NVML_SUCCESS)
        {
            clocks.clear();
        }

        clocks.resize(std::min<size_t>(clocks.size(), count));
    }

    return std::vector<double>(clocks.cbegin(), clocks.cend());
}

std::vector<double> NvmlMonitor::SupportedSmClocks(const double memoryMHz) const
{
    unsigned int count = 0;
    std::vector<unsigned int> clocks;
    const auto memory = static_cast<unsigned int>(std::lround(memoryMHz));

    if (!std::isnan(memoryMHz)
        && nvmlDeviceGetSupportedGraphicsClocks(m_Device, memory, &count, nullptr) == NVML_ERROR_INSUFFICIENT_SIZE && count > 0)
    {
        clocks.resize(count);

        if (nvmlDeviceGetSupportedGraphicsClocks(m_Device, memory, &count, clocks.data()) != NVML_SUCCESS)
        {
            clocks.clear();
        }

        clocks.resize(std::min<size_t>(clocks.size(), count));
    }

    return std::vector<double>(clocks.cbegin(), clocks.cend());
}

nlohmann::json NvmlMonitor::GetBoard() const
{
    nlohmann::json board = DescribeBoard(m_Device);
    const std::vector<double> now = LimitedNs(m_Device);
    nlohmann::json limited = nlohmann::json::object();

    for (size_t i = 0; i < now.size(); ++i)
    {
        const double ms = (now[i] - m_LimitedNsAtCreation[i]) / 1e6;
        limited[LimitReasons()[i].second] = std::isnan(ms) ? nlohmann::json() : nlohmann::json(ms);
    }

    board["clock_policy_ms_during_run"] = limited; // NVML's cumulative counters; see TraceSummary::limitedMs
    return board;
}

DeviceProvenance NvmlMonitor::GetProvenance() const
{
    DeviceProvenance provenance;
    char text[NVML_DEVICE_UUID_V2_BUFFER_SIZE > 96 ? NVML_DEVICE_UUID_V2_BUFFER_SIZE : 96] = {};

    if (nvmlSystemGetDriverVersion(text, sizeof(text)) == NVML_SUCCESS)
    {
        provenance.driverVersion = text;
    }

    int cuda = 0;

    if (nvmlSystemGetCudaDriverVersion_v2(&cuda) == NVML_SUCCESS && cuda > 0)
    {
        provenance.cudaDriverVersion = std::to_string(cuda / 1000) + "." + std::to_string(cuda % 1000 / 10);
    }

    if (nvmlDeviceGetUUID(m_Device, text, sizeof(text)) == NVML_SUCCESS)
    {
        provenance.uuid = text;
    }

    if (nvmlDeviceGetSerial(m_Device, text, sizeof(text)) == NVML_SUCCESS)
    {
        provenance.serial = text;
    }

    provenance.powerLimitW = m_PowerLimitW;
    return provenance;
}

NvmlMonitor::~NvmlMonitor()
{
    StopSampling();

    if (m_ClocksLocked)
    {
        const nvmlReturn_t status = nvmlDeviceResetGpuLockedClocks(m_Device);
        std::cout << (status == NVML_SUCCESS ? "Reset the locked SM clock.\n"
            : "WARNING: could not reset the locked SM clock, run: sudo nvidia-smi -rgc\n");
    }

    if (m_Initialized)
    {
        nvmlShutdown();
    }
}

void NvmlMonitor::LockClocks(const uint32_t mhz)
{
    const nvmlReturn_t status = nvmlDeviceSetGpuLockedClocks(m_Device, mhz, mhz);

    if (status == NVML_ERROR_NO_PERMISSION)
    {
        throw std::runtime_error("locking the SM clock needs root. Run the program with sudo, or lock the clock "
            "yourself: sudo nvidia-smi -lgc " + std::to_string(mhz) + "," + std::to_string(mhz));
    }

    if (status != NVML_SUCCESS)
    {
        throw std::runtime_error(std::string("nvmlDeviceSetGpuLockedClocks failed: ") + nvmlErrorString(status));
    }

    m_ClocksLocked = true;
}

void NvmlMonitor::Start(const std::string& label, const uint64_t intervalMs)
{
    StopSampling();
    m_Label = label;
    m_Samples.clear();
    m_Buffer.clear();
    m_LimitedNsAtStart = LimitedNs(m_Device);
    m_Begin = std::chrono::steady_clock::now();
    m_BeginEpochUs = static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    // Only the buffer samples taken after the start.
    m_BufferLastSeenUs = static_cast<unsigned long long>(m_BeginEpochUs);
    m_Stop = false;

    m_Thread = std::thread([this, intervalMs]()
    {
        double nextDrainS = BufferDrainS;

        while (!m_Stop.load())
        {
            const double timeS = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_Begin).count();
            const TraceSample sample = TakeSample(timeS);
            {
                const std::lock_guard<std::mutex> lock(m_SamplesMutex);
                m_Samples.push_back(sample);
            }

            if (timeS >= nextDrainS)
            {
                DrainBuffer();
                nextDrainS = timeS + BufferDrainS;
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(intervalMs));
        }
    });
}

bool NvmlMonitor::HasSettled(const double warmupS, const double tailS, const double maxRelative) const
{
    std::vector<double> times;
    std::vector<double> powers;
    std::vector<double> energies;
    {
        const std::lock_guard<std::mutex> lock(m_SamplesMutex);

        for (const auto& sample : m_Samples)
        {
            times.push_back(sample.timeS);
            powers.push_back(sample.powerW);
            energies.push_back(sample.energyJ);
        }
    }

    // The drift from the power reading's 1-s bins, not the energy counter: on the RTX 3090 the counter's average power over
    // 2-s halves swung by 2-8 % while the bin means agreed within 0.1 % (A/B run P5_Global_monitor, 2026-11-27), so with
    // it most configurations ran into --max-time-ms.
    return PowerSettled(times, powers, energies, warmupS, tailS, maxRelative, false);
}

TraceSummary NvmlMonitor::Stop(const double tailSeconds)
{
    const double stopS = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_Begin).count();
    StopSampling();
    DrainBuffer();

    for (const auto& sample : m_Samples)
    {
        m_AllSamples.emplace_back(m_Label, sample);
    }

    TraceSummary summary = Summarize(m_Samples, tailSeconds);
    std::sort(m_Buffer.begin(), m_Buffer.end(), [](const BufferSample& a, const BufferSample& b) { return a.timeS < b.timeS; });
    m_Buffer.erase(std::remove_if(m_Buffer.begin(), m_Buffer.end(), [](const BufferSample& b) { return std::isnan(b.powerW); }),
        m_Buffer.end());

    // The buffer's mean over the second half, as for the sampled power, weighted by the time each sample stands for (half
    // the way to its neighbours): under load the driver takes a sample every 20 ms, at idle about one a second with bursts
    // of 20-ms samples (RTX 3090), where a plain mean would follow the bursts. The driver publishes a sample some tens of
    // milliseconds after taking it, so the last ones before the stop may be missing; the last sample then stands for the
    // rest of the window.
    double weighted = 0.0;
    double weights = 0.0;

    for (size_t i = 0; i < m_Buffer.size(); ++i)
    {
        const BufferSample& sample = m_Buffer[i];
        m_AllBuffer.emplace_back(m_Label, sample);
        const double from = i == 0 ? -Inf : (m_Buffer[i - 1].timeS + sample.timeS) / 2.0;
        const double to = i + 1 == m_Buffer.size() ? Inf : (sample.timeS + m_Buffer[i + 1].timeS) / 2.0;
        const double weight = std::min(to, stopS) - std::max(from, stopS / 2.0);

        if (weight > 0.0)
        {
            weighted += weight * sample.powerW;
            weights += weight;
        }

        if (sample.timeS >= stopS / 2.0 && sample.timeS <= stopS)
        {
            ++summary.bufferSamples;
        }
    }

    summary.bufferPowerW = weights > 0.0 ? weighted / weights : NaN;
    const std::vector<double> now = LimitedNs(m_Device);

    for (size_t i = 0; i < now.size() && i < m_LimitedNsAtStart.size(); ++i)
    {
        const double ms = (now[i] - m_LimitedNsAtStart[i]) / 1e6;

        if (std::isnan(ms))
        {
            continue;
        }

        summary.limitedMs = (std::isnan(summary.limitedMs) ? 0.0 : summary.limitedMs) + ms;

        if (ms > 0.0)
        {
            summary.limitedBy += (summary.limitedBy.empty() ? "" : "+") + std::string(LimitReasons()[i].second);
        }
    }

    return summary;
}

void NvmlMonitor::WriteTraces(const std::string& file) const
{
    std::ofstream output(file);
    output << "configuration,time_s,power_w,instant_power_w,average_power_w,energy_j,sm_clock_mhz,memory_clock_mhz,"
        << "temperature_c,fan_pct,reasons\n";

    for (const auto& [label, sample] : m_AllSamples)
    {
        output << label << "," << CsvValue(sample.timeS) << "," << CsvValue(sample.powerW) << ","
            << CsvValue(sample.instantPowerW) << "," << CsvValue(sample.averagePowerW) << ","
            << CsvValue(sample.energyJ, 16) << "," << CsvValue(sample.smClockMHz) << "," << CsvValue(sample.memoryClockMHz)
            << "," << CsvValue(sample.temperatureC) << "," << CsvValue(sample.fanPct) << ","
            << DescribeReasons(sample.reasons, false) << "\n";
    }
}

void NvmlMonitor::WriteBufferSamples(const std::string& file) const
{
    if (m_AllBuffer.empty())
    {
        return;
    }

    std::ofstream output(file);
    output << "configuration,time_s,power_w\n";

    for (const auto& [label, sample] : m_AllBuffer)
    {
        output << label << "," << CsvValue(sample.timeS) << "," << CsvValue(sample.powerW) << "\n";
    }
}

void NvmlMonitor::DrainBuffer()
{
    if (!m_HasSampleBuffer)
    {
        return;
    }

    // NOT_FOUND: no sample newer than the last one seen. The driver keeps about 120 samples (2.4 s at 20 ms on an RTX 3090),
    // so a drain every BufferDrainS loses none.
    nvmlValueType_t type{};
    unsigned int count = 0;

    if (nvmlDeviceGetSamples(m_Device, NVML_TOTAL_POWER_SAMPLES, m_BufferLastSeenUs, &type, &count, nullptr) != NVML_SUCCESS
        || count == 0)
    {
        return;
    }

    std::vector<nvmlSample_t> samples(count);

    if (nvmlDeviceGetSamples(m_Device, NVML_TOTAL_POWER_SAMPLES, m_BufferLastSeenUs, &type, &count, samples.data())
        != NVML_SUCCESS)
    {
        return;
    }

    for (unsigned int i = 0; i < count && i < samples.size(); ++i)
    {
        if (samples[i].timeStamp <= m_BufferLastSeenUs)
        {
            continue;
        }

        double milliwatts = NaN;

        switch (type)
        {
        case NVML_VALUE_TYPE_DOUBLE: milliwatts = samples[i].sampleValue.dVal; break;
        case NVML_VALUE_TYPE_UNSIGNED_INT: milliwatts = static_cast<double>(samples[i].sampleValue.uiVal); break;
        case NVML_VALUE_TYPE_UNSIGNED_LONG: milliwatts = static_cast<double>(samples[i].sampleValue.ulVal); break;
        case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: milliwatts = static_cast<double>(samples[i].sampleValue.ullVal); break;
        case NVML_VALUE_TYPE_SIGNED_LONG_LONG: milliwatts = static_cast<double>(samples[i].sampleValue.sllVal); break;
        case NVML_VALUE_TYPE_SIGNED_INT: milliwatts = static_cast<double>(samples[i].sampleValue.siVal); break;
        default: break;
        }

        m_Buffer.push_back(BufferSample{(static_cast<double>(samples[i].timeStamp) - m_BeginEpochUs) * 1e-6, milliwatts / 1000.0});
    }

    for (unsigned int i = 0; i < count && i < samples.size(); ++i)
    {
        m_BufferLastSeenUs = std::max(m_BufferLastSeenUs, samples[i].timeStamp);
    }
}

void NvmlMonitor::StopSampling()
{
    m_Stop = true;

    if (m_Thread.joinable())
    {
        m_Thread.join();
    }
}

TraceSample NvmlMonitor::TakeSample(const double timeS) const
{
    TraceSample sample;
    sample.timeS = timeS;
    unsigned int value = 0;
    unsigned long long large = 0;

    if (nvmlDeviceGetPowerUsage(m_Device, &value) == NVML_SUCCESS)
    {
        sample.powerW = static_cast<double>(value) / 1000.0;
    }

    // nvmlDeviceGetPowerUsage averages over 1 s on Ampere and newer (except GA100); the instant field shows the
    // current power. Both help to understand differences to the energy counter.
    nvmlFieldValue_t fields[2] = {};
    fields[0].fieldId = NVML_FI_DEV_POWER_INSTANT;
    fields[1].fieldId = NVML_FI_DEV_POWER_AVERAGE;

    if (nvmlDeviceGetFieldValues(m_Device, 2, fields) == NVML_SUCCESS)
    {
        // FieldNumber reads the value by its reported type (a driver may report another than unsigned int).
        const double instant = FieldNumber(fields[0]);
        const double average = FieldNumber(fields[1]);

        if (!std::isnan(instant))
        {
            sample.instantPowerW = instant / 1000.0;
        }

        if (!std::isnan(average))
        {
            sample.averagePowerW = average / 1000.0;
        }
    }

    if (m_HasEnergyCounter && nvmlDeviceGetTotalEnergyConsumption(m_Device, &large) == NVML_SUCCESS)
    {
        sample.energyJ = static_cast<double>(large) / 1000.0;
    }

    if (nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_SM, &value) == NVML_SUCCESS)
    {
        sample.smClockMHz = value;
    }

    if (nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_MEM, &value) == NVML_SUCCESS)
    {
        sample.memoryClockMHz = value;
    }

    if (nvmlDeviceGetTemperature(m_Device, NVML_TEMPERATURE_GPU, &value) == NVML_SUCCESS)
    {
        sample.temperatureC = value;
    }

    if (nvmlDeviceGetFanSpeed(m_Device, &value) == NVML_SUCCESS)
    {
        sample.fanPct = value;
    }

    // The newer name of nvmlDeviceGetCurrentClocksThrottleReasons (NVML 12.x, driver R535 and newer), same bits.
    if (nvmlDeviceGetCurrentClocksEventReasons(m_Device, &large) == NVML_SUCCESS)
    {
        sample.reasons = large;
    }

    return sample;
}

TraceSummary NvmlMonitor::Summarize(const std::vector<TraceSample>& samples, const double tailSeconds)
{
    TraceSummary summary;

    if (samples.empty())
    {
        return summary;
    }

    const double halfTime = samples.back().timeS / 2.0;
    const TraceSample* firstEnergy = nullptr;
    const TraceSample* lastEnergy = nullptr;

    // Means over the samples that have the value.
    struct Mean
    {
        double sum = 0.0;
        size_t count = 0;

        void Add(const double value)
        {
            if (!std::isnan(value))
            {
                sum += value;
                ++count;
            }
        }

        double Get() const
        {
            return count > 0 ? sum / static_cast<double>(count) : NaN;
        }
    };

    Mean power;
    Mean instant;
    Mean average;
    Mean clock;
    Mean memoryClock;
    Mean temperature;
    Mean fan;

    for (const auto& sample : samples)
    {
        if (sample.timeS < halfTime)
        {
            continue;
        }

        ++summary.samples;
        summary.reasons |= sample.reasons;
        power.Add(sample.powerW);
        instant.Add(sample.instantPowerW);
        average.Add(sample.averagePowerW);
        clock.Add(sample.smClockMHz);
        memoryClock.Add(sample.memoryClockMHz);
        temperature.Add(sample.temperatureC);
        fan.Add(sample.fanPct);

        if (!std::isnan(sample.smClockMHz))
        {
            summary.minClockMHz = std::isnan(summary.minClockMHz) ? sample.smClockMHz
                : std::min(summary.minClockMHz, sample.smClockMHz);
            summary.maxClockMHz = std::isnan(summary.maxClockMHz) ? sample.smClockMHz
                : std::max(summary.maxClockMHz, sample.smClockMHz);
        }

        if (!std::isnan(sample.temperatureC))
        {
            summary.maxTemperatureC = std::isnan(summary.maxTemperatureC) ? sample.temperatureC
                : std::max(summary.maxTemperatureC, sample.temperatureC);
        }

        if (!std::isnan(sample.energyJ))
        {
            firstEnergy = firstEnergy == nullptr ? &sample : firstEnergy;
            lastEnergy = &sample;
        }
    }

    summary.sampledPowerW = power.Get();
    summary.instantPowerW = instant.Get();
    summary.averagePowerW = average.Get();
    summary.meanClockMHz = clock.Get();
    summary.meanMemoryClockMHz = memoryClock.Get();
    summary.meanTemperatureC = temperature.Get();
    summary.meanFanPct = fan.Get();

    if (tailSeconds > 0.0)
    {
        Mean tail;

        for (const auto& sample : samples)
        {
            if (sample.timeS >= samples.back().timeS - tailSeconds)
            {
                tail.Add(sample.powerW);
            }
        }

        const double mean = tail.Get();
        double spread = 0.0;

        for (const auto& sample : samples)
        {
            if (sample.timeS >= samples.back().timeS - tailSeconds && !std::isnan(sample.powerW) && mean > 0.0)
            {
                spread = std::max(spread, std::abs(sample.powerW - mean) / mean * 100.0);
            }
        }

        summary.tailSpreadPct = mean > 0.0 ? spread : NaN;
    }

    if (firstEnergy != nullptr && lastEnergy != nullptr && lastEnergy->timeS > firstEnergy->timeS)
    {
        summary.counterPowerW = (lastEnergy->energyJ - firstEnergy->energyJ) / (lastEnergy->timeS - firstEnergy->timeS);
    }

    return summary;
}
