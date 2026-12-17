#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>

#include <cuda.h>

#include "NvmlMonitor.h"

#if defined(nvmlWorkloadPowerProfileCurrentProfiles_v1)
#pragma weak nvmlDeviceWorkloadPowerProfileGetCurrentProfiles
#endif

// Names that the nvml.h of CUDA 12.0 (still in distribution packages) lacks. The field ids are stable and the driver
// serves them whatever the header; the function only got a new name.
#ifndef NVML_FI_DEV_POWER_AVERAGE
#define NVML_FI_DEV_POWER_AVERAGE 185
#endif
#ifndef NVML_FI_DEV_POWER_INSTANT
#define NVML_FI_DEV_POWER_INSTANT 186
#endif
#ifndef NVML_POWER_SCOPE_MEMORY
#define NVML_POWER_SCOPE_MEMORY 2U
#endif
#ifndef nvmlClocksEventReasonGpuIdle
#define nvmlDeviceGetCurrentClocksEventReasons nvmlDeviceGetCurrentClocksThrottleReasons
#endif

// CUDA 13.3 marks nvmlDeviceGetTemperature as deprecated. Older drivers lack its successor, and the program would not start there.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace
{

constexpr double BufferDrainS = 0.25;

// Fields that the nvml.h of CUDA 12.4 and older lacks are not read (their value is NaN, "not reported"): they only feed
// diagnostics, and an old driver does not know them either.
constexpr unsigned int NotInHeader = 0;
#ifdef NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN
constexpr unsigned int SwThermalField = NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN;
constexpr unsigned int HwThermalField = NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN;
constexpr unsigned int HwPowerBrakeField = NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN;
#else
constexpr unsigned int SwThermalField = NotInHeader;
constexpr unsigned int HwThermalField = NotInHeader;
constexpr unsigned int HwPowerBrakeField = NotInHeader;
#endif
#ifdef NVML_FI_PWR_SMOOTHING_ENABLED
constexpr unsigned int PowerSmoothingField = NVML_FI_PWR_SMOOTHING_ENABLED;
#else
constexpr unsigned int PowerSmoothingField = NotInHeader;
#endif

const std::vector<ClockReason> ClockReasons = {
    {0x1ULL, "idle", false},
    {0x2ULL, "app-clocks", false},
    {0x4ULL, "sw-power-cap", true},
    {0x8ULL, "hw-slowdown", true},
    {0x10ULL, "sync-boost", false},
    {0x20ULL, "sw-thermal", true},
    {0x40ULL, "hw-thermal", true},
    {0x80ULL, "hw-power-brake", true},
    {0x100ULL, "display", false},
};

const std::vector<std::pair<unsigned int, const char*>>& LimitReasons()
{
    static const std::vector<std::pair<unsigned int, const char*>> reasons = {
        {NVML_FI_DEV_PERF_POLICY_POWER, "sw-power-cap"},
        {SwThermalField, "sw-thermal"},
        {HwThermalField, "hw-thermal"},
        {HwPowerBrakeField, "hw-power-brake"},
        {NVML_FI_DEV_PERF_POLICY_BOARD_LIMIT, "board-limit"},
        {NVML_FI_DEV_PERF_POLICY_RELIABILITY, "reliability"},
    };
    return reasons;
}

double NvmlValueAsDouble(const nvmlValueType_t type, const nvmlValue_t& value)
{
    constexpr int SignedInt = 5; // NVML_VALUE_TYPE_SIGNED_INT, which the nvml.h of CUDA 12.0 lacks
    switch (static_cast<int>(type))
    {
    case NVML_VALUE_TYPE_DOUBLE: return value.dVal;
    case NVML_VALUE_TYPE_UNSIGNED_INT: return static_cast<double>(value.uiVal);
    case NVML_VALUE_TYPE_UNSIGNED_LONG: return static_cast<double>(value.ulVal);
    case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: return static_cast<double>(value.ullVal);
    case NVML_VALUE_TYPE_SIGNED_LONG_LONG: return static_cast<double>(value.sllVal);
    case SignedInt: return static_cast<double>(static_cast<int>(value.uiVal));
    default: return NaN;
    }
}

double FieldNumber(const nvmlFieldValue_t& field)
{
    return field.nvmlReturn == NVML_SUCCESS ? NvmlValueAsDouble(field.valueType, field.value) : NaN;
}

std::vector<double> ReadFields(nvmlDevice_t device, const std::vector<std::pair<unsigned int, unsigned int>>& ids)
{
    std::vector<double> values(ids.size(), NaN);
    std::vector<nvmlFieldValue_t> fields;
    std::vector<size_t> positions;
    for (size_t i = 0; i < ids.size(); ++i)
    {
        if (ids[i].first != NotInHeader)
        {
            fields.emplace_back();
            fields.back().fieldId = ids[i].first;
            fields.back().scopeId = ids[i].second;
            positions.push_back(i);
        }
    }

    if (!fields.empty() && nvmlDeviceGetFieldValues(device, static_cast<int>(fields.size()), fields.data()) == NVML_SUCCESS)
    {
        for (size_t i = 0; i < fields.size(); ++i)
        {
            values[positions[i]] = FieldNumber(fields[i]);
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

std::vector<double> QuerySupportedClocks(const std::function<nvmlReturn_t(unsigned int*, unsigned int*)>& query)
{
    unsigned int count = 0;
    std::vector<unsigned int> clocks;
    if (query(&count, nullptr) == NVML_ERROR_INSUFFICIENT_SIZE && count > 0)
    {
        clocks.resize(count);
        if (query(&count, clocks.data()) != NVML_SUCCESS)
        {
            clocks.clear();
        }
        clocks.resize(std::min<size_t>(clocks.size(), count));
    }
    return std::vector<double>(clocks.cbegin(), clocks.cend());
}

const std::vector<std::string> PowerProfileNames = {"max-p", "max-q", "compute", "memory-bound", "network", "balanced",
    "llm-inference", "llm-training", "rbm", "dcpcie", "hmma-sparse", "hmma-dense", "sync-balanced", "hpc", "mig"};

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
    const auto flag = [](const double value) { return std::isnan(value) ? nlohmann::json() : nlohmann::json(value != 0.0); };
    nlohmann::json board;
    nvmlEnableState_t current{};
    nvmlEnableState_t pending{};
    board["ecc_enabled"] = nvmlDeviceGetEccMode(device, &current, &pending) == NVML_SUCCESS
        ? nlohmann::json(current == NVML_FEATURE_ENABLED) : nlohmann::json();

    const std::vector<double> values = ReadFields(device, {{PowerSmoothingField, 0u},
        {NVML_FI_DEV_MEMORY_TEMP, 0u}, {NVML_FI_DEV_POWER_INSTANT, NVML_POWER_SCOPE_MEMORY},
        {NVML_FI_DEV_NVLINK_GET_POWER_STATE, 0u}});
    board["power_smoothing_enabled"] = flag(values[0]);
    board["memory_temperature_c"] = ToJson(values[1]);
    board["memory_power_w"] = ToJson(values[2] / 1000.0);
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
        if ((reasons & reason.bit) != 0 && (!limitersOnly || reason.limiter))
        {
            result += (result.empty() ? "" : "+") + std::string(reason.name);
        }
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

    try
    {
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
    return QuerySupportedClocks([this](unsigned int* count, unsigned int* clocks)
        { return nvmlDeviceGetSupportedMemoryClocks(m_Device, count, clocks); });
}

std::vector<double> NvmlMonitor::SupportedSmClocks(const double memoryMHz) const
{
    if (std::isnan(memoryMHz))
    {
        return {};
    }
    const auto memory = static_cast<unsigned int>(std::lround(memoryMHz));
    return QuerySupportedClocks([this, memory](unsigned int* count, unsigned int* clocks)
        { return nvmlDeviceGetSupportedGraphicsClocks(m_Device, memory, count, clocks); });
}

nlohmann::json NvmlMonitor::GetBoard() const
{
    nlohmann::json board = DescribeBoard(m_Device);
    const std::vector<double> now = LimitedNs(m_Device);
    nlohmann::json limited = nlohmann::json::object();
    for (size_t i = 0; i < now.size(); ++i)
    {
        limited[LimitReasons()[i].second] = ToJson((now[i] - m_LimitedNsAtCreation[i]) / 1e6);
    }
    board["clock_policy_ms_during_run"] = limited;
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

double NvmlMonitor::CurrentSmClockMHz() const
{
    unsigned int value = 0;
    return nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_SM, &value) == NVML_SUCCESS ? static_cast<double>(value) : NaN;
}

std::pair<double, double> NvmlMonitor::TemperatureAndSmClock() const
{
    unsigned int value = 0;
    const double temperatureC = nvmlDeviceGetTemperature(m_Device, NVML_TEMPERATURE_GPU, &value) == NVML_SUCCESS
        ? static_cast<double>(value) : NaN;
    return {temperatureC, CurrentSmClockMHz()};
}

void NvmlMonitor::Start(const std::string& label, const uint64_t intervalMs)
{
    StopSampling();
    m_Label = label;
    m_Samples.clear();
    m_Buffer.clear();
    m_LimitedNsAtStart = LimitedNs(m_Device);
    m_MarkS = NaN;
    m_Begin = std::chrono::steady_clock::now();
    m_BeginEpochUs = static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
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
    return PowerSettled(times, powers, energies, warmupS, tailS, maxRelative, false);
}

void NvmlMonitor::Mark()
{
    m_MarkS = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_Begin).count();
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

    const double fromS = std::isnan(m_MarkS) ? stopS / 2.0 : m_MarkS;
    TraceSummary summary = Summarize(m_Samples, fromS, tailSeconds);
    summary.windowMs = stopS * 1e3;
    std::sort(m_Buffer.begin(), m_Buffer.end(), [](const BufferSample& a, const BufferSample& b) { return a.timeS < b.timeS; });
    m_Buffer.erase(std::remove_if(m_Buffer.begin(), m_Buffer.end(), [](const BufferSample& b) { return std::isnan(b.powerW); }),
        m_Buffer.end());

    std::vector<double> times;
    std::vector<double> powers;
    for (const BufferSample& sample : m_Buffer)
    {
        m_AllBuffer.emplace_back(m_Label, sample);
        times.push_back(sample.timeS);
        powers.push_back(sample.powerW);
        summary.bufferSamples += sample.timeS >= fromS && sample.timeS <= stopS ? 1 : 0;
    }
    summary.bufferPowerW = WindowMeanW(times, powers, fromS, stopS);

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
        if (samples[i].timeStamp > m_BufferLastSeenUs)
        {
            const double milliwatts = NvmlValueAsDouble(type, samples[i].sampleValue);
            m_Buffer.push_back(BufferSample{(static_cast<double>(samples[i].timeStamp) - m_BeginEpochUs) * 1e-6,
                milliwatts / 1000.0});
        }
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

    const std::vector<double> fields = ReadFields(m_Device, {{NVML_FI_DEV_POWER_INSTANT, 0u}, {NVML_FI_DEV_POWER_AVERAGE, 0u}});
    sample.instantPowerW = fields[0] / 1000.0;
    sample.averagePowerW = fields[1] / 1000.0;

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
    if (nvmlDeviceGetCurrentClocksEventReasons(m_Device, &large) == NVML_SUCCESS)
    {
        sample.reasons = large;
    }
    return sample;
}

TraceSummary NvmlMonitor::Summarize(const std::vector<TraceSample>& samples, const double fromS, const double tailSeconds)
{
    TraceSummary summary;
    if (samples.empty())
    {
        return summary;
    }

    struct Mean
    {
        double sum = 0.0;
        size_t count = 0;
        void Add(const double v) { if (!std::isnan(v)) { sum += v; ++count; } }
        double Get() const { return count > 0 ? sum / static_cast<double>(count) : NaN; }
    };

    const TraceSample* firstEnergy = nullptr;
    const TraceSample* lastEnergy = nullptr;
    Mean power, instant, average, clock, memoryClock, temperature, fan;

    for (const auto& sample : samples)
    {
        if (sample.timeS < fromS)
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
        summary.minClockMHz = std::fmin(summary.minClockMHz, sample.smClockMHz);
        summary.maxClockMHz = std::fmax(summary.maxClockMHz, sample.smClockMHz);
        summary.maxTemperatureC = std::fmax(summary.maxTemperatureC, sample.temperatureC);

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
        const double cutoff = samples.back().timeS - tailSeconds;
        for (const auto& sample : samples)
        {
            if (sample.timeS >= cutoff)
            {
                tail.Add(sample.powerW);
            }
        }
        const double mean = tail.Get();
        double spread = 0.0;
        for (const auto& sample : samples)
        {
            if (sample.timeS >= cutoff && !std::isnan(sample.powerW) && mean > 0.0)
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
