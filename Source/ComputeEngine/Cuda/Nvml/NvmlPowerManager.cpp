#if defined(KTT_POWER_USAGE_NVML)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>

#include <Api/KttException.h>
#include <ComputeEngine/Cuda/Nvml/NvmlPowerManager.h>
#include <ComputeEngine/Cuda/CudaContext.h>
#include <ComputeEngine/Cuda/CudaUtility.h>
#include <Utility/Logger/Logger.h>
#include <Utility/Timer/Timer.h>

// CUDA 13.3 marks nvmlDeviceGetTemperature as deprecated, but older drivers lack its replacement.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace ktt
{

namespace
{

constexpr double BufferDrainIntervalS = 0.25;
constexpr size_t MinBufferSampleCount = 5;

double SampleValueAsWatts(const nvmlValueType_t type, const nvmlValue_t& value)
{
    constexpr int SignedIntType = 5; // NVML_VALUE_TYPE_SIGNED_INT, omitted in CUDA 12.0 headers
    double milliwatts = std::numeric_limits<double>::quiet_NaN();
    switch (static_cast<int>(type))
    {
    case NVML_VALUE_TYPE_DOUBLE:
        milliwatts = value.dVal;
        break;
    case NVML_VALUE_TYPE_UNSIGNED_INT:
        milliwatts = static_cast<double>(value.uiVal);
        break;
    case NVML_VALUE_TYPE_UNSIGNED_LONG:
        milliwatts = static_cast<double>(value.ulVal);
        break;
    case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
        milliwatts = static_cast<double>(value.ullVal);
        break;
    case NVML_VALUE_TYPE_SIGNED_LONG_LONG:
        milliwatts = static_cast<double>(value.sllVal);
        break;
    case SignedIntType:
        milliwatts = static_cast<double>(static_cast<int>(value.uiVal));
        break;
    default:
        return std::numeric_limits<double>::quiet_NaN();
    }
    return milliwatts / 1000.0;
}

double WindowMeanW(const std::vector<double>& timesS, const std::vector<double>& powersW,
    const double fromS, const double toS)
{
    if (!(toS > fromS))
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double weighted = 0.0;
    double weights = 0.0;
    for (size_t i = 0; i < timesS.size() && i < powersW.size(); ++i)
    {
        const double from = i == 0 ? fromS : 0.5 * (timesS[i - 1] + timesS[i]);
        const double to = i + 1 == timesS.size() ? toS : 0.5 * (timesS[i] + timesS[i + 1]);
        const double weight = std::min(to, toS) - std::max(from, fromS);
        if (weight > 0.0)
        {
            weighted += weight * powersW[i];
            weights += weight;
        }
    }
    return weights > 0.0 ? weighted / weights : std::numeric_limits<double>::quiet_NaN();
}

} // namespace

NvmlPowerManager::NvmlPowerManager(const CudaContext& context, const DeviceIndex device, const std::string& pciBusId,
    const uint32_t samplingFrequency) :
    m_Context(context),
    m_PciBusId(pciBusId),
    m_Pool(1),
    m_StopFlag(true),
    m_SamplingInterval(static_cast<Nanoseconds>(1.0 / static_cast<double>(samplingFrequency) * 1'000'000'000.0))
{
    CheckError(nvmlInit_v2(), "nvmlInit_v2");

    bool matchedByPci = false;
    if (!pciBusId.empty())
    {
        const nvmlReturn_t status = nvmlDeviceGetHandleByPciBusId_v2(pciBusId.c_str(), &m_Device);
        if (status == NVML_SUCCESS)
        {
            matchedByPci = true;
            unsigned int nvmlIndex = 0;
            if (nvmlDeviceGetIndex(m_Device, &nvmlIndex) == NVML_SUCCESS)
            {
                Logger::LogDebug("Matched NVML device " + std::to_string(nvmlIndex) + " via PCI bus id " + pciBusId);
            }
        }
        else
        {
            Logger::LogWarning("nvmlDeviceGetHandleByPciBusId_v2 failed for " + pciBusId + " ("
                + std::string(nvmlErrorString(status)) + "); falling back to device index");
        }
    }

    if (!matchedByPci)
    {
        CheckError(nvmlDeviceGetHandleByIndex(device, &m_Device), "nvmlDeviceGetHandleByIndex");
        nvmlPciInfo_t pciInfo{};
        if (nvmlDeviceGetPciInfo_v3(m_Device, &pciInfo) == NVML_SUCCESS)
        {
            m_PciBusId = pciInfo.busId;
        }
    }

    nvmlValueType_t sampleType{};
    unsigned int available = 0;
    const nvmlReturn_t sampleStatus = nvmlDeviceGetSamples(m_Device, NVML_TOTAL_POWER_SAMPLES, 0, &sampleType, &available, nullptr);
    m_HasSampleBuffer = (sampleStatus == NVML_SUCCESS || sampleStatus == NVML_ERROR_NOT_FOUND);

    unsigned long long energy = 0;
    m_HasEnergyCounter = (nvmlDeviceGetTotalEnergyConsumption(m_Device, &energy) == NVML_SUCCESS);

    m_PowerSamples.reserve(samplingFrequency);
    m_TempSamples.reserve(samplingFrequency);
    m_SMFreqSamples.reserve(samplingFrequency);
    m_MemFreqSamples.reserve(samplingFrequency);
    m_FanSpeedSamples.reserve(samplingFrequency);
}

NvmlPowerManager::~NvmlPowerManager()
{
    nvmlShutdown();
}

void NvmlPowerManager::StartCollection()
{
    m_Context.Synchronize();

    m_PowerSamples.clear();
    m_TempSamples.clear();
    m_SMFreqSamples.clear();
    m_MemFreqSamples.clear();
    m_FanSpeedSamples.clear();
    m_StopFlag = false;

    m_Future = m_Pool.push([this]()
    {
        CollectPowerSamples();
    });
}

void NvmlPowerManager::EndCollection()
{
    m_Context.Synchronize();

    m_StopFlag = true;
    if (m_Future.valid())
    {
        m_Future.wait();
    }
}

uint32_t NvmlPowerManager::GetPowerUsage() const
{
    Logger::LogDebug("Generating average power usage from number of samples: " + std::to_string(m_PowerSamples.size()));

    if (m_PowerSamples.empty())
    {
        return 0;
    }

    const uint64_t sum = std::accumulate(m_PowerSamples.cbegin(), m_PowerSamples.cend(), static_cast<uint64_t>(0));
    return static_cast<uint32_t>(sum / static_cast<uint64_t>(m_PowerSamples.size()));
}

uint64_t NvmlPowerManager::GetTotalDeviceEnergy() const
{
    m_Context.Synchronize();
    long long unsigned int energy = 0;
    CheckError(nvmlDeviceGetTotalEnergyConsumption(m_Device, &energy), "nvmlDeviceGetTotalEnergyConsumption");
    return energy;
}

double NvmlPowerManager::GetTemperature() const
{
    Logger::LogDebug("Generating average temperatures from number of samples: " + std::to_string(m_TempSamples.size()));

    if (m_TempSamples.empty())
    {
        return 0.0;
    }

    const double sum = std::accumulate(m_TempSamples.cbegin(), m_TempSamples.cend(), 0.0);
    return sum / static_cast<double>(m_TempSamples.size());
}

uint32_t NvmlPowerManager::GetSMFrequency() const
{
    Logger::LogDebug("Generating average SM frequency from number of samples: " + std::to_string(m_SMFreqSamples.size()));

    if (m_SMFreqSamples.empty())
    {
        return 0;
    }

    const uint64_t sum = std::accumulate(m_SMFreqSamples.cbegin(), m_SMFreqSamples.cend(), static_cast<uint64_t>(0));
    return static_cast<uint32_t>(sum / static_cast<uint64_t>(m_SMFreqSamples.size()));
}

uint32_t NvmlPowerManager::GetMemoryFrequency() const
{
    Logger::LogDebug("Generating average memory frequency from number of samples: " + std::to_string(m_MemFreqSamples.size()));

    if (m_MemFreqSamples.empty())
    {
        return 0;
    }

    const uint64_t sum = std::accumulate(m_MemFreqSamples.cbegin(), m_MemFreqSamples.cend(), static_cast<uint64_t>(0));
    return static_cast<uint32_t>(sum / static_cast<uint64_t>(m_MemFreqSamples.size()));
}

int32_t NvmlPowerManager::GetFanSpeed() const
{
    Logger::LogDebug("Generating average fan speed from number of samples: " + std::to_string(m_FanSpeedSamples.size()));

    if (m_FanSpeedSamples.empty() || m_FanSpeedSamples[0] == -1)
    {
        return -1;
    }

    const int64_t sum = std::accumulate(m_FanSpeedSamples.cbegin(), m_FanSpeedSamples.cend(), static_cast<int64_t>(0));
    return static_cast<int32_t>(sum / static_cast<int64_t>(m_FanSpeedSamples.size()));
}

const std::string& NvmlPowerManager::GetPciBusId() const
{
    return m_PciBusId;
}

bool NvmlPowerManager::HasSampleBuffer() const
{
    return m_HasSampleBuffer;
}

bool NvmlPowerManager::HasEnergyCounter() const
{
    return m_HasEnergyCounter;
}

DeviceTelemetrySnapshot NvmlPowerManager::QueryTelemetry() const
{
    DeviceTelemetrySnapshot snapshot;
    unsigned int value = 0;

    if (nvmlDeviceGetTemperature(m_Device, NVML_TEMPERATURE_GPU, &value) == NVML_SUCCESS)
    {
        snapshot.temperatureC = static_cast<double>(value);
    }
    if (nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_SM, &value) == NVML_SUCCESS)
    {
        snapshot.smClockMHz = static_cast<double>(value);
    }
    if (nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_MEM, &value) == NVML_SUCCESS)
    {
        snapshot.memoryClockMHz = static_cast<double>(value);
    }
    if (nvmlDeviceGetEnforcedPowerLimit(m_Device, &value) == NVML_SUCCESS)
    {
        snapshot.powerLimitW = static_cast<double>(value) / 1000.0;
    }

    return snapshot;
}

EnergyMeasurement NvmlPowerManager::MeasureWindow(const std::function<uint64_t()>& runBatch, const double minSeconds,
    const double sampleIntervalMs)
{
    if (!runBatch)
    {
        throw KttException("NvmlPowerManager::MeasureWindow requires a valid run callback");
    }
    if (!(minSeconds > 0.0) || !std::isfinite(minSeconds))
    {
        throw KttException("NvmlPowerManager::MeasureWindow requires positive finite duration");
    }

    struct BufferPoint
    {
        double timeS = 0.0;
        double powerW = 0.0;
    };
    struct PollPoint
    {
        double timeS = 0.0;
        double powerW = std::numeric_limits<double>::quiet_NaN();
        double tempC = std::numeric_limits<double>::quiet_NaN();
        double smClockMHz = std::numeric_limits<double>::quiet_NaN();
        double memClockMHz = std::numeric_limits<double>::quiet_NaN();
    };

    m_Context.Synchronize();

    // Warm up before the timed/powered window so first-launch setup pauses are not billed to the configuration.
    runBatch();
    m_Context.Synchronize();

    std::vector<BufferPoint> bufferPoints;
    std::vector<PollPoint> pollPoints;
    std::mutex mutex;
    std::atomic<bool> stop{false};

    const auto beginSteady = std::chrono::steady_clock::now();
    const double beginEpochUs = static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    unsigned long long lastSeenUs = static_cast<unsigned long long>(std::max(0.0, beginEpochUs));

    unsigned long long startEnergyMj = 0;
    const bool haveStartEnergy = m_HasEnergyCounter
        && (nvmlDeviceGetTotalEnergyConsumption(m_Device, &startEnergyMj) == NVML_SUCCESS);

    const auto drainBuffer = [&]()
    {
        if (!m_HasSampleBuffer)
        {
            return;
        }
        nvmlValueType_t type{};
        unsigned int count = 0;
        if (nvmlDeviceGetSamples(m_Device, NVML_TOTAL_POWER_SAMPLES, lastSeenUs, &type, &count, nullptr) != NVML_SUCCESS
            || count == 0)
        {
            return;
        }

        std::vector<nvmlSample_t> raw(count);
        if (nvmlDeviceGetSamples(m_Device, NVML_TOTAL_POWER_SAMPLES, lastSeenUs, &type, &count, raw.data()) != NVML_SUCCESS)
        {
            return;
        }

        const std::lock_guard<std::mutex> lock(mutex);
        for (unsigned int i = 0; i < count && i < raw.size(); ++i)
        {
            if (raw[i].timeStamp > lastSeenUs)
            {
                const double powerW = SampleValueAsWatts(type, raw[i].sampleValue);
                if (std::isfinite(powerW))
                {
                    bufferPoints.push_back({(static_cast<double>(raw[i].timeStamp) - beginEpochUs) * 1e-6, powerW});
                }
            }
            lastSeenUs = std::max(lastSeenUs, raw[i].timeStamp);
        }
    };

    const auto intervalDuration = std::chrono::milliseconds(std::max<long long>(5, std::llround(sampleIntervalMs)));
    std::thread sampler([&]()
    {
        double nextDrainS = BufferDrainIntervalS;
        while (!stop.load())
        {
            const double timeS = std::chrono::duration<double>(std::chrono::steady_clock::now() - beginSteady).count();
            PollPoint point;
            point.timeS = timeS;

            unsigned int val = 0;
            if (nvmlDeviceGetPowerUsage(m_Device, &val) == NVML_SUCCESS)
            {
                point.powerW = static_cast<double>(val) / 1000.0;
            }
            if (nvmlDeviceGetTemperature(m_Device, NVML_TEMPERATURE_GPU, &val) == NVML_SUCCESS)
            {
                point.tempC = static_cast<double>(val);
            }
            if (nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_SM, &val) == NVML_SUCCESS)
            {
                point.smClockMHz = static_cast<double>(val);
            }
            if (nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_MEM, &val) == NVML_SUCCESS)
            {
                point.memClockMHz = static_cast<double>(val);
            }

            {
                const std::lock_guard<std::mutex> lock(mutex);
                pollPoints.push_back(point);
            }

            if (timeS >= nextDrainS)
            {
                drainBuffer();
                nextDrainS = timeS + BufferDrainIntervalS;
            }
            std::this_thread::sleep_for(intervalDuration);
        }
    });

    uint64_t totalLaunches = 0;
    uint64_t skippedLaunches = 0;
    bool marked = false;
    double markS = 0.0;
    unsigned long long markEnergyMj = 0;
    bool haveMarkEnergy = false;
    try
    {
        do
        {
            totalLaunches += runBatch();
            const double nowS = std::chrono::duration<double>(std::chrono::steady_clock::now() - beginSteady).count();
            if (!marked && nowS >= 0.5 * minSeconds)
            {
                m_Context.Synchronize();
                markS = std::chrono::duration<double>(std::chrono::steady_clock::now() - beginSteady).count();
                skippedLaunches = totalLaunches;
                marked = true;
                if (m_HasEnergyCounter)
                {
                    haveMarkEnergy = (nvmlDeviceGetTotalEnergyConsumption(m_Device, &markEnergyMj) == NVML_SUCCESS);
                }
            }
        }
        while (!marked || totalLaunches <= skippedLaunches
            || std::chrono::duration<double>(std::chrono::steady_clock::now() - beginSteady).count() < minSeconds);

        m_Context.Synchronize();
    }
    catch (...)
    {
        stop = true;
        if (sampler.joinable())
        {
            sampler.join();
        }
        throw;
    }

    const double stopS = std::chrono::duration<double>(std::chrono::steady_clock::now() - beginSteady).count();
    stop = true;
    if (sampler.joinable())
    {
        sampler.join();
    }
    drainBuffer();

    unsigned long long stopEnergyMj = 0;
    const bool haveStopEnergy = haveStartEnergy
        && (nvmlDeviceGetTotalEnergyConsumption(m_Device, &stopEnergyMj) == NVML_SUCCESS)
        && (stopEnergyMj >= startEnergyMj);

    std::sort(bufferPoints.begin(), bufferPoints.end(), [](const BufferPoint& a, const BufferPoint& b)
    {
        return a.timeS < b.timeS;
    });

    const double fromS = marked ? markS : 0.5 * stopS;
    const uint64_t measuredLaunches = totalLaunches - skippedLaunches;
    const double measuredSpanS = std::max(0.0, stopS - fromS);

    std::vector<double> bufferTimes;
    std::vector<double> bufferPowers;
    bufferTimes.reserve(bufferPoints.size());
    bufferPowers.reserve(bufferPoints.size());
    size_t halfSamples = 0;
    for (const auto& pt : bufferPoints)
    {
        bufferTimes.push_back(pt.timeS);
        bufferPowers.push_back(pt.powerW);
        if (pt.timeS >= fromS && pt.timeS <= stopS)
        {
            ++halfSamples;
        }
    }
    const double bufferPowerW = WindowMeanW(bufferTimes, bufferPowers, fromS, stopS);

    EnergyMeasurement result;
    result.wallS = (measuredLaunches > 0 && measuredSpanS > 0.0)
        ? (measuredSpanS / static_cast<double>(measuredLaunches))
        : (totalLaunches > 0 ? stopS / static_cast<double>(totalLaunches) : stopS);
    result.durationS = result.wallS;
    result.busyFraction = 1.0;

    const auto meanSecondHalf = [&](auto extractor) -> double
    {
        double sum = 0.0;
        size_t count = 0;
        double fallbackSum = 0.0;
        size_t fallbackCount = 0;
        for (const auto& p : pollPoints)
        {
            const double v = extractor(p);
            if (!std::isfinite(v))
            {
                continue;
            }
            fallbackSum += v;
            ++fallbackCount;
            if (p.timeS >= fromS)
            {
                sum += v;
                ++count;
            }
        }
        return count > 0 ? sum / static_cast<double>(count)
            : (fallbackCount > 0 ? fallbackSum / static_cast<double>(fallbackCount) : std::numeric_limits<double>::quiet_NaN());
    };

    result.temperatureC = meanSecondHalf([](const PollPoint& p) { return p.tempC; });
    result.smClockMHz = meanSecondHalf([](const PollPoint& p) { return p.smClockMHz; });
    result.memoryClockMHz = meanSecondHalf([](const PollPoint& p) { return p.memClockMHz; });

    if (halfSamples >= MinBufferSampleCount && std::isfinite(bufferPowerW))
    {
        result.powerW = bufferPowerW;
        result.sampleCount = halfSamples;
        result.method = "nvml_buffer";
    }
    else if (haveMarkEnergy && haveStopEnergy && stopEnergyMj >= markEnergyMj && measuredSpanS > 0.0)
    {
        result.powerW = static_cast<double>(stopEnergyMj - markEnergyMj) / 1000.0 / measuredSpanS;
        result.sampleCount = pollPoints.size();
        result.method = "nvml_energy_counter";
    }
    else if (haveStopEnergy && stopS > 0.0)
    {
        result.powerW = static_cast<double>(stopEnergyMj - startEnergyMj) / 1000.0 / stopS;
        result.sampleCount = pollPoints.size();
        result.method = "nvml_energy_counter";
    }
    else
    {
        result.powerW = meanSecondHalf([](const PollPoint& p) { return p.powerW; });
        result.sampleCount = pollPoints.size();
        result.method = "nvml_poll";
    }

    if (std::isfinite(result.powerW))
    {
        result.energyJ = result.powerW * result.wallS;
    }
    return result;
}

void NvmlPowerManager::CollectPowerSamples()
{
    uint32_t initialValue = 0;
    CheckError(nvmlDeviceGetPowerUsage(m_Device, &initialValue), "nvmlDeviceGetPowerUsage");
    m_PowerSamples.push_back(initialValue);
    CheckError(nvmlDeviceGetTemperature(m_Device, NVML_TEMPERATURE_GPU, &initialValue), "nvmlDeviceGetTemperature");
    m_TempSamples.push_back(initialValue);
    CheckError(nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_SM, &initialValue), "nvmlDeviceGetClockInfo");
    m_SMFreqSamples.push_back(initialValue);
    CheckError(nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_MEM, &initialValue), "nvmlDeviceGetClockInfo");
    m_MemFreqSamples.push_back(initialValue);

    uint32_t fanSpeed = 0;
    nvmlReturn_t fanResult = nvmlDeviceGetFanSpeed(m_Device, &fanSpeed);
    if (fanResult == NVML_ERROR_NOT_SUPPORTED)
    {
        m_FanSpeedSamples.push_back(-1);
    }
    else
    {
        CheckError(fanResult, "nvmlDeviceGetFanSpeed");
        m_FanSpeedSamples.push_back(static_cast<int32_t>(fanSpeed));
    }

    Timer timer;
    timer.Start();

    while (!m_StopFlag.load())
    {
        const Nanoseconds elapsed = timer.GetCheckpointTime();
        if (elapsed < m_SamplingInterval)
        {
            const Nanoseconds remaining = m_SamplingInterval - elapsed;
            if (remaining > 200'000)
            {
                std::this_thread::sleep_for(std::chrono::nanoseconds(remaining / 2));
            }
            else
            {
                std::this_thread::yield();
            }
            continue;
        }

        timer.Restart();

        uint32_t value = 0;
        CheckError(nvmlDeviceGetPowerUsage(m_Device, &value), "nvmlDeviceGetPowerUsage");
        m_PowerSamples.push_back(value);

        uint32_t temp = 0;
        CheckError(nvmlDeviceGetTemperature(m_Device, NVML_TEMPERATURE_GPU, &temp), "nvmlDeviceGetTemperature");
        m_TempSamples.push_back(temp);

        uint32_t smClk = 0;
        uint32_t memClk = 0;
        CheckError(nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_SM, &smClk), "nvmlDeviceGetClockInfo");
        CheckError(nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_MEM, &memClk), "nvmlDeviceGetClockInfo");
        m_SMFreqSamples.push_back(smClk);
        m_MemFreqSamples.push_back(memClk);

        uint32_t currentFan = 0;
        const nvmlReturn_t currentFanResult = nvmlDeviceGetFanSpeed(m_Device, &currentFan);
        if (currentFanResult == NVML_ERROR_NOT_SUPPORTED)
        {
            m_FanSpeedSamples.push_back(-1);
        }
        else
        {
            CheckError(currentFanResult, "nvmlDeviceGetFanSpeed");
            m_FanSpeedSamples.push_back(static_cast<int32_t>(currentFan));
        }
    }

    timer.Stop();
}

} // namespace ktt

#endif // KTT_POWER_USAGE_NVML
