// Direct NVML telemetry: PCI bus matching, clock locking, background power/clock/temperature/buffer sampling, and board provenance.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nvml.h>
#include <json.hpp>
#include <Ktt.h>

#include "Common.h"

struct ClockReason
{
    unsigned long long bit;
    const char* name;
    bool limiter;
};

struct TraceSample
{
    double timeS = NaN;
    double powerW = NaN;
    double instantPowerW = NaN;
    double averagePowerW = NaN;
    double energyJ = NaN;
    double smClockMHz = NaN;
    double memoryClockMHz = NaN;
    double temperatureC = NaN;
    double fanPct = NaN;
    unsigned long long reasons = 0;
};

struct BufferSample
{
    double timeS = NaN;
    double powerW = NaN;
};

struct TraceSummary
{
    size_t samples = 0;
    double sampledPowerW = NaN;
    double instantPowerW = NaN;
    double averagePowerW = NaN;
    double counterPowerW = NaN;
    double bufferPowerW = NaN;
    size_t bufferSamples = 0;
    double minClockMHz = NaN;
    double maxClockMHz = NaN;
    double meanClockMHz = NaN;
    double meanMemoryClockMHz = NaN;
    double meanTemperatureC = NaN;
    double maxTemperatureC = NaN;
    double meanFanPct = NaN;
    double tailSpreadPct = NaN;
    unsigned long long reasons = 0;
    double limitedMs = NaN;
    std::string limitedBy;
    double windowMs = NaN;  // the measurement window's length (Start to Stop)
};

constexpr size_t MinBufferSamples = 5;
double MeasuredPowerW(const TraceSummary& trace, bool buffer);
std::string DescribeReasons(unsigned long long reasons, bool limitersOnly);

struct DeviceProvenance
{
    std::string driverVersion;
    std::string cudaDriverVersion;
    std::string uuid;
    std::string serial;
    double powerLimitW = NaN;
};

nlohmann::json DescribeBoard(nvmlDevice_t device);
std::string ProfileText(const nlohmann::json& profiles);
std::string ProfileMismatch(const nlohmann::json& model, const nlohmann::json& running);
nlohmann::json DescribeCudaContext();

class NvmlMonitor
{
public:
    explicit NvmlMonitor(ktt::DeviceIndex cudaOrdinal);
    ~NvmlMonitor();

    NvmlMonitor(const NvmlMonitor&) = delete;
    NvmlMonitor& operator=(const NvmlMonitor&) = delete;

    void LockClocks(uint32_t mhz);
    double CurrentSmClockMHz() const;
    void Start(const std::string& label, uint64_t intervalMs);
    // The means of Stop() start here instead of at half of the time since Start (MeasureWindow: the same part as the wall time).
    void Mark();
    TraceSummary Stop(double tailSeconds = 0.0);
    // Temperature (C) and SM clock (MHz) now; NaN where NVML does not give them.
    std::pair<double, double> TemperatureAndSmClock() const;
    bool HasSettled(double warmupS, double tailS, double maxRelative) const;

    void WriteTraces(const std::string& file) const;
    void WriteBufferSamples(const std::string& file) const;

    bool HasSampleBuffer() const { return m_HasSampleBuffer; }
    const std::string& GetBusId() const { return m_BusId; }
    std::optional<unsigned int> GetNvmlIndex() const { return m_NvmlIndex; }
    std::optional<unsigned int> GetGpuCount() const { return m_GpuCount; }
    std::optional<bool> KttReadsSameGpu() const { return m_KttReadsSameGpu; }
    double GetPowerLimitW() const { return m_PowerLimitW; }
    bool HasEnergyCounter() const { return m_HasEnergyCounter; }

    DeviceProvenance GetProvenance() const;
    nlohmann::json GetBoard() const;
    std::vector<double> SupportedMemoryClocks() const;
    std::vector<double> SupportedSmClocks(double memoryMHz) const;

private:
    nvmlDevice_t m_Device{};
    std::string m_BusId;
    std::optional<bool> m_KttReadsSameGpu;
    std::optional<unsigned int> m_NvmlIndex;
    std::optional<unsigned int> m_GpuCount;
    double m_PowerLimitW = NaN;
    bool m_Initialized = false;
    bool m_HasEnergyCounter = false;
    bool m_ClocksLocked = false;
    bool m_HasSampleBuffer = false;
    std::thread m_Thread;
    std::atomic<bool> m_Stop{true};
    std::string m_Label;
    std::vector<TraceSample> m_Samples;
    mutable std::mutex m_SamplesMutex;
    std::vector<double> m_LimitedNsAtStart;
    std::vector<double> m_LimitedNsAtCreation;
    std::vector<std::pair<std::string, TraceSample>> m_AllSamples;
    std::vector<BufferSample> m_Buffer;
    std::vector<std::pair<std::string, BufferSample>> m_AllBuffer;
    unsigned long long m_BufferLastSeenUs = 0;
    double m_MarkS = NaN;
    std::chrono::steady_clock::time_point m_Begin;
    double m_BeginEpochUs = NaN;

    void StopSampling();
    void DrainBuffer();
    TraceSample TakeSample(double timeS) const;
    static TraceSummary Summarize(const std::vector<TraceSample>& samples, double fromS, double tailSeconds);
};
