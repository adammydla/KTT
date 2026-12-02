// Direct NVML access, independent of KTT's own power measurement: finds the GPU by PCI bus id, locks its clock on request,
// records a trace of power, energy counter, clocks, temperature and clock-limiter reasons for every configuration, and
// summarizes it.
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

// Bits of nvmlDeviceGetCurrentClocksEventReasons (formerly ...ThrottleReasons, same bits). Limiters lower the clock.
struct ClockReason
{
    unsigned long long bit;
    const char* name;
    bool limiter;
};

struct TraceSample
{
    double timeS = NaN;
    double powerW = NaN;        // nvmlDeviceGetPowerUsage, which KTT uses too
    double instantPowerW = NaN; // field NVML_FI_DEV_POWER_INSTANT
    double averagePowerW = NaN; // field NVML_FI_DEV_POWER_AVERAGE (1 s average, Ampere and newer)
    double energyJ = NaN;
    double smClockMHz = NaN;
    double memoryClockMHz = NaN;
    double temperatureC = NaN;
    double fanPct = NaN;        // nvmlDeviceGetFanSpeed: intended fan speed, % of the maximum (the fans draw board power)
    unsigned long long reasons = 0;
};

// One sample of NVML's power sample buffer (nvmlDeviceGetSamples, NVML_TOTAL_POWER_SAMPLES): on an RTX 3090 a new value
// about every 20 ms under load, where nvmlDeviceGetPowerUsage is a 1-s mean the driver updates every 0.5 s (2026-11-30).
struct BufferSample
{
    double timeS = NaN;  // from Start(), by the sample's own timestamp
    double powerW = NaN;
};

// Statistics over the second half of one configuration's trace (the first half contains the warm-up of the reading).
struct TraceSummary
{
    size_t samples = 0;
    double sampledPowerW = NaN;
    double instantPowerW = NaN;
    double averagePowerW = NaN;
    double counterPowerW = NaN;
    // The mean of NVML's buffer samples over the second half of the measurement (by their timestamps), and their number;
    // NaN and 0 where the GPU keeps no buffer.
    double bufferPowerW = NaN;
    size_t bufferSamples = 0;
    double minClockMHz = NaN;
    double maxClockMHz = NaN;
    double meanClockMHz = NaN;
    double meanMemoryClockMHz = NaN;
    double meanTemperatureC = NaN;
    double maxTemperatureC = NaN;
    double meanFanPct = NaN;
    // Largest deviation of the sampled power from its mean over the last tailSeconds of Stop(), in % (KTT's precise
    // measurement stops once its own samples of the same reading stay within --max-power-diff over --min-time-ms).
    double tailSpreadPct = NaN;
    unsigned long long reasons = 0;
    // Time NVML's clock policies were active during the configuration, from its cumulative counters per reason (read at
    // Start() and Stop(); NEWER_ARCHITECTURES.md section 12), which can catch events shorter than the sampling interval.
    // Not always a lowered clock: on an RTX 3090 at a locked 1200 MHz, the power-cap counter ran for 98 % of the IMMA
    // probe at 192 W while the clock stayed at the lock and the sampled reasons were clear (run Tensor1, 2026-11-16).
    // NaN where the driver does not report them; limitedBy names the reasons with time.
    double limitedMs = NaN;
    std::string limitedBy;
};

// The power of a measurement by --power-reading: with `buffer`, the mean of the buffer samples over its second half if
// there are at least MinBufferSamples of them, else (and without `buffer`) nvmlDeviceGetPowerUsage's mean.
constexpr size_t MinBufferSamples = 5;
double MeasuredPowerW(const TraceSummary& trace, const bool buffer);

// The reasons set in a bit mask of nvmlDeviceGetCurrentClocksThrottleReasons, joined by '+' (only the limiters if asked).
std::string DescribeReasons(const unsigned long long reasons, const bool limitersOnly);

// Talks to NVML directly, independently of KTT's own power measurement.
// What a model file records about the GPU and its software (tools/build_model.py), so that a model can tell when it was
// made on another card or driver. Empty or NaN where NVML does not report it (GeForce cards have no serial number).
struct DeviceProvenance
{
    std::string driverVersion;     // nvmlSystemGetDriverVersion
    std::string cudaDriverVersion; // the CUDA version the driver supports, e.g. 12.9
    std::string uuid;              // nvmlDeviceGetUUID
    std::string serial;            // nvmlDeviceGetSerial
    double powerLimitW = NaN;      // the enforced power limit
};

// The board's settings that change what a power reading means (NEWER_ARCHITECTURES.md sections 4.5, 4.7 and 12): read
// once per run and written to the energy table. Null where the driver or GPU does not report a value.
nlohmann::json DescribeBoard(nvmlDevice_t device);
// The board's enforced workload power profiles as text: "not reported" (null), "none" (empty) or the names.
std::string ProfileText(const nlohmann::json& profiles);
// Empty if a model calibrated under the profiles `model` (from its device record) may run under `running` (the board's):
// equal lists, or either not reported; else a warning that names both.
std::string ProfileMismatch(const nlohmann::json& model, const nlohmann::json& running);

// Settings of the current CUDA context that change what the memory probes measure (NEWER_ARCHITECTURES.md sections 4.4
// and 21): whether the GPU supports compressible memory (the probes' default allocations are not compressible), the L2
// fetch granularity hint and the persisting-L2 set-aside. Null where the driver does not report them.
nlohmann::json DescribeCudaContext();

class NvmlMonitor
{
public:
    explicit NvmlMonitor(const ktt::DeviceIndex cudaOrdinal);

    ~NvmlMonitor();

    NvmlMonitor(const NvmlMonitor&) = delete;
    NvmlMonitor& operator=(const NvmlMonitor&) = delete;

    void LockClocks(const uint32_t mhz);

    void Start(const std::string& label, const uint64_t intervalMs);

    TraceSummary Stop(const double tailSeconds = 0.0);

    // --settle monitor: whether the reading of the running trace has settled (PowerSettled in Common.h, drift from the
    // reading's own 1-s bins). Thread-safe against the sampling thread.
    bool HasSettled(double warmupS, double tailS, double maxRelative) const;

    void WriteTraces(const std::string& file) const;

    // The buffer samples of every measurement (configuration, time_s, power_w); nothing if there are none.
    void WriteBufferSamples(const std::string& file) const;

    // Whether the GPU keeps NVML's power sample buffer (BufferSample).
    bool HasSampleBuffer() const
    {
        return m_HasSampleBuffer;
    }

    const std::string& GetBusId() const
    {
        return m_BusId;
    }

    // Index of this GPU as nvidia-smi shows it.
    std::optional<unsigned int> GetNvmlIndex() const
    {
        return m_NvmlIndex;
    }

    std::optional<unsigned int> GetGpuCount() const
    {
        return m_GpuCount;
    }

    std::optional<bool> KttReadsSameGpu() const
    {
        return m_KttReadsSameGpu;
    }

    DeviceProvenance GetProvenance() const;

    // DescribeBoard() of this GPU, with the clock-limited time per reason since the monitor started.
    nlohmann::json GetBoard() const;

    // NVML's supported memory clocks, and the supported SM clocks at the memory clock `memoryMHz` (empty where NVML does not
    // list them).
    std::vector<double> SupportedMemoryClocks() const;
    std::vector<double> SupportedSmClocks(const double memoryMHz) const;

    double GetPowerLimitW() const
    {
        return m_PowerLimitW;
    }

    bool HasEnergyCounter() const
    {
        return m_HasEnergyCounter;
    }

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
    mutable std::mutex m_SamplesMutex; // the sampling thread appends, HasSettled reads
    std::vector<double> m_LimitedNsAtStart;   // per LimitReasons() entry, at Start()
    std::vector<double> m_LimitedNsAtCreation;
    std::vector<std::pair<std::string, TraceSample>> m_AllSamples;
    // The buffer samples of the running measurement (the sampling thread drains the buffer, then Stop()), the newest
    // timestamp seen (us since the epoch), and the start's steady and system time.
    std::vector<BufferSample> m_Buffer;
    std::vector<std::pair<std::string, BufferSample>> m_AllBuffer;
    unsigned long long m_BufferLastSeenUs = 0;
    std::chrono::steady_clock::time_point m_Begin;
    double m_BeginEpochUs = NaN;

    void StopSampling();

    void DrainBuffer();

    TraceSample TakeSample(const double timeS) const;

    static TraceSummary Summarize(const std::vector<TraceSample>& samples, const double tailSeconds);
};
