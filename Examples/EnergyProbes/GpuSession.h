// GPU measurement session and shared KTT/NVML helpers for probe, validation, recount, and tune runs.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Ktt.h>

#include "EnergyTuner.h"
#include "Hardware.h"
#include "NvmlMonitor.h"
#include "Options.h"
#include "ProbeKernels.h"
#include "Rows.h"

void ConfigureTuner(ktt::Tuner& tuner, ktt::LoggingLevel level);
std::unique_ptr<NvmlMonitor> OpenOptionalMonitor(const Options& options);

// Validates monitor availability and resolves {useSampleBuffer, measureMs} for --validate or --tune-measure.
std::pair<bool, uint64_t> PreparePowerMeasurement(const Options& options, const NvmlMonitor* monitor, bool tuneMeasure,
    const std::string& requiringFlag);

// The monitor as the tuner's PowerMeter: start (a label per measurement), mark, now; stop is the caller's.
PowerMeter MonitorMeter(NvmlMonitor& monitor, std::function<std::string()> label, uint64_t intervalMs);

// Times the empty kernel (added to the tuner here) and prints what KTT adds to every launch time; warns where KTT's NVML
// hook hides the time of short kernels. Returns it in seconds.
double MeasureKttOverhead(ktt::Tuner& tuner, EnergyTuner& energy);

class GpuSession
{
public:
    explicit GpuSession(const Options& options);

    void OpenMonitor();
    ktt::KernelId CreateKernel(const std::string& name, ktt::KernelDefinitionId definition, const Configure& configure,
        bool checkPlacement, ktt::ArgumentId counts);

    void MeasureIdle(const std::string& label);
    void CheckClocks() const;
    void WarmUp(ktt::KernelId kernel);
    void Run(ktt::KernelId kernel, const std::string& label, const std::string& probe, const std::string& operation,
        const std::string& level);
    void WriteTrace() const;

    ktt::Tuner& GetTuner() { return m_Tuner; }
    const Hardware& GetHardware() const { return m_Hardware; }
    const Footprints& GetFootprints() const { return m_Footprints; }
    const NvmlMonitor* GetMonitor() const { return m_Monitor.get(); }
    NvmlMonitor* GetMonitor() { return m_Monitor.get(); }
    uint64_t GetBlocks() const { return static_cast<uint64_t>(m_Hardware.multiprocessors) * m_Options.blocksPerSm; }
    std::vector<Row>& GetRows() { return m_Rows; }

private:
    const Options& m_Options;
    std::vector<Row> m_Rows; // MUST precede m_Tuner so deep-idle reading runs before CUDA context creation
    ktt::Tuner m_Tuner;
    Hardware m_Hardware;
    Footprints m_Footprints;
    std::unique_ptr<NvmlMonitor> m_Monitor; // MUST follow m_Tuner so locked clocks reset before KTT tears down CUDA
    StatsMap m_Stats;
};

class SleepBaselines
{
public:
    SleepBaselines(GpuSession& session, ktt::KernelDefinitionId sleep, ktt::ArgumentId counts, size_t count);
    void RunNext();

private:
    GpuSession& m_Session;
    ktt::KernelDefinitionId m_Sleep;
    ktt::ArgumentId m_Counts;
    std::vector<ktt::KernelId> m_Kernels;
    size_t m_Next = 0;
};
