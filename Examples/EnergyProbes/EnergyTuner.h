// Standalone two-pass KTT energy tuner wrapper: timing pass, pruned CUPTI counter pass, and optional NVML power measurement.
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <Ktt.h>

#include "Common.h"
#include "EnergyModel.h"

double CounterValue(const ktt::KernelProfilingCounter& counter);
double CounterKernelS(const CounterValues& counters);

struct MeterReading
{
    double powerW = std::numeric_limits<double>::quiet_NaN();
    double temperatureC = std::numeric_limits<double>::quiet_NaN();
    double smClockMHz = std::numeric_limits<double>::quiet_NaN();
};

struct PowerMeter
{
    std::function<void()> start;
    std::function<MeterReading()> stop;  // the means from mark (without mark: from start) to now
    std::function<double(double temperatureC, double smClockMHz)> baselineW = {};
    double gapBelowBaselineW = 0.0;
    // The measured part of the run starts now (MeasureWindow): stop's means must leave out what came before. A meter
    // without it is taken to average over the whole run, and the wall time then covers the whole run too.
    std::function<void()> mark = {};
    // Temperature and SM clock at this moment, for the timing pass of a KTT built without --power-usage (recommended: KTT's
    // own readings cost every launch a round of NVML calls, which hides the time of short kernels).
    std::function<MeterReading()> now = {};
};

struct TunedConfiguration
{
    std::string kernel;
    std::string configuration;
    ktt::KernelConfiguration kttConfiguration;
    double kernelS = std::numeric_limits<double>::quiet_NaN();
    double kttKernelS = std::numeric_limits<double>::quiet_NaN();
    double temperatureC = std::numeric_limits<double>::quiet_NaN();
    double smClockMHz = std::numeric_limits<double>::quiet_NaN();
    double tuneClockMHz = std::numeric_limits<double>::quiet_NaN();  // --tune-clocks: the clock set for this row
    double memoryClockMHz = std::numeric_limits<double>::quiet_NaN();  // NaN: the model's calibration memory clock
    double tuneMemoryClockMHz = std::numeric_limits<double>::quiet_NaN();  // --tune-memory-clocks: the one set
    double tunePowerLimitW = std::numeric_limits<double>::quiet_NaN();     // --tune-power-limits: the one set
    // computations (AddComputation): one entry per kernel definition launched, with the counters and time of one launch;
    // kernelS is then the kernels' time and computationWallS the host's wall time of one computation
    std::vector<ComputationLaunch> launches;
    std::vector<ktt::KernelDefinitionId> launchDefinitions;  // the definition of each entry of launches
    double computationWallS = std::numeric_limits<double>::quiet_NaN();
    CounterValues counters;
    std::string note;
    bool predicted = false;
    EnergyPrediction prediction;
    double measuredPowerW = std::numeric_limits<double>::quiet_NaN();
    double measuredS = std::numeric_limits<double>::quiet_NaN();
    double measuredKttS = std::numeric_limits<double>::quiet_NaN();
    double measuredJ = std::numeric_limits<double>::quiet_NaN();
    double measuredWallS = std::numeric_limits<double>::quiet_NaN();
    double busy = std::numeric_limits<double>::quiet_NaN();
    double measuredTemperatureC = std::numeric_limits<double>::quiet_NaN();
    double measuredSmClockMHz = std::numeric_limits<double>::quiet_NaN();
    // 2026-12-05: timed in a sustained run (a free or power-limited point): kernelS is the run's own time, and the power
    // measurement takes the kernel time from its window too; sustainKttS is that run's KTT duration per launch (second
    // half), burstKttS its first launch's
    bool windowTime = false;
    double sustainKttS = std::numeric_limits<double>::quiet_NaN();
    double burstKttS = std::numeric_limits<double>::quiet_NaN();
    double scaledPredictedJ = std::numeric_limits<double>::quiet_NaN();
    std::string measuredChoice;
    std::string measuredRole;
};

struct CounterPruning
{
    const EnergyModel* model = nullptr;
    EnergyObjective objective = EnergyObjective::Energy;
    double margin = std::numeric_limits<double>::quiet_NaN();
    double maxSlowdown = std::numeric_limits<double>::quiet_NaN();
    // The same configurations timed at other clocks (TimeAtCurrentClock): a configuration is then left out only when
    // its bound at every clock is above the best predicted value over all (configuration, clock) pairs.
    const std::vector<TunedConfiguration>* otherClocks = nullptr;
    // --clock-scope program: compare a bound only with the best predicted value at its own clock, since the program's
    // clock may not be the kernel's best (left out only when above the best at every clock)
    bool perClock = false;
    // --prune power (default): a configuration's bound is also the lowest average power seen so far at its clock (predicted
    // energy per launch time among the profiled), less powerDrop, times its time; NaN keeps the baseline bound alone
    double powerDrop = std::numeric_limits<double>::quiet_NaN();
    // --counter-budget: profile at most this many configurations per kernel (0: no limit; the command line's default is 50)
    uint64_t budget = 0;
    // What KTT's launch time may carry on top of the kernel's: twice its time for an empty kernel (EnergyTuner::FastestKttS),
    // or this default where it is not known
    double launchOverheadS = 1.5e-3;
    static constexpr double MinLaunchOverheadS = 0.1e-3;
    static constexpr double TimeFactor = 0.85;
    // Which configurations get the budget: the fastest, or (guided, the command line's default) the GuidedAfter fastest and
    // then always the one with the largest expected improvement of the objective. Its time is known; its average power is
    // learned from the ones profiled. Only without otherClocks: there the fastest were timed at the other clocks.
    bool guided = false;
    static constexpr size_t GuidedAfter = 10;
    static constexpr double GuidedLength = 2.0;  // ConfigurationModel's correlation length
};

class EnergyTuner
{
public:
    static constexpr uint64_t TimedLaunches = 3;

    explicit EnergyTuner(ktt::Tuner& tuner, PowerMeter meter = {});

    void AddKernel(const std::string& name, ktt::KernelId kernel, ktt::KernelDefinitionId definition,
        const std::string& compilerOptions = "");

    // A whole computation: a KTT kernel (composite or not) with its own launcher, which may launch several definitions
    // and move data. The tuner wraps the launcher: it times whole computations, profiles the first launch of each
    // definition (KTT profiles one definition per run and one instance per definition, so each definition gets its own
    // profiling runs, in which the launches after it are skipped; repeated launches of one definition must have the same
    // sizes, and their counts are multiplied), and measures power over whole computations.
    void AddComputation(const std::string& name, ktt::KernelId kernel, const std::vector<ktt::KernelDefinitionId>& definitions,
        ktt::KernelLauncher launcher, const std::string& compilerOptions = "");
    bool IsComputation(const std::string& name) const;
    void TimeConfigurations(const std::string& name, uint64_t count);
    void TimeConfigurations(const std::string& name, const std::vector<ktt::KernelConfiguration>& configurations);

    // KTT's shortest launch time of a kernel in the timing pass (NaN: none). For an empty kernel this is what KTT adds to
    // every launch time: about 0.01 ms, or a round of NVML calls (0.7-7 ms) in a KTT built with --power-usage.
    double FastestKttS(const std::string& name) const;

    std::vector<TunedConfiguration> CollectCounters(const std::vector<std::string>& counterNames,
        const std::string& resultPrefix = "", const CounterPruning& pruning = {});

    // The configurations of the timing pass again at the GPU's current clock, for the kernels named: KTT's timing for
    // the temperature and the SM clock, then a profiling pass with the GPU's duration counter only for the time (KTT's
    // launch time includes its NVML hook). The rows carry only that counter; their counts come from CollectCounters.
    // fastest > 0: only that many configurations per kernel, the fastest in the timing pass (with a counter budget, the
    // others get no counters anyway).
    std::vector<TunedConfiguration> TimeAtCurrentClock(const std::vector<std::string>& names, uint64_t fastest = 0);

    void SetGapBelowBaselineW(const double watts) { m_Meter.gapBelowBaselineW = watts; }
    // the GPU runs without a clock lock: every power measurement takes the kernel time from its window (WindowKernelS)
    void SetClockFree(const bool free) { m_ClockFree = free; }
    // TimeAtCurrentClock: run each configuration for this long and time the second half (0: the short burst)
    void SetSustainS(const double seconds) { m_SustainS = seconds; }

    void MeasurePower(TunedConfiguration& row, double seconds);

private:
    struct Launch
    {
        ktt::KernelDefinitionId definition;
        ktt::DimensionVector globalSize;
        ktt::DimensionVector localSize;
    };

    struct Timing
    {
        double wallS = std::numeric_limits<double>::quiet_NaN();
        std::vector<Launch> launches;
        MeterReading now;  // PowerMeter::now after the timed launches
    };

    struct Kernel
    {
        ktt::KernelId kernel;
        ktt::KernelDefinitionId definition;
        std::string compilerOptions;
        std::vector<ktt::KernelResult> timed;
        std::vector<ktt::KernelDefinitionId> definitions = {};
        ktt::KernelLauncher launcher = {};
        std::map<std::string, Timing> timings = {};      // the last timing, by configuration
        std::map<std::string, Timing> passTimings = {};  // the same from the timing pass (TimeConfigurations)
        ktt::KernelDefinitionId profileTarget = 0;       // the one definition KTT profiles in a computation's run
    };

    static TunedConfiguration TimedRow(const std::string& name, const ktt::KernelResult& result,
        const std::map<std::string, Timing>& timings);
    static TunedConfiguration ComputationRow(const std::string& name, const ktt::KernelResult& result,
        const std::map<std::string, Timing>& timings);
    // Back-to-back launches for m_MeasureS with the power meter on; launch returns the number of kernels it launched.
    void RunMeasured(const std::function<size_t()>& launch, size_t launchesBefore);
    void ComputationCounters(Kernel& kernel, TunedConfiguration& row, std::vector<ktt::KernelResult>& profiled);

    ktt::Tuner& m_Tuner;
    PowerMeter m_Meter;
    std::vector<std::string> m_Order;
    std::map<std::string, Kernel> m_Kernels;
    double m_MeasureS = 0.0;
    std::optional<MeterReading> m_Reading;
    double m_WallS = 0.0;              // the measured part: wall time per launch, launches, index of its first KTT result
    uint64_t m_Launches = 0;
    size_t m_FirstResult = 0;
    bool m_ClockFree = false;
    double m_SustainS = 0.0;
    uint64_t m_SustainLaunches = 0;    // the sustained run's second half: launches, first result index
    size_t m_SustainFirst = 0;
};
