#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <map>
#include <tuple>
#include <utility>

#include "Common.h"
#include "ConfigurationModel.h"
#include "EnergyTuner.h"

namespace
{

const std::string DurationCounter = "gpu__time_duration.sum";
constexpr double SustainReadingS = 0.05;  // a sustained run reads the temperature and the SM clock this often

void Note(std::string& note, const std::string& text)
{
    note += (note.empty() ? "" : "; ") + text;
}

// Temperature and SM clock: KTT's means over its launches from first on, or (a KTT built without --power-usage has neither)
// the meter's reading after them.
MeterReading LaunchConditions(const std::vector<ktt::ComputationResult>& computations, const size_t first,
    const MeterReading& after)
{
    double temperature = 0.0;
    double clock = 0.0;
    for (size_t i = first; i < computations.size(); ++i)
    {
        temperature += computations[i].HasTemperatureData() ? computations[i].GetTemperature() : 0.0;
        clock += computations[i].HasSMFrequencyData() ? static_cast<double>(computations[i].GetSMFrequency()) : 0.0;
    }
    const double count = static_cast<double>(computations.size() - first);
    MeterReading conditions = after;
    conditions.temperatureC = temperature > 0.0 ? temperature / count : after.temperatureC;
    conditions.smClockMHz = clock > 0.0 ? clock / count : after.smClockMHz;
    return conditions;
}

// Profiling runs until KTT has collected every counter; the counters of the first launch, or none.
CounterValues ProfiledCounters(ktt::Tuner& tuner, const ktt::KernelId kernel, const ktt::KernelConfiguration& configuration,
    ktt::KernelResult& result)
{
    result = tuner.Run(kernel, configuration, {});
    while (result.IsValid() && result.HasRemainingProfilingRuns())
    {
        result = tuner.Run(kernel, configuration, {});
    }

    CounterValues counters;
    if (result.IsValid() && !result.GetResults().empty() && result.GetResults()[0].HasProfilingData())
    {
        for (const auto& counter : result.GetResults()[0].GetProfilingData().GetCounters())
        {
            counters[counter.GetName()] = CounterValue(counter);
        }
    }
    return counters;
}

std::string ConfigurationText(const ktt::KernelConfiguration& configuration)
{
    std::string text;
    for (const auto& pair : configuration.GetPairs())
    {
        text += (text.empty() ? "" : " ") + pair.GetName() + "=" + pair.GetValueString();
    }
    return text;
}

double Seconds(const std::chrono::steady_clock::time_point begin)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

// Forwards a computation's launcher to KTT's interface and records its kernel launches. When profiling, the first launch of
// each definition per call runs with profiling: KTT keeps one profiling instance per definition and configuration.
class LaunchRecorder : public ktt::ComputeInterface
{
public:
    struct Record
    {
        ktt::KernelDefinitionId definition;
        ktt::DimensionVector globalSize;
        ktt::DimensionVector localSize;
    };

    // profile: run the first launch of target with profiling, the launches before it as usual, and skip the ones after it
    LaunchRecorder(ktt::ComputeInterface& inner, const bool profile, const ktt::KernelDefinitionId target = 0) :
        m_Inner(inner),
        m_Profile(profile),
        m_Target(target)
    {}

    std::vector<Record> records;

    void RunKernel(const ktt::KernelDefinitionId id) override
    {
        Run(id, m_Inner.GetCurrentGlobalSize(id), m_Inner.GetCurrentLocalSize(id), false);
    }
    void RunKernel(const ktt::KernelDefinitionId id, const ktt::DimensionVector& globalSize,
        const ktt::DimensionVector& localSize) override
    {
        Run(id, globalSize, localSize, true);
    }
    ktt::ComputeActionId RunKernelAsync(const ktt::KernelDefinitionId id, const ktt::QueueId queue) override
    {
        records.push_back({id, m_Inner.GetCurrentGlobalSize(id), m_Inner.GetCurrentLocalSize(id)});
        return m_Inner.RunKernelAsync(id, queue);
    }
    ktt::ComputeActionId RunKernelAsync(const ktt::KernelDefinitionId id, const ktt::QueueId queue,
        const ktt::DimensionVector& globalSize, const ktt::DimensionVector& localSize) override
    {
        records.push_back({id, globalSize, localSize});
        return m_Inner.RunKernelAsync(id, queue, globalSize, localSize);
    }
    void WaitForComputeAction(const ktt::ComputeActionId id) override { m_Inner.WaitForComputeAction(id); }
    void RunKernelWithProfiling(const ktt::KernelDefinitionId id) override
    {
        records.push_back({id, m_Inner.GetCurrentGlobalSize(id), m_Inner.GetCurrentLocalSize(id)});
        m_Inner.RunKernelWithProfiling(id);
    }
    void RunKernelWithProfiling(const ktt::KernelDefinitionId id, const ktt::DimensionVector& globalSize,
        const ktt::DimensionVector& localSize) override
    {
        records.push_back({id, globalSize, localSize});
        m_Inner.RunKernelWithProfiling(id, globalSize, localSize);
    }
    uint64_t GetRemainingProfilingRuns(const ktt::KernelDefinitionId id) const override { return m_Inner.GetRemainingProfilingRuns(id); }
    uint64_t GetRemainingProfilingRuns() const override { return m_Inner.GetRemainingProfilingRuns(); }
    ktt::QueueId GetDefaultQueue() const override { return m_Inner.GetDefaultQueue(); }
    std::vector<ktt::QueueId> GetAllQueues() const override { return m_Inner.GetAllQueues(); }
    void SynchronizeQueue(const ktt::QueueId queue) override { m_Inner.SynchronizeQueue(queue); }
    void SynchronizeQueues() override { m_Inner.SynchronizeQueues(); }
    void SynchronizeDevice() override { m_Inner.SynchronizeDevice(); }
    const ktt::DimensionVector& GetCurrentGlobalSize(const ktt::KernelDefinitionId id) const override
    {
        return m_Inner.GetCurrentGlobalSize(id);
    }
    const ktt::DimensionVector& GetCurrentLocalSize(const ktt::KernelDefinitionId id) const override
    {
        return m_Inner.GetCurrentLocalSize(id);
    }
    const ktt::KernelConfiguration& GetCurrentConfiguration() const override { return m_Inner.GetCurrentConfiguration(); }
    ktt::KernelRunMode GetRunMode() const override { return m_Inner.GetRunMode(); }
    void ChangeArguments(const ktt::KernelDefinitionId id, const std::vector<ktt::ArgumentId>& arguments) override
    {
        m_Inner.ChangeArguments(id, arguments);
    }
    void SwapArguments(const ktt::KernelDefinitionId id, const ktt::ArgumentId& first, const ktt::ArgumentId& second) override
    {
        m_Inner.SwapArguments(id, first, second);
    }
    void UpdateScalarArgument(const ktt::ArgumentId& id, const void* data) override { m_Inner.UpdateScalarArgument(id, data); }
    void UpdateLocalArgument(const ktt::ArgumentId& id, const size_t dataSize) override { m_Inner.UpdateLocalArgument(id, dataSize); }
    void UploadBuffer(const ktt::ArgumentId& id) override { m_Inner.UploadBuffer(id); }
    ktt::TransferActionId UploadBufferAsync(const ktt::ArgumentId& id, const ktt::QueueId queue) override
    {
        return m_Inner.UploadBufferAsync(id, queue);
    }
    void DownloadBuffer(const ktt::ArgumentId& id, void* destination, const size_t dataSize) override
    {
        m_Inner.DownloadBuffer(id, destination, dataSize);
    }
    ktt::TransferActionId DownloadBufferAsync(const ktt::ArgumentId& id, const ktt::QueueId queue, void* destination,
        const size_t dataSize) override
    {
        return m_Inner.DownloadBufferAsync(id, queue, destination, dataSize);
    }
    void UpdateBuffer(const ktt::ArgumentId& id, const void* data, const size_t dataSize) override
    {
        m_Inner.UpdateBuffer(id, data, dataSize);
    }
    ktt::TransferActionId UpdateBufferAsync(const ktt::ArgumentId& id, const ktt::QueueId queue, const void* data,
        const size_t dataSize) override
    {
        return m_Inner.UpdateBufferAsync(id, queue, data, dataSize);
    }
    void CopyBuffer(const ktt::ArgumentId& destination, const ktt::ArgumentId& source, const size_t dataSize) override
    {
        m_Inner.CopyBuffer(destination, source, dataSize);
    }
    ktt::TransferActionId CopyBufferAsync(const ktt::ArgumentId& destination, const ktt::ArgumentId& source,
        const ktt::QueueId queue, const size_t dataSize) override
    {
        return m_Inner.CopyBufferAsync(destination, source, queue, dataSize);
    }
    void WaitForTransferAction(const ktt::TransferActionId id) override { m_Inner.WaitForTransferAction(id); }
    void ResizeBuffer(const ktt::ArgumentId& id, const size_t newDataSize, const bool preserveData) override
    {
        m_Inner.ResizeBuffer(id, newDataSize, preserveData);
    }
    void ClearBuffer(const ktt::ArgumentId& id) override { m_Inner.ClearBuffer(id); }
    bool HasBuffer(const ktt::ArgumentId& id) override { return m_Inner.HasBuffer(id); }
    void GetUnifiedMemoryBufferHandle(const ktt::ArgumentId& id, ktt::UnifiedBufferMemory& memoryHandle) override
    {
        m_Inner.GetUnifiedMemoryBufferHandle(id, memoryHandle);
    }
    bool GetProfiling(const ktt::KernelId id) override { return m_Inner.GetProfiling(id); }

private:
    void Run(const ktt::KernelDefinitionId id, const ktt::DimensionVector& globalSize, const ktt::DimensionVector& localSize,
        const bool explicitSizes)
    {
        if (m_Profile && m_Profiled)
        {
            return;
        }
        records.push_back({id, globalSize, localSize});
        if (m_Profile && id == m_Target)
        {
            explicitSizes ? m_Inner.RunKernelWithProfiling(id, globalSize, localSize) : m_Inner.RunKernelWithProfiling(id);
            m_Profiled = true;
            return;
        }
        explicitSizes ? m_Inner.RunKernel(id, globalSize, localSize) : m_Inner.RunKernel(id);
    }

    ktt::ComputeInterface& m_Inner;
    bool m_Profile;
    ktt::KernelDefinitionId m_Target;
    bool m_Profiled = false;
};

} // namespace

double CounterKernelS(const CounterValues& counters)
{
    const auto duration = counters.find("gpu__time_duration.sum");
    return duration != counters.cend() && duration->second > 0.0 ? duration->second * 1e-9
        : std::numeric_limits<double>::quiet_NaN();
}

double CounterValue(const ktt::KernelProfilingCounter& counter)
{
    switch (counter.GetType())
    {
    case ktt::ProfilingCounterType::Int: return static_cast<double>(counter.GetValueInt());
    case ktt::ProfilingCounterType::Double:
    case ktt::ProfilingCounterType::Percent: return counter.GetValueDouble();
    default: return static_cast<double>(counter.GetValueUint());
    }
}

EnergyTuner::EnergyTuner(ktt::Tuner& tuner, PowerMeter meter) :
    m_Tuner(tuner),
    m_Meter(std::move(meter))
{}

void EnergyTuner::AddKernel(const std::string& name, const ktt::KernelId kernel, const ktt::KernelDefinitionId definition,
    const std::string& compilerOptions)
{
    m_Order.push_back(name);
    m_Kernels[name] = Kernel{kernel, definition, compilerOptions, {}};

    m_Tuner.SetLauncher(kernel, [this, name, definition](ktt::ComputeInterface& interface)
    {
        if (interface.GetProfiling(definition))
        {
            interface.RunKernelWithProfiling(definition);
            return;
        }

        interface.RunKernel(definition);
        if (m_MeasureS > 0.0)
        {
            RunMeasured([&interface, definition]()
            {
                interface.RunKernel(definition);
                return size_t{1};
            }, 1);
            return;
        }

        Timing timing;
        if (m_SustainS > 0.0)
        {
            // a sustained run (2026-12-05): launches for m_SustainS, timed over the second half, so that a free or
            // power-limited GPU has settled at the clock it holds under load
            MeasureWindow window(m_SustainS);
            const auto begin = std::chrono::steady_clock::now();
            double temperature = 0.0;
            double clock = 0.0;
            double readings = 0.0;
            double nextS = 0.0;
            do
            {
                interface.RunKernel(definition);
                window.Launched(Seconds(begin));
                if (m_Meter.now && window.Started() && Seconds(begin) >= nextS)
                {
                    const MeterReading reading = m_Meter.now();
                    temperature += reading.temperatureC;
                    clock += reading.smClockMHz;
                    readings += 1.0;
                    nextS = Seconds(begin) + SustainReadingS;
                }
            }
            while (!window.Done());
            m_SustainLaunches = window.Launches();
            m_SustainFirst = static_cast<size_t>(window.Skipped()) + 1;  // results: the first launch, then the loop's
            if (readings > 0.0)
            {
                timing.now.temperatureC = temperature / readings;
                timing.now.smClockMHz = clock / readings;
            }
        }
        else
        {
            for (uint64_t i = 0; i < TimedLaunches; ++i)
            {
                interface.RunKernel(definition);
            }
            timing.now = m_Meter.now ? m_Meter.now() : MeterReading{};
        }
        m_Kernels.at(name).timings[ConfigurationText(interface.GetCurrentConfiguration())] = std::move(timing);
    });
}

void EnergyTuner::RunMeasured(const std::function<size_t()>& launch, const size_t launchesBefore)
{
    m_Meter.start();
    MeasureWindow window(m_MeasureS, static_cast<bool>(m_Meter.mark));
    size_t results = launchesBefore;
    m_FirstResult = results;
    const auto begin = std::chrono::steady_clock::now();
    do
    {
        results += launch();
        if (window.Launched(Seconds(begin)))
        {
            m_Meter.mark();
            m_FirstResult = results;
        }
    }
    while (!window.Done());

    m_WallS = window.WallS();
    m_Launches = window.Launches();
    m_Reading = m_Meter.stop();
}

void EnergyTuner::AddComputation(const std::string& name, const ktt::KernelId kernel,
    const std::vector<ktt::KernelDefinitionId>& definitions, ktt::KernelLauncher launcher, const std::string& compilerOptions)
{
    if (definitions.empty() || !launcher)
    {
        throw std::runtime_error("EnergyTuner::AddComputation needs the computation's definitions and launcher");
    }
    m_Order.push_back(name);
    m_Kernels[name] = Kernel{kernel, definitions.front(), compilerOptions, {}, definitions, std::move(launcher)};
    m_Kernels[name].profileTarget = definitions.front();
    m_Tuner.SetProfiledDefinitions(kernel, {definitions.front()});

    m_Tuner.SetLauncher(kernel, [this, name](ktt::ComputeInterface& interface)
    {
        Kernel& k = m_Kernels.at(name);
        const auto call = [&k, &interface](const bool profile)
        {
            LaunchRecorder recorder(interface, profile, k.profileTarget);
            const auto begin = std::chrono::steady_clock::now();
            k.launcher(recorder);
            Timing timing{Seconds(begin), {}, {}};
            for (const auto& r : recorder.records)
            {
                timing.launches.push_back({r.definition, r.globalSize, r.localSize});
            }
            return timing;
        };

        if (interface.GetProfiling(k.profileTarget))
        {
            call(true);
            return;
        }
        if (!(m_MeasureS > 0.0))
        {
            call(false);
            Timing timed{0.0, {}, {}};
            for (uint64_t i = 0; i < TimedLaunches; ++i)
            {
                Timing one = call(false);
                timed.wallS += one.wallS / static_cast<double>(TimedLaunches);
                timed.launches = std::move(one.launches);
            }
            timed.now = m_Meter.now ? m_Meter.now() : MeterReading{};
            k.timings[ConfigurationText(interface.GetCurrentConfiguration())] = std::move(timed);
            return;
        }

        // a warm-up computation first, as in the timing pass: the first one after KTT has set up the buffers takes longer
        // (2026-12-16: 80-300 ms on the RTX 4060 Ti server, which a 1 s measurement charged to the computation)
        const size_t warmup = call(false).launches.size();
        RunMeasured([&call]() { return call(false).launches.size(); }, warmup);
    });
}

bool EnergyTuner::IsComputation(const std::string& name) const
{
    const auto found = m_Kernels.find(name);
    return found != m_Kernels.cend() && static_cast<bool>(found->second.launcher);
}

// A row from KTT's timing of one configuration (the launcher's first launch is a warm-up and not counted).
TunedConfiguration EnergyTuner::TimedRow(const std::string& name, const ktt::KernelResult& result,
    const std::map<std::string, Timing>& timings)
{
    TunedConfiguration row;
    row.kernel = name;
    row.kttConfiguration = result.GetConfiguration();
    row.configuration = ConfigurationText(result.GetConfiguration());

    const auto& computations = result.GetResults();
    if (!result.IsValid() || computations.size() < 2)
    {
        Note(row.note, "run failed");
        return row;
    }

    double ns = 0.0;
    for (size_t i = 1; i < computations.size(); ++i)
    {
        ns += static_cast<double>(computations[i].GetDuration());
    }
    row.kernelS = ns * 1e-9 / static_cast<double>(computations.size() - 1);
    row.kttKernelS = row.kernelS;

    const auto timing = timings.find(row.configuration);
    const MeterReading conditions = LaunchConditions(computations, 1, timing != timings.cend() ? timing->second.now : MeterReading{});
    row.temperatureC = conditions.temperatureC;
    row.smClockMHz = conditions.smClockMHz;
    return row;
}

// A computation's row from KTT's timing: the launches of its last timed call by definition (in the order of their first
// launch), the host's wall time per computation, and the mean temperature and SM clock.
TunedConfiguration EnergyTuner::ComputationRow(const std::string& name, const ktt::KernelResult& result,
    const std::map<std::string, Timing>& timings)
{
    TunedConfiguration row;
    row.kernel = name;
    row.kttConfiguration = result.GetConfiguration();
    row.configuration = ConfigurationText(result.GetConfiguration());
    const auto& computations = result.GetResults();
    const auto timing = timings.find(row.configuration);

    if (!result.IsValid() || timing == timings.cend() || timing->second.launches.empty()
        || computations.size() < timing->second.launches.size())
    {
        Note(row.note, "run failed");
        return row;
    }

    const auto& launches = timing->second.launches;
    const size_t first = computations.size() - launches.size();
    std::vector<ktt::KernelDefinitionId> order;
    for (size_t i = 0; i < launches.size(); ++i)
    {
        const auto at = std::find(order.cbegin(), order.cend(), launches[i].definition);
        const double seconds = static_cast<double>(computations[first + i].GetDuration()) * 1e-9;
        if (at == order.cend())
        {
            order.push_back(launches[i].definition);
            row.launchDefinitions.push_back(launches[i].definition);
            row.launches.push_back({computations[first + i].GetKernelFunction(), 1.0, {}, seconds});
            continue;
        }
        const size_t index = static_cast<size_t>(at - order.cbegin());
        const auto earlier = std::find_if(launches.cbegin(), launches.cend(), [&](const Launch& l) { return l.definition == *at; });
        if (!(earlier->globalSize == launches[i].globalSize) || !(earlier->localSize == launches[i].localSize))
        {
            Note(row.note, "launches of " + row.launches[index].name + " with different sizes: KTT profiles one instance per "
                "definition, so this computation is not priced");
            row.launches.clear();
            row.launchDefinitions.clear();
            return row;
        }
        ComputationLaunch& launch = row.launches[index];
        launch.kernelS = (launch.kernelS * launch.count + seconds) / (launch.count + 1.0);
        launch.count += 1.0;
    }

    const MeterReading conditions = LaunchConditions(computations, 0, timing->second.now);
    row.temperatureC = conditions.temperatureC;
    row.smClockMHz = conditions.smClockMHz;
    row.computationWallS = timing->second.wallS;
    row.kernelS = 0.0;
    for (const auto& launch : row.launches)
    {
        row.kernelS += launch.count * launch.kernelS;
    }
    row.kttKernelS = row.kernelS;
    return row;
}

// Profiling runs of one computation, one definition at a time (KTT profiles one definition per kernel run), until KTT has
// every counter: the counters and time of each definition's first launch.
void EnergyTuner::ComputationCounters(Kernel& kernel, TunedConfiguration& row, std::vector<ktt::KernelResult>& profiled)
{
    size_t found = 0;
    for (size_t index = 0; index < row.launches.size() && index < row.launchDefinitions.size(); ++index)
    {
        ComputationLaunch& launch = row.launches[index];
        kernel.profileTarget = row.launchDefinitions[index];
        m_Tuner.SetProfiledDefinitions(kernel.kernel, {kernel.profileTarget});

        ktt::KernelResult result = m_Tuner.Run(kernel.kernel, row.kttConfiguration, {});
        while (result.IsValid() && result.HasRemainingProfilingRuns())
        {
            result = m_Tuner.Run(kernel.kernel, row.kttConfiguration, {});
        }
        if (!result.IsValid())
        {
            continue;
        }

        for (const auto& computation : result.GetResults())
        {
            if (computation.GetKernelFunction() == launch.name && computation.HasProfilingData())
            {
                launch.counters.clear();
                for (const auto& counter : computation.GetProfilingData().GetCounters())
                {
                    launch.counters[counter.GetName()] = CounterValue(counter);
                }
                if (CounterKernelS(launch.counters) > 0.0)
                {
                    launch.kernelS = CounterKernelS(launch.counters);
                }
                ++found;
                profiled.push_back(result);
                break;
            }
        }
    }
    kernel.profileTarget = kernel.definitions.front();
    m_Tuner.SetProfiledDefinitions(kernel.kernel, {kernel.profileTarget});

    if (found != row.launches.size())
    {
        Note(row.note, "no counters for " + std::to_string(row.launches.size() - found) + " of its kernels");
        for (auto& launch : row.launches)
        {
            launch.counters.clear();
        }
        return;
    }
    row.kernelS = 0.0;
    for (const auto& launch : row.launches)
    {
        row.kernelS += launch.count * launch.kernelS;
    }
}

void EnergyTuner::TimeConfigurations(const std::string& name, const uint64_t count)
{
    Kernel& kernel = m_Kernels.at(name);
    m_MeasureS = 0.0;
    m_Tuner.SetCompilerOptions(kernel.compilerOptions);
    kernel.timed = m_Tuner.Tune(kernel.kernel, std::make_unique<ktt::ConfigurationCount>(count));
    kernel.passTimings = kernel.timings;
    m_Tuner.SetCompilerOptions("");
}

void EnergyTuner::TimeConfigurations(const std::string& name, const std::vector<ktt::KernelConfiguration>& configurations)
{
    Kernel& kernel = m_Kernels.at(name);
    m_MeasureS = 0.0;
    m_Tuner.SetCompilerOptions(kernel.compilerOptions);
    for (const auto& configuration : configurations)
    {
        kernel.timed.push_back(m_Tuner.Run(kernel.kernel, configuration, {}));
    }
    kernel.passTimings = kernel.timings;
    m_Tuner.SetCompilerOptions("");
}

double EnergyTuner::FastestKttS(const std::string& name) const
{
    double fastest = std::numeric_limits<double>::quiet_NaN();
    for (const auto& result : m_Kernels.at(name).timed)
    {
        for (size_t i = 1; i < result.GetResults().size(); ++i)
        {
            fastest = std::fmin(fastest, static_cast<double>(result.GetResults()[i].GetDuration()) * 1e-9);
        }
    }
    return fastest;
}

std::vector<TunedConfiguration> EnergyTuner::CollectCounters(const std::vector<std::string>& counterNames,
    const std::string& resultPrefix, const CounterPruning& pruning)
{
    m_Tuner.SetProfiling(true);
    if (!m_Tuner.GetProfiling())
    {
        throw std::runtime_error("profiling could not be enabled (build KTT with --profiling=cupti)");
    }

    m_Tuner.SetProfilingCounters(counterNames);
    const bool prune = pruning.model != nullptr && pruning.objective != EnergyObjective::Time && pruning.margin >= 0.0;
    std::vector<TunedConfiguration> rows;

    for (const auto& name : m_Order)
    {
        Kernel& kernel = m_Kernels.at(name);
        m_Tuner.SetCompilerOptions(kernel.compilerOptions);
        std::vector<ktt::KernelResult> profiled;
        std::vector<size_t> timed;

        const bool computation = static_cast<bool>(kernel.launcher);
        for (const auto& result : kernel.timed)
        {
            TunedConfiguration row = computation ? ComputationRow(name, result, kernel.passTimings)
                : TimedRow(name, result, kernel.passTimings);
            if (!std::isnan(row.kernelS) && (!computation || !row.launches.empty()))
            {
                timed.push_back(rows.size());
            }
            rows.push_back(std::move(row));
        }

        // --tune-clocks: the same configurations timed at the other clocks, by configuration
        std::map<std::string, std::vector<const TunedConfiguration*>> others;
        if (pruning.otherClocks != nullptr)
        {
            for (const auto& other : *pruning.otherClocks)
            {
                if (other.kernel == name && other.kernelS > 0.0)
                {
                    others[other.configuration].push_back(&other);
                }
            }
        }

        // the time each bound uses: KTT's launch time (with its overhead) for a kernel, the host's wall time for a computation
        const auto powerTime = [computation](const TunedConfiguration& r) { return computation ? r.computationWallS : r.kttKernelS; };
        // the operating point of a row: its SM clock, memory clock and power limit (0 where the row has none)
        using PointKey = std::tuple<double, double, double>;
        const auto clockKey = [](const TunedConfiguration& r)
        {
            const auto zero = [](const double v) { return std::isnan(v) ? 0.0 : v; };
            return PointKey{zero(r.tuneClockMHz), zero(r.tuneMemoryClockMHz), zero(r.tunePowerLimitW)};
        };
        const auto predict = [&](const TunedConfiguration& at, const TunedConfiguration& counted)
        {
            if (computation)
            {
                std::vector<ComputationLaunch> launches = counted.launches;
                for (auto& launch : launches)
                {
                    const auto same = std::find_if(at.launches.cbegin(), at.launches.cend(),
                        [&launch](const ComputationLaunch& l) { return l.name == launch.name; });
                    if (same != at.launches.cend() && &at != &counted)
                    {
                        launch.kernelS = same->kernelS;
                        launch.counters[DurationCounter] = same->kernelS * 1e9;
                    }
                }
                return pruning.model->PredictComputation(launches, at.computationWallS, at.temperatureC, at.smClockMHz, 0.0,
                    false, name, at.memoryClockMHz, at.tunePowerLimitW);
            }
            CounterValues counters = counted.counters;
            counters[DurationCounter] = at.kernelS * 1e9;
            return pruning.model->Predict(counters, at.kernelS, at.temperatureC, at.smClockMHz, false, name, at.memoryClockMHz,
                at.tunePowerLimitW);
        };

        if (prune)
        {
            std::stable_sort(timed.begin(), timed.end(), [&rows, &powerTime](const size_t a, const size_t b)
                { return powerTime(rows[a]) < powerTime(rows[b]); });
        }

        std::vector<std::pair<double, double>> values;
        std::vector<PointKey> valueClocks;      // the operating point of each value (clockKey)
        std::map<PointKey, double> lowestPower;  // by point: the lowest predicted energy per bound time among the profiled
        size_t counted = 0;
        double coolest = std::numeric_limits<double>::infinity();
        for (const size_t index : timed)
        {
            if (!std::isnan(rows[index].temperatureC))
            {
                coolest = std::min(coolest, rows[index].temperatureC);
            }
        }
        for (const auto& entry : others)
        {
            for (const TunedConfiguration* other : entry.second)
            {
                coolest = std::isnan(other->temperatureC) ? coolest : std::min(coolest, other->temperatureC);
            }
        }

        // guided: log(objective) = log(average power) + known, where known comes from the time
        const bool guided = prune && pruning.guided && pruning.otherClocks == nullptr && timed.size() > pruning.GuidedAfter;
        std::optional<ConfigurationModel> power;
        std::vector<double> known;
        if (guided)
        {
            const double exponent = pruning.objective == EnergyObjective::Energy ? 1.0
                : pruning.objective == EnergyObjective::Edp ? 2.0 : 3.0;
            const double slowest = std::isnan(pruning.maxSlowdown) ? std::numeric_limits<double>::infinity()
                : powerTime(rows[timed.front()]) * (1.0 + pruning.maxSlowdown);
            std::vector<std::vector<std::pair<std::string, std::string>>> configurations;
            for (const size_t index : timed)
            {
                configurations.emplace_back();
                for (const auto& pair : rows[index].kttConfiguration.GetPairs())
                {
                    configurations.back().emplace_back(pair.GetName(), pair.GetValueString());
                }
                const double seconds = powerTime(rows[index]);
                known.push_back(seconds <= slowest ? exponent * std::log(seconds) : std::numeric_limits<double>::infinity());
            }
            power.emplace(ParameterRanks(configurations), pruning.GuidedLength);
        }
        std::vector<char> done(timed.size(), 0);
        const auto next = [&]()
        {
            if (guided && counted >= pruning.GuidedAfter && (pruning.budget == 0 || counted < pruning.budget)
                && power->Observations() < ConfigurationModel::MaxObservations)
            {
                for (size_t i = 0; i < done.size(); ++i)
                {
                    if (done[i] != 0 && !power->IsObserved(i))  // left out by its bound, or no counters
                    {
                        known[i] = std::numeric_limits<double>::infinity();
                    }
                }
                const size_t place = power->Next(known);
                if (place < timed.size())
                {
                    return place;
                }
            }
            return static_cast<size_t>(std::find(done.cbegin(), done.cend(), 0) - done.cbegin());
        };

        const std::vector<const TunedConfiguration*> atNoOtherClock;
        for (size_t step = 0; step < timed.size(); ++step)
        {
            const size_t place = next();
            done[place] = 1;
            TunedConfiguration& row = rows[timed[place]];
            const auto found = others.find(row.configuration);
            const auto& atOthers = found != others.cend() ? found->second : atNoOtherClock;

            if (prune && pruning.budget > 0 && counted >= pruning.budget)
            {
                Note(row.note, "not profiled: beyond --counter-budget " + std::to_string(pruning.budget) + " (pruned)");
                continue;
            }

            if (prune && !values.empty())
            {
                double fastest = values.front().first;
                for (const auto& value : values)
                {
                    fastest = std::min(fastest, value.first);
                }

                // lower bounds of the time: KTT's launch time less its overhead here (a computation: its wall time), the
                // GPU's own duration at the other clocks; the configuration is left out only if every bound is above the best
                std::vector<std::pair<double, const TunedConfiguration*>> bounds{{computation
                    ? pruning.TimeFactor * row.computationWallS : pruning.TimeFactor * row.kttKernelS - pruning.launchOverheadS, &row}};
                for (const TunedConfiguration* other : atOthers)
                {
                    bounds.emplace_back(pruning.TimeFactor * (computation ? other->computationWallS : other->kernelS), other);
                }
                const bool positive = std::all_of(bounds.cbegin(), bounds.cend(), [](const auto& b) { return b.first > 0.0; });
                double lowS = bounds.front().first;
                for (const auto& b : bounds)
                {
                    lowS = std::min(lowS, b.first);
                }

                const double guaranteed = positive ? std::min(fastest, lowS) : 0.0;
                // the best predicted value over all pairs, or (perClock) at one clock
                const auto bestAt = [&](const PointKey& clock)
                {
                    double best = std::numeric_limits<double>::infinity();
                    for (size_t v = 0; v < values.size(); ++v)
                    {
                        if ((!pruning.perClock || valueClocks[v] == clock)
                            && (std::isnan(pruning.maxSlowdown) || values[v].first <= guaranteed * (1.0 + pruning.maxSlowdown)))
                        {
                            best = std::min(best, values[v].second);
                        }
                    }
                    return best;
                };

                if (positive)
                {
                    // left out only if the bound at every clock is above the best (at that clock, with perClock)
                    double ratio = std::numeric_limits<double>::infinity();
                    for (const auto& [boundS, at] : bounds)
                    {
                        const double temperature = std::isnan(at->temperatureC) ? at->temperatureC
                            : std::min(at->temperatureC, coolest);
                        EnergyPrediction bound = pruning.model->Predict({}, boundS, temperature, at->smClockMHz, false, name,
                            at->memoryClockMHz);
                        const auto power = lowestPower.find(clockKey(*at));
                        if (!std::isnan(pruning.powerDrop) && power != lowestPower.cend())
                        {
                            bound.energyJ = std::max(bound.energyJ, power->second * (1.0 - pruning.powerDrop) * powerTime(*at));
                        }
                        bound.kernelS = boundS;
                        const double best = bestAt(clockKey(*at));
                        ratio = std::min(ratio, std::isfinite(best) ? ObjectiveValue(bound, pruning.objective) / best : 0.0);
                    }
                    if (ratio > 1.0 + pruning.margin)
                    {
                        Note(row.note, "not profiled: from its time alone at least "
                            + std::to_string(static_cast<int>(100.0 * (ratio - 1.0))) + " % above the best predicted "
                            + "value" + (atOthers.empty() ? "" : " at every clock") + " (pruned)");
                        continue;
                    }
                }
            }

            bool ok = false;
            if (computation)
            {
                ComputationCounters(kernel, row, profiled);
                ok = !row.launches.empty() && std::all_of(row.launches.cbegin(), row.launches.cend(),
                    [](const ComputationLaunch& l) { return !l.counters.empty(); });
            }
            else
            {
                ktt::KernelResult result;
                row.counters = ProfiledCounters(m_Tuner, kernel.kernel, row.kttConfiguration, result);
                ok = !row.counters.empty();
                if (ok)
                {
                    if (CounterKernelS(row.counters) > 0.0)
                    {
                        row.kernelS = CounterKernelS(row.counters);
                    }
                    profiled.push_back(result);
                }
                else
                {
                    Note(row.note, "no counters");
                }
            }
            counted += ok;

            if (ok && prune)
            {
                try
                {
                    std::vector<const TunedConfiguration*> pairs{&row};
                    pairs.insert(pairs.end(), atOthers.cbegin(), atOthers.cend());
                    for (const TunedConfiguration* at : pairs)
                    {
                        const EnergyPrediction p = predict(*at, row);
                        values.emplace_back(p.kernelS, ObjectiveValue(p, pruning.objective));
                        valueClocks.push_back(clockKey(*at));
                        const double perSecond = p.energyJ / powerTime(*at);
                        if (guided && at == &row)
                        {
                            power->Add(place, perSecond);
                        }
                        auto& lowest = lowestPower.emplace(clockKey(*at), perSecond).first->second;
                        lowest = std::min(lowest, perSecond);
                    }
                }
                catch (const std::exception&)
                {
                }
            }
        }

        if (!resultPrefix.empty())
        {
            m_Tuner.SaveResults(profiled, resultPrefix + "_" + name + "_counters", ktt::OutputFormat::JSON);
        }
    }

    m_Tuner.SetCompilerOptions("");
    m_Tuner.SetProfiling(false);
    return rows;
}

std::vector<TunedConfiguration> EnergyTuner::TimeAtCurrentClock(const std::vector<std::string>& names, const uint64_t fastest)
{
    std::vector<TunedConfiguration> rows;
    m_MeasureS = 0.0;

    for (const auto& name : names)
    {
        Kernel& kernel = m_Kernels.at(name);
        const bool computation = static_cast<bool>(kernel.launcher);
        m_Tuner.SetCompilerOptions(kernel.compilerOptions);
        const size_t first = rows.size();

        // the configurations to run again: all valid ones, or the `fastest` fastest in the timing pass
        std::vector<std::pair<double, const ktt::KernelResult*>> valid;
        for (const auto& result : kernel.timed)
        {
            const TunedConfiguration timed = computation ? ComputationRow(name, result, kernel.passTimings)
                : TimedRow(name, result, kernel.passTimings);
            const double seconds = computation ? timed.computationWallS : timed.kttKernelS;
            if (result.IsValid() && !std::isnan(timed.kernelS))
            {
                valid.emplace_back(std::isnan(seconds) ? std::numeric_limits<double>::infinity() : seconds, &result);
            }
        }
        if (fastest > 0 && valid.size() > fastest)
        {
            std::stable_sort(valid.begin(), valid.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            valid.resize(fastest);
        }
        for (const auto& [seconds, result] : valid)
        {
            m_SustainLaunches = 0;
            const ktt::KernelResult again = m_Tuner.Run(kernel.kernel, result->GetConfiguration(), {});
            TunedConfiguration row = computation ? ComputationRow(name, again, kernel.timings)
                : TimedRow(name, again, kernel.timings);
            if (!computation && m_SustainS > 0.0 && m_SustainLaunches > 0 && !std::isnan(row.kernelS))
            {
                // the clock and KTT's duration per launch of the second half; the first launch's as the burst
                const auto& results = again.GetResults();
                double clock = 0.0;
                double ns = 0.0;
                size_t count = 0;
                for (size_t i = m_SustainFirst; i < results.size(); ++i)
                {
                    clock += results[i].HasSMFrequencyData() ? static_cast<double>(results[i].GetSMFrequency()) : 0.0;
                    ns += static_cast<double>(results[i].GetDuration());
                    ++count;
                }
                if (clock > 0.0 && count > 0)
                {
                    row.smClockMHz = clock / static_cast<double>(count);
                }
                if (count > 0 && !results.empty())
                {
                    row.sustainKttS = ns * 1e-9 / static_cast<double>(count);
                    row.burstKttS = static_cast<double>(results.front().GetDuration()) * 1e-9;
                    row.windowTime = true;
                }
            }
            rows.push_back(std::move(row));
        }

        m_Tuner.SetProfiling(true);
        if (!m_Tuner.GetProfiling())
        {
            throw std::runtime_error("profiling could not be enabled (build KTT with --profiling=cupti)");
        }
        m_Tuner.SetProfilingCounters({DurationCounter});

        for (size_t i = first; i < rows.size(); ++i)
        {
            TunedConfiguration& row = rows[i];
            if (std::isnan(row.kernelS))
            {
                continue;
            }
            if (computation)
            {
                // the GPU's duration of each definition's first launch; the counts come from CollectCounters
                std::vector<ktt::KernelResult> unused;
                if (!row.launches.empty())
                {
                    ComputationCounters(kernel, row, unused);
                }
                continue;
            }
            ktt::KernelResult result;
            const CounterValues counters = ProfiledCounters(m_Tuner, kernel.kernel, row.kttConfiguration, result);
            if (CounterKernelS(counters) > 0.0)
            {
                row.counters[DurationCounter] = counters.at(DurationCounter);
                row.kernelS = CounterKernelS(counters);
            }
            else
            {
                Note(row.note, "no duration counter: KTT's launch time, which includes its NVML hook");
            }
            if (row.windowTime)
            {
                const double burstS = row.kernelS;
                row.kernelS = WindowKernelS(row.sustainKttS, row.burstKttS, burstS);
                if (burstS > 0.0 && std::abs(row.kernelS / burstS - 1.0) > ClockTolerance)
                {
                    Note(row.note, "sustained time " + std::to_string(std::lround(100.0 * (row.kernelS / burstS - 1.0)))
                        + " % against a short burst");
                }
            }
        }
        m_Tuner.SetProfiling(false);
    }

    m_Tuner.SetCompilerOptions("");
    return rows;
}

void EnergyTuner::MeasurePower(TunedConfiguration& row, const double seconds)
{
    if (!m_Meter.start || !m_Meter.stop)
    {
        throw std::runtime_error("EnergyTuner::MeasurePower needs a power meter");
    }

    const Kernel& kernel = m_Kernels.at(row.kernel);
    m_MeasureS = seconds;
    m_Reading.reset();
    m_Tuner.SetCompilerOptions(kernel.compilerOptions);
    const ktt::KernelResult result = m_Tuner.Run(kernel.kernel, row.kttConfiguration, {});
    m_Tuner.SetCompilerOptions("");
    m_MeasureS = 0.0;
    const auto& computations = result.GetResults();

    if (!result.IsValid() || !m_Reading.has_value() || computations.size() <= m_FirstResult)
    {
        Note(row.note, "power measurement failed");
        return;
    }

    // KTT's durations in the measured part, where the power and the wall time come from
    double ns = 0.0;
    for (size_t i = m_FirstResult; i < computations.size(); ++i)
    {
        ns += static_cast<double>(computations[i].GetDuration());
    }

    if (kernel.launcher)
    {
        // a computation: its energy is the power times the wall time of one computation, gaps and copies included
        row.measuredS = m_WallS;
        row.measuredKttS = ns * 1e-9 / static_cast<double>(m_Launches);
        row.measuredWallS = row.measuredS;
        row.measuredPowerW = m_Reading->powerW;
        row.measuredTemperatureC = m_Reading->temperatureC;
        row.measuredSmClockMHz = m_Reading->smClockMHz;
        row.busy = row.kernelS > 0.0 ? row.kernelS / row.measuredS : std::numeric_limits<double>::quiet_NaN();
        row.measuredJ = row.measuredPowerW * row.measuredS;
        return;
    }

    row.measuredKttS = ns * 1e-9 / static_cast<double>(computations.size() - m_FirstResult);
    const double burstS = CounterKernelS(row.counters) > 0.0 ? CounterKernelS(row.counters) : row.measuredKttS;
    row.measuredPowerW = m_Reading->powerW;
    row.measuredTemperatureC = m_Reading->temperatureC;
    row.measuredSmClockMHz = m_Reading->smClockMHz;
    // 2026-12-05: the counter time is a short burst; on a GPU without a clock lock, when the window ran at another SM
    // clock (a power limit), or the row was timed in a sustained run, the kernel's time is the window's own
    // (WindowKernelS, from KTT's durations there). At a held lock the burst time stays, as the model was calibrated.
    row.measuredS = burstS;
    if (row.windowTime || m_ClockFree || ClockMoved(row.smClockMHz, row.measuredSmClockMHz))
    {
        const double kttBurstS = row.windowTime ? row.burstKttS : row.kttKernelS;
        row.measuredS = WindowKernelS(row.measuredKttS, kttBurstS, burstS);
        if (burstS > 0.0 && std::abs(row.measuredS / burstS - 1.0) > ClockTolerance)
        {
            Note(row.note, "kernel time from the measurement window (" + std::to_string(std::lround(100.0
                * (row.measuredS / burstS - 1.0))) + " % against the timed burst; SM clock "
                + std::to_string(std::lround(row.measuredSmClockMHz)) + " MHz there, " + std::to_string(std::lround(row.smClockMHz))
                + " MHz when timed)");
        }
    }
    if (row.measuredS > (1.0 + ClockTolerance) * m_WallS)
    {
        Note(row.note, "the profiled launch took " + std::to_string(std::lround(100.0 * (row.measuredS / m_WallS - 1.0)))
            + " % longer than the launches measured; their wall time is used");
    }
    row.measuredS = LaunchKernelS(row.measuredS, m_WallS);
    row.measuredWallS = m_WallS;
    row.busy = row.measuredS / row.measuredWallS;

    if (m_Meter.baselineW)
    {
        const double baseline = m_Meter.baselineW(row.measuredTemperatureC,
            !std::isnan(row.measuredSmClockMHz) ? row.measuredSmClockMHz : row.smClockMHz);
        row.measuredJ = baseline * row.measuredS + (row.measuredPowerW - baseline) * row.measuredWallS
            + m_Meter.gapBelowBaselineW * (row.measuredWallS - row.measuredS);
    }
    else
    {
        row.measuredJ = row.measuredPowerW * row.measuredWallS;
    }

    if (row.busy < 0.95)
    {
        Note(row.note, "kernel busy " + std::to_string(static_cast<int>(100.0 * row.busy + 0.5)) + " % of the wall time");
    }
}
