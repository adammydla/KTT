// EnergyProbes CLI entrypoint and probe-calibration runner.
#include <iostream>
#include <stdexcept>

#include "Analysis.h"
#include "CounterTable.h"
#include "GpuSession.h"
#include "Hardware.h"
#include "Modes.h"
#include "Options.h"
#include "ProbeKernels.h"
#include "ProbePlan.h"
#include "Rows.h"

namespace
{

Hardware HardwareFromFile(const Options& options, const std::string& mode)
{
    if (options.mt4gFile.empty())
    {
        throw std::runtime_error(mode + " needs --mt4g");
    }
    Hardware hardware;
    ApplyOverrides(hardware, options);
    return hardware;
}

int AnalyzeRun(const Options& options)
{
    const Hardware hardware = HardwareFromFile(options, "--analyze");
    std::vector<Row> rows = ReadCsv(options.analyzePrefix + ".csv");
    ReportProbeRun(rows, FitBaseline(rows), hardware, options, nullptr);
    return 0;
}

int DryRun(const Options& options)
{
    const Hardware hardware = HardwareFromFile(options, "--dry-run");
    const Footprints footprints = ChooseFootprints(hardware, options);
    DescribeSetup(hardware, options, footprints, ProbeGroups(options, hardware, footprints));
    return 0;
}

} // namespace

int RunProbes(const Options& options)
{
    GpuSession session(options);
    const std::vector<ProbeGroup> groups = ProbeGroups(options, session.GetHardware(), session.GetFootprints());
    DescribeSetup(session.GetHardware(), options, session.GetFootprints(), groups);
    session.OpenMonitor();

    ktt::Tuner& tuner = session.GetTuner();
    const BaselineKernels baseline = AddBaselineKernels(tuner, options, session.GetBlocks(),
        session.GetHardware().multiprocessors);
    const ProbeSet probes(tuner, options, session.GetFootprints(), baseline, session.GetHardware().multiprocessors);

    const ktt::KernelId warmup = session.CreateKernel("warmup", baseline.spin, Configure{}, false, baseline.counts);
    std::vector<ktt::KernelId> kernels;

    for (const ProbeGroup& group : groups)
    {
        const ktt::KernelId kernel = session.CreateKernel(group.name, probes.Definition(group.kernel),
            probes.Settings(group.kernel), group.placement, baseline.counts);
        std::vector<std::string> names;

        for (const auto& [name, values] : group.parameters)
        {
            tuner.AddParameter(kernel, name, values);
            names.push_back(name);
        }
        tuner.AddParameter(kernel, "DUTY", group.duties);
        if (group.allowed)
        {
            tuner.AddConstraint(kernel, names, group.allowed);
        }
        kernels.push_back(kernel);
    }

    if (options.ncuPass)
    {
        for (size_t i = 0; i < groups.size(); ++i)
        {
            session.Run(kernels[i], groups[i].name, groups[i].probe, "", "");
        }
        WriteCsv(session.GetRows(), options.outputPrefix + ".csv");
        std::cout << "\nWrote " << options.outputPrefix << ".csv: " << session.GetRows().size() << " probe rows, one launch "
            << "each, without counters (tools/ncu_counters.py adds Nsight Compute's)\n";
        return 0;
    }

    SleepBaselines sleeps(session, baseline.sleep, baseline.counts, 1 + groups.size());
    if (options.profile)
    {
        try
        {
            tuner.SetProfiling(true);
            tuner.SetProfilingCounters(ModelCounters(options.counterTable, session.GetHardware().ComputeCapability()));
        }
        catch (const ktt::KttException& error)
        {
            std::cerr << "Profiling could not be enabled (build KTT with --profiling=cupti): " << error.what() << "\n";
            return 1;
        }
    }

    session.MeasureIdle("idle-start");
    session.WarmUp(warmup);
    sleeps.RunNext();

    for (size_t i = 0; i < groups.size(); ++i)
    {
        session.Run(kernels[i], groups[i].name, groups[i].probe, "", "");
        sleeps.RunNext();
    }

    session.MeasureIdle("idle-end");
    session.WriteTrace();

    std::vector<Row>& rows = session.GetRows();
    const BaselineModel model = FitBaseline(rows);
    if (model.runs == 0)
    {
        WriteCsv(rows, options.outputPrefix + ".csv");
        std::cout << "\nNo power data was collected: the NVML monitor is off or cannot read this GPU's power (see the "
            << "warnings above). Without the monitor, KTT must be built with --power-usage.\n";
        return 1;
    }

    ReportProbeRun(rows, model, session.GetHardware(), options, session.GetMonitor());
    return 0;
}

int main(int argc, char** argv)
{
    Options options;
    try
    {
        options = ParseOptions(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << "\n";
        PrintUsage();
        return 1;
    }

    try
    {
        if (!options.analyzePrefix.empty())
        {
            return AnalyzeRun(options);
        }
        if (!options.predictCsv.empty())
        {
            return RunPredict(options);
        }
        if (!options.tune.empty())
        {
            return RunTune(options);
        }
        if (!options.recountCsv.empty())
        {
            return RunRecount(options);
        }
        if (options.dryRun)
        {
            return DryRun(options);
        }
        return options.validate.empty() ? RunProbes(options) : RunValidation(options);
    }
    catch (const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
