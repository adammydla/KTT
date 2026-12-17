#include <string>
#include <sstream>
#include <date.h>

#include <Api/KttException.h>
#include <KernelRunner/KernelActivator.h>
#include <KernelRunner/KernelRunner.h>
#include <Output/TimeConfiguration/TimeConfiguration.h>
#include <Utility/Logger/Logger.h>
#include <Utility/Timer/ScopeTimer.h>
#include <Utility/Timer/Timer.h>
#include <Utility/Timer/Timestamp.h>

namespace ktt
{

KernelRunner::KernelRunner(ComputeEngine& engine, KernelArgumentManager& argumentManager) :
    m_ComputeLayer(std::make_unique<ComputeLayer>(engine, argumentManager)),
    m_Validator(std::make_unique<ResultValidator>(*this)),
    m_Engine(engine),
    m_ArgumentManager(argumentManager),
    m_ReadOnlyCacheFlag(true)
    //m_ProfilingFlag(false)
{}

KernelResult KernelRunner::RunKernel(const Kernel& kernel, const KernelConfiguration& configuration, const KernelDimensions& dimensions,
    const KernelRunMode mode, const std::vector<BufferOutputDescriptor>& output, const bool manageBuffers, const bool validate)
{
    m_Engine.EnsureThreadContext();

    if (validate && !m_Validator->HasReferenceResult(kernel))
    {
        m_Validator->ComputeReferenceResult(kernel, mode);
    }

    Nanoseconds dataOverhead = 0;

    if (manageBuffers)
    {
        dataOverhead += RunScopeTimer([this, &kernel]()
        {
            SetupBuffers(kernel);
        });
    }

    if (IsProfilingActive())
        Logger::LogInfo("Profiling kernel " + kernel.GetName() + " with configuration: " + configuration.GetString());
    else
        Logger::LogInfo("Running kernel " + kernel.GetName() + " with configuration: " + configuration.GetString());
    auto launcher = GetKernelLauncher(kernel);
    KernelResult result = RunKernelInternal(kernel, configuration, dimensions, mode, launcher, output);
    if (validate)
    {
        ValidateResult(kernel, result, mode);
    }

    if (manageBuffers)
    {
        dataOverhead += RunScopeTimer([this, &kernel]()
        {
            CleanupBuffers(kernel);
        });
    }

    result.SetDataMovementOverhead(result.GetDataMovementOverhead() + dataOverhead);
    return result;
}

void KernelRunner::SetupBuffers(const Kernel& kernel)
{
    const auto vectorArguments = kernel.GetVectorArguments();

    for (auto* argument : vectorArguments)
    {
        const auto id = argument->GetId();

        if (argument->GetManagementType() == ArgumentManagementType::User)
        {
            if (!kernel.HasLauncher() && !argument->HasUserBuffer())
            {
                Logger::LogWarning("Kernel argument with id " + id + " has buffer managed by user, but its "
                    + "associated kernel " + kernel.GetName() + " does not have a launcher defined by user");
            }

            continue;
        }

        if (m_ReadOnlyCacheFlag && argument->GetAccessType() == ArgumentAccessType::ReadOnly && m_Engine.HasBuffer(id))
        {
            continue;
        }

        const auto actionId = m_Engine.UploadArgument(*argument, m_ComputeLayer->GetDefaultQueue());
        m_Engine.WaitForTransferAction(actionId);
    }
}

void KernelRunner::CleanupBuffers(const Kernel& kernel)
{
    const auto vectorArguments = kernel.GetVectorArguments();

    for (const auto* argument : vectorArguments)
    {
        const auto id = argument->GetId();

        if (argument->GetManagementType() == ArgumentManagementType::User)
        {
            continue;
        }

        if (m_ReadOnlyCacheFlag && argument->GetAccessType() == ArgumentAccessType::ReadOnly)
        {
            continue;
        }

        m_Engine.ClearBuffer(id);
    }
}

void KernelRunner::DownloadBuffers(const std::vector<BufferOutputDescriptor>& output)
{
    m_Engine.EnsureThreadContext();

    for (const auto& descriptor : output)
    {
        const auto id = m_Engine.DownloadArgument(descriptor.GetArgumentId(), m_Engine.GetDefaultQueue(),
            descriptor.GetOutputDestination(), descriptor.GetOutputSize());
        m_Engine.WaitForTransferAction(id);
    }
}

void KernelRunner::SetReadOnlyArgumentCache(const bool flag)
{
    m_ReadOnlyCacheFlag = flag;
}

void KernelRunner::SetProfiling(const bool flag)
{
    //m_ProfilingFlag = flag;
    m_Engine.SetProfiling(flag);
}

bool KernelRunner::IsProfilingActive() const
{
    //return m_ProfilingFlag;
    return m_Engine.IsProfilingActive();
}

void KernelRunner::SetPreciseMeasurementParameters(const std::optional<PreciseMeasurementParameters>& params)
{
    // Store the precise measurement params to be applied after kernel data is added to compute layer
    m_PendingPreciseParams = params;
}

void KernelRunner::SetValidationMethod(const ValidationMethod method, const double toleranceThreshold)
{
    m_Validator->SetValidationMethod(method, toleranceThreshold);
}

void KernelRunner::SetValidationMode(const ValidationMode mode)
{
    m_Validator->SetValidationMode(mode);
}

void KernelRunner::SetValidationRange(const ArgumentId& id, const size_t range)
{
    PrepareValidationData(id);
    m_Validator->SetValidationRange(id, range);
}

void KernelRunner::SetValueComparator(const ArgumentId& id, ValueComparator comparator)
{
    PrepareValidationData(id);
    m_Validator->SetValueComparator(id, comparator);
}

void KernelRunner::SetReferenceComputation(const ArgumentId& id, ReferenceComputation computation)
{
    PrepareValidationData(id);
    m_Validator->SetReferenceComputation(id, computation);
}

void KernelRunner::SetReferenceKernel(const ArgumentId& id, const Kernel& kernel, const KernelConfiguration& configuration,
    const KernelDimensions& dimensions)
{
    PrepareValidationData(id);
    m_Validator->SetReferenceKernel(id, kernel, configuration, dimensions);
}

void KernelRunner::SetReferenceArgument(const ArgumentId& id, const KernelArgument& argument)
{
    PrepareValidationData(id);
    m_Validator->SetReferenceArgument(id, argument);
}

void KernelRunner::ClearReferenceResult(const Kernel& kernel)
{
    m_Validator->ClearReferenceResult(kernel);
}

void KernelRunner::RemoveKernelData(const KernelId id)
{
    m_ComputeLayer->ClearData(id);
    m_Validator->RemoveDataWithReferenceKernel(id);
}

void KernelRunner::RemoveValidationData(const ArgumentId& id)
{
    m_Validator->RemoveValidationData(id);
}

KernelLauncher KernelRunner::GetKernelLauncher(const Kernel& kernel)
{
    if (kernel.HasLauncher())
    {
        return kernel.GetLauncher();
    }

    if (kernel.IsComposite())
    {
        throw KttException("Composite kernel must have kernel launcher defined by user");
    }

    const auto primaryId = kernel.GetPrimaryDefinition().GetId();
    KernelLauncher result;

    if (IsProfilingActive())
    {
        result = [primaryId](ComputeInterface& interface)
        {
            interface.RunKernelWithProfiling(primaryId);
        };
    }
    else
    {
        result = [primaryId](ComputeInterface& interface)
        {
            interface.RunKernel(primaryId);
        };
    }

    return result;
}

KernelLauncher KernelRunner::GetPlainKernelLauncher(const Kernel& kernel)
{
    if (kernel.HasLauncher())
    {
        return kernel.GetLauncher();
    }

    if (kernel.IsComposite())
    {
        throw KttException("Composite kernel must have kernel launcher defined by user");
    }

    const auto primaryId = kernel.GetPrimaryDefinition().GetId();
    return [primaryId](ComputeInterface& interface)
    {
        interface.RunKernel(primaryId);
    };
}

KernelResult KernelRunner::RunKernelWithLauncherProfiling(const Kernel& kernel, const KernelConfiguration& configuration,
    const KernelDimensions& dimensions, const KernelRunMode mode, const std::vector<BufferOutputDescriptor>& output,
    const KernelResult* existingPass0Result)
{
    struct ProfilingRestoreGuard
    {
        ComputeEngine& engine;
        bool saved;
        ~ProfilingRestoreGuard() { engine.SetProfiling(saved); }
    };
    struct LauncherSessionGuard
    {
        ComputeEngine& engine;
        bool active = true;
        ~LauncherSessionGuard()
        {
            if (active)
            {
                engine.AbortLauncherProfiling();
            }
        }
    };

    KernelResult baseResult;
    if (existingPass0Result != nullptr)
    {
        baseResult = *existingPass0Result;
    }
    else
    {
        const bool wasProfiling = m_Engine.IsProfilingActive();
        ProfilingRestoreGuard restoreGuard{m_Engine, wasProfiling};
        m_Engine.SetProfiling(false);
        baseResult = RunKernel(kernel, configuration, dimensions, mode, output, true);
    }

    if (!baseResult.IsValid() || baseResult.GetResults().empty())
    {
        return baseResult;
    }

    if (!m_Engine.SupportsLauncherProfiling())
    {
        throw KttException("Whole-launcher CUPTI profiling is not supported by the active compute engine");
    }

    const size_t launchCount = baseResult.GetResults().size();
    const bool wasProfiling = m_Engine.IsProfilingActive();
    ProfilingRestoreGuard restoreGuard{m_Engine, wasProfiling};
    m_Engine.SetProfiling(false);

    m_Engine.EnsureThreadContext();
    m_Engine.BeginLauncherProfiling(static_cast<uint32_t>(std::max<size_t>(launchCount, 2u)));
    LauncherSessionGuard abortGuard{m_Engine, true};

    auto plainLauncher = GetPlainKernelLauncher(kernel);
    constexpr uint32_t maxPasses = 64;
    bool allPassesSubmitted = false;
    Nanoseconds profilingRunsOverhead = 0;

    const Nanoseconds totalPassOverhead = RunScopeTimer([&]()
    {
        for (uint32_t pass = 0; pass < maxPasses && !allPassesSubmitted; ++pass)
        {
            SetupBuffers(kernel);
            m_Engine.Sanitize(m_ComputeLayer->GetDefaultQueue());

            m_ComputeLayer->AddData(kernel, configuration, dimensions, mode);
            {
                KernelActivator activator(*m_ComputeLayer, kernel.GetId());
                m_Engine.BeginLauncherProfilingPass();
                try
                {
                    const Nanoseconds passDuration = RunLauncher(plainLauncher);
                    profilingRunsOverhead += passDuration;
                    allPassesSubmitted = m_Engine.EndLauncherProfilingPass();
                }
                catch (...)
                {
                    m_ComputeLayer->SynchronizeDevice();
                    m_ComputeLayer->ClearData(kernel.GetId());
                    CleanupBuffers(kernel);
                    throw;
                }
            }
            m_ComputeLayer->ClearData(kernel.GetId());
            CleanupBuffers(kernel);
        }
    });

    if (!allPassesSubmitted)
    {
        throw KttException("Whole-launcher CUPTI profiling did not complete within maximum replay passes ("
            + std::to_string(maxPasses) + ")");
    }

    auto perRangeData = m_Engine.FinishLauncherProfiling();
    abortGuard.active = false;

    if (perRangeData.size() != launchCount)
    {
        Logger::LogWarning("Whole-launcher CUPTI captured " + std::to_string(perRangeData.size())
            + " ranges, expected " + std::to_string(launchCount) + " launches for kernel " + kernel.GetName());
    }

    const size_t attachCount = std::min(launchCount, perRangeData.size());
    for (size_t i = 0; i < attachCount; ++i)
    {
        baseResult.SetComputationProfilingData(i, std::move(perRangeData[i]));
    }

    baseResult.SetProfilingRunsOverhead(baseResult.GetProfilingRunsOverhead() + totalPassOverhead);
    (void)profilingRunsOverhead;
    return baseResult;
}

KernelResult KernelRunner::RunKernelInternal(const Kernel& kernel, const KernelConfiguration& configuration,
    const KernelDimensions& dimensions, const KernelRunMode mode, KernelLauncher launcher,
    const std::vector<BufferOutputDescriptor>& output)
{
    m_ComputeLayer->AddData(kernel, configuration, dimensions, mode);
    const KernelId id = kernel.GetId();

    auto activator = std::make_unique<KernelActivator>(*m_ComputeLayer, id);
    
    // Apply any pending precise measurement parameters now that kernel data is active
    if (m_PendingPreciseParams.has_value())
    {
        m_ComputeLayer->SetPreciseMeasurementParameters(m_PendingPreciseParams);
        m_PendingPreciseParams.reset();
    }
    KernelResult result(kernel.GetName(), configuration, "");

    Timer timer;
    timer.Start();
    try
    {
        const Nanoseconds duration = RunLauncher(launcher);
        result = m_ComputeLayer->GenerateResult(id, duration);
        timer.Stop();
    }
    catch (const KttException& exception)
    {
        Logger::LogWarning(std::string("Kernel run failed with reason: ") + exception.what());
        
        m_ComputeLayer->SynchronizeDevice();
        m_ComputeLayer->ClearComputeEngineData();

        timer.Stop();

        result.SetFailedKernelOverhead(timer.GetElapsedTime());

        const auto reason = exception.GetReason();
        result.SetStatus(GetStatusFromException(reason));
    }

    const Nanoseconds dataOverhead = RunScopeTimer([this, &output]()
    {
        DownloadBuffers(output);
    });

    // Measure and add L2 cache flush overhead during tuning
    if (mode == KernelRunMode::OfflineTuning || mode == KernelRunMode::OnlineTuning)
    {
        const Nanoseconds flushOverhead = RunScopeTimer([this]()
        {
            m_Engine.Sanitize(m_ComputeLayer->GetDefaultQueue());
        });
        result.SetDataMovementOverhead(result.GetDataMovementOverhead() + dataOverhead + flushOverhead);
    }
    else
    {
        result.SetDataMovementOverhead(result.GetDataMovementOverhead() + dataOverhead);
    }
    m_ComputeLayer->ClearData(id);

    return result;
}

Nanoseconds KernelRunner::RunLauncher(KernelLauncher launcher)
{
    Timer timer;

    timer.Start();
    launcher(*m_ComputeLayer);
    timer.Stop();

    return timer.GetElapsedTime();
}

void KernelRunner::PrepareValidationData(const ArgumentId& id)
{
    if (!m_Validator->HasValidationData(id))
    {
        const auto& argument = m_ArgumentManager.GetArgument(id);
        m_Validator->InitializeValidationData(argument);
    }
}

void KernelRunner::ValidateResult(const Kernel& kernel, KernelResult& result, const KernelRunMode mode)
{
    if (!result.IsValid())
    {
        return;
    }

    bool validResult = false;

    const Nanoseconds validationOverhead = RunScopeTimer([this, &kernel, mode, &validResult]()
    {
        validResult = m_Validator->ValidateArguments(kernel, mode);
    });

    result.SetValidationOverhead(validationOverhead);
    const auto& time = TimeConfiguration::GetInstance();
    const uint64_t duration = time.ConvertFromNanoseconds(result.GetTotalDuration());
    const uint64_t kernelDuration = time.ConvertFromNanoseconds(result.GetKernelDuration());
    const std::string tag = time.GetUnitTag();

    if (validResult)
    {
        Logger::LogInfo("Kernel run completed successfully in " + std::to_string(duration) + tag
            + ", kernel duration was " + std::to_string(kernelDuration) + tag);
        return;
    }

    Logger::LogWarning("Kernel run completed in " + std::to_string(duration) + tag
        + ", kernel duration was " + std::to_string(kernelDuration) + tag + ", but results differ");
    result.SetStatus(ResultStatus::ValidationFailed);
}

ResultStatus KernelRunner::GetStatusFromException(const ExceptionReason reason)
{
    switch (reason)
    {
    case ExceptionReason::General:
        return ResultStatus::ComputationFailed;
    case ExceptionReason::CompilerError:
        return ResultStatus::CompilationFailed;
    case ExceptionReason::DeviceLimitsExceeded:
        return ResultStatus::DeviceLimitsExceeded;
    default:
        KttError("Unhandled value");
        return ResultStatus::ComputationFailed;
    }
}

} // namespace ktt
