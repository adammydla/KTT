#include <ComputeEngine/EngineConfiguration.h>

namespace ktt
{

EngineConfiguration::EngineConfiguration() :
    EngineConfiguration(GlobalSizeType::OpenCL)
{}

EngineConfiguration::EngineConfiguration(const GlobalSizeType sizeType) :
    m_GlobalSizeType(sizeType),
    m_GlobalSizeCorrection(false),
    m_ProfilingFlag(false),
    m_PowerCollectionMode(PowerCollectionMode::PerLaunch)
{}

void EngineConfiguration::SetStaticCompilerOptions(const std::string& options)
{
    m_StaticCompilerOptions = options;
}

void EngineConfiguration::SetTuningCompilerOptions(const std::string& options)
{
    m_TuningCompilerOptions = options;
}

void EngineConfiguration::SetGlobalSizeType(const GlobalSizeType sizeType)
{
    m_GlobalSizeType = sizeType;
}

void EngineConfiguration::SetGlobalSizeCorrection(const bool sizeCorrection)
{
    m_GlobalSizeCorrection = sizeCorrection;
}

std::string EngineConfiguration::GetCompilerOptions() const
{
    return m_StaticCompilerOptions + m_TuningCompilerOptions;
}

GlobalSizeType EngineConfiguration::GetGlobalSizeType() const
{
    return m_GlobalSizeType;
}

bool EngineConfiguration::GetGlobalSizeCorrection() const
{
    return m_GlobalSizeCorrection;
}

void EngineConfiguration::SetProfiling(const bool profiling)
{
    m_ProfilingFlag = profiling;
}

bool EngineConfiguration::IsProfilingActive() const
{
    return m_ProfilingFlag;
}

PowerCollectionMode EngineConfiguration::GetPowerCollectionMode() const
{
    return m_PowerCollectionMode;
}

void EngineConfiguration::SetPowerCollectionMode(const PowerCollectionMode mode)
{
    m_PowerCollectionMode = mode;
}

} // namespace ktt
