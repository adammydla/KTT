#include <cmath>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <utility>

#ifdef KTT_POWER_USAGE_NVML
#include <nvml.h>
#endif

#include <Api/Energy/HardwareController.h>
#include <Api/KttException.h>
#include <Utility/Logger/Logger.h>

namespace ktt
{

namespace
{

bool IsSafeTokenString(const std::string& value)
{
    for (const char ch : value)
    {
        if (ch == ';' || ch == '&' || ch == '|' || ch == '`' || ch == '$' || ch == '\n' || ch == '\r')
        {
            return false;
        }
    }
    return true;
}

std::string ReplaceAll(std::string text, const std::string& from, const std::string& to)
{
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos)
    {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
    return text;
}

std::string FormatCommand(const std::string& tmpl, const int gpuIndex, const std::string& pciBusId,
    const double mhz, const double watts)
{
    if (!IsSafeTokenString(pciBusId))
    {
        throw KttException("Unsafe characters in PCI bus id: " + pciBusId);
    }
    std::string cmd = tmpl;
    if (gpuIndex >= 0)
    {
        cmd = ReplaceAll(cmd, "{gpu}", std::to_string(gpuIndex));
    }
    else if (!pciBusId.empty())
    {
        cmd = ReplaceAll(cmd, "{gpu}", pciBusId);
    }
    cmd = ReplaceAll(cmd, "{pci}", pciBusId);
    if (std::isfinite(mhz) && mhz > 0.0)
    {
        cmd = ReplaceAll(cmd, "{mhz}", std::to_string(static_cast<unsigned int>(std::llround(mhz))));
    }
    if (std::isfinite(watts) && watts > 0.0)
    {
        cmd = ReplaceAll(cmd, "{w}", std::to_string(static_cast<unsigned int>(std::llround(watts))));
    }
    return cmd;
}

void RunShellCommand(const std::string& command)
{
    const int rc = std::system(command.c_str());
    if (rc != 0)
    {
        throw KttException("HardwareController command failed (exit " + std::to_string(rc) + "): " + command);
    }
}

} // namespace

NoOpHardwareController::NoOpHardwareController() :
    m_Name("NoOp")
{
    m_Point.freeClock = true;
}

void NoOpHardwareController::Apply(const HardwareOperatingPoint& point)
{
    m_Point = point;
}

void NoOpHardwareController::Reset()
{
    m_Point = HardwareOperatingPoint{};
    m_Point.freeClock = true;
}

HardwareOperatingPoint NoOpHardwareController::GetCurrentOperatingPoint() const
{
    return m_Point;
}

bool NoOpHardwareController::SupportsClockLock() const
{
    return false;
}

bool NoOpHardwareController::SupportsMemoryClockLock() const
{
    return false;
}

bool NoOpHardwareController::SupportsPowerLimit() const
{
    return false;
}

const std::string& NoOpHardwareController::GetName() const
{
    return m_Name;
}

struct NvidiaSmiHardwareController::Impl
{
    NvidiaSmiHardwareControllerOptions options;
    std::string name = "NvidiaSmiHardwareController";
    HardwareOperatingPoint currentPoint;
    int resolvedGpuIndex = -1;
    std::string resolvedPciBusId;
    double defaultPowerLimitW = std::numeric_limits<double>::quiet_NaN();
    bool clockDirty = false;
    bool memClockDirty = false;
    bool powerLimitDirty = false;

#ifdef KTT_POWER_USAGE_NVML
    bool nvmlInitialized = false;
    nvmlDevice_t nvmlDevice = nullptr;
#endif

    explicit Impl(NvidiaSmiHardwareControllerOptions opts) :
        options(std::move(opts)),
        resolvedGpuIndex(options.gpuIndex),
        resolvedPciBusId(options.pciBusId)
    {
        currentPoint.freeClock = true;

#ifdef KTT_POWER_USAGE_NVML
        if (options.allowNvmlFallback)
        {
            if (nvmlInit_v2() == NVML_SUCCESS)
            {
                nvmlInitialized = true;
                nvmlReturn_t status = NVML_ERROR_NOT_FOUND;
                if (!options.pciBusId.empty())
                {
                    status = nvmlDeviceGetHandleByPciBusId_v2(options.pciBusId.c_str(), &nvmlDevice);
                }
                if (status != NVML_SUCCESS)
                {
                    const unsigned int idx = options.gpuIndex >= 0 ? static_cast<unsigned int>(options.gpuIndex) : 0u;
                    status = nvmlDeviceGetHandleByIndex_v2(idx, &nvmlDevice);
                }
                if (status == NVML_SUCCESS && nvmlDevice != nullptr)
                {
                    unsigned int idx = 0;
                    if (resolvedGpuIndex < 0 && nvmlDeviceGetIndex(nvmlDevice, &idx) == NVML_SUCCESS)
                    {
                        resolvedGpuIndex = static_cast<int>(idx);
                    }
                    nvmlPciInfo_t pci{};
                    if (resolvedPciBusId.empty() && nvmlDeviceGetPciInfo_v3(nvmlDevice, &pci) == NVML_SUCCESS)
                    {
                        resolvedPciBusId = pci.busId;
                    }
                    unsigned int limitMw = 0;
                    if (nvmlDeviceGetPowerManagementDefaultLimit(nvmlDevice, &limitMw) == NVML_SUCCESS
                        || nvmlDeviceGetEnforcedPowerLimit(nvmlDevice, &limitMw) == NVML_SUCCESS)
                    {
                        defaultPowerLimitW = static_cast<double>(limitMw) / 1000.0;
                    }
                }
                else
                {
                    nvmlDevice = nullptr;
                }
            }
        }
#endif
    }

    ~Impl()
    {
#ifdef KTT_POWER_USAGE_NVML
        if (nvmlInitialized)
        {
            nvmlShutdown();
            nvmlInitialized = false;
            nvmlDevice = nullptr;
        }
#endif
    }

    void LockSmClock(const double mhz)
    {
        if (!options.clockLockCommand.empty())
        {
            RunShellCommand(FormatCommand(options.clockLockCommand, resolvedGpuIndex, resolvedPciBusId, mhz, 0.0));
            clockDirty = true;
            return;
        }
#ifdef KTT_POWER_USAGE_NVML
        if (options.allowNvmlFallback && nvmlDevice != nullptr)
        {
            const unsigned int clk = static_cast<unsigned int>(std::llround(mhz));
            const nvmlReturn_t st = nvmlDeviceSetGpuLockedClocks(nvmlDevice, clk, clk);
            if (st != NVML_SUCCESS)
            {
                throw KttException(std::string("nvmlDeviceSetGpuLockedClocks failed: ") + nvmlErrorString(st)
                    + " (hint: run as root or provide clockLockCommand)");
            }
            clockDirty = true;
            return;
        }
#endif
        throw KttException("SM clock locking requires clockLockCommand or NVML support");
    }

    void ResetSmClock()
    {
        if (!options.clockResetCommand.empty())
        {
            RunShellCommand(FormatCommand(options.clockResetCommand, resolvedGpuIndex, resolvedPciBusId, 0.0, 0.0));
            clockDirty = false;
            return;
        }
#ifdef KTT_POWER_USAGE_NVML
        if (options.allowNvmlFallback && nvmlDevice != nullptr)
        {
            const nvmlReturn_t st = nvmlDeviceResetGpuLockedClocks(nvmlDevice);
            if (st != NVML_SUCCESS)
            {
                throw KttException(std::string("nvmlDeviceResetGpuLockedClocks failed: ") + nvmlErrorString(st));
            }
            clockDirty = false;
            return;
        }
#endif
        clockDirty = false;
    }

    void LockMemoryClock(const double mhz)
    {
        if (!options.memoryClockLockCommand.empty())
        {
            RunShellCommand(FormatCommand(options.memoryClockLockCommand, resolvedGpuIndex, resolvedPciBusId, mhz, 0.0));
            memClockDirty = true;
            return;
        }
#ifdef KTT_POWER_USAGE_NVML
        if (options.allowNvmlFallback && nvmlDevice != nullptr)
        {
            const unsigned int clk = static_cast<unsigned int>(std::llround(mhz));
            const nvmlReturn_t st = nvmlDeviceSetMemoryLockedClocks(nvmlDevice, clk, clk);
            if (st != NVML_SUCCESS)
            {
                throw KttException(std::string("nvmlDeviceSetMemoryLockedClocks failed: ") + nvmlErrorString(st)
                    + " (hint: run as root or provide memoryClockLockCommand)");
            }
            memClockDirty = true;
            return;
        }
#endif
        throw KttException("Memory clock locking requires memoryClockLockCommand or NVML support");
    }

    void ResetMemoryClock()
    {
        if (!options.memoryClockResetCommand.empty())
        {
            RunShellCommand(FormatCommand(options.memoryClockResetCommand, resolvedGpuIndex, resolvedPciBusId, 0.0, 0.0));
            memClockDirty = false;
            return;
        }
#ifdef KTT_POWER_USAGE_NVML
        if (options.allowNvmlFallback && nvmlDevice != nullptr)
        {
            const nvmlReturn_t st = nvmlDeviceResetMemoryLockedClocks(nvmlDevice);
            if (st != NVML_SUCCESS)
            {
                throw KttException(std::string("nvmlDeviceResetMemoryLockedClocks failed: ") + nvmlErrorString(st));
            }
            memClockDirty = false;
            return;
        }
#endif
        memClockDirty = false;
    }

    void SetPowerLimit(const double watts)
    {
        if (!options.powerLimitCommand.empty())
        {
            RunShellCommand(FormatCommand(options.powerLimitCommand, resolvedGpuIndex, resolvedPciBusId, 0.0, watts));
            powerLimitDirty = true;
            return;
        }
#ifdef KTT_POWER_USAGE_NVML
        if (options.allowNvmlFallback && nvmlDevice != nullptr)
        {
            const unsigned int mw = static_cast<unsigned int>(std::llround(watts * 1000.0));
            const nvmlReturn_t st = nvmlDeviceSetPowerManagementLimit(nvmlDevice, mw);
            if (st != NVML_SUCCESS)
            {
                throw KttException(std::string("nvmlDeviceSetPowerManagementLimit failed: ") + nvmlErrorString(st));
            }
            powerLimitDirty = true;
            return;
        }
#endif
        throw KttException("Power limit control requires powerLimitCommand or NVML support");
    }

    void ResetPowerLimit()
    {
        if (!options.powerLimitResetCommand.empty())
        {
            RunShellCommand(FormatCommand(options.powerLimitResetCommand, resolvedGpuIndex, resolvedPciBusId,
                0.0, std::isfinite(defaultPowerLimitW) ? defaultPowerLimitW : 0.0));
            powerLimitDirty = false;
            return;
        }
        if (std::isfinite(defaultPowerLimitW) && defaultPowerLimitW > 0.0)
        {
            if (!options.powerLimitCommand.empty())
            {
                RunShellCommand(FormatCommand(options.powerLimitCommand, resolvedGpuIndex, resolvedPciBusId,
                    0.0, defaultPowerLimitW));
                powerLimitDirty = false;
                return;
            }
#ifdef KTT_POWER_USAGE_NVML
            if (options.allowNvmlFallback && nvmlDevice != nullptr)
            {
                const unsigned int mw = static_cast<unsigned int>(std::llround(defaultPowerLimitW * 1000.0));
                const nvmlReturn_t st = nvmlDeviceSetPowerManagementLimit(nvmlDevice, mw);
                if (st != NVML_SUCCESS)
                {
                    throw KttException(std::string("nvmlDeviceSetPowerManagementLimit reset failed: ") + nvmlErrorString(st));
                }
            }
#endif
        }
        powerLimitDirty = false;
    }
};

NvidiaSmiHardwareController::NvidiaSmiHardwareController() :
    m_Impl(std::make_unique<Impl>(NvidiaSmiHardwareControllerOptions{}))
{}

NvidiaSmiHardwareController::NvidiaSmiHardwareController(NvidiaSmiHardwareControllerOptions options) :
    m_Impl(std::make_unique<Impl>(std::move(options)))
{}

NvidiaSmiHardwareController::NvidiaSmiHardwareController(NvidiaSmiHardwareController&&) noexcept = default;
NvidiaSmiHardwareController& NvidiaSmiHardwareController::operator=(NvidiaSmiHardwareController&&) noexcept = default;
NvidiaSmiHardwareController::~NvidiaSmiHardwareController() = default;

void NvidiaSmiHardwareController::Apply(const HardwareOperatingPoint& point)
{
    if (point.freeClock && m_Impl->clockDirty)
    {
        m_Impl->ResetSmClock();
    }
    if (point.smClockMHz.has_value())
    {
        m_Impl->LockSmClock(*point.smClockMHz);
    }
    else if (m_Impl->clockDirty)
    {
        m_Impl->ResetSmClock();
    }

    if (point.memoryClockMHz.has_value())
    {
        m_Impl->LockMemoryClock(*point.memoryClockMHz);
    }
    else if (m_Impl->memClockDirty)
    {
        m_Impl->ResetMemoryClock();
    }

    if (point.powerLimitW.has_value())
    {
        m_Impl->SetPowerLimit(*point.powerLimitW);
    }
    else if (m_Impl->powerLimitDirty)
    {
        m_Impl->ResetPowerLimit();
    }

    m_Impl->currentPoint = point;
}

void NvidiaSmiHardwareController::Reset()
{
    std::string firstError;
    if (m_Impl->clockDirty)
    {
        try
        {
            m_Impl->ResetSmClock();
        }
        catch (const std::exception& e)
        {
            firstError = e.what();
        }
    }
    if (m_Impl->memClockDirty)
    {
        try
        {
            m_Impl->ResetMemoryClock();
        }
        catch (const std::exception& e)
        {
            if (firstError.empty())
            {
                firstError = e.what();
            }
        }
    }
    if (m_Impl->powerLimitDirty)
    {
        try
        {
            m_Impl->ResetPowerLimit();
        }
        catch (const std::exception& e)
        {
            if (firstError.empty())
            {
                firstError = e.what();
            }
        }
    }

    m_Impl->currentPoint = HardwareOperatingPoint{};
    m_Impl->currentPoint.freeClock = true;
    if (!firstError.empty())
    {
        throw KttException(firstError);
    }
}

HardwareOperatingPoint NvidiaSmiHardwareController::GetCurrentOperatingPoint() const
{
    return m_Impl->currentPoint;
}

bool NvidiaSmiHardwareController::SupportsClockLock() const
{
    if (!m_Impl->options.clockLockCommand.empty())
    {
        return true;
    }
#ifdef KTT_POWER_USAGE_NVML
    return m_Impl->options.allowNvmlFallback && m_Impl->nvmlDevice != nullptr;
#else
    return false;
#endif
}

bool NvidiaSmiHardwareController::SupportsMemoryClockLock() const
{
    if (!m_Impl->options.memoryClockLockCommand.empty())
    {
        return true;
    }
#ifdef KTT_POWER_USAGE_NVML
    return m_Impl->options.allowNvmlFallback && m_Impl->nvmlDevice != nullptr;
#else
    return false;
#endif
}

bool NvidiaSmiHardwareController::SupportsPowerLimit() const
{
    if (!m_Impl->options.powerLimitCommand.empty())
    {
        return true;
    }
#ifdef KTT_POWER_USAGE_NVML
    return m_Impl->options.allowNvmlFallback && m_Impl->nvmlDevice != nullptr;
#else
    return false;
#endif
}

const std::string& NvidiaSmiHardwareController::GetName() const
{
    return m_Impl->name;
}

OperatingPointGuard::OperatingPointGuard(HardwareController* controller) :
    m_Controller(controller),
    m_Dirty(false)
{}

OperatingPointGuard::~OperatingPointGuard()
{
    if (m_Controller != nullptr && m_Dirty)
    {
        m_Dirty = false;
        try
        {
            m_Controller->Reset();
        }
        catch (const std::exception& e)
        {
            Logger::LogError(std::string("OperatingPointGuard failed to reset hardware operating point: ") + e.what());
        }
        catch (...)
        {
            Logger::LogError("OperatingPointGuard failed to reset hardware operating point (unknown error)");
        }
    }
}

void OperatingPointGuard::Apply(const HardwareOperatingPoint& point)
{
    if (m_Controller != nullptr)
    {
        m_Controller->Apply(point);
        m_Dirty = true;
    }
}

void OperatingPointGuard::ResetNow()
{
    if (m_Controller != nullptr && m_Dirty)
    {
        m_Dirty = false;
        m_Controller->Reset();
    }
}

bool OperatingPointGuard::IsDirty() const
{
    return m_Dirty;
}

} // namespace ktt
