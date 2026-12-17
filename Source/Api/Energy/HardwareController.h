/** @file HardwareController.h
  * Concrete hardware operating-point controllers and RAII reset guard for energy co-tuning.
  */
#pragma once

#include <memory>
#include <string>

#include <Api/Energy/HardwareOperatingPoint.h>
#include <KttPlatform.h>

namespace ktt
{

class KTT_API NoOpHardwareController final : public HardwareController
{
public:
    NoOpHardwareController();

    void Apply(const HardwareOperatingPoint& point) override;
    void Reset() override;
    HardwareOperatingPoint GetCurrentOperatingPoint() const override;
    bool SupportsClockLock() const override;
    bool SupportsMemoryClockLock() const override;
    bool SupportsPowerLimit() const override;
    const std::string& GetName() const override;

private:
    HardwareOperatingPoint m_Point;
    std::string m_Name;
};

struct KTT_API NvidiaSmiHardwareControllerOptions
{
    std::string pciBusId;
    int gpuIndex = -1;
    std::string clockLockCommand;
    std::string clockResetCommand;
    std::string memoryClockLockCommand;
    std::string memoryClockResetCommand;
    std::string powerLimitCommand;
    std::string powerLimitResetCommand;
    bool allowNvmlFallback = true;
};

class KTT_API NvidiaSmiHardwareController final : public HardwareController
{
public:
    NvidiaSmiHardwareController();
    explicit NvidiaSmiHardwareController(NvidiaSmiHardwareControllerOptions options);
    NvidiaSmiHardwareController(const NvidiaSmiHardwareController&) = delete;
    NvidiaSmiHardwareController& operator=(const NvidiaSmiHardwareController&) = delete;
    NvidiaSmiHardwareController(NvidiaSmiHardwareController&&) noexcept;
    NvidiaSmiHardwareController& operator=(NvidiaSmiHardwareController&&) noexcept;
    ~NvidiaSmiHardwareController() override;

    void Apply(const HardwareOperatingPoint& point) override;
    void Reset() override;
    HardwareOperatingPoint GetCurrentOperatingPoint() const override;
    bool SupportsClockLock() const override;
    bool SupportsMemoryClockLock() const override;
    bool SupportsPowerLimit() const override;
    const std::string& GetName() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_Impl;
};

class KTT_API OperatingPointGuard
{
public:
    explicit OperatingPointGuard(HardwareController* controller);
    OperatingPointGuard(const OperatingPointGuard&) = delete;
    OperatingPointGuard& operator=(const OperatingPointGuard&) = delete;
    ~OperatingPointGuard();

    void Apply(const HardwareOperatingPoint& point);
    void ResetNow();
    bool IsDirty() const;

private:
    HardwareController* m_Controller;
    bool m_Dirty;
};

} // namespace ktt
