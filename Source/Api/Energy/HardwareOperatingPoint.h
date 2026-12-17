/** @file HardwareOperatingPoint.h
  * GPU operating-point specification and controller abstraction for energy co-tuning.
  */
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <KttPlatform.h>

namespace ktt
{

struct KTT_API HardwareOperatingPoint
{
    std::optional<double> smClockMHz;
    std::optional<double> memoryClockMHz;
    std::optional<double> powerLimitW;
    bool freeClock = false;

    std::string GetLabel() const;

    bool operator==(const HardwareOperatingPoint& other) const;
    bool operator!=(const HardwareOperatingPoint& other) const;
    bool operator<(const HardwareOperatingPoint& other) const;
};

struct KTT_API HardwareTuningSpace
{
    std::vector<double> smClocksMHz;
    std::vector<double> memoryClocksMHz;
    std::vector<double> powerLimitsW;
    bool includeFreeClock = false;

    bool IsEmpty() const;
    std::vector<HardwareOperatingPoint> Expand() const;
};

class KTT_API HardwareController
{
public:
    virtual ~HardwareController() = default;

    virtual void Apply(const HardwareOperatingPoint& point) = 0;
    virtual void Reset() = 0;
    virtual HardwareOperatingPoint GetCurrentOperatingPoint() const = 0;
    virtual bool SupportsClockLock() const = 0;
    virtual bool SupportsMemoryClockLock() const = 0;
    virtual bool SupportsPowerLimit() const = 0;
    virtual const std::string& GetName() const = 0;
};

} // namespace ktt
