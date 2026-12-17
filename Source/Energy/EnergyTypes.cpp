#include <algorithm>
#include <cmath>
#include <sstream>

#include <Api/Energy/EnergyObjective.h>
#include <Api/Energy/EnergyPrediction.h>
#include <Api/Energy/HardwareOperatingPoint.h>
#include <Api/KttException.h>

namespace ktt
{

EnergyTradeoffPolicy EnergyTradeoffPolicy::MinEnergy(const double zValue)
{
    EnergyTradeoffPolicy policy;
    policy.objective = EnergyObjective::Energy;
    policy.z = zValue;
    return policy;
}

EnergyTradeoffPolicy EnergyTradeoffPolicy::MinTime()
{
    EnergyTradeoffPolicy policy;
    policy.objective = EnergyObjective::Time;
    policy.z = 0.0;
    return policy;
}

EnergyTradeoffPolicy EnergyTradeoffPolicy::MinEdp(const double zValue)
{
    EnergyTradeoffPolicy policy;
    policy.objective = EnergyObjective::Edp;
    policy.z = zValue;
    return policy;
}

EnergyTradeoffPolicy EnergyTradeoffPolicy::MinEd2p(const double zValue)
{
    EnergyTradeoffPolicy policy;
    policy.objective = EnergyObjective::Ed2p;
    policy.z = zValue;
    return policy;
}

EnergyTradeoffPolicy EnergyTradeoffPolicy::BoundedSlowdown(const double maxSlowdownFraction, const double slackZValue, const double zValue)
{
    EnergyTradeoffPolicy policy;
    policy.objective = EnergyObjective::BoundedSlowdown;
    policy.maxSlowdown = maxSlowdownFraction;
    policy.slackZ = slackZValue;
    policy.z = zValue;
    return policy;
}

EnergyTradeoffPolicy EnergyTradeoffPolicy::BoundedEnergyIncrease(const double maxEnergyIncreaseFraction, const double slackZValue,
    const double zValue)
{
    EnergyTradeoffPolicy policy;
    policy.objective = EnergyObjective::BoundedEnergyIncrease;
    policy.maxEnergyIncrease = maxEnergyIncreaseFraction;
    policy.slackZ = slackZValue;
    policy.z = zValue;
    return policy;
}

EnergyTradeoffPolicy EnergyTradeoffPolicy::ParetoFront(const double zValue)
{
    EnergyTradeoffPolicy policy;
    policy.objective = EnergyObjective::Pareto;
    policy.z = zValue;
    return policy;
}

EnergyAccounting EnergyAccountingFromString(const std::string& name)
{
    if (name == "awake")
    {
        return EnergyAccounting::Awake;
    }
    if (name == "above-idle")
    {
        return EnergyAccounting::AboveIdle;
    }
    if (name == "dynamic")
    {
        return EnergyAccounting::Dynamic;
    }
    throw KttException("Energy accounting must be awake, above-idle, or dynamic, not '" + name + "'");
}

std::string HardwareOperatingPoint::GetLabel() const
{
    std::ostringstream stream;
    const auto addPart = [&stream](const std::string& part)
    {
        if (stream.tellp() > 0)
        {
            stream << ", ";
        }
        stream << part;
    };

    if (freeClock)
    {
        addPart("free SM clock");
    }
    else if (smClockMHz.has_value())
    {
        addPart(std::to_string(std::llround(*smClockMHz)) + " MHz");
    }

    if (memoryClockMHz.has_value())
    {
        addPart("mem " + std::to_string(std::llround(*memoryClockMHz)) + " MHz");
    }

    if (powerLimitW.has_value())
    {
        addPart("cap " + std::to_string(std::llround(*powerLimitW)) + " W");
    }

    return stream.tellp() == 0 ? std::string("default") : stream.str();
}

bool HardwareOperatingPoint::operator==(const HardwareOperatingPoint& other) const
{
    const auto optEq = [](const std::optional<double>& a, const std::optional<double>& b)
    {
        if (a.has_value() != b.has_value())
        {
            return false;
        }
        return !a.has_value() || std::abs(*a - *b) <= 1e-6;
    };

    return freeClock == other.freeClock
        && optEq(smClockMHz, other.smClockMHz)
        && optEq(memoryClockMHz, other.memoryClockMHz)
        && optEq(powerLimitW, other.powerLimitW);
}

bool HardwareOperatingPoint::operator!=(const HardwareOperatingPoint& other) const
{
    return !(*this == other);
}

bool HardwareOperatingPoint::operator<(const HardwareOperatingPoint& other) const
{
    if (freeClock != other.freeClock)
    {
        return !freeClock && other.freeClock;
    }
    const auto keyVal = [](const std::optional<double>& value)
    {
        return value.value_or(0.0);
    };
    if (std::abs(keyVal(smClockMHz) - keyVal(other.smClockMHz)) > 1e-6)
    {
        return keyVal(smClockMHz) < keyVal(other.smClockMHz);
    }
    if (std::abs(keyVal(memoryClockMHz) - keyVal(other.memoryClockMHz)) > 1e-6)
    {
        return keyVal(memoryClockMHz) < keyVal(other.memoryClockMHz);
    }
    if (std::abs(keyVal(powerLimitW) - keyVal(other.powerLimitW)) > 1e-6)
    {
        return keyVal(powerLimitW) < keyVal(other.powerLimitW);
    }
    return false;
}

bool HardwareTuningSpace::IsEmpty() const
{
    return smClocksMHz.empty() && memoryClocksMHz.empty() && powerLimitsW.empty() && !includeFreeClock;
}

std::vector<HardwareOperatingPoint> HardwareTuningSpace::Expand() const
{
    if (IsEmpty())
    {
        return {HardwareOperatingPoint{}};
    }

    std::vector<std::optional<double>> memList;
    if (memoryClocksMHz.empty())
    {
        memList.push_back(std::nullopt);
    }
    else
    {
        for (const double mhz : memoryClocksMHz)
        {
            memList.emplace_back(mhz);
        }
    }

    std::vector<std::optional<double>> capList;
    if (powerLimitsW.empty())
    {
        capList.push_back(std::nullopt);
    }
    else
    {
        for (const double watts : powerLimitsW)
        {
            capList.emplace_back(watts);
        }
    }

    std::vector<HardwareOperatingPoint> points;
    const auto appendCartesian = [&](const std::optional<double>& smClk, const bool isFree)
    {
        for (const auto& memClk : memList)
        {
            for (const auto& capW : capList)
            {
                HardwareOperatingPoint point;
                point.smClockMHz = smClk;
                point.memoryClockMHz = memClk;
                point.powerLimitW = capW;
                point.freeClock = isFree;
                points.push_back(point);
            }
        }
    };

    if (smClocksMHz.empty() && !includeFreeClock)
    {
        appendCartesian(std::nullopt, false);
    }
    else
    {
        for (const double smClk : smClocksMHz)
        {
            appendCartesian(smClk, false);
        }
        if (includeFreeClock)
        {
            appendCartesian(std::nullopt, true);
        }
    }

    return points;
}

bool EnergyMeasurement::IsValid() const
{
    return std::isfinite(powerW) && powerW >= 0.0 && std::isfinite(energyJ) && energyJ >= 0.0
        && std::isfinite(wallS) && wallS > 0.0;
}

} // namespace ktt
