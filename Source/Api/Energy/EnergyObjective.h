/** @file EnergyObjective.h
  * Energy tuning objectives, policies, pruning modes, and power collection configuration.
  */
#pragma once

#include <limits>
#include <string>

#include <KttPlatform.h>

namespace ktt
{

enum class EnergyObjective
{
    Time,
    Energy,
    Edp,
    Ed2p,
    Pareto,
    BoundedSlowdown,
    BoundedEnergyIncrease
};

enum class CounterPruningMode
{
    Auto,
    Off,
    Baseline,
    Power,
    ParetoSafe
};

enum class CounterOrdering
{
    Guided,
    Fastest
};

enum class PowerCollectionMode
{
    Disabled,
    OnDemand,
    PerLaunch
};

enum class ClockScope
{
    PerKernel,
    Program
};

enum class EnergyAccounting
{
    Awake,
    AboveIdle,
    Dynamic
};

struct KTT_API EnergyTradeoffPolicy
{
    EnergyObjective objective = EnergyObjective::Energy;
    double maxSlowdown = std::numeric_limits<double>::quiet_NaN();
    double maxEnergyIncrease = std::numeric_limits<double>::quiet_NaN();
    double z = 2.0;
    double slackZ = 2.0;

    static EnergyTradeoffPolicy MinEnergy(double z = 2.0);
    static EnergyTradeoffPolicy MinTime();
    static EnergyTradeoffPolicy MinEdp(double z = 2.0);
    static EnergyTradeoffPolicy MinEd2p(double z = 2.0);
    static EnergyTradeoffPolicy BoundedSlowdown(double maxSlowdown, double slackZ = 2.0, double z = 2.0);
    static EnergyTradeoffPolicy BoundedEnergyIncrease(double maxEnergyIncrease, double slackZ = 2.0, double z = 2.0);
    static EnergyTradeoffPolicy ParetoFront(double z = 2.0);
};

KTT_API EnergyAccounting EnergyAccountingFromString(const std::string& name);

} // namespace ktt
