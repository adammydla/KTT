#ifdef KTT_PYTHON

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <pybind11/functional.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Ktt.h>

namespace py = pybind11;

class KTT_VISIBILITY_HIDDEN PyHardwareController : public ktt::HardwareController, public py::trampoline_self_life_support
{
public:
    using HardwareController::HardwareController;

    void Apply(const ktt::HardwareOperatingPoint& point) override
    {
        PYBIND11_OVERRIDE_PURE(void, ktt::HardwareController, Apply, point);
    }

    void Reset() override
    {
        PYBIND11_OVERRIDE_PURE(void, ktt::HardwareController, Reset);
    }

    ktt::HardwareOperatingPoint GetCurrentOperatingPoint() const override
    {
        PYBIND11_OVERRIDE_PURE(ktt::HardwareOperatingPoint, ktt::HardwareController, GetCurrentOperatingPoint);
    }

    bool SupportsClockLock() const override
    {
        PYBIND11_OVERRIDE_PURE(bool, ktt::HardwareController, SupportsClockLock);
    }

    bool SupportsMemoryClockLock() const override
    {
        PYBIND11_OVERRIDE_PURE(bool, ktt::HardwareController, SupportsMemoryClockLock);
    }

    bool SupportsPowerLimit() const override
    {
        PYBIND11_OVERRIDE_PURE(bool, ktt::HardwareController, SupportsPowerLimit);
    }

    const std::string& GetName() const override
    {
        py::gil_scoped_acquire gil;
        py::function override = py::get_override(static_cast<const ktt::HardwareController*>(this), "GetName");
        if (override)
        {
            m_CachedName = override().cast<std::string>();
            return m_CachedName;
        }
        return m_DefaultName;
    }

private:
    mutable std::string m_CachedName;
    std::string m_DefaultName = "PyHardwareController";
};

void InitializePythonEnergy(py::module_& module)
{
    py::enum_<ktt::EnergyObjective>(module, "EnergyObjective")
        .value("Time", ktt::EnergyObjective::Time)
        .value("Energy", ktt::EnergyObjective::Energy)
        .value("Edp", ktt::EnergyObjective::Edp)
        .value("Ed2p", ktt::EnergyObjective::Ed2p)
        .value("Pareto", ktt::EnergyObjective::Pareto)
        .value("BoundedSlowdown", ktt::EnergyObjective::BoundedSlowdown)
        .value("BoundedEnergyIncrease", ktt::EnergyObjective::BoundedEnergyIncrease);

    py::enum_<ktt::CounterPruningMode>(module, "CounterPruningMode")
        .value("Auto", ktt::CounterPruningMode::Auto)
        .value("Off", ktt::CounterPruningMode::Off)
        .value("Baseline", ktt::CounterPruningMode::Baseline)
        .value("Power", ktt::CounterPruningMode::Power)
        .value("ParetoSafe", ktt::CounterPruningMode::ParetoSafe);

    py::enum_<ktt::CounterOrdering>(module, "CounterOrdering")
        .value("Guided", ktt::CounterOrdering::Guided)
        .value("Fastest", ktt::CounterOrdering::Fastest);

    py::enum_<ktt::PowerCollectionMode>(module, "PowerCollectionMode")
        .value("Disabled", ktt::PowerCollectionMode::Disabled)
        .value("OnDemand", ktt::PowerCollectionMode::OnDemand)
        .value("PerLaunch", ktt::PowerCollectionMode::PerLaunch);

    py::enum_<ktt::ClockScope>(module, "ClockScope")
        .value("PerKernel", ktt::ClockScope::PerKernel)
        .value("Program", ktt::ClockScope::Program);

    py::enum_<ktt::EnergyAccounting>(module, "EnergyAccounting")
        .value("Awake", ktt::EnergyAccounting::Awake)
        .value("AboveIdle", ktt::EnergyAccounting::AboveIdle)
        .value("Dynamic", ktt::EnergyAccounting::Dynamic);

    module.def("EnergyAccountingFromString", &ktt::EnergyAccountingFromString, py::arg("name"));

    py::class_<ktt::EnergyTradeoffPolicy>(module, "EnergyTradeoffPolicy")
        .def(py::init<>())
        .def_readwrite("objective", &ktt::EnergyTradeoffPolicy::objective)
        .def_readwrite("maxSlowdown", &ktt::EnergyTradeoffPolicy::maxSlowdown)
        .def_readwrite("maxEnergyIncrease", &ktt::EnergyTradeoffPolicy::maxEnergyIncrease)
        .def_readwrite("z", &ktt::EnergyTradeoffPolicy::z)
        .def_readwrite("slackZ", &ktt::EnergyTradeoffPolicy::slackZ)
        .def_static("MinEnergy", &ktt::EnergyTradeoffPolicy::MinEnergy, py::arg("z") = 2.0)
        .def_static("MinTime", &ktt::EnergyTradeoffPolicy::MinTime)
        .def_static("MinEdp", &ktt::EnergyTradeoffPolicy::MinEdp, py::arg("z") = 2.0)
        .def_static("MinEd2p", &ktt::EnergyTradeoffPolicy::MinEd2p, py::arg("z") = 2.0)
        .def_static("BoundedSlowdown", &ktt::EnergyTradeoffPolicy::BoundedSlowdown,
            py::arg("maxSlowdown"), py::arg("slackZ") = 2.0, py::arg("z") = 2.0)
        .def_static("BoundedEnergyIncrease", &ktt::EnergyTradeoffPolicy::BoundedEnergyIncrease,
            py::arg("maxEnergyIncrease"), py::arg("slackZ") = 2.0, py::arg("z") = 2.0)
        .def_static("ParetoFront", &ktt::EnergyTradeoffPolicy::ParetoFront, py::arg("z") = 2.0);

    py::class_<ktt::HardwareOperatingPoint>(module, "HardwareOperatingPoint")
        .def(py::init<>())
        .def_readwrite("smClockMHz", &ktt::HardwareOperatingPoint::smClockMHz)
        .def_readwrite("memoryClockMHz", &ktt::HardwareOperatingPoint::memoryClockMHz)
        .def_readwrite("powerLimitW", &ktt::HardwareOperatingPoint::powerLimitW)
        .def_readwrite("freeClock", &ktt::HardwareOperatingPoint::freeClock)
        .def("GetLabel", &ktt::HardwareOperatingPoint::GetLabel)
        .def(py::self == py::self)
        .def(py::self != py::self)
        .def(py::self < py::self)
        .def("__repr__", &ktt::HardwareOperatingPoint::GetLabel);

    py::class_<ktt::HardwareTuningSpace>(module, "HardwareTuningSpace")
        .def(py::init<>())
        .def_readwrite("smClocksMHz", &ktt::HardwareTuningSpace::smClocksMHz)
        .def_readwrite("memoryClocksMHz", &ktt::HardwareTuningSpace::memoryClocksMHz)
        .def_readwrite("powerLimitsW", &ktt::HardwareTuningSpace::powerLimitsW)
        .def_readwrite("includeFreeClock", &ktt::HardwareTuningSpace::includeFreeClock)
        .def("IsEmpty", &ktt::HardwareTuningSpace::IsEmpty)
        .def("Expand", &ktt::HardwareTuningSpace::Expand);

    py::class_<ktt::HardwareController, PyHardwareController, py::smart_holder>(module, "HardwareController")
        .def(py::init<>())
        .def("Apply", &ktt::HardwareController::Apply, py::arg("point"))
        .def("Reset", &ktt::HardwareController::Reset)
        .def("GetCurrentOperatingPoint", &ktt::HardwareController::GetCurrentOperatingPoint)
        .def("SupportsClockLock", &ktt::HardwareController::SupportsClockLock)
        .def("SupportsMemoryClockLock", &ktt::HardwareController::SupportsMemoryClockLock)
        .def("SupportsPowerLimit", &ktt::HardwareController::SupportsPowerLimit)
        .def("GetName", &ktt::HardwareController::GetName, py::return_value_policy::reference);

    py::class_<ktt::NoOpHardwareController, ktt::HardwareController, py::smart_holder>(module, "NoOpHardwareController")
        .def(py::init<>());

    py::class_<ktt::NvidiaSmiHardwareControllerOptions>(module, "NvidiaSmiHardwareControllerOptions")
        .def(py::init<>())
        .def_readwrite("pciBusId", &ktt::NvidiaSmiHardwareControllerOptions::pciBusId)
        .def_readwrite("gpuIndex", &ktt::NvidiaSmiHardwareControllerOptions::gpuIndex)
        .def_readwrite("clockLockCommand", &ktt::NvidiaSmiHardwareControllerOptions::clockLockCommand)
        .def_readwrite("clockResetCommand", &ktt::NvidiaSmiHardwareControllerOptions::clockResetCommand)
        .def_readwrite("memoryClockLockCommand", &ktt::NvidiaSmiHardwareControllerOptions::memoryClockLockCommand)
        .def_readwrite("memoryClockResetCommand", &ktt::NvidiaSmiHardwareControllerOptions::memoryClockResetCommand)
        .def_readwrite("powerLimitCommand", &ktt::NvidiaSmiHardwareControllerOptions::powerLimitCommand)
        .def_readwrite("powerLimitResetCommand", &ktt::NvidiaSmiHardwareControllerOptions::powerLimitResetCommand)
        .def_readwrite("allowNvmlFallback", &ktt::NvidiaSmiHardwareControllerOptions::allowNvmlFallback);

    py::class_<ktt::NvidiaSmiHardwareController, ktt::HardwareController, py::smart_holder>(
        module, "NvidiaSmiHardwareController")
        .def(py::init<>())
        .def(py::init<ktt::NvidiaSmiHardwareControllerOptions>(), py::arg("options"));

    py::class_<ktt::ComputationLaunch>(module, "ComputationLaunch")
        .def(py::init<>())
        .def_readwrite("name", &ktt::ComputationLaunch::name)
        .def_readwrite("count", &ktt::ComputationLaunch::count)
        .def_readwrite("counters", &ktt::ComputationLaunch::counters)
        .def_readwrite("kernelS", &ktt::ComputationLaunch::kernelS)
        .def_readwrite("smClockMHz", &ktt::ComputationLaunch::smClockMHz)
        .def_readwrite("memoryClockMHz", &ktt::ComputationLaunch::memoryClockMHz);

    py::class_<ktt::EnergyPrediction>(module, "EnergyPrediction")
        .def(py::init<>())
        .def_readwrite("label", &ktt::EnergyPrediction::label)
        .def_readwrite("energyJ", &ktt::EnergyPrediction::energyJ)
        .def_readwrite("sdJ", &ktt::EnergyPrediction::sdJ)
        .def_readwrite("dynamicJ", &ktt::EnergyPrediction::dynamicJ)
        .def_readwrite("baselineJ", &ktt::EnergyPrediction::baselineJ)
        .def_readwrite("kernelS", &ktt::EnergyPrediction::kernelS)
        .def_readwrite("events", &ktt::EnergyPrediction::events)
        .def_readwrite("warnings", &ktt::EnergyPrediction::warnings)
        .def_readwrite("dynamicSdJ", &ktt::EnergyPrediction::dynamicSdJ)
        .def_readwrite("baselineWeight", &ktt::EnergyPrediction::baselineWeight)
        .def_readwrite("clamped", &ktt::EnergyPrediction::clamped)
        .def_readwrite("group", &ktt::EnergyPrediction::group)
        .def_readwrite("unscaledDynamicJ", &ktt::EnergyPrediction::unscaledDynamicJ)
        .def_readwrite("pricedClockMHz", &ktt::EnergyPrediction::pricedClockMHz)
        .def_readwrite("pricedMemoryClockMHz", &ktt::EnergyPrediction::pricedMemoryClockMHz)
        .def_readwrite("clockPriced", &ktt::EnergyPrediction::clockPriced)
        .def_readwrite("temperatureKnown", &ktt::EnergyPrediction::temperatureKnown)
        .def_readwrite("busyS", &ktt::EnergyPrediction::busyS)
        .def_readwrite("gapJ", &ktt::EnergyPrediction::gapJ)
        .def_readwrite("launchJ", &ktt::EnergyPrediction::launchJ)
        .def_readwrite("effectiveClockMHz", &ktt::EnergyPrediction::effectiveClockMHz)
        .def_readwrite("relativeSd", &ktt::EnergyPrediction::relativeSd)
        .def_readwrite("clampedDynamicSdJ", &ktt::EnergyPrediction::clampedDynamicSdJ)
        .def_readwrite("unclampedDynamicJ", &ktt::EnergyPrediction::unclampedDynamicJ)
        .def_readwrite("gapSdJ", &ktt::EnergyPrediction::gapSdJ)
        .def_readwrite("subsystemJ", &ktt::EnergyPrediction::subsystemJ);

    py::class_<ktt::DeviceTelemetrySnapshot>(module, "DeviceTelemetrySnapshot")
        .def(py::init<>())
        .def_readwrite("temperatureC", &ktt::DeviceTelemetrySnapshot::temperatureC)
        .def_readwrite("smClockMHz", &ktt::DeviceTelemetrySnapshot::smClockMHz)
        .def_readwrite("memoryClockMHz", &ktt::DeviceTelemetrySnapshot::memoryClockMHz)
        .def_readwrite("powerLimitW", &ktt::DeviceTelemetrySnapshot::powerLimitW);

    py::class_<ktt::EnergyMeasurement>(module, "EnergyMeasurement")
        .def(py::init<>())
        .def_readwrite("powerW", &ktt::EnergyMeasurement::powerW)
        .def_readwrite("durationS", &ktt::EnergyMeasurement::durationS)
        .def_readwrite("wallS", &ktt::EnergyMeasurement::wallS)
        .def_readwrite("busyFraction", &ktt::EnergyMeasurement::busyFraction)
        .def_readwrite("energyJ", &ktt::EnergyMeasurement::energyJ)
        .def_readwrite("temperatureC", &ktt::EnergyMeasurement::temperatureC)
        .def_readwrite("smClockMHz", &ktt::EnergyMeasurement::smClockMHz)
        .def_readwrite("memoryClockMHz", &ktt::EnergyMeasurement::memoryClockMHz)
        .def_readwrite("sampleCount", &ktt::EnergyMeasurement::sampleCount)
        .def_readwrite("method", &ktt::EnergyMeasurement::method)
        .def("IsValid", &ktt::EnergyMeasurement::IsValid);

    py::class_<ktt::EnergyRecommendation>(module, "EnergyRecommendation")
        .def(py::init<>())
        .def_readwrite("index", &ktt::EnergyRecommendation::index)
        .def_readwrite("contenders", &ktt::EnergyRecommendation::contenders)
        .def_readwrite("values", &ktt::EnergyRecommendation::values);

    py::class_<ktt::ParetoPoint>(module, "ParetoPoint")
        .def(py::init<>())
        .def_readwrite("resultIndex", &ktt::ParetoPoint::resultIndex)
        .def_readwrite("durationS", &ktt::ParetoPoint::durationS)
        .def_readwrite("energyJ", &ktt::ParetoPoint::energyJ)
        .def_readwrite("sdJ", &ktt::ParetoPoint::sdJ)
        .def_readwrite("verified", &ktt::ParetoPoint::verified)
        .def_readwrite("operatingPoint", &ktt::ParetoPoint::operatingPoint);

    py::class_<ktt::ParetoTradeStep>(module, "ParetoTradeStep")
        .def(py::init<>())
        .def_readwrite("fromIndex", &ktt::ParetoTradeStep::fromIndex)
        .def_readwrite("toIndex", &ktt::ParetoTradeStep::toIndex)
        .def_readwrite("deltaTimeS", &ktt::ParetoTradeStep::deltaTimeS)
        .def_readwrite("deltaEnergyJ", &ktt::ParetoTradeStep::deltaEnergyJ)
        .def_readwrite("joulesPerSecond", &ktt::ParetoTradeStep::joulesPerSecond)
        .def_readwrite("zScore", &ktt::ParetoTradeStep::zScore);

    py::class_<ktt::EnergyTuningParameters>(module, "EnergyTuningParameters")
        .def(py::init<>())
        .def_readwrite("policy", &ktt::EnergyTuningParameters::policy)
        .def_readwrite("pruningMode", &ktt::EnergyTuningParameters::pruningMode)
        .def_readwrite("counterBudget", &ktt::EnergyTuningParameters::counterBudget)
        .def_readwrite("counterOrdering", &ktt::EnergyTuningParameters::counterOrdering)
        .def_readwrite("powerDrop", &ktt::EnergyTuningParameters::powerDrop)
        .def_readwrite("verifyContenders", &ktt::EnergyTuningParameters::verifyContenders)
        .def_readwrite("verifyDurationS", &ktt::EnergyTuningParameters::verifyDurationS)
        .def_readwrite("verifySlackZ", &ktt::EnergyTuningParameters::verifySlackZ)
        .def_readwrite("verifyParetoFront", &ktt::EnergyTuningParameters::verifyParetoFront)
        .def_readwrite("sustainDurationS", &ktt::EnergyTuningParameters::sustainDurationS)
        .def_readwrite("timedLaunches", &ktt::EnergyTuningParameters::timedLaunches)
        .def_readwrite("hardwareSpace", &ktt::EnergyTuningParameters::hardwareSpace)
        .def_readwrite("clockScope", &ktt::EnergyTuningParameters::clockScope)
        .def_readwrite("gapBelowBaselineW", &ktt::EnergyTuningParameters::gapBelowBaselineW)
        .def_readwrite("strictModel", &ktt::EnergyTuningParameters::strictModel);

    py::class_<ktt::EnergyReport>(module, "EnergyReport")
        .def(py::init<>())
        .def_readwrite("results", &ktt::EnergyReport::results)
        .def_readwrite("recommendation", &ktt::EnergyReport::recommendation)
        .def_readwrite("paretoFront", &ktt::EnergyReport::paretoFront)
        .def_readwrite("paretoSteps", &ktt::EnergyReport::paretoSteps)
        .def_readwrite("recommendedIndex", &ktt::EnergyReport::recommendedIndex)
        .def_readwrite("verifiedCount", &ktt::EnergyReport::verifiedCount)
        .def_readwrite("profiledCount", &ktt::EnergyReport::profiledCount)
        .def_readwrite("prunedCount", &ktt::EnergyReport::prunedCount);

    py::class_<ktt::ProgramKernelSpec>(module, "ProgramKernelSpec")
        .def(py::init<>())
        .def_readwrite("kernelId", &ktt::ProgramKernelSpec::kernelId)
        .def_readwrite("dimensions", &ktt::ProgramKernelSpec::dimensions)
        .def_readwrite("weight", &ktt::ProgramKernelSpec::weight)
        .def_readwrite("fixedConfiguration", &ktt::ProgramKernelSpec::fixedConfiguration);

    py::class_<ktt::ProgramChoice>(module, "ProgramChoice")
        .def(py::init<>())
        .def_readwrite("kernelId", &ktt::ProgramChoice::kernelId)
        .def_readwrite("configuration", &ktt::ProgramChoice::configuration)
        .def_readwrite("operatingPoint", &ktt::ProgramChoice::operatingPoint)
        .def_readwrite("prediction", &ktt::ProgramChoice::prediction)
        .def_readwrite("measurement", &ktt::ProgramChoice::measurement)
        .def_readwrite("weight", &ktt::ProgramChoice::weight)
        .def_readwrite("result", &ktt::ProgramChoice::result);

    py::class_<ktt::ProgramEnergyResult>(module, "ProgramEnergyResult")
        .def(py::init<>())
        .def_readwrite("choices", &ktt::ProgramEnergyResult::choices)
        .def_readwrite("totalEnergyJ", &ktt::ProgramEnergyResult::totalEnergyJ)
        .def_readwrite("totalTimeS", &ktt::ProgramEnergyResult::totalTimeS)
        .def_readwrite("totalSdJ", &ktt::ProgramEnergyResult::totalSdJ)
        .def_readwrite("paretoFront", &ktt::ProgramEnergyResult::paretoFront)
        .def_readwrite("paretoPortfolios", &ktt::ProgramEnergyResult::paretoPortfolios)
        .def_readwrite("paretoSteps", &ktt::ProgramEnergyResult::paretoSteps);

    const double nanVal = std::numeric_limits<double>::quiet_NaN();

    py::class_<ktt::EnergyModel>(module, "EnergyModel")
        .def(py::init<>())
        .def(py::init<const std::string&>(), py::arg("filePath"))
        .def(py::init<const ktt::EnergyModel&>())
        .def_static("LoadFromFile", &ktt::EnergyModel::LoadFromFile, py::arg("filePath"))
        .def_static("LoadFromJsonString", &ktt::EnergyModel::LoadFromJsonString,
            py::arg("jsonText"), py::arg("sourceLabel") = std::string("<memory>"))
        .def("IsValid", &ktt::EnergyModel::IsValid)
        .def("DeviceName", &ktt::EnergyModel::DeviceName, py::return_value_policy::reference)
        .def("ClockMHz", &ktt::EnergyModel::ClockMHz)
        .def("GetPowerProfilesJson", &ktt::EnergyModel::GetPowerProfilesJson)
        .def("AddedClocksMHz", &ktt::EnergyModel::AddedClocksMHz)
        .def("PricedClockMHz", &ktt::EnergyModel::PricedClockMHz, py::arg("smClockMHz"))
        .def("PricesClock", &ktt::EnergyModel::PricesClock, py::arg("smClockMHz"))
        .def("MemoryClockMHz", &ktt::EnergyModel::MemoryClockMHz)
        .def("AddedMemoryClocksMHz", &ktt::EnergyModel::AddedMemoryClocksMHz)
        .def("PricesMemoryClock", &ktt::EnergyModel::PricesMemoryClock, py::arg("memoryClockMHz"))
        .def("RelativeSd", &ktt::EnergyModel::RelativeSd)
        .def("KernelCorrection", &ktt::EnergyModel::KernelCorrection)
        .def("SetPowerLimitW", &ktt::EnergyModel::SetPowerLimitW, py::arg("watts"))
        .def("PowerLimitW", &ktt::EnergyModel::PowerLimitW)
        .def("FilePowerLimitW", &ktt::EnergyModel::FilePowerLimitW)
        .def("SetAccounting", &ktt::EnergyModel::SetAccounting,
            py::arg("accounting"), py::arg("idleW") = nanVal)
        .def("Accounting", &ktt::EnergyModel::Accounting)
        .def("IdlePowerW", &ktt::EnergyModel::IdlePowerW)
        .def("Counters", &ktt::EnergyModel::Counters)
        .def("MissingCounters", &ktt::EnergyModel::MissingCounters, py::arg("counters"))
        .def("BaselineW", &ktt::EnergyModel::BaselineW,
            py::arg("temperatureC") = nanVal, py::arg("smClockMHz") = nanVal, py::arg("memoryClockMHz") = nanVal)
        .def("Events", &ktt::EnergyModel::Events, py::arg("counters"), py::arg("kernelS"))
        .def("Predict", &ktt::EnergyModel::Predict,
            py::arg("counters"), py::arg("kernelS"), py::arg("temperatureC") = nanVal,
            py::arg("smClockMHz") = nanVal, py::arg("strict") = true, py::arg("group") = std::string(),
            py::arg("memoryClockMHz") = nanVal, py::arg("powerLimitW") = nanVal)
        .def("PredictComputation", &ktt::EnergyModel::PredictComputation,
            py::arg("launches"), py::arg("wallS"), py::arg("temperatureC") = nanVal,
            py::arg("smClockMHz") = nanVal, py::arg("gapBelowBaselineW") = 0.0,
            py::arg("strict") = true, py::arg("group") = std::string(),
            py::arg("memoryClockMHz") = nanVal, py::arg("powerLimitW") = nanVal, py::arg("gapSdW") = nanVal)
        .def("BetweenKernelsSd", &ktt::EnergyModel::BetweenKernelsSd)
        .def("BaselineSdW", &ktt::EnergyModel::BaselineSdW)
        .def("KernelScale", &ktt::EnergyModel::KernelScale,
            py::arg("group"), py::arg("predictions"), py::arg("measuredDynamicJ"), py::arg("minimum") = size_t{3})
        .def("PairSd", &ktt::EnergyModel::PairSd,
            py::arg("a"), py::arg("b"), py::arg("scaleA") = 1.0, py::arg("scaleB") = 1.0)
        .def("Recommend",
            py::overload_cast<const std::vector<ktt::EnergyPrediction>&, ktt::EnergyObjective,
                double, double, double, double>(&ktt::EnergyModel::Recommend, py::const_),
            py::arg("predictions"), py::arg("objective") = ktt::EnergyObjective::Energy,
            py::arg("z") = 2.0, py::arg("maxSlowdown") = nanVal,
            py::arg("maxEnergyIncrease") = nanVal, py::arg("slackZ") = 0.0)
        .def("Recommend",
            py::overload_cast<const std::vector<ktt::EnergyPrediction>&,
                const ktt::EnergyTradeoffPolicy&>(&ktt::EnergyModel::Recommend, py::const_),
            py::arg("predictions"), py::arg("policy"));

    module.def("ObjectiveValue", &ktt::ObjectiveValue, py::arg("prediction"), py::arg("objective"));
    module.def("ObjectiveScale", &ktt::ObjectiveScale, py::arg("prediction"), py::arg("objective"));
    module.def("ParetoFront", &ktt::ParetoFront, py::arg("predictions"));
    module.def("ParetoSteps", &ktt::ParetoSteps,
        py::arg("model"), py::arg("predictions"), py::arg("front"), py::arg("z") = 2.0);
    module.def("ParetoContenders", &ktt::ParetoContenders,
        py::arg("model"), py::arg("predictions"), py::arg("front"), py::arg("z") = 2.0);
    module.def("ContenderMargin", &ktt::ContenderMargin,
        py::arg("model"), py::arg("z") = 2.0, py::arg("smClockMHz") = nanVal,
        py::arg("memoryClockMHz") = nanVal, py::arg("includeMemoryClocks") = false);
}

#endif // KTT_PYTHON
