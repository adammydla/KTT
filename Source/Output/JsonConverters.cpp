#include <cmath>
#include <limits>

#include <Output/TimeConfiguration/TimeConfiguration.h>
#include <Output/JsonConverters.h>
#include <Utility/ErrorHandling/Assert.h>

namespace ktt
{

namespace
{

void SetFiniteDouble(json& j, const char* key, const double value)
{
    if (std::isfinite(value))
    {
        j[key] = value;
    }
}

double ReadOptionalDouble(const json& j, const char* key, const double defaultVal = std::numeric_limits<double>::quiet_NaN())
{
    if (!j.contains(key) || j.at(key).is_null())
    {
        return defaultVal;
    }
    return j.at(key).get<double>();
}

bool HasNonDefaultOperatingPoint(const HardwareOperatingPoint& op)
{
    return op.freeClock || op.smClockMHz.has_value() || op.memoryClockMHz.has_value() || op.powerLimitW.has_value();
}

} // namespace

void to_json(json& j, const TunerMetadata& metadata)
{
    j = json
    {
        {"ComputeApi", metadata.GetComputeApi()},
        {"GlobalSizeType", metadata.GetGlobalSizeType()},
        {"Platform", metadata.GetPlatformName()},
        {"Device", metadata.GetDeviceName()},
        {"KttVersion", metadata.GetKttVersion()},
        {"Timestamp", metadata.GetTimestamp()},
        {"TimeUnit", metadata.GetTimeUnit()},
    };
    if (!metadata.GetPciBusId().empty())
    {
        j["PciBusId"] = metadata.GetPciBusId();
    }
}

void from_json(const json& j, TunerMetadata& metadata)
{
    metadata.SetComputeApi(j.at("ComputeApi").get<ComputeApi>());
    metadata.SetGlobalSizeType(j.at("GlobalSizeType").get<GlobalSizeType>());
    metadata.SetPlatformName(j.at("Platform").get<std::string>());
    metadata.SetDeviceName(j.at("Device").get<std::string>());
    metadata.SetKttVersion(j.at("KttVersion").get<std::string>());
    metadata.SetTimestamp(j.at("Timestamp").get<std::string>());
    metadata.SetTimeUnit(j.at("TimeUnit").get<TimeUnit>());
    if (j.contains("PciBusId") && j.at("PciBusId").is_string())
    {
        metadata.SetPciBusId(j.at("PciBusId").get<std::string>());
    }
}

void to_json(json& j, const DimensionVector& vector)
{
    j = json
    {
        {"X", vector.GetSizeX()},
        {"Y", vector.GetSizeY()},
        {"Z", vector.GetSizeZ()}
    };
}

void from_json(const json& j, DimensionVector& vector)
{
    vector.SetSizeX(j.at("X").get<size_t>());
    vector.SetSizeY(j.at("Y").get<size_t>());
    vector.SetSizeZ(j.at("Z").get<size_t>());
}

void to_json(json& j, const ParameterPair& pair)
{
    j = json
    {
        {"Name", pair.GetName()},
        {"ValueType", pair.GetValueType()}
    };

    switch (pair.GetValueType())
    {
    case ParameterValueType::Int:
        j["Value"] = std::get<int64_t>(pair.GetValue());
        break;
    case ParameterValueType::UnsignedInt:
        j["Value"] = pair.GetValueUint();
        break;
    case ParameterValueType::Double:
        j["Value"] = std::get<double>(pair.GetValue());
        break;
    case ParameterValueType::Bool:
        j["Value"] = std::get<bool>(pair.GetValue());
        break;
    case ParameterValueType::String:
        j["Value"] = pair.GetValueString();
        break;
    case ParameterValueType::CompilerParameter:
        j["Value"] = pair.GetValueString();
        break;
    default:
        KttError("Unhandled parameter value type");
    }
}

void from_json(const json& j, ParameterPair& pair)
{
    std::string name;
    j.at("Name").get_to(name);

    ParameterValueType valueType;
    j.at("ValueType").get_to(valueType);

    switch (valueType)
    {
    case ParameterValueType::Int:
    {
        int64_t valueInt;
        j.at("Value").get_to(valueInt);
        pair = ParameterPair(name, valueInt);
        break;
    }
    case ParameterValueType::UnsignedInt:
    {
        uint64_t valueUint;
        j.at("Value").get_to(valueUint);
        pair = ParameterPair(name, valueUint);
        break;
    }
    case ParameterValueType::Double:
    {
        double valueDouble;
        j.at("Value").get_to(valueDouble);
        pair = ParameterPair(name, valueDouble);
        break;
    }
    case ParameterValueType::Bool:
    {
        bool valueBool;
        j.at("Value").get_to(valueBool);
        pair = ParameterPair(name, valueBool);
        break;
    }
    case ParameterValueType::String:
    {
        std::string valueString;
        j.at("Value").get_to(valueString);
        pair = ParameterPair(name, valueString);
        break;
    }
    case ParameterValueType::CompilerParameter:
    {
        bool isCompilerParameter = true;
        std::string valueString;
        j.at("Value").get_to(valueString);
        if (valueString == "set" || valueString == "notSet")
        {
            pair = ParameterPair(name, valueString == "set", isCompilerParameter);
        }
        else
        {
            pair = ParameterPair(name, valueString, isCompilerParameter);
        }
        break;
    }
    default:
        KttError("Unhandled parameter value type");
    }
}

void to_json(json& j, const KernelConfiguration& configuration)
{
    j = json(configuration.GetPairs());
}

void from_json(const json& j, KernelConfiguration& configuration)
{
    auto pairs = j.get<std::vector<ParameterPair>>();
    configuration = KernelConfiguration(pairs);
}

void to_json(json& j, const KernelProfilingCounter& counter)
{
    j = json
    {
        {"Name", counter.GetName()},
        {"Type", counter.GetType()}
    };

    switch (counter.GetType())
    {
    case ProfilingCounterType::Int:
        j["Value"] = counter.GetValueInt();
        break;
    case ProfilingCounterType::UnsignedInt:
    case ProfilingCounterType::Throughput:
    case ProfilingCounterType::UtilizationLevel:
        j["Value"] = counter.GetValueUint();
        break;
    case ProfilingCounterType::Double:
    case ProfilingCounterType::Percent:
        j["Value"] = counter.GetValueDouble();
        break;
    default:
        KttError("Unhandled profiling counter type value");
    }
}

void from_json(const json& j, KernelProfilingCounter& counter)
{
    std::string name;
    j.at("Name").get_to(name);

    ProfilingCounterType type;
    j.at("Type").get_to(type);

    switch (type)
    {
    case ProfilingCounterType::Int:
        int64_t valueInt;
        j.at("Value").get_to(valueInt);
        counter = KernelProfilingCounter(name, type, valueInt);
        break;
    case ProfilingCounterType::UnsignedInt:
    case ProfilingCounterType::Throughput:
    case ProfilingCounterType::UtilizationLevel:
        uint64_t valueUint;
        j.at("Value").get_to(valueUint);
        counter = KernelProfilingCounter(name, type, valueUint);
        break;
    case ProfilingCounterType::Double:
    case ProfilingCounterType::Percent:
        double valueDouble;
        j.at("Value").get_to(valueDouble);
        counter = KernelProfilingCounter(name, type, valueDouble);
        break;
    default:
        KttError("Unhandled profiling counter type value");
    }
}

void to_json(json& j, const KernelCompilationData& data)
{
    j = json
    {
        {"MaxWorkGroupSize", data.m_MaxWorkGroupSize},
        {"LocalMemorySize", data.m_LocalMemorySize},
        {"PrivateMemorySize", data.m_PrivateMemorySize},
        {"ConstantMemorySize", data.m_ConstantMemorySize},
        {"RegistersCount", data.m_RegistersCount},
    };
}

void from_json(const json& j, KernelCompilationData& data)
{
    j.at("MaxWorkGroupSize").get_to(data.m_MaxWorkGroupSize);
    j.at("LocalMemorySize").get_to(data.m_LocalMemorySize);
    j.at("PrivateMemorySize").get_to(data.m_PrivateMemorySize);
    j.at("ConstantMemorySize").get_to(data.m_ConstantMemorySize);
    j.at("RegistersCount").get_to(data.m_RegistersCount);
}

void to_json(json& j, const KernelProfilingData& data)
{
    j = json
    {
        {"Counters", data.GetCounters()},
        {"RemainingProfilingRuns", data.GetRemainingProfilingRuns()}
    };
}

void from_json(const json& j, KernelProfilingData& data)
{
    uint64_t remainingRuns;
    j.at("RemainingProfilingRuns").get_to(remainingRuns);

    if (remainingRuns == 0)
    {
        data.SetCounters(j.at("Counters").get<std::vector<KernelProfilingCounter>>());
    }
    else
    {
        data = KernelProfilingData(remainingRuns);
    }
}

void to_json(json& j, const ComputationResult& result)
{
    const auto& time = TimeConfiguration::GetInstance();

    j = json
    {
        {"KernelFunction", result.GetKernelFunction()},
        {"Duration", time.ConvertFromNanosecondsDouble(result.GetDuration())},
        {"Overhead", time.ConvertFromNanosecondsDouble(result.GetOverhead())},
        {"CompilationOverhead", time.ConvertFromNanosecondsDouble(result.GetCompilationOverhead())},
        {"GlobalSize", result.GetGlobalSize()},
        {"LocalSize", result.GetLocalSize()}
    };

    if (result.HasCompilationData())
    {
        j["CompilationData"] = result.GetCompilationData();
    }

    if (result.HasProfilingData())
    {
        j["ProfilingData"] = result.GetProfilingData();
    }

    if (result.HasPowerData())
    {
        j["PowerUsage"] = result.GetPowerUsage();
        j["EnergyConsumption"] = result.GetEnergyConsumption();
    }

    if (result.HasTemperatureData())
    {
        j["Temperature"] = result.GetTemperature();
    }

    if (result.HasSMFrequencyData())
    {
        j["SMFrequency"] = result.GetSMFrequency();
    }

    if (result.HasMemoryFrequencyData())
    {
        j["MemoryFrequency"] = result.GetMemoryFrequency();
    }

    if (result.HasFanSpeedData())
    {
        j["FanSpeed"] = result.GetFanSpeed();
    }

    if (result.HasDurationStdevData())
    {
        j["DurationStdev"] = time.ConvertFromNanosecondsDouble(result.GetDurationStdev());
    }

    if (result.HasMeasuredEnergyData())
    {
        j["MeasuredEnergyJ"] = result.GetMeasuredEnergyJ();
    }
}

void from_json(const json& j, ComputationResult& result)
{
    std::string kernelFunction;
    j.at("KernelFunction").get_to(kernelFunction);
    result = ComputationResult(kernelFunction);

    const auto& time = TimeConfiguration::GetInstance();

    double duration;
    j.at("Duration").get_to(duration);
    const Nanoseconds durationNs = time.ConvertToNanosecondsDouble(duration);

    double overhead;
    j.at("Overhead").get_to(overhead);
    const Nanoseconds overheadNs = time.ConvertToNanosecondsDouble(overhead);

    double compilationOverhead;
    j.at("CompilationOverhead").get_to(compilationOverhead);
    const Nanoseconds overheadCompNs = time.ConvertToNanosecondsDouble(compilationOverhead);

    result.SetDurationData(durationNs, overheadNs, overheadCompNs);

    DimensionVector globalSize;
    j.at("GlobalSize").get_to(globalSize);

    DimensionVector localSize;
    j.at("LocalSize").get_to(localSize);

    result.SetSizeData(globalSize, localSize);

    if (j.contains("CompilationData"))
    {
        KernelCompilationData data;
        j.at("CompilationData").get_to(data);

        auto uniqueData = std::make_unique<KernelCompilationData>(data);
        result.SetCompilationData(std::move(uniqueData));
    }

    if (j.contains("ProfilingData"))
    {
        KernelProfilingData data;
        j.at("ProfilingData").get_to(data);

        auto uniqueData = std::make_unique<KernelProfilingData>(data);
        result.SetProfilingData(std::move(uniqueData));
    }

    if (j.contains("PowerUsage"))
    {
        uint32_t powerUsage;
        j.at("PowerUsage").get_to(powerUsage);
        result.SetPowerUsage(powerUsage);
    }

    if (j.contains("Temperature"))
    {
        double temperature;
        j.at("Temperature").get_to(temperature);
        result.SetTemperature(temperature);
    }

    if (j.contains("MeasuredEnergyJ"))
    {
        double measuredEnergyJ;
        j.at("MeasuredEnergyJ").get_to(measuredEnergyJ);
        result.SetMeasuredEnergyJ(measuredEnergyJ);
    }

    if (j.contains("SMFrequency"))
    {
        uint32_t frequency;
        j.at("SMFrequency").get_to(frequency);
        result.SetSMFrequency(frequency);
    }

    if (j.contains("MemoryFrequency"))
    {
        uint32_t frequency;
        j.at("MemoryFrequency").get_to(frequency);
        result.SetMemoryFrequency(frequency);
    }

    if (j.contains("FanSpeed"))
    {
        int32_t fanSpeed;
        j.at("FanSpeed").get_to(fanSpeed);
        result.SetFanSpeed(fanSpeed);
    }
}

void to_json(json& j, const HardwareOperatingPoint& point)
{
    j = json{{"FreeClock", point.freeClock}};
    if (point.smClockMHz.has_value() && std::isfinite(*point.smClockMHz))
    {
        j["SmClockMHz"] = *point.smClockMHz;
    }
    if (point.memoryClockMHz.has_value() && std::isfinite(*point.memoryClockMHz))
    {
        j["MemoryClockMHz"] = *point.memoryClockMHz;
    }
    if (point.powerLimitW.has_value() && std::isfinite(*point.powerLimitW))
    {
        j["PowerLimitW"] = *point.powerLimitW;
    }
}

void from_json(const json& j, HardwareOperatingPoint& point)
{
    point = HardwareOperatingPoint{};
    if (j.contains("FreeClock"))
    {
        j.at("FreeClock").get_to(point.freeClock);
    }
    if (j.contains("SmClockMHz") && !j.at("SmClockMHz").is_null())
    {
        point.smClockMHz = j.at("SmClockMHz").get<double>();
    }
    if (j.contains("MemoryClockMHz") && !j.at("MemoryClockMHz").is_null())
    {
        point.memoryClockMHz = j.at("MemoryClockMHz").get<double>();
    }
    if (j.contains("PowerLimitW") && !j.at("PowerLimitW").is_null())
    {
        point.powerLimitW = j.at("PowerLimitW").get<double>();
    }
}

void to_json(json& j, const EnergyPrediction& prediction)
{
    j = json
    {
        {"Label", prediction.label},
        {"Clamped", prediction.clamped},
        {"Group", prediction.group},
        {"ClockPriced", prediction.clockPriced},
        {"TemperatureKnown", prediction.temperatureKnown},
        {"SubsystemJ", prediction.subsystemJ}
    };
    SetFiniteDouble(j, "EnergyJ", prediction.energyJ);
    SetFiniteDouble(j, "SdJ", prediction.sdJ);
    SetFiniteDouble(j, "DynamicJ", prediction.dynamicJ);
    SetFiniteDouble(j, "BaselineJ", prediction.baselineJ);
    SetFiniteDouble(j, "KernelS", prediction.kernelS);
    SetFiniteDouble(j, "DynamicSdJ", prediction.dynamicSdJ);
    SetFiniteDouble(j, "BaselineWeight", prediction.baselineWeight);
    SetFiniteDouble(j, "UnscaledDynamicJ", prediction.unscaledDynamicJ);
    SetFiniteDouble(j, "PricedClockMHz", prediction.pricedClockMHz);
    SetFiniteDouble(j, "PricedMemoryClockMHz", prediction.pricedMemoryClockMHz);
    SetFiniteDouble(j, "BusyS", prediction.busyS);
    SetFiniteDouble(j, "GapJ", prediction.gapJ);
    SetFiniteDouble(j, "EffectiveClockMHz", prediction.effectiveClockMHz);
    SetFiniteDouble(j, "RelativeSd", prediction.relativeSd);
    SetFiniteDouble(j, "ClampedDynamicSdJ", prediction.clampedDynamicSdJ);
    SetFiniteDouble(j, "UnclampedDynamicJ", prediction.unclampedDynamicJ);
    SetFiniteDouble(j, "GapSdJ", prediction.gapSdJ);

    if (!prediction.events.empty())
    {
        json jEvents = json::array();
        for (const auto& ev : prediction.events)
        {
            jEvents.push_back(json{{"Name", ev.first}, {"Value", ev.second}});
        }
        j["Events"] = std::move(jEvents);
    }
    if (!prediction.warnings.empty())
    {
        j["Warnings"] = prediction.warnings;
    }
    if (!prediction.launchJ.empty())
    {
        json jLaunches = json::array();
        for (const auto& item : prediction.launchJ)
        {
            jLaunches.push_back(json{{"Name", item.first}, {"Value", item.second}});
        }
        j["LaunchJ"] = std::move(jLaunches);
    }
}

void from_json(const json& j, EnergyPrediction& prediction)
{
    prediction = EnergyPrediction{};
    prediction.label = j.value("Label", std::string());
    prediction.energyJ = ReadOptionalDouble(j, "EnergyJ", 0.0);
    prediction.sdJ = ReadOptionalDouble(j, "SdJ", 0.0);
    prediction.dynamicJ = ReadOptionalDouble(j, "DynamicJ", 0.0);
    prediction.baselineJ = ReadOptionalDouble(j, "BaselineJ", 0.0);
    prediction.kernelS = ReadOptionalDouble(j, "KernelS", 0.0);
    prediction.dynamicSdJ = ReadOptionalDouble(j, "DynamicSdJ", 0.0);
    prediction.baselineWeight = ReadOptionalDouble(j, "BaselineWeight", 1.0);
    prediction.clamped = j.value("Clamped", false);
    prediction.group = j.value("Group", std::string());
    prediction.unscaledDynamicJ = ReadOptionalDouble(j, "UnscaledDynamicJ", 0.0);
    prediction.pricedClockMHz = ReadOptionalDouble(j, "PricedClockMHz");
    prediction.pricedMemoryClockMHz = ReadOptionalDouble(j, "PricedMemoryClockMHz");
    prediction.clockPriced = j.value("ClockPriced", true);
    prediction.temperatureKnown = j.value("TemperatureKnown", false);
    prediction.busyS = ReadOptionalDouble(j, "BusyS", 0.0);
    prediction.gapJ = ReadOptionalDouble(j, "GapJ", 0.0);
    prediction.effectiveClockMHz = ReadOptionalDouble(j, "EffectiveClockMHz");
    prediction.relativeSd = ReadOptionalDouble(j, "RelativeSd");
    prediction.clampedDynamicSdJ = ReadOptionalDouble(j, "ClampedDynamicSdJ", 0.0);
    prediction.unclampedDynamicJ = ReadOptionalDouble(j, "UnclampedDynamicJ", 0.0);
    prediction.gapSdJ = ReadOptionalDouble(j, "GapSdJ", 0.0);

    if (j.contains("SubsystemJ") && j.at("SubsystemJ").is_array())
    {
        const auto& arr = j.at("SubsystemJ");
        for (size_t i = 0; i < prediction.subsystemJ.size() && i < arr.size(); ++i)
        {
            prediction.subsystemJ[i] = arr[i].get<double>();
        }
    }
    if (j.contains("Events") && j.at("Events").is_array())
    {
        for (const auto& item : j.at("Events"))
        {
            prediction.events.emplace_back(item.at("Name").get<std::string>(), item.at("Value").get<double>());
        }
    }
    if (j.contains("Warnings") && j.at("Warnings").is_array())
    {
        prediction.warnings = j.at("Warnings").get<std::vector<std::string>>();
    }
    if (j.contains("LaunchJ") && j.at("LaunchJ").is_array())
    {
        for (const auto& item : j.at("LaunchJ"))
        {
            prediction.launchJ.emplace_back(item.at("Name").get<std::string>(), item.at("Value").get<double>());
        }
    }
}

void to_json(json& j, const EnergyMeasurement& measurement)
{
    j = json
    {
        {"SampleCount", measurement.sampleCount},
        {"Method", measurement.method}
    };
    SetFiniteDouble(j, "PowerW", measurement.powerW);
    SetFiniteDouble(j, "DurationS", measurement.durationS);
    SetFiniteDouble(j, "WallS", measurement.wallS);
    SetFiniteDouble(j, "BusyFraction", measurement.busyFraction);
    SetFiniteDouble(j, "EnergyJ", measurement.energyJ);
    SetFiniteDouble(j, "TemperatureC", measurement.temperatureC);
    SetFiniteDouble(j, "SmClockMHz", measurement.smClockMHz);
    SetFiniteDouble(j, "MemoryClockMHz", measurement.memoryClockMHz);
}

void from_json(const json& j, EnergyMeasurement& measurement)
{
    measurement = EnergyMeasurement{};
    measurement.powerW = ReadOptionalDouble(j, "PowerW");
    measurement.durationS = ReadOptionalDouble(j, "DurationS");
    measurement.wallS = ReadOptionalDouble(j, "WallS");
    measurement.busyFraction = ReadOptionalDouble(j, "BusyFraction");
    measurement.energyJ = ReadOptionalDouble(j, "EnergyJ");
    measurement.temperatureC = ReadOptionalDouble(j, "TemperatureC");
    measurement.smClockMHz = ReadOptionalDouble(j, "SmClockMHz");
    measurement.memoryClockMHz = ReadOptionalDouble(j, "MemoryClockMHz");
    measurement.sampleCount = j.value("SampleCount", size_t{0});
    measurement.method = j.value("Method", std::string());
}

void to_json(json& j, const KernelResult& result)
{
    const auto& time = TimeConfiguration::GetInstance();

    j = json
    {
        {"KernelName", result.GetKernelName()},
        {"Status", result.GetStatus()},
        {"TotalDuration", time.ConvertFromNanosecondsDouble(result.GetTotalDuration())},
        {"TotalOverhead", time.ConvertFromNanosecondsDouble(result.GetTotalOverhead())},
        {"ExtraDuration", time.ConvertFromNanosecondsDouble(result.GetExtraDuration())},
        {"DataMovementOverhead", time.ConvertFromNanosecondsDouble(result.GetDataMovementOverhead())},
        {"ValidationOverhead", time.ConvertFromNanosecondsDouble(result.GetValidationOverhead())},
        {"SearcherOverhead", time.ConvertFromNanosecondsDouble(result.GetSearcherOverhead())},
        {"CompilationOverhead", time.ConvertFromNanosecondsDouble(result.GetCompilationOverhead())},
        {"ProfilingOverhead", time.ConvertFromNanosecondsDouble(result.GetProfilingTotalOverhead())},
        {"PreciseMeasurementOverhead", time.ConvertFromNanosecondsDouble(result.GetPreciseMeasurementOverhead())},
        {"Configuration", result.GetConfiguration()},
        {"ComputationResults", result.GetResults()},
        {"Timestamp", result.GetTimestamp()}
    };

    if (result.HasEnergyPrediction())
    {
        j["EnergyPrediction"] = result.GetEnergyPrediction();
    }
    if (result.HasEnergyMeasurement())
    {
        j["EnergyMeasurement"] = result.GetEnergyMeasurement();
    }
    if (HasNonDefaultOperatingPoint(result.GetOperatingPoint()))
    {
        j["OperatingPoint"] = result.GetOperatingPoint();
    }
}

void from_json(const json& j, KernelResult& result)
{
    std::string kernelName;
    j.at("KernelName").get_to(kernelName);

    KernelConfiguration configuration;
    j.at("Configuration").get_to(configuration);
    
    std::vector<ComputationResult> results;
    j.at("ComputationResults").get_to(results);

    std::string timestamp;
    j.at("Timestamp").get_to(timestamp);

    result = KernelResult(kernelName, configuration, results, timestamp);

    ResultStatus status;
    j.at("Status").get_to(status);
    result.SetStatus(status);

    const auto& time = TimeConfiguration::GetInstance();

    double extraDuration;
    j.at("ExtraDuration").get_to(extraDuration);
    const Nanoseconds extraDurationNs = time.ConvertToNanosecondsDouble(extraDuration);
    result.SetExtraDuration(extraDurationNs);

    double dataMovementOverhead;
    j.at("DataMovementOverhead").get_to(dataMovementOverhead);
    const Nanoseconds dataMovementOverheadNs = time.ConvertToNanosecondsDouble(dataMovementOverhead);
    result.SetDataMovementOverhead(dataMovementOverheadNs);

    double validationOverhead;
    j.at("ValidationOverhead").get_to(validationOverhead);
    const Nanoseconds validationOverheadNs = time.ConvertToNanosecondsDouble(validationOverhead);
    result.SetValidationOverhead(validationOverheadNs);

    double searcherOverhead;
    j.at("SearcherOverhead").get_to(searcherOverhead);
    const Nanoseconds searcherOverheadNs = time.ConvertToNanosecondsDouble(searcherOverhead);
    result.SetSearcherOverhead(searcherOverheadNs);

    double preciseMeasurementOverhead = 0.0;
    if (j.contains("PreciseMeasurementOverhead"))
        j.at("PreciseMeasurementOverhead").get_to(preciseMeasurementOverhead);
    const Nanoseconds preciseMeasurementOverheadNs = time.ConvertToNanosecondsDouble(preciseMeasurementOverhead);
    result.SetPreciseMeasurementOverhead(preciseMeasurementOverheadNs);

    if (j.contains("EnergyPrediction") && !j.at("EnergyPrediction").is_null())
    {
        result.SetEnergyPrediction(j.at("EnergyPrediction").get<EnergyPrediction>());
    }
    if (j.contains("EnergyMeasurement") && !j.at("EnergyMeasurement").is_null())
    {
        result.SetEnergyMeasurement(j.at("EnergyMeasurement").get<EnergyMeasurement>());
    }
    if (j.contains("OperatingPoint") && !j.at("OperatingPoint").is_null())
    {
        result.SetOperatingPoint(j.at("OperatingPoint").get<HardwareOperatingPoint>());
    }
}

} // namespace ktt
