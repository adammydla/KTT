// Measured row representation (probe, sleep baseline, or idle reading), trace-to-row mapping, and probe CSV I/O.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "Common.h"
#include "NvmlMonitor.h"

struct LaunchStats
{
    uint64_t accesses = 0;
    uint64_t launches = 0;
    double meanActiveSeconds = 0.0;
    std::string placement;
    double measureS = NaN;
    int powerSettled = -1;
    bool monitorSettle = false;
    std::optional<TraceSummary> trace;
};

using StatsMap = std::map<std::string, LaunchStats>;

struct Row
{
    std::string probe;
    std::string operation;
    std::string level;
    uint64_t footprint = 0;
    uint64_t width = 0;
    uint64_t duty = 100;
    bool valid = false;
    bool hasPower = false;
    double powerW = NaN;
    double durationS = NaN;
    double energyJ = NaN;
    double smClockMHz = NaN;
    double memoryClockMHz = NaN;
    double temperatureC = NaN;
    double fanPct = NaN;
    uint64_t accesses = 0;
    uint64_t launches = 0;
    double activeS = NaN;
    double bandwidthGBs = NaN;
    double counterPowerW = NaN;
    double tracePowerW = NaN;
    double instantPowerW = NaN;
    double averagePowerW = NaN;
    double minClockMHz = NaN;
    double maxClockMHz = NaN;
    std::string limiters;
    uint64_t registers = 0;
    uint64_t blocksPerSmFit = 0;
    double measureS = NaN;
    int powerSettled = -1;
    double powerSpreadPct = NaN;
    double clockDifference = NaN;
    double baselineW = NaN;
    double dynamicJ = NaN;
    double pJPerAccess = NaN;
    std::string note;
    std::map<std::string, double> counters;
};

bool IsProbeRow(const Row& row);

// Copies second-half NVML trace cross-check fields onto `row`, and optionally sets the primary power/clock/temperature fields.
void ApplyTraceToRow(Row& row, const TraceSummary& trace, bool asPrimaryReading);

void WriteCsv(const std::vector<Row>& rows, const std::string& file);

std::vector<Row> ReadCsv(const std::string& file);
