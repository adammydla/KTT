// Probe analysis and reporting: sleep-baseline temperature OLS, dynamic energy per access, duty fits, and CSV/JSON output.
#pragma once

#include <cmath>
#include <string>
#include <vector>
#include "Common.h"
#include "Hardware.h"
#include "NvmlMonitor.h"
#include "Options.h"
#include "Rows.h"

struct BaselineModel
{
    size_t runs = 0;
    double meanW = NaN;
    double minW = NaN;
    double maxW = NaN;
    double meanTemperatureC = NaN;
    double minTemperatureC = NaN;
    double maxTemperatureC = NaN;
    double slopeWPerC = 0.0;
    bool temperatureModel = false;
    std::string note;
    double clockMHz = NaN;

    double At(const double temperatureC) const
    {
        return temperatureModel && !std::isnan(temperatureC) ? meanW + slopeWPerC * (temperatureC - meanTemperatureC) : meanW;
    }
};

struct ProbeFit
{
    std::string operation;
    std::string level;
    uint64_t footprint = 0;
    uint64_t width = 0;
    std::string duties;
    size_t points = 0;
    double pJPerAccess = NaN;
    double fixedW = NaN;
    double r2 = NaN;
};

BaselineModel FitBaseline(const std::vector<Row>& rows);
bool ClockMatched(const Row& row);
void ComputeEnergies(std::vector<Row>& rows, const BaselineModel& baseline, bool clockLocked, bool force);
std::vector<ProbeFit> FitProbes(const std::vector<Row>& rows, uint64_t minDuty);

void ReportProbeRun(std::vector<Row>& rows, const BaselineModel& baseline, const Hardware& hardware, const Options& options,
    const NvmlMonitor* monitor);
