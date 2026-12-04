// Top-level execution modes of EnergyProbesCuda.
#pragma once

#include "Options.h"

int RunProbes(const Options& options);
int RunValidation(const Options& options);
int RunRecount(const Options& options);
int RunTune(const Options& options);
int RunPredict(const Options& options);
