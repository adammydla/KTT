// Declarative probe plan: all 22 probe groups (12 calibration + 10 optional), grid-walk L2 reach check, and setup summary.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "Hardware.h"
#include "Options.h"

enum class ProbeKernel
{
    Global,
    Compute,
    Shared,
    Banks,
    Constant,
    Scatter,
    Partial,
    Write,
    Latency
};

struct ProbeGroup
{
    std::string name;
    std::string probe;
    ProbeKernel kernel;
    std::vector<std::pair<std::string, std::vector<uint64_t>>> parameters;
    std::function<bool(const std::vector<uint64_t>&)> allowed;
    std::vector<uint64_t> duties;
    bool placement;
    std::string description;
    bool optional = false;
};

uint64_t GridWalkPerSm(uint64_t footprint, uint64_t multiprocessors, uint64_t blocksPerSm, uint64_t sectorsPerBlock);
bool GridWalkReachesL2(const Options& options, const Hardware& hardware, const Footprints& footprints);
// What the rows probe walks of its footprint: every working thread a row of its own, of a power of two of words (kernels/Latency.cu).
uint64_t RowsWalk(uint64_t footprint, uint64_t blocks, uint64_t workingThreadsPerBlock);
std::vector<ProbeGroup> ProbeGroups(const Options& options, const Hardware& hardware, const Footprints& footprints);
const std::vector<std::string>& ProbeGroupNames();
size_t Configurations(const ProbeGroup& group);
std::string SlowPaths(uint32_t major, uint32_t minor);
void DescribeSetup(const Hardware& hardware, const Options& options, const Footprints& footprints,
    const std::vector<ProbeGroup>& groups);
