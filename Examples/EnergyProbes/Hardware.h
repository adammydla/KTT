// GPU hardware topology, MT4G cache-size overrides, probe memory footprints, and SM register occupancy.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include "Common.h"
#include "Options.h"

struct Hardware
{
    std::string name;
    uint32_t multiprocessors = 0;
    uint64_t globalMemory = 0;
    uint64_t sharedPerBlock = 0;
    std::optional<uint64_t> l1Size;
    std::optional<uint64_t> l2Size;
    std::optional<uint64_t> l2SegmentSize;
    std::optional<uint64_t> maxThreadsPerMultiprocessor;
    std::optional<uint64_t> registersPerMultiprocessor;
    std::optional<uint64_t> sharedPerMultiprocessor;
    std::optional<uint64_t> constantL1Size;
    std::optional<uint64_t> constantL15Size;
    uint32_t computeCapabilityMajor = 0;
    uint32_t computeCapabilityMinor = 0;

    double ComputeCapability() const { return computeCapabilityMajor + computeCapabilityMinor / 10.0; }
};

struct Footprints
{
    uint64_t minimum = 0;
    uint64_t l1 = 0;
    uint64_t l2 = 0;
    uint64_t dram = 0;
    uint64_t dramSharedWalk = 0;  // DRAM footprint of the probes whose blocks share one walk: locality, sub-sector, write-path
    uint64_t gridStripes = 1;
    uint64_t disjointFrom = 0;
    uint64_t constantL1 = 0;
    uint64_t constantL15 = 0;
};

void ApplyOverrides(Hardware& hardware, const Options& options);
Footprints ChooseFootprints(const Hardware& hardware, const Options& options);
uint64_t ResidentBlocks(uint64_t registers, uint64_t blockSize, const Hardware& hardware);
std::string ExpectedLevel(uint64_t operation, uint64_t footprint, const Hardware& hardware, const Footprints& footprints);
std::string ExpectedConstantLevel(uint64_t footprint, const Hardware& hardware, const Footprints& footprints);
