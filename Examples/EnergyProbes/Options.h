// Command-line options, presets, and validation.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <Ktt.h>
#include "Common.h"

#if defined(_MSC_VER)
inline const std::string kernelPrefix = "";
#else
inline const std::string kernelPrefix = "../";
#endif

inline const std::string defaultKernelDirectory = kernelPrefix + "../Examples/EnergyProbes/kernels/";

struct Options
{
    ktt::PlatformIndex platform = 0;
    ktt::DeviceIndex device = 0;
    std::string kernelDirectory = defaultKernelDirectory;
    std::string counterTable = defaultKernelDirectory + "../tools/counters.json";
    std::string mt4gFile;
    std::string outputPrefix = "EnergyProbes";
    std::optional<uint64_t> l1Override;
    std::optional<uint64_t> l2Override;

    std::vector<std::string> only;
    bool profile = false;
    bool ncuPass = false;
    std::vector<std::string> validate;
    uint64_t validateConfigs = 24;
    bool validateConfigsGiven = false;
    std::optional<uint64_t> validateMs;
    std::string powerReading = "auto";
    std::string validateData = "example";
    std::vector<std::string> tune;
    std::string modelFile;
    bool allowUncalibratedDevice = false;
    std::string recountCsv;
    std::string validateFromCsv;
    std::string predictCsv;
    std::string analyzePrefix;
    bool dryRun = false;

    std::string objective = "energy";
    std::optional<double> maxSlowdownPct;
    std::optional<double> maxEnergyIncreasePct;
    std::string accounting = "awake";
    std::optional<double> powerLimitW;
    std::optional<double> idleW;
    bool prune = true;
    double contenderSd = 2.0;
    std::string tuneMeasure = "none";
    std::optional<uint64_t> tuneScaleConfigs;
    double measureMarginPct = 1.0;
    uint64_t measureMax = 10;
    std::string measureTie = "lowest";
    uint64_t measureWarmupS = 0;
    uint64_t tuneSustainMs = 300;
    bool measureFront = false;
    bool lenient = false;
    std::string tuneSearch = "model";
    std::string counterOrder = "guided";
    std::string pruneMode = "power";
    uint64_t counterBudget = 50;
    std::vector<uint32_t> tuneClocksMHz;
    std::string clockCommand;
    bool tuneClockFree = false;      // --tune-clocks free: the SM clock unlocked (--clock-free-command)
    std::string clockFreeCommand;
    std::vector<uint32_t> tuneMemoryClocksMHz;
    std::string memoryClockCommand;
    std::string memoryClockResetCommand;
    std::vector<uint32_t> tunePowerLimitsW;
    std::string powerLimitCommand;
    std::string clockScope = "program";
    std::vector<std::pair<std::string, double>> programWeights;
    uint64_t clockSettleS = 5;

    std::vector<uint64_t> duties{100, 25};
    uint64_t fitMinDuty = 25;
    uint64_t launchMs = 200;
    uint64_t minTimeMs = 10000;
    uint64_t maxTimeMs = 60000;
    bool maxTimeGiven = false;
    double maxPowerDiff = 0.02;
    std::string settle = "monitor";
    double settleSemPct = 0.5;
    uint64_t warmupS = 120;
    uint64_t idleS = 20;
    uint64_t traceIntervalMs = 50;
    bool randomOrder = true;
    bool forceEnergy = false;
    bool monitor = true;
    std::optional<uint32_t> lockClockMHz;
    bool clockLockedExternally = false;
    double expectedSmClockMHz = NaN;
    double expectedMemoryClockMHz = NaN;

    uint64_t blockSize = 256;
    uint64_t blocksPerSm = 4;
    uint64_t unroll = 16;
    uint64_t burstAccesses = 64;
    uint64_t sharedBytes = 8 * KiB;
};

bool ClockIsLocked(const Options& options);
bool UseSampleBuffer(const Options& options, bool tuneMeasure, bool gpuHasBuffer);
uint64_t MeasureMs(const Options& options, bool tuneMeasure, bool buffer);
void PrintUsage();
Options ParseOptions(int argc, char** argv);
