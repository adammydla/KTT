// Shared constants, operation codes, math/regression helpers, and CSV/JSON utilities (STL + nlohmann::json only).
#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <json.hpp>

constexpr uint64_t KiB = 1024;
constexpr uint64_t MiB = 1024 * KiB;
constexpr uint64_t GiB = 1024 * MiB;

constexpr uint64_t DefaultWidth = 16;           // bytes per access and thread: one ld.v4.u32
constexpr uint64_t SectorBytes = 32;
constexpr uint64_t LineBytes = 128;
constexpr uint64_t SmCounterEntries = 1024;     // must match SM_COUNTER_ENTRIES in kernels/Common.cuh
constexpr uint64_t ConstantWords = 16384;       // 64 KiB of constant memory, must match CONSTANT_WORDS in kernels/Constant.cu
constexpr uint64_t AtomicWidth = 4;             // bytes per atomic access and thread (32-bit atomics)
constexpr uint64_t WavefrontBytes = 128;        // a shared-memory wavefront serves up to 128 bytes
constexpr uint32_t ScatterStride = 0x9e3779b1u; // odd multiplier that places the runs of the locality probe
constexpr uint64_t WriteLocalFrameBytes = 1024; // local memory per thread, must match LOCAL_FRAME_BYTES in kernels/Write.cu
constexpr uint32_t AllSms = 0xffffffffu;        // activeSms argument of the kernels: every SM works
constexpr double ClockTolerance = 0.02;         // relative SM clock difference to baseline above which energies are withheld
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

enum LoadOp : uint64_t
{
    LoadDefault = 0,
    LoadBypass = 1, // ld.global.cg: L1 bypassed (optional group "bypass")
    LoadNone = 2,
    StoreDefault = 5,
    AtomicRed = 6,  // red.global.add.u32
    AtomicAdd = 7   // atom.global.add.u32
};

enum SharedOp : uint64_t
{
    SharedLoad = 0,
    SharedStore = 1,
    SharedRed = 2
};

enum ComputeOp : uint64_t
{
    ComputeLoop = 0,
    ComputeFfma = 1,
    ComputeDfma = 2,
    ComputeImad = 3,
    ComputeHfma2 = 4,
    ComputeHmma = 5,
    ComputeMufu = 6,
    ComputeDynamicIndex = 8,
    ComputeFfma3 = 9,
    ComputeShfl = 10,
    ComputeBar = 11,
    ComputeFfmaLoop = 12,
    ComputeImma = 13,
    ComputeDmma = 14,
    ComputeHmmaSparse = 15,
    ComputeQmmaFp8 = 16,
    ComputeOpcode = 17
};

constexpr uint64_t OpcodeCount = 19;
constexpr uint64_t OpcodeLastWithConstant = 7;
constexpr uint64_t OpcodeReuseFirst = 20;
constexpr uint64_t OpcodeReuseLast = 22;

enum WriteOp : uint64_t
{
    WriteCopy = 0,
    WriteUpdate = 1,
    WriteLocal = 2
};

std::string OperationName(uint64_t loadOp);
std::string ComputeName(uint64_t computeOp);
std::string OpcodeName(uint64_t opcode);

bool IsPowerOfTwo(uint64_t value);
uint64_t FloorPowerOfTwo(uint64_t value);
uint64_t CeilPowerOfTwo(uint64_t value);

std::string FormatBytes(uint64_t bytes);
std::string Fixed(double value, int precision);
std::string CsvValue(double value, int precision = 10);
std::string CsvText(std::string text);
void AppendNote(std::string& note, const std::string& text);
std::string SignedPercent(double fraction);
std::string JoinList(const std::vector<uint64_t>& values, const std::string& separator);

std::string ClockMismatch(const std::string& domain, double expectedMHz, double observedMHz,
    const std::vector<double>& supportedMHz, double fallbackStepMHz);

bool PowerSettled(const std::vector<double>& timesS, const std::vector<double>& powersW, const std::vector<double>& energiesJ,
    double warmupS, double tailS, double maxRelative, bool useEnergy);

nlohmann::json ToJson(double value);
void WriteCompactJson(const nlohmann::json& table, const std::string& file);
uint32_t FloatBits(float value);

struct Line
{
    double slope = NaN;
    double intercept = NaN;
    double r2 = NaN;
};

Line FitLine(const std::vector<std::pair<double, double>>& points);

// Shared unquoted CSV reader supporting CRLF line endings and pre-2026-11-11 unquoted commas in `note`.
std::vector<std::string> SplitCsvLine(const std::string& line);

struct CsvTable
{
    std::vector<std::string> header;
    std::map<std::string, size_t> columns;
    std::vector<std::vector<std::string>> rows;

    bool HasColumn(const std::string& name) const { return columns.count(name) > 0; }
    size_t ColumnIndex(const std::string& name) const;
    std::string Cell(const std::vector<std::string>& row, const std::string& name) const;
    static double Number(const std::vector<std::string>& row, size_t index);
};

CsvTable ReadCsvTable(const std::string& file, bool repairUnquotedNotes = false);
