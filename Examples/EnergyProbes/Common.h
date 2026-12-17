// Shared constants, operation codes, math/regression helpers, and CSV/JSON utilities (STL + nlohmann::json only).
#pragma once

#include <algorithm>
#include <cmath>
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
constexpr double SameClock = 0.01;              // closer than this is the same clock: NVML reads the RTX 5050's 1800 MHz lock as 1792
constexpr double IgnoredClock = 0.05;           // further than this from --expect-clock the GPU did not apply the lock: the run stops
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
// 2026-12-05: KTT's duration of a launch is the kernel's GPU time plus about KttEventOverheadS, or the host's work between
// the launch and its end event, whichever is longer. That work is the NVML hook of a KTT built with --power-usage: one round
// of NVML calls per launch, 0.65 ms on the RTX 3090 server, 1.4 ms on the RTX 4060 Ti's, 7 ms on the RTX 2080 Ti's.
constexpr double KttEventOverheadS = 25e-6;
constexpr double HostBoundS = 0.1e-3;  // KTT's duration more than this above the GPU time: the launch was host-bound
constexpr double HostMargin = 1.05;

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
constexpr uint64_t OpcodeSimpleFirst = 23;  // minimum/maximum, compare and select, additions of three and of two operands
constexpr uint64_t OpcodeSimpleLast = 28;

enum WriteOp : uint64_t
{
    WriteCopy = 0,
    WriteUpdate = 1,
    WriteLocal = 2
};

std::string OperationName(uint64_t loadOp);
std::string ComputeName(uint64_t computeOp);
std::string OpcodeName(uint64_t opcode);

// The kernel's own time per launch in a power-measurement window (or a sustained timing run) from KTT's mean duration
// there (kttWindowS) less KttEventOverheadS. A launch whose short burst was host-bound (KTT's duration kttBurstS more
// than HostBoundS above the burst's GPU time burstS) shows the kernel only when it outlasts the host's part by
// HostMargin; otherwise its time cannot be read, and burstS is kept.
inline double WindowKernelS(const double kttWindowS, const double kttBurstS, const double burstS)
{
    if (!(kttWindowS > 0.0))
    {
        return burstS;
    }
    const double kernelS = std::max(kttWindowS - KttEventOverheadS, 0.0);
    if (!(burstS > 0.0))
    {
        return kernelS;
    }
    const bool hostBound = kttBurstS > 0.0 && kttBurstS - burstS > HostBoundS;
    if (hostBound && kernelS < HostMargin * (kttBurstS - KttEventOverheadS))
    {
        return burstS;
    }
    return kernelS;
}

// The kernel's time in a measured launch: at most the wall time per launch. Now and then the one profiled launch runs slower
// than all launches measured (RTX 4060 Ti, 2026-12-13: transpose, up to twice as long); until 2026-12-16 the wall time was
// stretched to it, and the energy with it.
inline double LaunchKernelS(const double kernelS, const double wallS)
{
    return wallS > 0.0 && kernelS > wallS ? wallS : kernelS;
}
// Whether two SM clocks differ by more than ClockTolerance (both known).
inline bool ClockMoved(const double timedMHz, const double measuredMHz)
{
    return timedMHz > 0.0 && measuredMHz > 0.0 && std::abs(measuredMHz / timedMHz - 1.0) > ClockTolerance;
}

// A run of back-to-back launches with a measured part: from the first launch boundary after SkipShare of the run to the
// run's end. Power, wall time and launch count must all come from this part. Until 2026-12-16 the power came from the
// second half and the wall time from the whole run, so an idle pause was charged at the wrong power (RTX 4060 Ti: gemm off
// by up to 16 %).
class MeasureWindow
{
public:
    static constexpr double SkipShare = 0.5;

    // skip: false measures the whole run (a power meter that cannot be told where the measured part starts)
    explicit MeasureWindow(const double seconds, const bool skip = true) : m_Seconds(seconds), m_Started(!skip) {}

    // A launch ended nowS after the run began. True when the measured part starts here.
    bool Launched(const double nowS)
    {
        ++m_Launches;
        m_NowS = nowS;
        if (m_Started || nowS < SkipShare * m_Seconds)
        {
            return false;
        }
        m_Started = true;
        m_Skipped = m_Launches;
        m_FromS = nowS;
        return true;
    }

    bool Started() const { return m_Started; }
    bool Done() const { return m_Started && Launches() > 0 && m_NowS >= m_Seconds; }
    uint64_t Skipped() const { return m_Skipped; }              // launches before the measured part
    uint64_t Launches() const { return m_Launches - m_Skipped; } // launches in it
    double WallS() const                                        // wall time per launch in it
    {
        return m_Started && Launches() > 0 ? (m_NowS - m_FromS) / static_cast<double>(Launches()) : NaN;
    }

private:
    double m_Seconds;
    bool m_Started;
    uint64_t m_Launches = 0;
    uint64_t m_Skipped = 0;
    double m_NowS = 0.0;
    double m_FromS = 0.0;
};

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
// How far an operating point's SM clock is from the model's calibration clock (0 within SameClock; a point that sets no clock (0)
// counts as at it, a free clock (-1) as furthest): the counter pass runs at the nearest one. Until 2026-12-17 the clocks had to be
// equal, so a model calibrated at "1792 MHz" was searched at 900 MHz although 1800 MHz was in the list (RTX 5050).
double ClockDistance(double pointMHz, double calibrationMHz);

bool PowerSettled(const std::vector<double>& timesS, const std::vector<double>& powersW, const std::vector<double>& energiesJ,
    double warmupS, double tailS, double maxRelative, bool useEnergy);

// The time-weighted mean of power samples over [fromS, toS]; each sample stands for the time nearest to it (times ascending).
double WindowMeanW(const std::vector<double>& timesS, const std::vector<double>& powersW, double fromS, double toS);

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
