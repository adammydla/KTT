#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <tuple>

#include "ProbePlan.h"

namespace
{

std::vector<ProbeGroup> AllProbeGroups(const Options& options, const Hardware& hardware, const Footprints& footprints)
{
    const uint64_t l1 = footprints.l1;
    const uint64_t l2 = footprints.l2;
    const uint64_t dram = footprints.dram;
    const uint64_t walk = footprints.dramSharedWalk;
    const uint64_t localDram = WriteLocalFrameBytes * options.blockSize * options.blocksPerSm;
    const std::vector<uint64_t> fullRate = {100};
    const std::pair<std::string, std::vector<uint64_t>> stripes = {"GRID_STRIPES", {footprints.gridStripes}};
    const std::pair<std::string, std::vector<uint64_t>> shared = {"SMEM_BYTES", {options.sharedBytes}};
    using Values = const std::vector<uint64_t>&;

    std::set<std::tuple<uint64_t, uint64_t, uint64_t>> global;
    std::set<std::tuple<uint64_t, uint64_t, uint64_t>> streams;
    for (const uint64_t width : {4, 8, 16})
    {
        global.insert({{LoadDefault, l1, width}, {LoadDefault, l2, width}, {LoadDefault, dram, width}, {LoadNone, l1, width}});
    }
    for (const uint64_t footprint : {l2, dram})
    {
        global.insert({{StoreDefault, footprint, 4}, {StoreDefault, footprint, 16}, {AtomicRed, footprint, AtomicWidth},
            {AtomicAdd, footprint, AtomicWidth}});
    }
    for (const uint64_t width : {4, 16})
    {
        streams.insert({{LoadDefault, l1, width}, {LoadDefault, l2, width}, {LoadDefault, dram, width},
            {StoreDefault, l2, width}, {StoreDefault, dram, width}});
    }

    const auto in = [](const std::set<std::tuple<uint64_t, uint64_t, uint64_t>>& plan)
    {
        return [plan](Values v) { return plan.count({v[0], v[1], v[2]}) > 0; };
    };

    const uint32_t major = hardware.computeCapabilityMajor;
    const uint32_t minor = hardware.computeCapabilityMinor;
    std::vector<uint64_t> compute = {ComputeLoop, ComputeFfma, ComputeDfma, ComputeImad, ComputeHfma2, ComputeMufu,
        ComputeFfma3, ComputeShfl, ComputeBar, ComputeFfmaLoop, ComputeDynamicIndex};
    if (major >= 7 || major == 0)
    {
        compute.push_back(ComputeHmma);
    }
    if (major >= 8 || major == 0)
    {
        compute.push_back(ComputeImma);
    }

    std::vector<uint64_t> tensor;
    if (major >= 8 || major == 0)
    {
        tensor = {ComputeDmma, ComputeHmmaSparse};
    }
    if ((major == 8 && minor == 9) || major == 12 || major == 0)
    {
        tensor.push_back(ComputeQmmaFp8);
    }

    std::vector<uint64_t> opcodes(OpcodeCount);
    std::iota(opcodes.begin(), opcodes.end(), uint64_t{1});
    for (uint64_t opcode = OpcodeSimpleFirst; opcode <= OpcodeSimpleLast; ++opcode)
    {
        opcodes.push_back(opcode);
    }

    return {
        {"global", "global", ProbeKernel::Global,
            {{"LOAD_OP", {LoadDefault, LoadNone, StoreDefault, AtomicRed, AtomicAdd}}, {"FOOTPRINT", {l1, l2, dram}},
                {"WIDTH", {4, 8, 16}}, stripes},
            in(global), options.duties, true,
            "ld of 4, 8, 16 B at L1, L2, DRAM; the no-load loop; st of 4, 16 B and 32-bit red, atom at L2, DRAM"},
        {"compute", "compute", ProbeKernel::Compute, {{"COMPUTE_OP", compute}}, {}, options.duties, false,
            "the empty loop, FFMA (x * x + c and three registers), DFMA, IMAD, HFMA2, HMMA, IMMA, MUFU, shuffle, barrier, the "
            "FFMA loop with branches, FFMA accumulators with a runtime index"},
        {"lanes", "compute", ProbeKernel::Compute, {{"COMPUTE_OP", {ComputeFfma, ComputeImad}}, {"COMPUTE_LANES", {1, 8}}},
            {}, options.duties, false,
            "optional (--only lanes): FFMA and IMAD in 1 or 8 lanes of every warp, the others branching around them "
            "(partly idle warps); checks, not in the fit", true},
        {"shared", "shared", ProbeKernel::Shared, {shared, {"SHARED_OP", {SharedLoad, SharedStore, SharedRed}}}, {},
            options.duties, false, "conflict-free ld.shared, st.shared (16 B) and red.shared"},
        {"latency", "latency", ProbeKernel::Latency,
            {{"FOOTPRINT", {l2, dram}}, {"WIDTH", {4}}, {"CHAINS", {1, 4, 16}}, {"ACTIVE_WARPS", {1, 2, 4, 8}}}, {}, fullRate,
            false, "chains of dependent 4-byte loads at L2, DRAM: 1, 4 or 16 chains per warp, 1, 2, 4 or 8 working warps per "
            "block (steady traffic from about 100 to 900 GB/s at DRAM, which pins the DRAM busy event's shape)"},
        {"rows", "rows", ProbeKernel::Latency,
            {{"FOOTPRINT", {dram}}, {"WIDTH", {4}}, {"CHAINS", {1}}, {"ROWS", {1}}, {"ACTIVE_WARPS", {1, 2, 4, 8}}}, {}, fullRate,
            false, "every thread walking a row of its own (4-byte words, one thread per matrix row) at DRAM, 1, 2, 4 or 8 "
            "working warps per block"},
        {"banks", "banks", ProbeKernel::Banks,
            {shared, {"SHARED_OP", {SharedLoad, SharedStore}}, {"SHARED_WIDTH", {4, 16}}, {"BANK_WAYS", {1, 8}}},
            [](Values v) { return v[2] * v[3] <= WavefrontBytes; }, options.duties, false,
            "ld.shared, st.shared of 4, 16 B with 1 and 8 times the wavefronts of the conflict-free access"},
        {"constant", "constant", ProbeKernel::Constant, {{"CONST_BYTES", {footprints.constantL1, footprints.constantL15}}},
            {}, options.duties, true, "ld.const (one word per warp access) at the constant L1 and L1.5"},
        {"locality", "locality", ProbeKernel::Scatter,
            {{"LOAD_OP", {LoadDefault, StoreDefault}}, {"FOOTPRINT", {l2, walk}}, {"WIDTH", {DefaultWidth}},
                {"RUN_BYTES", {0, 32, 128}}},
            [walk](Values v) { return v[1] == walk || v[3] <= SectorBytes; }, options.duties, false,
            "16-byte ld, st in one stream or in runs of 32 B (one sector per L2 request) and 128 B placed apart, at DRAM; "
            "stream and 32 B at L2"},
        {"sub-sector", "sub-sector", ProbeKernel::Partial,
            {{"LOAD_OP", {LoadDefault, StoreDefault}}, {"FOOTPRINT", {l2, walk}}, {"WIDTH", {4, 8}}, {"SPREAD", {0, 1}}},
            [walk](Values v) { return v[1] == walk || v[3] != 0; }, options.duties, false,
            "ld, st of 4, 8 B, every thread walking a sector of its own: the sectors of a warp adjacent or scattered at DRAM, "
            "scattered at L2"},
        {"write-path", "write path", ProbeKernel::Partial,
            {{"LOAD_OP", {LoadDefault, StoreDefault}}, {"FOOTPRINT", {l2, walk}}, {"WIDTH", {4}}, {"SPREAD", {0, 2, 1}},
                {"PARTIAL_WORDS", {1, 8}}},
            {}, fullRate, false, "4-byte ld, st of 1 or 8 words of each sector, with 4, 2 or 1 sectors per L2 request, at L2, DRAM"},
        {"misaligned", "misaligned", ProbeKernel::Global,
            {{"LOAD_OP", {LoadDefault, StoreDefault}}, {"FOOTPRINT", {l1, l2, dram}}, {"WIDTH", {4, 16}}, stripes,
                {"OFFSET_BYTES", {16, 32, 64, 96}}},
            in(streams), fullRate, true,
            "ld of 4, 16 B at L1, L2, DRAM and st at L2, DRAM, started 16, 32, 64, 96 B off the 128-byte line"},
        {"writes", "write", ProbeKernel::Write,
            {{"WRITE_OP", {WriteCopy, WriteUpdate, WriteLocal}}, {"FOOTPRINT", {l1, l2, dram, localDram}}, {"WIDTH", {4, 16}},
                stripes},
            [=](Values v) { return v[0] == WriteLocal ? v[1] == l1 || v[1] == localDram : v[1] == l2 || v[1] == dram; },
            options.duties, true,
            "loads and stores together, 4 and 16 B: copy and update in place at L2, DRAM; local memory at L1 and with the "
            "whole frame of every thread"},
        {"opcodes", "compute", ProbeKernel::Compute,
            {{"COMPUTE_OP", {ComputeOpcode}}, {"COMPUTE_OPCODE", opcodes}, {"COMPUTE_CONSTANT", {0, 1}}},
            [](Values v) { return v[2] == 0 || v[1] <= OpcodeLastWithConstant; }, options.duties, false,
            "optional (--only opcodes): single SASS opcodes within their pipes (FADD, FMUL, FFMA and DADD, DMUL, DFMA with "
            "three registers, IADD3, LOP3, SHF, MUFU EX2/LG2/SIN/RCP/SQRT/TANH, I2F, F2I, POPC, F2F to double and back, the first seven "
            "also with almost constant operands; and the simple ones Blackwell runs on ALU Lite: integer and float minimum/maximum, "
            "compare and select, additions of three and of two operands); checks for tools/opcode_energy.py, not in the fit", true},
        {"reuse", "compute", ProbeKernel::Compute,
            {{"COMPUTE_OP", {ComputeOpcode}}, {"COMPUTE_OPCODE", {3, OpcodeReuseFirst, OpcodeReuseFirst + 1, OpcodeReuseLast}}},
            {}, options.duties, false,
            "optional (--only reuse): FFMA x = x * m + o with three registers (opcode 3, as in the opcodes group) and with "
            "the same m and o in all chains from 0, 1 or 2 shared registers (the operand reuse cache: 0, 0.75, 1.5 reused "
            "operands per FFMA on sm_86); checks for tools/opcode_energy.py, not in the fit", true},
        {"broadcast", "banks", ProbeKernel::Banks,
            {shared, {"SHARED_OP", {SharedLoad}}, {"SHARED_WIDTH", {4, 16}}, {"BANK_WAYS", {1}}, {"SHARED_GROUP", {2, 16, 32}}},
            {}, options.duties, false,
            "optional (--only broadcast): ld.shared of 4, 16 B where 2, 16 or 32 lanes read the same address (32 / group "
            "distinct elements per warp load); checks, not in the fit", true},
        {"mix", "mix", ProbeKernel::Global,
            {{"LOAD_OP", {LoadDefault}}, {"FOOTPRINT", {l1, l2, dram}}, {"WIDTH", {4, 16}}, stripes, {"MIX_FFMA", {4, 16}}},
            {}, options.duties, true,
            "optional (--only mix): ld of 4, 16 B at L1, L2, DRAM with 4 or 16 FFMAs (three registers) per load: do load "
            "and FFMA energies add up as the model adds them; checks, not in the fit", true},
        {"saturate", "saturate", ProbeKernel::Global,
            {{"LOAD_OP", {LoadDefault}}, {"FOOTPRINT", {l2, dram}}, {"WIDTH", {4, 16}}, stripes, {"MIX_L1", {0, 2, 8}},
                {"MIX_SHARED", {0, 2, 8}}},
            [](Values v) { return (v[4] == 0) != (v[5] == 0); }, options.duties, true,
            "optional (--only saturate): ld of 4, 16 B streaming from L2 or DRAM with 2 or 8 more L1 loads or 16-byte "
            "shared loads per access: does memory-instruction work cost its price while L2 or DRAM is the bottleneck; "
            "checks, not in the fit", true},
        {"bypass", "bypass", ProbeKernel::Global,
            {{"LOAD_OP", {LoadBypass}}, {"FOOTPRINT", {l2, dram}}, {"WIDTH", {4, 16}}, stripes}, {}, options.duties, true,
            "optional (--only bypass): ld.global.cg of 4, 16 B from L2 and DRAM (L1 bypassed): L2 requests and DRAM "
            "sectors without L1 (review of 2026-11-27, Task 4.3.3); they enter the fit if their runs are given to it", true},
        {"l1broadcast", "l1broadcast", ProbeKernel::Global,
            {{"LOAD_OP", {LoadDefault}}, {"FOOTPRINT", {l1}}, {"WIDTH", {4, 16}}, stripes, {"GLOBAL_GROUP", {2, 16, 32}}},
            {}, options.duties, true,
            "optional (--only l1broadcast): ld of 4, 16 B at L1 where 2, 16 or 32 lanes load the same element: L1 "
            "wavefronts without as many sectors (RANKING_MISSES_ANALYSIS_2026-11-27 Step 3); checks, not in the fit", true},
        {"l1stride", "l1stride", ProbeKernel::Global,
            {{"LOAD_OP", {LoadDefault}}, {"FOOTPRINT", {l1}}, {"WIDTH", {4, 16}}, stripes, {"LANE_STRIDE", {32, 128, 132, 144}}},
            [](Values v) { return v[4] == 32 || v[4] == 128 || v[4] == 128 + v[2]; }, options.duties, true,
            "optional (--only l1stride): ld of 4, 16 B at L1 with the lanes 32, 128 or 128 + WIDTH bytes apart (32 sectors "
            "per warp load in 8 or 32 lines): L1 lines apart from L1 sectors (2026-11-28); they enter the fit if their "
            "runs are given to it", true},
        {"tensor", "compute", ProbeKernel::Compute, {{"COMPUTE_OP", tensor}}, {}, options.duties, false,
            "optional (--only tensor): DMMA f64, sparse HMMA f16 (sm_80+) and FP8 QMMA (sm_89, sm_120); checks of the "
            "tensor price, not in the fit", true},
    };
}

} // namespace

const std::vector<std::string>& ProbeGroupNames()
{
    static const std::vector<std::string> names = []()
    {
        std::vector<std::string> list;
        for (const ProbeGroup& group : AllProbeGroups(Options{}, Hardware{}, Footprints{}))
        {
            list.push_back(group.name);
        }
        return list;
    }();
    return names;
}

uint64_t GridWalkPerSm(const uint64_t footprint, const uint64_t multiprocessors, const uint64_t blocksPerSm,
    const uint64_t sectorsPerBlock)
{
    const uint64_t sectors = footprint / SectorBytes;
    const uint64_t blocks = multiprocessors * blocksPerSm;
    if (sectors == 0 || blocks == 0 || sectorsPerBlock == 0)
    {
        return footprint;
    }

    const uint64_t g = std::gcd(blocks * sectorsPerBlock, sectors);
    const uint64_t classes = std::max<uint64_t>(g / sectorsPerBlock, 1);
    std::set<uint64_t> distinct;
    for (uint64_t i = 0; i < blocksPerSm; ++i)
    {
        distinct.insert(i * multiprocessors % classes);
    }
    return std::min(footprint, distinct.size() * (footprint / classes));
}

bool GridWalkReachesL2(const Options& options, const Hardware& hardware, const Footprints& footprints)
{
    const uint64_t needed = 4 * hardware.l1Size.value_or(4 * footprints.l1);
    for (const uint64_t perBlock : {options.blockSize * DefaultWidth / SectorBytes, options.blockSize})
    {
        if (GridWalkPerSm(footprints.l2, hardware.multiprocessors, options.blocksPerSm, perBlock) < needed)
        {
            return false;
        }
    }
    return true;
}

uint64_t RowsWalk(const uint64_t footprint, const uint64_t blocks, const uint64_t workingThreadsPerBlock)
{
    const uint64_t threads = std::max<uint64_t>(blocks * workingThreadsPerBlock, 1);
    return threads * FloorPowerOfTwo(std::max<uint64_t>(footprint / 4 / threads, 1)) * 4;
}

std::vector<ProbeGroup> ProbeGroups(const Options& options, const Hardware& hardware, const Footprints& footprints)
{
    const std::vector<ProbeGroup> all = AllProbeGroups(options, hardware, footprints);
    std::vector<ProbeGroup> groups;
    std::copy_if(all.cbegin(), all.cend(), std::back_inserter(groups), [&options](const ProbeGroup& group)
    {
        const bool named = std::find(options.only.cbegin(), options.only.cend(), group.name) != options.only.cend();
        return group.parameters.front().second.empty() ? false : named || (options.only.empty() && !group.optional);
    });

    if (!GridWalkReachesL2(options, hardware, footprints))
    {
        const uint64_t l2 = footprints.l2;
        for (ProbeGroup& group : groups)
        {
            if (group.kernel == ProbeKernel::Scatter || group.kernel == ProbeKernel::Partial)
            {
                const auto allowed = group.allowed;
                group.allowed = [allowed, l2](const std::vector<uint64_t>& v) { return v[1] != l2 && (!allowed || allowed(v)); };
            }
        }
    }
    return groups;
}

size_t Configurations(const ProbeGroup& group)
{
    std::vector<uint64_t> values(group.parameters.size());
    size_t count = 0;
    const std::function<void(size_t)> visit = [&](const size_t index)
    {
        if (index == group.parameters.size())
        {
            count += !group.allowed || group.allowed(values) ? 1 : 0;
            return;
        }
        for (const uint64_t value : group.parameters[index].second)
        {
            values[index] = value;
            visit(index + 1);
        }
    };
    visit(0);
    return count * group.duties.size();
}

std::string SlowPaths(const uint32_t major, const uint32_t minor)
{
    const std::string nops = "; ptxas pads each FP64 instruction with about 3.9 NOPs (inst other, tools/check_sass.py)";
    if (major == 7 && minor == 5)
    {
        return "FP64 at 1/32 of FP32";
    }
    if ((major == 8 && minor >= 6) || (major == 8 && minor == 9))
    {
        return "FP64 and DMMA at 1/64 of FP32";
    }
    if (major == 10 && minor == 3)
    {
        return "IMMA at about 1/30 of FP8 (warp-level mma.sync is the only INT8 tensor path on B300), FP64 and DMMA at "
            "about 1/64 of FP32" + nops;
    }
    if (major == 11 || major == 12)
    {
        return "FP64 and DMMA at about 1/64 of FP32" + nops;
    }
    return "";
}

void DescribeSetup(const Hardware& hardware, const Options& options, const Footprints& footprints,
    const std::vector<ProbeGroup>& groups)
{
    const uint64_t blocks = static_cast<uint64_t>(hardware.multiprocessors) * options.blocksPerSm;
    const auto size = [](const std::optional<uint64_t>& bytes) { return bytes ? FormatBytes(bytes.value()) : "unknown"; };
    const auto warn = [](const std::string& text) { std::cout << "WARNING: " << text << "\n"; };

    std::cout << "Device: " << hardware.name << ", " << hardware.multiprocessors << " SMs, " << blocks << " blocks x "
        << options.blockSize << " threads\n"
        << "L1 size: " << size(hardware.l1Size) << ", L2 size: " << size(hardware.l2Size)
        << (hardware.l2SegmentSize ? ", L2 segment: " + FormatBytes(hardware.l2SegmentSize.value()) : "") << "\n"
        << "Footprints: L1 " << FormatBytes(footprints.l1) << ", L2 " << FormatBytes(footprints.l2) << ", DRAM "
        << FormatBytes(footprints.dram) << (footprints.dramSharedWalk != footprints.dram ? " ("
            + FormatBytes(footprints.dramSharedWalk) + " for locality, sub-sector and write-path, whose blocks share one walk)" : "")
        << "; constant L1 " << FormatBytes(footprints.constantL1) << ", L1.5 "
        << FormatBytes(footprints.constantL15) << "\n"
        << "Stripes: the " << options.blocksPerSm << " blocks of an SM access disjoint stripes; footprints from "
        << FormatBytes(footprints.disjointFrom) << " on are split over all " << blocks << " blocks (" << footprints.gridStripes
        << " stripes, " << FormatBytes(footprints.dram / footprints.gridStripes * blocks) << " of the DRAM footprint accessed)\n";

    uint64_t rowsWalk = footprints.dram;
    for (uint64_t threads = 32; threads <= options.blockSize; threads *= 2)
    {
        rowsWalk = std::min(rowsWalk, RowsWalk(footprints.dram, blocks, threads));
    }
    std::cout << "Rows: the working threads of the rows probe walk at least " << FormatBytes(rowsWalk) << " together";
    if (hardware.l2Size.has_value())
    {
        std::cout << ", " << Fixed(static_cast<double>(rowsWalk) / static_cast<double>(hardware.l2Size.value()), 1) << " times the L2";
    }
    std::cout << "\n";
    if (hardware.l2Size.has_value() && rowsWalk < 2 * hardware.l2Size.value())
    {
        warn("the rows probe walks less than 2x the L2, its rows may be read from L2 instead of DRAM.");
    }

    if (footprints.dram < footprints.disjointFrom)
    {
        warn("the DRAM footprint is too small to split over all blocks, blocks on different SMs may share lines in L2.");
    }
    if (options.mt4gFile.empty() && !options.l1Override && !options.l2Override)
    {
        warn("no MT4G file given, cache sizes are guesses. Pass --mt4g <GPU>.json for meaningful footprints.");
    }
    if (hardware.l1Size.has_value() && ExpectedLevel(LoadDefault, footprints.l1, hardware, footprints) != "L1")
    {
        warn("the L1 footprint (" + FormatBytes(footprints.l1) + ") is not below half of the L1 (" + size(hardware.l1Size)
            + "): its rows are labelled " + ExpectedLevel(LoadDefault, footprints.l1, hardware, footprints)
            + ". Check --l1-kib, or lower --block-size or --blocks-per-sm (the footprint is at least "
            + FormatBytes(footprints.minimum) + ").");
    }
    else if (hardware.l1Size.has_value() && 3 * footprints.l1 > hardware.l1Size.value())
    {
        warn("the L1 footprint (" + FormatBytes(footprints.l1) + ") is more than a third of the L1 (" + size(hardware.l1Size)
            + "); with a smaller L1/shared carve-out it may not stay in L1 (the hit rates of a --profile run show it).");
    }
    if (hardware.l1Size.has_value() && footprints.l2 < 4 * hardware.l1Size.value())
    {
        warn("the L2 footprint is less than 4x the L1 size, the L2 probes may still hit L1.");
    }
    if (hardware.computeCapabilityMajor != 0 && hardware.computeCapabilityMajor < 7)
    {
        warn("before Volta, plain global loads are not cached in L1 by default and the sleep baseline cannot sleep.");
    }
    if (hardware.maxThreadsPerMultiprocessor.has_value()
        && options.blocksPerSm * options.blockSize > hardware.maxThreadsPerMultiprocessor.value())
    {
        warn("more threads per SM than can be resident, blocks will run in several waves.");
    }
    if (options.sharedBytes > std::min<uint64_t>(48 * KiB, hardware.sharedPerBlock)
        || (hardware.sharedPerMultiprocessor.has_value()
            && options.sharedBytes * options.blocksPerSm > hardware.sharedPerMultiprocessor.value()))
    {
        warn("the shared probes do not fit " + std::to_string(options.blocksPerSm) + " blocks per SM.");
    }
    if (!GridWalkReachesL2(options, hardware, footprints))
    {
        const uint64_t perSm = std::min(GridWalkPerSm(footprints.l2, hardware.multiprocessors, options.blocksPerSm,
            options.blockSize), GridWalkPerSm(footprints.l2, hardware.multiprocessors, options.blocksPerSm,
            options.blockSize * DefaultWidth / SectorBytes));
        warn("with " + std::to_string(blocks) + " blocks the locality, sub-sector and write-path probes walk only "
            + FormatBytes(perSm) + " per SM at the L2 footprint (less than 4x the L1): their L2 rows would measure L1, so "
            "they are left out of the plan (ProbePlan.h, GridWalkReachesL2).");
    }

    const std::string slow = SlowPaths(hardware.computeCapabilityMajor, hardware.computeCapabilityMinor);
    if (!slow.empty())
    {
        std::cout << "Slow paths on sm_" << hardware.computeCapabilityMajor << hardware.computeCapabilityMinor << ": " << slow << "\n";
    }

    std::cout << "Plan" << (options.randomOrder ? " (the probes of a group in random order)" : "") << ": idle power for "
        << options.idleS << " s (without a CUDA context, before the warm-up and at the end), warm-up " << options.warmupS
        << " s, a sleep baseline, then every group followed by a sleep baseline:\n";
    size_t configurations = 1 + groups.size();
    for (const ProbeGroup& group : groups)
    {
        const size_t count = Configurations(group);
        configurations += count;
        std::cout << "  " << std::left << std::setw(11) << group.name << std::right << std::setw(4) << count << " at duty "
            << std::left << std::setw(7) << JoinList(group.duties, "/") << " " << group.description << "\n" << std::right;
    }

    const uint64_t fixedS = options.warmupS + 3 * options.idleS;
    std::cout << configurations << " configurations (" << 1 + groups.size() << " of them baselines), about "
        << (configurations * options.minTimeMs / 1000 + fixedS) / 60 << " min of measurement if every power reading settles "
        << "at once, at most " << (configurations * options.maxTimeMs / 1000 + fixedS) / 60 << " min\n";
}
