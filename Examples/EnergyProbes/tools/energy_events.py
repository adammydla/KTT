"""The events of the energy model, computed from CUPTI counters (standard library only).

An event is something the model prices: a warp instruction of a pipe, a sector served by a cache level or by DRAM, a
shared-memory wavefront, a nanosecond of DRAM kept awake. events() turns the counters of one row (a probe, or one launch
of a kernel) into event counts; add_busy() adds the two events that need the duration. energy_model.py fits an energy to
every event, energy_predictor.py prices a kernel with a model file. Both must count events the same way, so the
definitions live here and nowhere else (EnergyModel.cpp, the C++ predictor, repeats them; tests/ compares the two).
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402

number = counter_table.number
value_of = counter_table.value_of
read_rows = counter_table.read_rows

# The lsu pipe's instructions of shared memory and of the global path (smsp__inst_executed_op_<op>.sum).
SHARED_INSTRUCTIONS = counter_table.feeding("inst lsu shared")
GLOBAL_INSTRUCTIONS = counter_table.feeding("inst lsu global")


def counter(row, name):
    """A counter's value; 0 if the row has none. Negative values count as 0: CUPTI reports the two L2 reduction counters
    negative now and then in kernels without reductions, which would make an event negative."""
    value = value_of(row, name)
    return 0.0 if math.isnan(value) or value < 0 else value


def events(row):
    """Event counts of one row of counters. Counters a run did not collect count as 0, so the kernels to predict must be
    profiled with the same counters as the probes."""
    total = counter(row, "smsp__inst_executed.sum")
    alu = counter(row, "smsp__inst_executed_pipe_alu.sum")
    fma = counter(row, "smsp__inst_executed_pipe_fma.sum")
    # fp16 runs on the fma pipe on GA10x and newer (counted as its fp16 type), on a pipe of its own on Turing and GA100.
    separate_fp16 = not math.isnan(value_of(row, "smsp__inst_executed_pipe_fp16.sum"))
    fp16 = counter(row, "smsp__inst_executed_pipe_fp16.sum" if separate_fp16 else "smsp__inst_executed_pipe_fma_type_fp16.sum")
    fp64 = counter(row, "smsp__inst_executed_pipe_fp64.sum")
    tensor = counter(row, "smsp__inst_executed_pipe_tensor.sum")
    # Instructions the tensor pipe counts that are not matrix products of the tensor probe: HFMA2.MMA (fp16 FMAs that
    # ptxas places on the tensor pipe, GA100 and GH100) is fp16 work; DMMA (FP64 matrix products) is counted on the
    # fp64 pipe on GA102, AD102 and GB202, but on the tensor pipe on GA100 and GH100 and its sub-pipe on GB100, and is
    # priced with the fp64 pipe everywhere (NEWER_ARCHITECTURES.md items 8, 9). Chips without these counters count 0.
    tensor_hfma2 = counter(row, "smsp__inst_executed_pipe_tensor_op_hmma_type_hfma2.sum")
    tensor_dmma = counter(row, "smsp__inst_executed_pipe_tensor_op_dmma.sum") \
        + counter(row, "smsp__inst_executed_pipe_tensor_subpipe_dmma.sum")
    # IMMA (8-bit integer matrix products) costs 36 % more per warp instruction than HMMA on an RTX 3090 (3.32 against
    # 2.44 nJ), so it has an event of its own. Runs without the counter count it in "inst tensor", as before 2026-11-16.
    tensor_imma = counter(row, "smsp__inst_executed_pipe_tensor_op_imma.sum")
    xu = counter(row, "smsp__inst_executed_pipe_xu.sum")
    lsu = counter(row, "smsp__inst_executed_pipe_lsu.sum")
    tex = counter(row, "smsp__inst_executed_pipe_tex.sum")

    # The alu, fma and fp16 pipes count in active lanes / 32: a lane that is inactive or whose guard predicate is false
    # does no work (the guarded moves of a dynamically indexed register array cost almost nothing when the guard is false
    # in every lane). For fully active warps this is the warp instruction count; runs without the thread counters use it.
    def lanes(name, warp_count):
        value = value_of(row, name)
        return max(value, 0.0) / 32 if not math.isnan(value) else warp_count  # a negative count is 0 (as counter())
    alu_lanes = lanes("sm__thread_inst_executed_pipe_alu_pred_on.sum", alu)
    fma_lanes = lanes("sm__thread_inst_executed_pipe_fma_pred_on.sum", fma)
    fp16_lanes = lanes("sm__thread_inst_executed_pipe_fp16_pred_on.sum" if separate_fp16
                       else "sm__thread_inst_executed_pipe_fma_type_fp16_pred_on.sum", fp16)
    # A bank conflict replays a shared wavefront for the lanes whose bank another lane took. A replayed wavefront moves
    # fewer bytes than one of a conflict-free access, so conflicts are events of their own.
    ld_conflicts = counter(row, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum")
    st_conflicts = counter(row, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum")
    # An atomic that misses L2 reads its line from DRAM and later writes it back: one read and one write miss request.
    atomic_misses = counter(row, "lts__t_requests_srcunit_tex_op_atom_lookup_miss.sum") \
        + counter(row, "lts__t_requests_srcunit_tex_op_red_lookup_miss.sum")
    # The lsu pipe's instructions by memory space. With one lsu event the fit traded the energy of a shared instruction
    # for that of its wavefronts and priced the global instructions too low. Runs without these counters count all lsu
    # instructions as "inst lsu other".
    # Inactive lanes (2026-11-17): a warp instruction costs about a third of a full one whatever its active lanes (the
    # lanes probes: one FFMA lane 100 pJ, a full warp 282 pJ). Lanes a branch left inactive are 32 x the warp
    # instructions minus the thread instructions (which count predicated-off lanes as active, so the guarded moves of
    # the indexing probe, which cost almost nothing, are not inactive lanes). In warp instructions of 32 lanes; runs
    # without the thread counter count 0.
    thread_inst = value_of(row, "smsp__thread_inst_executed.sum")
    inactive = max(total - thread_inst / 32, 0.0) if not math.isnan(thread_inst) else 0.0
    shared_inst = sum(counter(row, name) for name in SHARED_INSTRUCTIONS)
    global_inst = sum(counter(row, name) for name in GLOBAL_INSTRUCTIONS)
    # Read requests that find their line's tag in L2 but not their sector (2026-12-01): each fetches its sector from DRAM
    # on its own. A thread that walks a row of its own asks for a line's four sectors one at a time, so its tag miss is
    # followed by three of these (lts__t_tag_requests_hit, 0.75 per DRAM sector in the rows probe against 0.01 in
    # coalesced loads; L2 promotes no sectors). No counter of every chip counts them: they are the read requests that
    # bring a DRAM sector (requests x DRAM sectors / L2 read sectors) less the lookup misses, which are tag misses.
    l2_sectors = counter(row, "lts__t_sectors_srcunit_tex_op_read.sum")
    sector_misses = max(counter(row, "lts__t_requests_srcunit_tex_op_read.sum")
                        * min(counter(row, "dram__sectors_read.sum") / l2_sectors, 1.0)
                        - counter(row, "lts__t_requests_srcunit_tex_op_read_lookup_miss.sum"), 0.0) if l2_sectors > 0 else 0.0
    return {
        "inst alu": alu_lanes,
        "inst fma (fp32, imad)": fma_lanes if separate_fp16 else max(fma_lanes - fp16_lanes, 0.0),
        "inst fp16": fp16_lanes + tensor_hfma2,
        "inst fp64": fp64 + tensor_dmma,
        "inst tensor": max(tensor - tensor_hfma2 - tensor_dmma - tensor_imma, 0.0),
        "inst tensor imma": tensor_imma,
        "inst xu (mufu)": xu,
        "inst lsu shared": shared_inst,
        "inst lsu global": global_inst,
        "inst lsu other": max(lsu - shared_inst - global_inst, 0.0),
        "inst tex": tex,  # no probe prices it (KTT has no texture arguments): a kernel that counts it gets a warning
        # Branches and the instructions of the control, address and uniform units.
        "inst other": max(total - alu - fma - fp64 - tensor - xu - lsu - tex - (fp16 if separate_fp16 else 0.0), 0.0),
        "inst inactive lanes": inactive,
        "L1 sector": counter(row, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
        + counter(row, "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum")
        + counter(row, "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum")
        + counter(row, "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"),
        # The L1 data stage reads a load in wavefronts (2026-11-29): one per 128 bytes the lanes ask for if their words
        # are in different banks or are the same word (a warp's 4-byte load is one, a 16-byte load four, broadcast or
        # not, on one line or on 32), and more if different words share a bank (up to one per lane). The l1stride
        # probes price an extra wavefront at about 127 pJ, while the lines of a conflict-free load cost little. Global
        # and local loads; runs without the counter count 0.
        "L1 read wavefront": counter(row, "l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read.sum"),
        "L1 tex sector": counter(row, "l1tex__t_sectors_pipe_tex_mem_texture.sum"),
        "L2 read sector": counter(row, "lts__t_sectors_srcunit_tex_op_read.sum"),
        "L2 write sector": counter(row, "lts__t_sectors_srcunit_tex_op_write.sum"),
        # An L2 request (one per line an instruction touches) carries what a transfer between L1 and L2 costs beyond its
        # sectors: coalesced 16-byte accesses send 4 sectors per request, scattered sectors one. A read miss request
        # does the same for DRAM reads.
        "L2 read request": counter(row, "lts__t_requests_srcunit_tex_op_read.sum"),
        "L2 write request": counter(row, "lts__t_requests_srcunit_tex_op_write.sum"),
        "L2 read miss request": counter(row, "lts__t_requests_srcunit_tex_op_read_lookup_miss.sum") + atomic_misses,
        "L2 sector miss request": sector_misses,
        # Writes to DRAM are priced by their sectors: L2 writes back every dirty line, whether the store that dirtied
        # it missed L2 or hit a line a load had brought in. Write miss requests beyond one per four written-back
        # sectors are partial writes (1 to 3 sectors per request), which cost a request of their own.
        "L2 partial write miss request": max(counter(row, "lts__t_requests_srcunit_tex_op_write_lookup_miss.sum")
                                             + atomic_misses - counter(row, "dram__sectors_write.sum") / 4, 0.0),
        "DRAM read sector": counter(row, "dram__sectors_read.sum"),
        "DRAM write sector": counter(row, "dram__sectors_write.sum"),
        # Global atomics are L2 operations of their own (neither read nor write sectors).
        "L2 atom sector": counter(row, "lts__t_sectors_srcunit_tex_op_atom.sum"),
        "L2 red sector": counter(row, "lts__t_sectors_srcunit_tex_op_red.sum"),
        "shared ld wavefront": max(counter(row, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum") - ld_conflicts, 0.0),
        "shared st wavefront": max(counter(row, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum") - st_conflicts, 0.0),
        "shared ld conflict": ld_conflicts,
        "shared st conflict": st_conflicts,
        "shared atom wavefront": counter(row, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_atom.sum"),
        # A constant load (LDC) is one request to the constant cache; a miss there is served by the constant L1.5.
        "const request": counter(row, "idc__requests.sum"),
        "const L1 miss": counter(row, "idc__requests_lookup_miss_tag_miss.sum"),
        "DRAM busy ns": 0.0,  # add_busy(), which needs the duration
        "DRAM row walk ns": 0.0,  # add_busy() too
    }


# Steady DRAM traffic costs a power of its own while it lasts. The dependent-load probes draw, above the sleep baseline, a
# cost per byte plus a fixed power that grows with the DRAM rate and saturates: on an RTX 3090 (rows from 1.3 to 900
# GB/s) 172 pJ/B + 13.4 W x (1 - exp(-rate / 95 GB/s)). That is the shape of DRAM power-down: the DRAM rests whenever a
# gap between requests outlasts its idle timer, and such gaps get exponentially rarer as the rate rises. The event is
# the nanoseconds DRAM is kept awake: a probe's time per access at duty 100, or a kernel's time, times
# 1 - exp(-rate / BUSY_SCALE_GBS) of its DRAM rate. The fit prices it; only the shape's scale is a setting (a model file
# carries its own). A kernel is taken at its average rate over its whole time.
BUSY_EVENT = "DRAM busy ns"
BUSY_SCALE_GBS = 95.0

# Threads that walk rows of their own from DRAM (one thread per matrix row: PolyBench gesummv and atax, the rows probes)
# cost a power of their own while they run, on top of the bytes (2026-12-02). gesummv drew 4.3-5 W more than the model
# predicted in every configuration, at 82 SMs or 4 and at 16 to 180 GB/s, and atax1 5.7 W; the rows probes at one warp
# per block, the slowest, were the most under-predicted. A per-request price ("L2 sector miss request", 2026-12-01)
# grows with the rate instead. A thread asks for its line's sectors one at a time, so every DRAM sector it reads comes
# from a request of its own to a DRAM row of its own, while a coalesced stream reads a line per request and the rows of
# a page one after another; holding many rows open would draw such a power (GA102 has no counter of row activations).
# The event is the time weighted by the share of DRAM read sectors that such requests fetched (their sector misses per
# DRAM read sector over 0.75, the value of a row walk: 1 for a walk, 0 for a stream), saturating with the DRAM read
# rate at ROW_WALK_SCALE_GBS so that a kernel that hardly reads DRAM (syrk, 1 GB/s) has none.
ROW_WALK_EVENT = "DRAM row walk ns"
ROW_WALK_SCALE_GBS = 20.0
ROW_WALK_SHARE = 0.75
# The events that need the duration: model files store probe counts without them (they are set again from the time).
TIME_EVENTS = (BUSY_EVENT, ROW_WALK_EVENT)


def add_busy(counts, ns, scale_gbs=None):
    """Set the DRAM busy and row-walk events of `counts` (events of one access or one launch) for a duration of `ns`
    nanoseconds."""
    counts[BUSY_EVENT] = 0.0
    counts[ROW_WALK_EVENT] = 0.0
    if ns > 0:
        rate = (counts["DRAM read sector"] + counts["DRAM write sector"]) * 32 / ns
        counts[BUSY_EVENT] = ns * -math.expm1(-rate / (scale_gbs or BUSY_SCALE_GBS))
        read = counts["DRAM read sector"]
        if read > 0:
            share = min(counts.get("L2 sector miss request", 0.0) / read / ROW_WALK_SHARE, 1.0)
            counts[ROW_WALK_EVENT] = ns * share * -math.expm1(-read * 32 / ns / ROW_WALK_SCALE_GBS)
    return counts


EVENTS = list(events({}).keys())
