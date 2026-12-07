#!/usr/bin/env python3
"""Problems in a kernel's code that its counters show, each with the model's energy for the extra work it causes.

The breakdown (energy_breakdown.py) says where a configuration's energy goes; for most kernels the largest part is the
baseline, so its advice is "run faster". This tool names what the counters show is avoidable, the energy of the extra
events at the model's prices, and the code change that removes it:

  scattered loads      L2 read requests that carry less than a full 128-byte line (4 sectors): a warp's lanes read
                       different lines (uncoalesced, a row per thread, a large stride)
  row walks            the "DRAM row walk ns" power: threads walk rows of their own through DRAM
  partial writes       writes of less than a sector that miss L2 (DRAM read before the write)
  bank conflicts       replayed shared-memory wavefronts
  idle lanes           lanes a branch left inactive (divergence, partial warps)
  register spills      local-memory traffic
  slow for its work    the baseline: the GPU's power while the kernel runs, most of the energy when the kernel waits

Only the dynamic energy of the extra events is priced. Removing a problem usually also shortens the run, which saves
baseline energy the model cannot predict before the code exists, so a measured saving is often far larger: on the
RTX 3090 (2026-12-04, handoff/advice_2026-12-04) the named problems of gesummv and syrk were priced at 1-5 % of their
energy, and fixing them (a warp per row; shared-memory tiles) saved 70 % and 67 %, mostly time. Once the fix is written,
the model predicts its energy from its counters (-68 % and -67 % predicted).

Usage:
  energy_diagnose.py --model MODEL --validation PREFIX[,PREFIX] [--kernels K,...] [--config best|median|all|TEXT]
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as m  # noqa: E402
import energy_predictor  # noqa: E402
from ep_fit import at_model_clock  # noqa: E402

MIN_SHARE = 0.01        # a problem below 1 % of the configuration's energy is not listed
SECTORS_PER_LINE = 4    # a full 128-byte line
BASELINE_SHARE = 0.6    # above this share of the energy, the run is slow for its work

ADVICE = {
    "scattered loads": "coalesce: let neighbouring lanes read neighbouring words (a warp per row instead of a thread per "
                       "row, or stage a tile through shared memory)",
    "row walks": "do not let each thread walk a row of its own through DRAM: assign rows to warps or tiles",
    "partial writes": "write whole 32-byte sectors (vector stores, or let neighbouring lanes write neighbouring words)",
    "bank conflicts": "pad shared-memory arrays (+1 word per row) or change the access stride",
    "idle lanes": "avoid divergent branches and partly filled warps (block sizes that divide the work, uniform loops)",
    "register spills": "fewer live values per thread (smaller unroll or tile per thread, __launch_bounds__)",
    "slow for its work": "the GPU's baseline dominates: more parallelism or fewer stalls (occupancy, independent loads)",
}


def priced(model, prediction):
    """Prices in pJ at the prediction's clock."""
    clock = getattr(prediction, "priced_clock_mhz", None)
    return model._at_clock(clock)[1] if clock is not None and not math.isnan(clock) else model.pj


def problems(model, row, prediction):
    """[(problem, extra events, joules, share of the configuration's energy, detail)], largest first."""
    pj = priced(model, prediction)
    counts = prediction.events
    total = prediction.energy_j
    scale = prediction.dynamic_j / sum(counts.get(e, 0.0) * pj.get(e, 0.0) * 1e-12 for e in counts) \
        if prediction.dynamic_j > 0 else 1.0
    found = []

    def add(name, extra, joules, detail):
        if joules > 0 and joules * scale / total >= MIN_SHARE:
            found.append((name, extra, joules * scale, joules * scale / total, detail))

    requests = m.number(row.get("lts__t_requests_srcunit_tex_op_read.sum", 0))
    sectors = m.number(row.get("lts__t_sectors_srcunit_tex_op_read.sum", 0))
    if requests > 0 and sectors > 0:
        extra = max(requests - sectors / SECTORS_PER_LINE, 0.0)
        add("scattered loads", extra, extra * pj.get("L2 read request", 0.0) * 1e-12,
            f"{sectors / requests:.1f} sectors per L2 read request (a full line: {SECTORS_PER_LINE})")
    walk = counts.get("DRAM row walk ns", 0.0)
    add("row walks", walk, walk * pj.get("DRAM row walk ns", 0.0) * 1e-12,
        f"{walk * 1e-6:.3g} ms of row-walk time")
    partial = counts.get("L2 partial write miss request", 0.0)
    add("partial writes", partial, partial * pj.get("L2 partial write miss request", 0.0) * 1e-12,
        f"{partial:.3g} partial write misses")
    conflicts = {e: counts.get(e, 0.0) for e in ("shared ld conflict", "shared st conflict")}
    add("bank conflicts", sum(conflicts.values()), sum(n * pj.get(e, 0.0) for e, n in conflicts.items()) * 1e-12,
        f"{sum(conflicts.values()):.3g} replayed wavefronts")
    idle = counts.get("inst inactive lanes", 0.0)
    add("idle lanes", idle, idle * pj.get("inst inactive lanes", 0.0) * 1e-12, f"{idle:.3g} idle lanes x warp instructions")
    local = sum(m.number(row.get(c, 0)) for c in ("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
                                                  "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"))
    if local > 0:
        add("register spills", local, local * pj.get("L1 sector", 0.0) * 1e-12, f"{local:.3g} local-memory sectors")
    found.sort(key=lambda p: -p[2])
    if prediction.baseline_j / total > BASELINE_SHARE:
        found.append(("slow for its work", None, prediction.baseline_j, prediction.baseline_j / total,
                      f"baseline {100 * prediction.baseline_j / total:.0f} % of the energy"))
    return found


def load(model, prefixes):
    table = {"baseline": {"slope_w_per_c": model.baseline["slope_w_per_c"]}}
    kernels = {}
    for prefix in prefixes:
        kept, _ = at_model_clock(m.load_validation(prefix, table), clock_fn=model.clock_mhz)
        for row in kept:
            p = model.predict(row, m.number(row["kernel_s"]), m.number(row["temperature_c"]), m.number(row["sm_clock_mhz"]),
                              row["configuration"], strict=False)
            kernels.setdefault(row["kernel"], []).append((row, p))
    return kernels


def pick(entries, which):
    measured = [(r["energy_j"], i) for i, (r, _) in enumerate(entries) if r.get("energy_j", 0) > 0]
    if which == "all":
        return list(range(len(entries)))
    if which in ("best", "median"):
        order = [i for _, i in sorted(measured)] if measured else \
            sorted(range(len(entries)), key=lambda i: entries[i][1].energy_j)
        return [order[0] if which == "best" else order[len(order) // 2]]
    return [i for i, (r, _) in enumerate(entries) if which in r["configuration"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--validation", required=True, help="--validate run prefixes, comma-separated")
    parser.add_argument("--kernels", help="only these kernels, comma-separated")
    parser.add_argument("--config", default="best", help="best (default), median, all, or text in the configuration")
    args = parser.parse_args()

    model = energy_predictor.Model.load(args.model)
    kernels = load(model, args.validation.split(","))
    wanted = args.kernels.split(",") if args.kernels else list(kernels)
    for kernel in wanted:
        entries = kernels.get(kernel, [])
        for i in pick(entries, args.config):
            row, p = entries[i]
            measured = f", measured {row['energy_j']:.4g} J" if row.get("energy_j", 0) > 0 else ""
            print(f"\n{kernel} {row['configuration']}: predicted {p.energy_j:.4g} J{measured}, {p.kernel_s * 1e3:.4g} ms")
            listed = problems(model, row, p)
            if not listed:
                print("  no problem above 1 % of the energy")
            elif any(name != "slow for its work" for name, *_ in listed) and p.baseline_j / p.energy_j > BASELINE_SHARE:
                print("  (the priced joules are the extra events alone; these problems usually cost more through the "
                      "time they add: fixing them saved 67-70 % on gesummv and syrk)")
            for name, _, joules, share, detail in listed:
                print(f"  {name:18} {joules:9.4g} J {100 * share:5.1f} %  {detail}")
                print(f"  {'':18} -> {ADVICE[name]}")


if __name__ == "__main__":
    main()
