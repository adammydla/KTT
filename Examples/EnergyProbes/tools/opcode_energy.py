#!/usr/bin/env python3
"""Price individual SASS opcodes and operand-reuse savings from `--only opcodes` / `--only reuse` runs."""

import argparse
import contextlib
import functools
import io
import json
import os
import statistics
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_sass  # noqa: E402
import energy_model  # noqa: E402
import energy_predictor  # noqa: E402
import ep_core  # noqa: E402

FMA = "inst fma (fp32, imad)"
OPCODES = {
    1: ("fadd", "FADD", FMA), 2: ("fmul", "FMUL", FMA), 3: ("ffma-rr", "FFMA", FMA),
    4: ("dadd", "DADD", "inst fp64"), 5: ("dmul", "DMUL", "inst fp64"), 6: ("dfma-rr", "DFMA", "inst fp64"),
    7: ("iadd3", "IADD3", "inst alu"), 8: ("lop3", "LOP3.LUT", "inst alu"), 9: ("shf", "SHF.L.W.U32.HI", "inst alu"),
    10: ("mufu-ex2", "MUFU.EX2", "inst xu (mufu)"), 11: ("mufu-lg2", "MUFU.LG2", "inst xu (mufu)"),
    12: ("mufu-sin", "MUFU.SIN", "inst xu (mufu)"), 13: ("mufu-rcp", "MUFU.RCP", "inst xu (mufu)"),
    14: ("mufu-sqrt", "MUFU.SQRT", "inst xu (mufu)"), 15: ("mufu-tanh", "MUFU.TANH", "inst xu (mufu)"),
    16: ("i2f", "I2FP.F32.S32", "inst alu"), 17: ("f2i", "F2I.NTZ", "inst xu (mufu)"),
    18: ("popc", "POPC", "inst xu (mufu)"), 19: ("f2f", "F2F", "inst fp64"),
}
# Simple operations of the ALU (2026-12-17). Blackwell can run them on ALU Lite, a part of its FMA Heavy pipe, and the counter "inst alu"
# does not tell the two apart. A pair is priced as the mean of its two instructions; the last two repeat IADD3 and LOP3 with another
# number of operands and stay out of the table.
SIMPLE_OPCODES = {
    23: ("imnmx", "IMNMX.U32", "inst alu"), 24: ("fmnmx", "FMNMX", "inst alu"),
    25: ("isetp-sel", "ISETP.GE.U32.AND+SEL", "inst alu"), 26: ("fsetp-fsel", "FSETP.GEU.AND+FSEL", "inst alu"),
    27: ("iadd3-rrr", "IADD3 (3 operands)", "inst alu"), 28: ("iadd-lop", "IADD, LOP3 (2 operands)", "inst alu"),
}
NOT_IN_TABLE = (27, 28)
REUSE_OPCODES = {20: ("ffma-same", "FFMA", FMA), 21: ("ffma-reuse1", "FFMA", FMA), 22: ("ffma-reuse2", "FFMA", FMA)}
TARGET_PARTS = {"F2F": ("F2F.F64.F32", "F2F.F32.F64")}
OPERATIONS_PER_ITERATION = 64
HELPERS = {"LOP3.LUT": 1, "IADD3": 1, "FMUL": 0, "FMUL.RZ": 0, "DMUL": 0}
HELPER_PROBES = {"LOP3.LUT": "LOP3.LUT", "IADD3": "IADD3", "FMUL": "FMUL", "FMUL.RZ": "FMUL", "DMUL": "DMUL const"}


@functools.lru_cache(maxsize=None)
def target_per_iteration(code, constant, arch, cuda):
    """Count target SASS instructions per loop iteration for `COMPUTE_OPCODE=code`."""
    nvrtc = check_sass.Nvrtc(cuda)
    with tempfile.TemporaryDirectory() as work:
        source = check_sass.probe_source("Compute.cu", {"COMPUTE_OP": 17, "COMPUTE_OPCODE": code,
                                                        "COMPUTE_CONSTANT": constant})
        addressed, _ = check_sass.sass(nvrtc, cuda, source, arch, "probeCompute", work, addresses=True)
    loop = check_sass.main_loop(addressed)
    target = {**OPCODES, **SIMPLE_OPCODES, **REUSE_OPCODES}[code][1]
    count = sum(loop.get(part, 0) for part in TARGET_PARTS.get(target, (target,)))
    own = check_sass.opcode_count_wanted(code, target, loop) - 32 if code in (7, 8) else 0
    if code in SIMPLE_OPCODES:
        parts, wanted = check_sass.OPCODE_SIMPLE[code]
        count = sum(loop.get(part, 0) for part in parts)
        own = count - wanted if 0 <= count - wanted <= check_sass.LOOP_CONTROL else 0
    elif code == 7 and loop.get(check_sass.TWO_OPERAND_ADD):
        count += loop[check_sass.TWO_OPERAND_ADD]
    loop["_reads"] = check_sass.register_reads(check_sass.loop_lines(addressed), target)
    return max(count - own, 0), loop


def reuse_summary(rows):
    """Summarize operand-reuse savings across `ffma-rr`, `ffma-same`, `ffma-reuse1`, and `ffma-reuse2`."""
    by_name = {row["probe"].split("opcode-", 1)[1]: row for row in rows}
    base = by_name.get("ffma-same")
    result = {}
    for name in ("ffma-rr", "ffma-same", "ffma-reuse1", "ffma-reuse2"):
        row = by_name.get(name)
        if row is None:
            continue
        reused, same_bank = row["loop"]["_reads"]
        entry = {"pj_per_ffma": row["opcode_pj"], "reused_per_ffma": reused, "same_bank_pairs_per_ffma": same_bank}
        if base is not None and name.startswith("ffma-reuse") and reused > base["loop"]["_reads"][0]:
            saving = (base["opcode_pj"] - row["opcode_pj"]) / (reused - base["loop"]["_reads"][0])
            entry["saving_pj_per_reused_operand"] = saving
            entry["saving_share_of_ffma"] = saving / base["opcode_pj"]
        result[name] = entry
    return result


def opcode_rows(probes, model, arch, cuda, verbose=False):
    """Two-pass pricing of opcode and reuse probes (subtracting helper opcodes priced in pass 1)."""
    table, rows = {}, []

    def price(code, constant, helpers):
        name, sass_opcode, pipe = {**OPCODES, **SIMPLE_OPCODES, **REUSE_OPCODES}[code]
        label = f"{energy_model.OPCODE_PREFIX}{name}" + ("-const" if constant else "")
        probe = probes.get(label)
        if probe is None:
            return None
        targets, loop = target_per_iteration(code, constant, arch, cuda)
        per_access = targets / OPERATIONS_PER_ITERATION / 32
        predicted = sum(probe.counts[e] * model.pj.get(e, 0.0) for e in probe.counts)
        for helper, own in HELPERS.items():
            if helper != sass_opcode and code not in NOT_IN_TABLE and helper in loop and HELPER_PROBES[helper] in helpers:
                entry = helpers[HELPER_PROBES[helper]]
                predicted += (entry["pj"] - entry["pipe_pj"]) * max(loop[helper] - own, 0) / OPERATIONS_PER_ITERATION / 32
        pipe_pj = model.pj[pipe]
        opcode_pj = pipe_pj + (probe.energy - predicted) / per_access if per_access > 0 else float("nan")
        return {
            "probe": label, "opcode": sass_opcode, "pipe": pipe, "constant_operands": bool(constant),
            "targets_per_iteration": targets, "measured_pj_per_access": probe.energy,
            "predicted_pj_per_access": predicted, "pipe_pj": pipe_pj, "opcode_pj": opcode_pj,
            "ratio": opcode_pj / pipe_pj, "loop": loop,
            "pipe_counts_per_access": {e: probe.counts[e] for e in probe.counts if e.startswith("inst")},
        }

    first, first_rows = {}, {}
    for code in OPCODES:
        for constant in (0, 1):
            row = price(code, constant, {})
            first_rows[(code, constant)] = row
            if row:
                first[row["opcode"] + (" const" if constant else "")] = {"pj": row["opcode_pj"], "pipe_pj": row["pipe_pj"]}
    helpers = {op: entry for op, entry in first.items() if op in HELPER_PROBES.values()}
    if verbose:
        print(f"{'probe':<30}{'pipe':<24}{'targets/iter':>13}{'measured':>10}{'predicted':>10}{'pipe pJ':>9}"
              f"{'opcode pJ':>10}{'ratio':>7}{'1st pass':>9}")
    for code in list(OPCODES) + list(SIMPLE_OPCODES) + list(REUSE_OPCODES):
        for constant in (0, 1):
            row = price(code, constant, helpers)
            if row is None:
                continue
            first_row = first_rows[(code, constant)] if (code, constant) in first_rows else price(code, constant, {})
            row["first_pass_pj"] = first_row["opcode_pj"]
            rows.append(row)
            if verbose:
                print(f"{row['probe']:<30}{row['pipe']:<24}{row['targets_per_iteration']:>13}"
                      f"{row['measured_pj_per_access']:>10.2f}{row['predicted_pj_per_access']:>10.2f}"
                      f"{row['pipe_pj']:>9.0f}{row['opcode_pj']:>10.0f}{row['ratio']:>7.2f}{row['first_pass_pj']:>9.0f}")
            if code in REUSE_OPCODES or code in NOT_IN_TABLE:
                continue
            if not constant:
                for opcode in row["opcode"].split("+"):
                    table[opcode] = {"pj": row["opcode_pj"], "pipe": row["pipe"], "pipe_pj": row["pipe_pj"],
                                     "probe": row["probe"]}
            elif row["opcode"] in table:
                table[row["opcode"]]["constant_operands_pj"] = row["opcode_pj"]
    if verbose and any("constant_operands_pj" in entry for entry in table.values()):
        print("\nwith almost constant operands / random operands:")
        for opcode, entry in table.items():
            if "constant_operands_pj" in entry:
                print(f"  {opcode:<10}{entry['constant_operands_pj'] / entry['pj']:.2f}")
    return first, rows, table


def print_reuse(reuse):
    print("\noperand reuse cache (FFMA; ffma-same, ffma-reuse1/2 have the same operand values, only their registers differ):")
    print(f"  {'probe':<14}{'pJ/FFMA':>9}{'reused/FFMA':>13}{'same-bank pairs':>17}{'saving/reused pJ':>18}{'share':>8}")
    for name, entry in reuse.items():
        saving = entry.get("saving_pj_per_reused_operand")
        tail = f"{saving:>18.1f}{entry['saving_share_of_ffma']:>8.1%}" if saving is not None else ""
        print(f"  {name:<14}{entry['pj_per_ffma']:>9.1f}{entry['reused_per_ffma']:>13.2f}"
              f"{entry['same_bank_pairs_per_ffma']:>17.2f}{tail}")


def print_per_run(runs):
    names = {}
    for _, (_, rows, _) in runs:
        for row in rows:
            names.setdefault(row["probe"], []).append(row["opcode_pj"])
    print(f"{'probe':<30}" + "".join(f"{power:>12}" for power, _ in runs) + f"{'mean':>10}{'spread':>9}")
    for probe, values in names.items():
        if len(values) == len(runs):
            mean = statistics.fmean(values)
            print(f"{probe:<30}" + "".join(f"{v:>12.1f}" for v in values) + f"{mean:>10.1f}"
                  f"{(max(values) - min(values)) / 2 / mean:>9.1%}")
    reuses = [reuse_summary([r for r in rows if r["probe"].split("opcode-", 1)[1].startswith("ffma-")])
              for _, (_, rows, _) in runs]
    for name in ("ffma-reuse1", "ffma-reuse2"):
        savings = [r[name]["saving_pj_per_reused_operand"] for r in reuses
                   if name in r and "saving_pj_per_reused_operand" in r[name]]
        if savings:
            base = statistics.fmean(r["ffma-same"]["pj_per_ffma"] for r in reuses if "ffma-same" in r)
            print(f"{name}: saving per reused operand " + ", ".join(f"{v:.1f}" for v in savings) + " pJ; mean "
                  f"{statistics.fmean(savings):.1f} pJ = {statistics.fmean(savings) / base:.1%} of the FFMA without reuse")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power", required=True, type=lambda s: s.split(","), help="power runs (prefixes)")
    parser.add_argument("--counters", required=True, type=lambda s: s.split(","), help="counter runs (prefixes)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--arch", default="86")
    parser.add_argument("--out", help="write the opcode table here")
    parser.add_argument("--into", help="write the opcode table into this model file (section `opcode_table`)")
    parser.add_argument("--per-run", action="store_true", help="price every power run on its own and print the spread")
    args = parser.parse_args()

    cuda = os.environ.get("CUDA_PATH", "/usr/local/cuda")
    model = energy_predictor.Model.load(args.model)
    busy_scale = float(model.options.get("busy_scale_gbs", 95.0))
    if args.per_run and len(args.power) > 1:
        runs = []
        for power in args.power:
            with contextlib.redirect_stdout(io.StringIO()):
                checks, _ = energy_model.probe_table([power], args.counters, busy_scale=busy_scale, checks=True)
            probes = {p.label: p for p in checks if p.label.startswith(energy_model.OPCODE_PREFIX)}
            runs.append((power, opcode_rows(probes, model, args.arch, cuda)))
        print_per_run(runs)
        return

    with contextlib.redirect_stdout(io.StringIO()):
        checks, _ = energy_model.probe_table(args.power, args.counters, busy_scale=busy_scale, checks=True)
    probes = {p.label: p for p in checks if p.label.startswith(energy_model.OPCODE_PREFIX)}
    if not probes:
        raise SystemExit("no opcode probes in these runs (EnergyProbes --only opcodes or --only reuse)")
    _, rows, table = opcode_rows(probes, model, args.arch, cuda, verbose=True)
    reuse = reuse_summary([row for row in rows if row["probe"].split("opcode-", 1)[1].startswith("ffma-")])
    if reuse:
        print_reuse(reuse)
    output = {
        "format": "energyprobes-opcodes", "version": 1, "model": os.path.basename(args.model),
        "model_events_sha256": model.data["tools"].get("events_sha256"),
        "model_pipe_pj": {name: entry["pj"] for name, entry in model.data["events"].items() if name.startswith("inst ")},
        "power_runs": args.power, "counter_runs": args.counters, "opcodes": table, "probes": rows,
        **({"operand_reuse": reuse} if reuse else {}),
    }
    if args.out:
        with open(args.out, "w") as file:
            json.dump(output, file, indent=1)
        print(f"wrote {args.out}")
    if args.into:
        with open(args.into) as file:
            data = json.load(file)
        data["opcode_table"] = output
        ep_core.write_compact_json(args.into, data)
        print(f"wrote the opcode table into {args.into}")


if __name__ == "__main__":
    main()
