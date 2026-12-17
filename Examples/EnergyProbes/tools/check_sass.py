#!/usr/bin/env python3
"""Compile probe kernels via NVRTC + ptxas and check register spills, SASS loops, and bit-parity."""

import argparse
import ctypes
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.join(HERE, "..", "kernels")
COMMON = {"BLOCK_SIZE": 256, "BLOCKS_PER_SM": 4, "UNROLL": 16, "BURST_ACCESSES": 64, "GRID_STRIPES": 512}
FOOTPRINTS = [32768, 2097152, 268435456]
SWEEPS = {
    "FOOTPRINT": ("FOOTPRINT", FOOTPRINTS),
    "CONST_BYTES": ("CONST_BYTES", [1024, 32768]),
    "LOCAL": ("FOOTPRINT", [32768, 1048576]),
}

TENSOR_OPCODES = {13: "IMMA", 14: "DMMA", 15: "HMMA.SP", 16: "QMMA"}
OPCODE_COUNT = 19
OPCODE_LAST_WITH_CONSTANT = 7
OPCODE_TARGETS = {
    1: "FADD", 2: "FMUL", 3: "FFMA", 4: "DADD", 5: "DMUL", 6: "DFMA", 7: "IADD3", 8: "LOP3.LUT",
    9: "SHF.L.W.U32.HI", 10: "MUFU.EX2", 11: "MUFU.LG2", 12: "MUFU.SIN", 13: "MUFU.RCP", 14: "MUFU.SQRT",
    15: "MUFU.TANH", 16: "I2FP.F32.S32", 17: "F2I.NTZ", 18: "POPC", 19: "F2F.F64.F32",
}
OPCODE_REUSE = {20: (0.0, 0.0), 21: (0.6, 0.8), 22: (1.25, 1.55)}
# The simple operations: the SASS opcodes they may become (Turing to Blackwell) and how many of them a loop iteration has
OPCODE_SIMPLE = {
    23: (("IMNMX.U32", "VIMNMX.U32"), 64), 24: (("FMNMX",), 64), 25: (("ISETP.GE.U32.AND", "SEL"), 128),
    26: (("FSETP.GEU.AND", "FSEL", "SEL"), 128), 27: (("IADD3",), 64),
    28: (("IADD3", "IADD", "IMAD.IADD", "LOP3.LUT"), 64),  # Turing to Ada add two operands on the FMA pipe (IMAD.IADD)
}
LOOP_CONTROL = 2  # of these opcodes the loop itself has up to this many
BRANCH = re.compile(r"\bBRA(?:\.U)?\s+(?:!?U?P[0-9T]+,\s*)?(?:`?\(?\.?L?_?x?_?)?0x([0-9a-f]+)")
OWN_MOVED = {"IADD3": "IADD.64", "LOP3.LUT": "ULOP3.LUT"}
# CUDA 13 writes an addition of two operands as IADD on Blackwell, which has more units for it than for IADD3
TWO_OPERAND_ADD = "IADD"


def planned(op, arch):
    arch = int(arch)
    if op == 5:
        return arch >= 70
    if op in (13, 14, 15):
        return arch >= 80
    if op == 16:
        return arch == 89 or arch // 10 == 12
    return True


def resident_blocks(registers, block_size=None, blocks_per_sm=None):
    block_size = block_size or COMMON["BLOCK_SIZE"]
    per_warp = (registers * 32 + 255) // 256 * 256
    return (65536 // 4) // per_warp * 4 // ((block_size + 31) // 32)


def variants():
    """All `(file, function, parameters, sweep_kind)` probe kernel variants compiled by `ProbePlan.cpp`."""
    result = [("Baseline.cu", "probeSleep", {}, None), ("Baseline.cu", "probeSpin", {}, None)]
    for op, width in itertools.product([0, 2, 5], [4, 8, 16]):
        result.append(("Global.cu", "probeGlobal", {"LOAD_OP": op, "WIDTH": width}, "FOOTPRINT"))
    for op in (6, 7):
        result.append(("Global.cu", "probeGlobal", {"LOAD_OP": op, "WIDTH": 4}, "FOOTPRINT"))
    for width in (4, 16):
        result.append(("Global.cu", "probeGlobal", {"LOAD_OP": 1, "WIDTH": width}, "FOOTPRINT"))
        for group in (2, 16, 32):
            result.append(("Global.cu", "probeGlobal", {"LOAD_OP": 0, "WIDTH": width, "GLOBAL_GROUP": group}, "FOOTPRINT"))
        for stride in (32, 128, 128 + width):
            result.append(("Global.cu", "probeGlobal", {"LOAD_OP": 0, "WIDTH": width, "LANE_STRIDE": stride}, "FOOTPRINT"))
        for extra in ({"MIX_FFMA": 4}, {"MIX_FFMA": 16}, {"MIX_L1": 2}, {"MIX_L1": 8}, {"MIX_SHARED": 2}, {"MIX_SHARED": 8}):
            result.append(("Global.cu", "probeGlobal", {"LOAD_OP": 0, "WIDTH": width, **extra}, "FOOTPRINT"))
    for op in (0, 5):
        result.append(("Scatter.cu", "probeScatter", {"LOAD_OP": op, "WIDTH": 16}, "FOOTPRINT"))
        for width in (4, 8):
            result.append(("Partial.cu", "probePartial", {"LOAD_OP": op, "WIDTH": width}, "FOOTPRINT"))
        result.append(("Partial.cu", "probePartial", {"LOAD_OP": op, "WIDTH": 4, "PARTIAL_WORDS": 1}, "FOOTPRINT"))
    for op in (0, 1, 2):
        result.append(("Shared.cu", "probeShared", {"SHARED_OP": op, "SMEM_BYTES": 8192}, None))
    for op, width in itertools.product([0, 1], [4, 16]):
        result.append(("Shared.cu", "probeSharedBanks", {"SHARED_OP": op, "SMEM_BYTES": 8192, "SHARED_WIDTH": width}, None))
    for width, group in itertools.product([4, 16], [2, 16, 32]):
        result.append(("Shared.cu", "probeSharedBanks", {"SHARED_OP": 0, "SMEM_BYTES": 8192, "SHARED_WIDTH": width,
                                                         "SHARED_GROUP": group}, None))
    result.append(("Constant.cu", "probeConstant", {}, "CONST_BYTES"))
    for op in [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12] + list(TENSOR_OPCODES):
        result.append(("Compute.cu", "probeCompute", {"COMPUTE_OP": op}, None))
    for op, lanes in itertools.product([1, 3], [1, 8]):
        result.append(("Compute.cu", "probeCompute", {"COMPUTE_OP": op, "COMPUTE_LANES": lanes}, None))
    for opcode in range(1, OPCODE_COUNT + 1):
        for constant in ([0, 1] if opcode <= OPCODE_LAST_WITH_CONSTANT else [0]):
            result.append(("Compute.cu", "probeCompute", {"COMPUTE_OP": 17, "COMPUTE_OPCODE": opcode,
                                                          "COMPUTE_CONSTANT": constant}, None))
    for opcode in list(OPCODE_REUSE) + list(OPCODE_SIMPLE):
        result.append(("Compute.cu", "probeCompute", {"COMPUTE_OP": 17, "COMPUTE_OPCODE": opcode}, None))
    for op, width in itertools.product(range(3), [4, 16]):
        result.append(("Write.cu", "probeWrite", {"WRITE_OP": op, "WIDTH": width}, "LOCAL" if op == 2 else "FOOTPRINT"))
    for chains in (1, 4, 16):
        result.append(("Latency.cu", "probeLatency", {"CHAINS": chains, "WIDTH": 4}, "FOOTPRINT"))
    result.append(("Latency.cu", "probeLatency", {"CHAINS": 1, "ROWS": 1, "WIDTH": 4}, "FOOTPRINT"))
    return result


class Nvrtc:
    def __init__(self, cuda):
        self.lib = ctypes.CDLL(os.path.join(cuda, "lib64", "libnvrtc.so"))

    def ptx(self, source, arch):
        program = ctypes.c_void_p()
        self.lib.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"probe.cu", 0, None, None)
        options = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{arch}".encode())
        status = self.lib.nvrtcCompileProgram(program, 1, options)
        if status != 0:
            size = ctypes.c_size_t()
            self.lib.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            self.lib.nvrtcGetProgramLog(program, log)
            self.lib.nvrtcDestroyProgram(ctypes.byref(program))
            raise RuntimeError(log.value.decode())
        size = ctypes.c_size_t()
        self.lib.nvrtcGetPTXSize(program, ctypes.byref(size))
        ptx = ctypes.create_string_buffer(size.value)
        self.lib.nvrtcGetPTX(program, ptx)
        self.lib.nvrtcDestroyProgram(ctypes.byref(program))
        return ptx.value.decode()


def defines(parameters):
    return "".join(f"#define {name} {value}\n" for name, value in {**COMMON, **parameters}.items())


def probe_source(file, parameters, directory=KERNELS):
    with open(os.path.join(directory, "Common.cuh")) as common, open(os.path.join(directory, file)) as probe:
        return defines(parameters) + '#line 1 "Common.cuh"\n' + common.read() + f'\n#line 1 "{file}"\n' + probe.read()


def sass(nvrtc, cuda, source, arch, function, work, addresses=False):
    """Compile `source` to SASS for `sm_<arch>` and return `(lines, registers)` without register spills."""
    ptx_file = os.path.join(work, "probe.ptx")
    cubin = os.path.join(work, "probe.cubin")
    with open(ptx_file, "w") as file:
        file.write(nvrtc.ptx(source, arch))
    result = subprocess.run([os.path.join(cuda, "bin", "ptxas"), "-v", f"-arch=sm_{arch}", "-o", cubin, ptx_file],
                            check=True, capture_output=True, text=True)
    registers, spills, current = {}, {}, None
    for line in result.stderr.splitlines():
        match = re.search(r"Compiling entry function '(\w+)'", line)
        current = match.group(1) if match else current
        match = re.search(r"Used (\d+) registers", line)
        if match and current:
            registers[current] = int(match.group(1))
        match = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if match and current:
            spills[current] = int(match.group(1)) + int(match.group(2))
    if spills.get(function):
        raise RuntimeError(f"{function} spills {spills[function]} bytes of registers")
    dump = subprocess.run([os.path.join(cuda, "bin", "cuobjdump"), "-sass", "-fun", function, cubin],
                          check=True, capture_output=True, text=True).stdout
    matches = [m for m in (re.match(r"\s*/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;", l) for l in dump.splitlines()) if m]
    if addresses:
        return [(int(m.group(1), 16), m.group(2)) for m in matches], registers.get(function)
    return [m.group(2) for m in matches], registers.get(function)


def opcode_of(line):
    parts = line.split()
    return parts[1] if parts and parts[0].startswith("@") else (parts[0] if parts else "")


def loop_lines(addressed):
    branches = [(int(m.group(1), 16), addr) for addr, line in addressed
                for m in [BRANCH.search(line)] if m and int(m.group(1), 16) <= addr]
    if not branches:
        return []
    start, end = max(branches, key=lambda b: b[1] - b[0])
    nested = [(a, b) for a, b in branches if start < a and b < end]
    return [line for addr, line in addressed if start <= addr <= end and not any(a <= addr <= b for a, b in nested)]


def main_loop(addressed):
    counts = {}
    for line in loop_lines(addressed):
        op = opcode_of(line)
        counts[op] = counts.get(op, 0) + 1
    return counts


def nop_padding(addressed):
    loop = main_loop(addressed)
    others = {op: n for op, n in loop.items() if op != "NOP"}
    top = max(others, key=others.get) if others else ""
    return loop.get("NOP", 0), sum(loop.values()), top, others.get(top, 0)


def opcode_count_wanted(opcode, target, loop):
    if opcode not in (7, 8):
        return 64
    return 32 if OWN_MOVED.get(target, "") in loop else 33


def register_reads(lines, opcode="FFMA"):
    reused = same_bank = count = 0
    for line in lines:
        if opcode_of(line) != opcode:
            continue
        operands = [o.strip() for o in line.split(None, 2 if line.startswith("@") else 1)[-1].split(",")][1:]
        count += 1
        reused += sum(1 for o in operands if ".reuse" in o)
        banks = [int(m.group(1)) % 2 for o in operands if ".reuse" not in o
                 for m in [re.match(r"[-|!]*R(\d+)", o)] if m]
        same_bank += sum(1 for i in range(len(banks)) for j in range(i + 1, len(banks)) if banks[i] == banks[j])
    return (reused / count, same_bank / count) if count else (0.0, 0.0)


def immediates_only(a, b):
    def normalize(line):
        line = re.sub(r"(?<![\w.])-?\d+\.\d+(?:e[-+]?\d+)?\b", "IMM", line)
        return re.sub(r"(?<![\w.])-?\d+\b", "IMM", re.sub(r"\b0x[0-9a-f]+\b", "IMM", line))
    return len(a) == len(b) and all(normalize(x) == normalize(y) for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", default="70,80,86,90", help="architectures, e.g. 86 or 70,80,86,90")
    parser.add_argument("--against", help="older kernels/ directory or monolithic .cu; SASS must match")
    parser.add_argument("--sms", type=int, default=82, help="SM count for GRID_STRIPES (default 82)")
    parser.add_argument("--nops", help="write NOP counts per loop iteration of compute probes to JSON")
    args = parser.parse_args()

    blocks = args.sms * COMMON["BLOCKS_PER_SM"]
    COMMON["GRID_STRIPES"] = 1 << max(blocks - 1, 0).bit_length()
    cuda = os.environ.get("CUDA_PATH", "/usr/local/cuda")
    nvrtc = Nvrtc(cuda)
    old_dir = args.against if args.against and os.path.isdir(args.against) else None
    old_src = open(args.against).read() if args.against and old_dir is None else None

    def old_program(file, function, parameters, full):
        if old_dir and not os.path.exists(os.path.join(old_dir, file)):
            return None
        body = probe_source(file, {}, old_dir) if old_dir else old_src
        if not re.search(rf"\b{function}\s*\(", body) or any(not re.search(rf"\b{name}\b", body) for name in parameters):
            return None
        return probe_source(file, full, old_dir) if old_dir else defines(full) + old_src

    problems = occupancy = 0
    reuse_report, nop_report, nop_table = [], [], {}

    with tempfile.TemporaryDirectory() as work:
        for arch in (a.strip().lower().replace("sm_", "") for a in args.arch.split(",")):
            checked = 0
            for file, function, parameters, footprint in variants():
                if function == "probeCompute" and not planned(parameters["COMPUTE_OP"], arch):
                    continue
                name, values = SWEEPS[footprint] if footprint else (None, [None])
                compiled = []
                for value in values:
                    full = {**parameters, **({name: value} if footprint else {})}
                    label = f"sm_{arch} {function} " + " ".join(f"{k}={v}" for k, v in full.items())
                    opcode_probe = (function == "probeCompute" and parameters.get("COMPUTE_OP") == 17
                                    and not (parameters.get("COMPUTE_OPCODE") == 7 and parameters.get("COMPUTE_CONSTANT")))
                    try:
                        if function == "probeCompute":
                            addressed, registers = sass(nvrtc, cuda, probe_source(file, full), arch, function, work,
                                                        addresses=True)
                            lines = [line for _, line in addressed]
                        else:
                            lines, registers = sass(nvrtc, cuda, probe_source(file, full), arch, function, work)
                    except (RuntimeError, subprocess.CalledProcessError) as error:
                        print(f"  {label}: does not compile: {str(error).strip()[:300]}")
                        problems += 1
                        continue
                    compiled.append(lines)
                    if function == "probeCompute":
                        nops, total, top, top_count = nop_padding(addressed)
                        variant = " ".join(f"{k}={v}" for k, v in full.items())
                        nop_table.setdefault(f"sm_{arch}", {})[variant] = {
                            "nops": nops, "instructions": total, "top_opcode": top, "top_count": top_count,
                        }
                        if nops:
                            nop_report.append(f"sm_{arch} {variant}: {nops} NOPs of {total} instructions per loop "
                                              f"iteration ({nops / max(top_count, 1):.2f} per {top})")
                    if opcode_probe:
                        target = OPCODE_TARGETS.get(parameters["COMPUTE_OPCODE"], "FFMA")
                        loop = main_loop(addressed)
                        found = loop.get(target, 0)
                        wanted = opcode_count_wanted(parameters["COMPUTE_OPCODE"], target, loop)
                        if parameters["COMPUTE_OPCODE"] in OPCODE_SIMPLE:
                            parts, wanted = OPCODE_SIMPLE[parameters["COMPUTE_OPCODE"]]
                            target, found = "+".join(parts), sum(loop.get(part, 0) for part in parts)
                            found = wanted if 0 <= found - wanted <= LOOP_CONTROL else found
                        elif parameters["COMPUTE_OPCODE"] == 7 and loop.get(TWO_OPERAND_ADD, 0) >= 32:
                            found = wanted  # two operands each, more than 32 of them: fine, opcode_energy.py counts them
                        if found != wanted:
                            print(f"  {label}: {found} {target} per loop iteration, not {wanted}")
                            problems += 1
                        if (parameters["COMPUTE_OPCODE"] in OPCODE_REUSE
                                or (parameters["COMPUTE_OPCODE"] == 3 and not parameters["COMPUTE_CONSTANT"])):
                            low, high = OPCODE_REUSE.get(parameters["COMPUTE_OPCODE"], (0.0, 0.0))
                            reused, same_bank = register_reads(loop_lines(addressed))
                            reuse_report.append(f"sm_{arch} opcode {parameters['COMPUTE_OPCODE']}: {reused:.2f} reused "
                                                f"operands, {same_bank:.2f} same-bank register pairs per FFMA")
                            if not low - 1e-9 <= reused <= high + 1e-9:
                                print(f"  {label}: {reused:.2f} reused operands per FFMA, not {low}-{high}")
                                problems += 1
                    expected = TENSOR_OPCODES.get(parameters.get("COMPUTE_OP")) if function == "probeCompute" else None
                    if expected and not any(re.search(rf"\b{re.escape(expected)}\b", line) for line in lines):
                        print(f"  {label}: no {expected} instruction in the SASS (emulated or removed)")
                        problems += 1
                    fit = resident_blocks(registers) if registers else 0
                    if registers is None:
                        print(f"  {label}: no register count from ptxas")
                        problems += 1
                    elif fit < COMMON["BLOCKS_PER_SM"]:
                        print(f"  {label}: {registers} registers per thread, {fit} of {COMMON['BLOCKS_PER_SM']} blocks of "
                              f"{COMMON['BLOCK_SIZE']} threads fit per SM")
                        occupancy += 1
                    old = old_program(file, function, parameters, full) if args.against else None
                    if old is not None:
                        try:
                            old_lines, old_registers = sass(nvrtc, cuda, old, arch, function, work)
                        except RuntimeError:
                            old_lines = None
                        if old_lines is not None and (old_lines != lines or old_registers != registers):
                            print(f"  {label}: SASS differs from {args.against} ({len(old_lines)} vs {len(lines)} "
                                  f"instructions, {old_registers} vs {registers} registers)")
                            problems += 1
                    checked += 1
                if not compiled:
                    continue
                differing = sum(1 for i in range(len(compiled[0]))
                                if len({len(c) for c in compiled}) == 1 and len({c[i] for c in compiled}) > 1)
                if not all(immediates_only(compiled[0], c) for c in compiled[1:]) or differing > 1:
                    print(f"  sm_{arch} {function} {parameters}: footprints differ in {differing} lines")
                    problems += 1
            print(f"sm_{arch}: {checked} variants compiled" + (", compared" if args.against else ""))

    if reuse_report:
        print("operand reuse probes (FFMA, main loop):\n  " + "\n  ".join(reuse_report))
    if nop_report:
        print("NOPs in the main loop (padding of slow units; no counter sees them, they count as inst other):\n  "
              + "\n  ".join(nop_report))
    if args.nops:
        with open(args.nops, "w") as file:
            json.dump(nop_table, file, indent=1)
    occ_note = (f"{occupancy} variants with fewer than {COMMON['BLOCKS_PER_SM']} blocks per SM (they run; the rows note it)\n"
                if occupancy else "")
    print(occ_note + ("all checks passed" if problems == 0 else f"{problems} problems"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
