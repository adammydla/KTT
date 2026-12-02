#!/usr/bin/env python3
"""The counter run with Nsight Compute instead of KTT's CUPTI profiling (NEWER_ARCHITECTURES_UPDATE_2026-11-27, task 3).

KTT collects counters through CUPTI's Profiling API (cupti_profiler_target.h, nvperf_host.h). NVIDIA deprecated that API
in CUDA 13.0, and it "will not support any future GPU architectures after Blackwell": on Rubin (cc 10.7) it returns
CUPTI_ERROR_LEGACY_PROFILER_NOT_SUPPORTED, so `EnergyProbesCuda --profile` gets no counters there. This tool gets them
from Nsight Compute instead, without touching KTT:

  1. it runs `EnergyProbesCuda ... --ncu-pass --output PREFIX` under `ncu`: every probe configuration is launched once,
     at duty 100, without power, warm-up, sleeps or KTT profiling, and the program writes the rows (PREFIX.csv, with the
     accesses per launch of every probe) in launch order;
  2. ncu profiles every probe launch (kernel replay, --clock-control none so that the GPU keeps the clock the user
     locked: ncu 2026.1 changed the default to boost) with the metrics of tools/counters.json that the GPU has;
  3. it adds the counts of the n-th probe launch to the n-th row and rewrites PREFIX.csv in the format of a --profile
     run, so energy_model.py, build_model.py and check_run.py take it as the counter run (--counters PREFIX).

    python3 tools/ncu_counters.py --output NcuProfile -- --device 1 --clock-locked --mt4g ../../Examples/EnergyProbes/models/NVIDIA_GeForce_RTX_3090.json
        (run in the build directory; arguments after -- go to the program; add --only global,compute for a part)
    python3 tools/ncu_counters.py --output NcuProfile --merge NcuProfile_ncu.csv    # merge an earlier ncu export again
    python3 tools/ncu_counters.py --compare P5_Profile --output NcuProfile          # counts per access against KTT's

Kernel replay saves and restores the memory a kernel touches, so the counts buffer after the launch holds one pass's
accesses, as with KTT's replay. The probes run by time (--launch-ms), so passes differ in iterations by a fraction of a
percent; counts per access are what the model uses. Needs ncu (on PATH, CUDA_PATH/bin or /opt/nvidia/nsight-compute) and
profiling permission (as for KTT's counter run). No SciPy.
"""

import argparse
import csv
import glob
import math
import os
import shutil
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402

# The probe kernels (kernels/*.cu); the program launches nothing else in --ncu-pass.
PROBE_PREFIX = "probe"
# Rows of a probe run that are not probes (baselines, idle) have no launch in --ncu-pass.
NOT_PROBES = ("baseline", "reference", "idle")


def find_ncu(explicit=None):
    if explicit:
        return explicit
    for candidate in (shutil.which("ncu"), os.path.join(os.environ.get("CUDA_PATH", "/usr/local/cuda"), "bin", "ncu")):
        if candidate and os.path.exists(candidate):
            return candidate
    installed = sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"))
    if installed:
        return installed[-1]
    raise SystemExit("ncu not found: pass --ncu PATH")


def ncu_environment():
    """ncu formats numbers in the user's locale ("61.024" for 61024 under a locale with '.' grouping): the C locale makes
    the export plain."""
    return dict(os.environ, LC_ALL="C", LANG="C")


def base_name(name):
    return name.rsplit(".", 1)[0] if name.endswith((".sum", ".avg", ".max", ".min", ".pct")) else name.split(".", 1)[0]


def device_metrics(ncu, device):
    """The base metric names Nsight Compute knows on CUDA device `device` (ncu --query-metrics --devices)."""
    out = subprocess.run([ncu, "--query-metrics", "--devices", str(device)], capture_output=True, text=True,
                         env=ncu_environment()).stdout
    known = {line.split()[0] for line in out.splitlines() if line.strip() and "__" in line.split()[0]}
    if not known:
        raise SystemExit(f"ncu --query-metrics listed no metrics on device {device}")
    return known


def metrics_for(known, cc=None):
    """The counters of tools/counters.json (names, aliases included) that the GPU has, for ncu --metrics. A canonical
    counter and its alias are both asked for where both exist; the merge keeps the canonical name."""
    names = []
    for name, entry in counter_table.ENTRIES.items():
        if cc is not None and entry.get("min_cc", 0) > cc + 1e-9:
            continue
        metric = name
        if metric.endswith(".pct"):
            base = metric[:-4]
        else:
            base = base_name(metric)
        if base in known or metric.split(".", 1)[0] in known:
            names.append(name)
    return names


def read_ncu_csv(path):
    """Probe launches of an `ncu --import ... --csv --page raw` export, in launch order: [(kernel name, {metric: value})].
    The export's second line holds the units; values with thousands separators are read as numbers."""
    with open(path, newline="") as file:
        lines = [line for line in file if not line.startswith("==")]
    reader = csv.reader(lines)
    header = next(reader)
    launches = []
    for row in reader:
        if len(row) != len(header):
            continue
        record = dict(zip(header, row))
        if not record.get("ID", "").strip().isdigit():
            continue  # the units line
        kernel = record.get("Kernel Name", "")
        if not kernel.startswith(PROBE_PREFIX):
            continue
        values = {}
        for name, value in record.items():
            if "__" not in name:
                continue
            try:
                values[name] = float(value.replace(",", ""))
            except ValueError:
                values[name] = math.nan
        launches.append((int(record["ID"]), kernel, values))
    launches.sort(key=lambda launch: launch[0])
    return [(kernel, values) for _, kernel, values in launches]


def merge(rows_path, ncu_csv, out_path=None):
    """Adds the counts of the n-th probe launch to the n-th probe row of rows_path (a --ncu-pass run) and writes the
    result in the format of a --profile run (counter columns after the others, sorted, canonical names)."""
    with open(rows_path, newline="") as file:
        reader = csv.DictReader(file)
        fields = [f for f in reader.fieldnames if "__" not in f]
        rows = list(reader)
    probes = [r for r in rows if r["level"] not in NOT_PROBES]
    launches = read_ncu_csv(ncu_csv)
    if len(launches) != len(probes):
        raise SystemExit(f"{ncu_csv}: {len(launches)} probe launches, but {rows_path} has {len(probes)} probe rows (was the "
                         "program run with --ncu-pass, and did ncu profile every launch?)")
    names = set()
    for row, (kernel, values) in zip(probes, launches):
        for metric, value in values.items():
            canonical = counter_table.CANONICAL.get(metric, metric)
            if canonical in counter_table.ENTRIES and not math.isnan(value):
                # A canonical counter wins over its alias where a GPU has both.
                if canonical not in row or metric == canonical:
                    row[canonical] = repr(value) if value != int(value) else str(int(value))
                names.add(canonical)
        row["note"] = (row.get("note", "") + ("; " if row.get("note") else "") + f"counters: ncu ({kernel})").replace(",", ";")
    columns = fields + sorted(names)
    with open(out_path or rows_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
    return len(probes), sorted(names)


def compare(ktt_prefix, ncu_prefix, tolerance=0.005):
    """Counts per access of the same probes in a KTT counter run and an ncu one: the relative difference per counter
    (median and largest over the probes that both have and that count it), the counters beyond `tolerance`."""
    def table(prefix):
        result = {}
        for r in counter_table.read_rows(prefix + ".csv"):
            if r["level"] in NOT_PROBES or r.get("duty_pct") not in ("100", "100.0"):
                continue
            accesses = counter_table.number(r["accesses_per_launch"])
            if accesses > 0:
                result[(r["probe"], r["operation"], r["level"], r["width_bytes"], r["footprint_bytes"])] = (r, accesses)
        return result
    ktt, ncu = table(ktt_prefix), table(ncu_prefix)
    shared = sorted(set(ktt) & set(ncu))
    print(f"{len(shared)} probes in both runs ({len(ktt)} in {ktt_prefix}, {len(ncu)} in {ncu_prefix})")
    worst = []
    for name in sorted(counter_table.ENTRIES):
        if name in counter_table.CANONICAL:
            continue
        ratios = []
        for key in shared:
            (a, na), (b, nb) = ktt[key], ncu[key]
            va, vb = counter_table.value_of(a, name), counter_table.value_of(b, name)
            if name.endswith((".pct", ".per_second")) or "time_duration" in name:
                per_a, per_b = va, vb  # rates and times, not counts per launch
            else:
                per_a, per_b = va / na, vb / nb
            # Counts below one per thousand accesses are noise (stray instructions of the launch, CUPTI's own).
            if per_a > 1e-3 and per_b >= 0 and not math.isnan(per_a + per_b):
                ratios.append((per_b / per_a - 1, " ".join(key[:4])))
        if not ratios:
            continue
        median = statistics.median(abs(r) for r, _ in ratios)
        largest = max(ratios, key=lambda r: abs(r[0]))
        worst.append((median, name, largest, len(ratios)))
    within = [w for w in worst if w[0] <= tolerance]
    print(f"{len(within)} of {len(worst)} counters agree within {100 * tolerance:.1f} % (median over the probes):")
    for median, name, (ratio, probe), n in sorted(worst, key=lambda w: -w[0]):
        mark = " " if median <= tolerance else "!"
        print(f"  {mark} {name:62} median {100 * median:6.2f} %  largest {100 * ratio:+7.2f} % ({probe})  n {n}")
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="the run's prefix (PREFIX.csv is written)")
    parser.add_argument("--program", default="./EnergyProbesCuda", help="the program (default ./EnergyProbesCuda)")
    parser.add_argument("--ncu", help="the ncu executable")
    parser.add_argument("--device", type=int, help="CUDA device for ncu --query-metrics (default: --device of the "
                        "program's arguments, else 0)")
    parser.add_argument("--cc", type=float, help="compute capability, for the counters' min_cc (default: all the GPU has)")
    parser.add_argument("--merge", metavar="NCU_CSV", help="only merge this ncu CSV export into PREFIX.csv (export it with "
                        "LC_ALL=C ncu --import R.ncu-rep --csv --page raw --print-units base)")
    parser.add_argument("--compare", metavar="KTT_PREFIX", help="only compare PREFIX with a KTT counter run")
    parser.add_argument("program_arguments", nargs=argparse.REMAINDER, help="-- then the program's arguments")
    arguments = parser.parse_args()

    if arguments.compare:
        worst = compare(arguments.compare, arguments.output)
        return 0 if worst and all(w[0] <= 0.005 for w in worst) else 1
    if arguments.merge:
        count, names = merge(arguments.output + ".csv", arguments.merge)
        print(f"{arguments.output}.csv: {count} probe rows, {len(names)} counters from {arguments.merge}")
        return 0

    program_arguments = [a for a in arguments.program_arguments if a != "--"]
    if "--ncu-pass" not in program_arguments:
        program_arguments.append("--ncu-pass")
    if "--output" in program_arguments:
        raise SystemExit("give the prefix with this tool's --output, not the program's")
    device = arguments.device
    if device is None:
        device = int(program_arguments[program_arguments.index("--device") + 1]) if "--device" in program_arguments else 0
    ncu = find_ncu(arguments.ncu)
    metrics = metrics_for(device_metrics(ncu, device), arguments.cc)
    report = arguments.output + "_ncu"
    command = [ncu, "--clock-control", "none", "--cache-control", "all", "--replay-mode", "kernel",
               "--kernel-name-base", "function", "--kernel-name", f"regex:^{PROBE_PREFIX}", "--metrics", ",".join(metrics),
               "--export", report, "--force-overwrite", arguments.program, *program_arguments,
               "--output", arguments.output]
    print(f"{len(metrics)} counters; running: {' '.join(command[:12])} ... {' '.join(command[-len(program_arguments) - 3:])}",
          flush=True)
    with open(arguments.output + "_ncu.log", "w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=ncu_environment())
    if result.returncode != 0:
        raise SystemExit(f"ncu exited with {result.returncode}: see {arguments.output}_ncu.log")
    with open(report + ".csv", "w") as out:
        subprocess.run([ncu, "--import", report + ".ncu-rep", "--csv", "--page", "raw", "--print-units", "base"],
                       stdout=out, check=True, env=ncu_environment())
    count, names = merge(arguments.output + ".csv", report + ".csv")
    print(f"{arguments.output}.csv: {count} probe rows, {len(names)} counters (ncu export {report}.ncu-rep / .csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
