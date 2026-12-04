#!/usr/bin/env python3
"""Collect probe hardware counters with Nsight Compute (`--ncu-pass`) instead of KTT's CUPTI profiler."""

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import ep_core  # noqa: E402

PROBE_PREFIX = "probe"
NOT_PROBES = ("baseline", "reference", "idle")
ncu_environment = ep_core.ncu_env


def find_ncu(explicit=None):
    return ep_core.find_cuda_tool("ncu", explicit, error_hint="ncu not found: pass --ncu PATH")


def base_name(name):
    return name.rsplit(".", 1)[0] if name.endswith((".sum", ".avg", ".max", ".min", ".pct")) else name.split(".", 1)[0]


def device_metrics(ncu, device):
    return ep_core.query_ncu_metrics(ncu, device=device, require_dunder=True, env=ncu_environment())


def metrics_for(known, cc=None):
    """Counters from `tools/counters.json` (including aliases) supported by `known` base metrics."""
    names = []
    for name, entry in counter_table.ENTRIES.items():
        if cc is not None and entry.get("min_cc", 0) > cc + 1e-9:
            continue
        base = name[:-4] if name.endswith(".pct") else base_name(name)
        if base in known or name.split(".", 1)[0] in known:
            names.append(name)
    return names


def read_ncu_csv(path):
    """Parse `ncu --import ... --csv --page raw` probe launches in launch ID order."""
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
            continue
        kernel = record.get("Kernel Name", "")
        if not kernel.startswith(PROBE_PREFIX):
            continue
        values = {}
        for name, value in record.items():
            if "__" in name:
                values[name] = ep_core.number(value.replace(",", ""))
        launches.append((int(record["ID"]), kernel, values))
    launches.sort(key=lambda launch: launch[0])
    return [(kernel, values) for _, kernel, values in launches]


def merge(rows_path, ncu_csv, out_path=None):
    """Attach the n-th NCU probe launch's counters to the n-th probe row of `rows_path`."""
    with open(rows_path, newline="") as file:
        reader = csv.DictReader(file)
        fields = [f for f in reader.fieldnames if "__" not in f]
        rows = list(reader)
    probes = [r for r in rows if r["level"] not in NOT_PROBES]
    launches = read_ncu_csv(ncu_csv)
    if len(launches) != len(probes):
        raise SystemExit(f"{ncu_csv}: {len(launches)} probe launches, but {rows_path} has {len(probes)} probe rows "
                         "(was the program run with --ncu-pass, and did ncu profile every launch?)")
    names = set()
    for row, (kernel, values) in zip(probes, launches):
        for metric, value in values.items():
            canonical = counter_table.CANONICAL.get(metric, metric)
            if canonical in counter_table.ENTRIES and not math.isnan(value):
                if canonical not in row or metric == canonical:
                    row[canonical] = repr(value) if value != int(value) else str(int(value))
                names.add(canonical)
        note = row.get("note", "")
        row["note"] = (note + ("; " if note else "") + f"counters: ncu ({kernel})").replace(",", ";")
    columns = fields + sorted(names)
    ep_core.write_rows(out_path or rows_path, columns, ({c: r.get(c, "") for c in columns} for r in rows))
    return len(probes), sorted(names)


def compare(ktt_prefix, ncu_prefix, tolerance=0.005):
    """Compare per-access counts between a KTT `--profile` run and an NCU counter run."""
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
        is_rate = name.endswith((".pct", ".per_second")) or "time_duration" in name
        for key in shared:
            (a, na), (b, nb) = ktt[key], ncu[key]
            va, vb = counter_table.value_of(a, name), counter_table.value_of(b, name)
            per_a, per_b = (va, vb) if is_rate else (va / na, vb / nb)
            if per_a > 1e-3 and per_b >= 0 and not math.isnan(per_a + per_b):
                ratios.append((per_b / per_a - 1, " ".join(key[:4])))
        if ratios:
            median = statistics.median(abs(r) for r, _ in ratios)
            worst.append((median, name, max(ratios, key=lambda r: abs(r[0])), len(ratios)))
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
    parser.add_argument("--device", type=int, help="CUDA device for ncu --query-metrics")
    parser.add_argument("--cc", type=float, help="compute capability, for the counters' min_cc")
    parser.add_argument("--merge", metavar="NCU_CSV", help="only merge this ncu CSV export into PREFIX.csv")
    parser.add_argument("--compare", metavar="KTT_PREFIX", help="only compare PREFIX with a KTT counter run")
    parser.add_argument("program_arguments", nargs=argparse.REMAINDER, help="-- then the program's arguments")
    args = parser.parse_args()

    if args.compare:
        worst = compare(args.compare, args.output)
        return 0 if worst and all(w[0] <= 0.005 for w in worst) else 1
    if args.merge:
        count, names = merge(args.output + ".csv", args.merge)
        print(f"{args.output}.csv: {count} probe rows, {len(names)} counters from {args.merge}")
        return 0

    prog_args = [a for a in args.program_arguments if a != "--"]
    if "--ncu-pass" not in prog_args:
        prog_args.append("--ncu-pass")
    if "--output" in prog_args:
        raise SystemExit("give the prefix with this tool's --output, not the program's")
    device = args.device if args.device is not None else (
        int(prog_args[prog_args.index("--device") + 1]) if "--device" in prog_args else 0
    )
    ncu = find_ncu(args.ncu)
    metrics = metrics_for(device_metrics(ncu, device), args.cc)
    report = args.output + "_ncu"
    command = [
        ncu, "--clock-control", "none", "--cache-control", "all", "--replay-mode", "kernel",
        "--kernel-name-base", "function", "--kernel-name", f"regex:^{PROBE_PREFIX}", "--metrics", ",".join(metrics),
        "--export", report, "--force-overwrite", args.program, *prog_args, "--output", args.output,
    ]
    print(f"{len(metrics)} counters; running: {' '.join(command[:12])} ... {' '.join(command[-len(prog_args) - 3:])}",
          flush=True)
    with open(args.output + "_ncu.log", "w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=ncu_environment())
    if result.returncode != 0:
        raise SystemExit(f"ncu exited with {result.returncode}: see {args.output}_ncu.log")
    with open(report + ".csv", "w") as out:
        subprocess.run([ncu, "--import", report + ".ncu-rep", "--csv", "--page", "raw", "--print-units", "base"],
                       stdout=out, check=True, env=ncu_environment())
    count, names = merge(args.output + ".csv", report + ".csv")
    print(f"{args.output}.csv: {count} probe rows, {len(names)} counters (ncu export {report}.ncu-rep / .csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
