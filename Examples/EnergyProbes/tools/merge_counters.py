#!/usr/bin/env python3
"""Merge counters from a `--recount` pass into an existing `--validate` CSV."""

import argparse
import collections
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import ep_core  # noqa: E402

COMPARED = ("smsp__inst_executed.sum", "dram__sectors_read.sum", "lts__t_sectors_srcunit_tex_op_read.sum")
TOLERANCE = 0.02
NOT_COUNTERS = ("kernel", "configuration", "kernel_s", "ktt_kernel_s", "note")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", help="PREFIX_validation.csv of the --validate run")
    parser.add_argument("recount", help="PREFIX_recount.csv of the --recount run")
    parser.add_argument("output", help="the merged PREFIX_validation.csv to write")
    args = parser.parse_args()

    original = counter_table.read_rows(args.original)
    recount = {(r["kernel"], r["configuration"]): r for r in counter_table.read_rows(args.recount)}
    with open(args.original) as file:
        header = next(csv.reader(file))
    with open(args.recount) as file:
        added = [name for name in next(csv.reader(file)) if name not in NOT_COUNTERS]
    fields = header + [name for name in added if name not in header]

    differences = collections.defaultdict(list)
    missing = 0
    for row in original:
        if row["valid"] != "1":
            continue
        new = recount.get((row["kernel"], row["configuration"]))
        if new is None or not new.get("smsp__inst_executed.sum"):
            missing += 1
            continue
        for name in COMPARED:
            old, value = counter_table.number(row.get(name, "")), counter_table.number(new.get(name, ""))
            if old > 0 and value == value:
                differences[row["kernel"]].append(abs(value / old - 1))
        for name in added:
            row[name] = new[name]

    worst = 0.0
    for kernel, values in differences.items():
        median = statistics.median(values)
        worst = max(worst, median)
        print(f"  {kernel:16} counts differ from the original by {100 * median:.2f} % (median of {', '.join(COMPARED)})")
    if missing:
        print(f"ERROR: {missing} valid configurations of {args.original} are not counted in {args.recount}")
        return 1
    if worst > TOLERANCE:
        print(f"ERROR: the counts differ by more than {100 * TOLERANCE:.0f} %: not the same kernels, data or GPU")
        return 1
    ep_core.write_rows(args.output, fields, original)
    print(f"Wrote {args.output}: {len(original)} rows, {len(added)} counters from the recount")
    return 0


if __name__ == "__main__":
    sys.exit(main())
