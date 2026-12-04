#!/usr/bin/env python3
"""Verify which counters from `tools/counters.json` exist on an Nsight Compute target chip."""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import ep_core  # noqa: E402

CHIP_CC = {
    "gv100": 7.0, "gv11b": 7.2, "tu1": 7.5, "ga100": 8.0, "ga10b": 8.7, "ga10": 8.6, "ad10": 8.9,
    "gh100": 9.0, "gb100": 10.0, "gb102": 10.0, "gb110": 10.3, "gb112": 10.3, "gb10b": 11.0,
    "gb20b": 12.1, "gb20c": 12.1, "gb20": 12.0,
}
KNOWN_CHIPS = (
    "ad102 ad103 ad104 ad106 ad107 ga100 ga102 ga103 ga104 ga106 ga107 ga10b gb100 gb102 gb10b gb110 gb112 "
    "gb202 gb203 gb205 gb206 gb207 gb20b gb20c gh100 tu102 tu104 tu106 tu116 tu117 gv100 gv11b"
).split()


def chip_cc(label):
    """Infer compute capability from a chip identifier or saved metric filename; None if unknown."""
    name = os.path.basename(label).lower()
    matches = [prefix for prefix in CHIP_CC if name.startswith(prefix)]
    return CHIP_CC[max(matches, key=len)] if matches else None


def base_name(counter):
    return counter.split(".", 1)[0]


def read_metrics(text):
    return ep_core.parse_ncu_metrics(text, require_dunder=True)


def find_ncu(explicit):
    return ep_core.find_cuda_tool("ncu", explicit, check_cuda_path=False,
                                  error_hint="ncu not found: pass --ncu PATH or --metrics FILE")


def query(ncu, chip):
    result = subprocess.run([ncu, "--query-metrics", "--chip", chip], capture_output=True, text=True)
    if result.returncode != 0 or "__" not in result.stdout:
        raise SystemExit(f"{ncu} --query-metrics --chip {chip} failed: {(result.stderr or result.stdout).strip()[:300]}")
    return result.stdout


def report(label, metrics, cc=None):
    """Print metric coverage for `label`; return required event-feeding counters missing on the chip."""
    entries = {name: entry for name, entry in counter_table.ENTRIES.items()
               if cc is None or entry.get("min_cc", 0) <= cc + 1e-9}
    stands_for = {name: {name} for name in entries}
    for name, entry in entries.items():
        for other in (entry.get("alias_of"), entry.get("alternative")):
            if other:
                stands_for[name].add(other)
                stands_for.setdefault(other, {other}).add(name)
    present = {name for name in entries if base_name(name) in metrics}
    covered = {name for name in entries if stands_for[name] & present}
    feeding = [name for name, entry in entries.items() if "feeds" in entry and "alias_of" not in entry]
    missing_feeding = [name for name in feeding if name not in covered and not entries[name].get("optional")]
    checks = [name for name, entry in entries.items() if "use" in entry]
    print(f"{label} (compute capability {cc if cc else 'unknown'}): {len(metrics)} metrics; of the {len(entries)} counters "
          f"expected there, {len(present)} exist under their name, {len(covered)} with aliases and alternatives")
    for name in feeding:
        if name not in present:
            via = sorted((stands_for[name] & present) - {name})
            state = f"via {', '.join(via)}" if via else "not here (optional)" if entries[name].get("optional") else "MISSING"
            print(f"  {state:46} {name}  (feeds {entries[name]['feeds']})")
    absent_checks = [name for name in checks if name not in covered]
    if absent_checks:
        print(f"  checks the chip does not have ({len(absent_checks)}): " + ", ".join(absent_checks))
    events = sorted({entries[name]["feeds"] for name in missing_feeding})
    if events:
        print("  events that lose a counter (it counts as 0 there): " + "; ".join(events))
    return missing_feeding


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chip", action="append", default=[], help="a chip name of `ncu --list-chips` (repeatable)")
    parser.add_argument("--metrics", action="append", default=[], help="a saved `ncu --query-metrics` listing (repeatable)")
    parser.add_argument("--cc", type=float, help="the compute capability (default: from the chip or file name)")
    parser.add_argument("--ncu", help="the ncu executable (default: on PATH, else the newest /opt/nvidia/nsight-compute)")
    args = parser.parse_args()
    if not args.chip and not args.metrics:
        parser.error("give --chip or --metrics")
    failed = False
    for path in args.metrics:
        with open(path) as file:
            failed |= bool(report(os.path.basename(path), read_metrics(file.read()), args.cc or chip_cc(path)))
    if args.chip:
        ncu = find_ncu(args.ncu)
        for chip in args.chip:
            failed |= bool(report(chip, read_metrics(query(ncu, chip)), args.cc or chip_cc(chip)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
