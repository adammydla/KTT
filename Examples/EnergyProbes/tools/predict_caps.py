#!/usr/bin/env python3
"""What a power limit (or the GPU's free boost) would do, predicted from runs at locked SM clocks (2026-12-05).

The GPU under a power limit holds the highest clock at which the configuration's power stays under the limit. From
--validate runs of the same configurations at two or more locked SM clocks, each configuration's time is fitted as
t(f) = a + b * 1000 / f (a part that does not scale with the SM clock, and one that does). The model gives its power at
every clock (its clock entries, interpolated); the clock the limit allows is the highest with power <= limit (at most
--boost-mhz, the GPU's highest boost under load), and the energy is that power times that time. No run at the limit is
needed, so a tuner can choose among power limits it never timed.

On the RTX 3090 (9 kernels, 259 configurations, 6 locked clocks; offline check of 2026-12-05): energy within 3.6 % at
250 W and 6.1 % at 350 W, 9.8 % at 200 W (clocks below the lowest model entry), and the program's best setting among 6
locks and 3 limits was the measured best. With these runs no power limit beat the best locked clock.

Usage:
  predict_caps.py --model MODEL --locked RUN[,RUN...] --limits 200,250,350 [--boost-mhz 1935] [--measured W=RUN,...]
RUN is a --validate prefix (RUN_validation.csv); the runs must share configurations. They may also be runs under two
power limits without a clock lock (each row's clock and time enter the fit): from the 350 W and 200 W runs alone, 250 W
was predicted within 3.5 % and chosen as the best limit, as measured. --measured compares with runs
at those limits (their kernel_s must be the window's time: runs from 2026-12-05 on; see handoff/limits_2026-12-05)."""

import argparse
import collections
import math
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counter_table  # noqa: E402
import energy_predictor  # noqa: E402

GRID_STEP_MHZ = 15.0
LOWEST_MHZ = 210.0


def load(prefix):
    path = prefix if prefix.endswith(".csv") else prefix + "_validation.csv"
    rows = {}
    for kernel, configurations in energy_predictor.from_validation_csv(path).items():
        for label, row, seconds, temperature, clock in configurations:
            energy = counter_table.number(row.get("energy_j"))
            if energy > 0 and clock:
                rows[(kernel, label)] = (row, seconds, temperature, clock, energy)
    return rows


def time_fit(clocks, times):
    """t(f) = a + b * 1000 / f by least squares (a >= 0, b >= 0); one clock: all of the time scales with the clock."""
    clocks, times = np.asarray(clocks, float), np.asarray(times, float)
    if len(clocks) < 2:
        return 0.0, float(times[0] * clocks[0] / 1000.0)
    a, b = np.linalg.lstsq(np.c_[np.ones_like(clocks), 1000.0 / clocks], times, rcond=None)[0]
    if a < 0:
        a, b = 0.0, float(np.mean(times * clocks / 1000.0))
    if b < 0:
        a, b = float(np.mean(times)), 0.0
    return float(a), float(b)


def predict_cap(model, row, a, b, limit_w, boost_mhz, temperature_c=None, memory_mhz=None):
    """(clock, time, energy, power) of one configuration under a power limit."""
    grid = np.arange(LOWEST_MHZ, boost_mhz + 1e-9, GRID_STEP_MHZ)
    best = None
    for f in grid:
        t = a + b * 1000.0 / f
        if not t > 0:
            continue
        p = model.predict(row, t, temperature_c, float(f), strict=False, memory_clock_mhz=memory_mhz)
        power = p.energy_j / t
        if best is None or power <= limit_w:
            best = (float(f), t, p.energy_j, power)
        if power > limit_w:
            break
    clock, t, energy, power = best
    if power > limit_w:  # even the lowest clock is above the limit: the GPU slows further, at the limit
        energy, power = limit_w * t, limit_w
    return clock, t, energy, power


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--locked", required=True, help="--validate runs at locked SM clocks (or under other power limits), comma-separated prefixes")
    parser.add_argument("--limits", required=True, help="power limits in W, comma-separated")
    parser.add_argument("--boost-mhz", type=float, default=1935.0,
                        help="the GPU's highest SM clock under load without a lock (default 1935, RTX 3090)")
    parser.add_argument("--temperature", type=float, default=70.0, help="temperature for the baseline (default 70 C)")
    parser.add_argument("--measured", help="runs at the limits to compare with: W=PREFIX,...")
    args = parser.parse_args()

    model = energy_predictor.Model.load(args.model)
    locked = [load(p) for p in args.locked.split(",")]
    limits = [float(x) for x in args.limits.split(",")]
    keys = sorted(set.intersection(*(set(r) for r in locked)))
    if not keys:
        raise SystemExit("the locked runs share no configuration")
    kernels = sorted({k for k, _ in keys})
    clocks_of = [statistics.median(v[3] for v in run.values()) for run in locked]
    print(f"{len(keys)} configurations of {len(kernels)} kernels; locked clocks "
          + ", ".join(f"{c:.0f}" for c in clocks_of) + f" MHz; boost max {args.boost_mhz:.0f} MHz")

    fits = {}
    for key in keys:
        fits[key] = time_fit([run[key][3] for run in locked], [run[key][1] for run in locked])

    predicted = collections.defaultdict(dict)  # setting -> key -> (clock, time, energy)
    for limit in limits:
        for key in keys:
            row = locked[0][key][0]
            memory = counter_table.number(row.get("memory_clock_mhz"))
            clock, t, energy, _ = predict_cap(model, row, *fits[key], limit, args.boost_mhz, args.temperature,
                                              None if math.isnan(memory) else memory)
            predicted[f"{limit:.0f} W"][key] = (clock, t, energy)
    names = [f"{os.path.basename(prefix)} ({clock:.0f} MHz)" for prefix, clock in zip(args.locked.split(","), clocks_of)]
    for run, name in zip(locked, names):
        for key in keys:
            row, seconds, _, c, _ = run[key]
            p = model.predict(row, seconds, args.temperature, c, key[1], strict=False, group=key[0])
            predicted[name][key] = (c, seconds, p.energy_j)

    def program(table):
        return sum(min(table[k][2] for k in keys if k[0] == kernel) for kernel in kernels)

    sums = {name: program(table) for name, table in predicted.items()}
    print("\nPredicted program energy (each kernel's lowest), and the median clock under each limit:")
    for name, value in sorted(sums.items(), key=lambda item: item[1]):
        clocks = [v[0] for v in predicted[name].values()]
        print(f"  {name:16} {value:9.3f} J  ({100 * (value / min(sums.values()) - 1):+5.1f} %)  clock median "
              f"{statistics.median(clocks):.0f} MHz")
    choice = min(sums, key=sums.get)
    print(f"Choice: {choice}")

    if args.measured:
        print("\nAgainst measured runs at the limits:")
        measured_sums = {}
        for item in args.measured.split(","):
            watts, prefix = item.split("=", 1)
            name = f"{float(watts):.0f} W"
            run = load(prefix)
            common = [k for k in keys if k in run]
            if name not in predicted or not common:
                print(f"  {name}: nothing to compare")
                continue
            table = predicted[name]
            clock_error = [table[k][0] - run[k][3] for k in common]
            time_error = [table[k][1] / run[k][1] - 1 for k in common]
            energy_error = [table[k][2] / run[k][4] - 1 for k in common]
            print(f"  {name}: {len(common)} configurations; clock error median {statistics.median(clock_error):+.0f} MHz "
                  f"(abs {statistics.median(map(abs, clock_error)):.0f}), time MAPE "
                  f"{100 * statistics.mean(map(abs, time_error)):.1f} %, energy MAPE "
                  f"{100 * statistics.mean(map(abs, energy_error)):.1f} %, bias {100 * statistics.mean(energy_error):+.1f} %")
            measured_sums[name] = sum(min(run[k][4] for k in common if k[0] == kernel) for kernel in kernels
                                      if any(k[0] == kernel for k in common))
        for run, name in zip(locked, names):
            measured_sums[name] = sum(min(run[k][4] for k in keys if k[0] == kernel) for kernel in kernels)
        best = min(measured_sums, key=measured_sums.get)
        if choice in measured_sums:
            print(f"  measured best {best} ({measured_sums[best]:.3f} J); the choice {choice} measured "
                  f"{100 * (measured_sums[choice] / measured_sums[best] - 1):+.1f} % above it")


if __name__ == "__main__":
    main()
