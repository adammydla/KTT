"""CUPTI counter metadata (`tools/counters.json`) and counter lookup helpers (stdlib-only)."""

import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ep_core import number, read_rows  # noqa: E402,F401

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "counters.json")
with open(PATH) as _file:
    _TABLE = json.load(_file)

NAMES = [entry["name"] for entry in _TABLE["counters"]]
ENTRIES = {entry["name"]: entry for entry in _TABLE["counters"]}
GROUPS = dict(_TABLE["groups"])

CANONICAL = {name: entry["alias_of"] for name, entry in ENTRIES.items() if "alias_of" in entry}
ALIASES = {}
for _alias, _name in CANONICAL.items():
    ALIASES[_name] = ALIASES.get(_name, ()) + (_alias,)

DEVICE_CC = [
    (r"RTX 20\d\d|TITAN RTX|Quadro RTX|\bT4\b|GTX 16\d\d", 7.5),
    (r"V100|TITAN V\b", 7.0),
    (r"A100|A30\b|A800", 8.0),
    (r"RTX 30\d\d|RTX A\d+|\bA10G?\b|\bA40\b|A16\b|A2\b", 8.6),
    (r"RTX 40\d\d|RTX \d+ Ada|L4\b|L40", 8.9),
    (r"H100|H200|H800|GH200", 9.0),
    (r"B100|B200|GB200", 10.0),
    (r"RTX 50\d\d|RTX PRO", 12.0),
]


def value_of(row, name):
    """Return counter `name` (or a chip alias) from `row`, or NaN; raise KeyError if `name` is unknown."""
    if name not in ENTRIES:
        raise KeyError(f"counter {name} is not in {PATH}; add it there first")
    for candidate in (name,) + ALIASES.get(name, ()):
        value = number(row.get(candidate))
        if not math.isnan(value):
            return value
    return math.nan


def feeding(event):
    """Return counters that feed `event`, in table order."""
    return [name for name in NAMES if ENTRIES[name].get("feeds") == event]


def coverage(present, compute_capability=None):
    """Which counters of the table a chip of this compute capability (None: any) has, given the names present.

    Returns (expected entries, stands_for, missing): stands_for maps a counter to itself, its alias and its alternative;
    missing lists the counters an event needs that neither exist nor are stood in for (the event counts 0 of them)."""
    entries = {name: entry for name, entry in ENTRIES.items()
               if compute_capability is None or entry.get("min_cc", 0) <= compute_capability + 1e-9}
    stands_for = {name: {name} for name in entries}
    for name, entry in entries.items():
        for other in (entry.get("alias_of"), entry.get("alternative")):
            if other:
                stands_for[name].add(other)
                stands_for.setdefault(other, {other}).add(name)
    missing = [name for name, entry in entries.items() if "feeds" in entry and "alias_of" not in entry
               and not entry.get("optional") and not stands_for[name] & set(present)]
    return entries, stands_for, missing


def device_compute_capability(device):
    """Infer compute capability from a GPU product name, or None if unknown."""
    return next((cc for pattern, cc in DEVICE_CC if re.search(pattern, device)), None)
