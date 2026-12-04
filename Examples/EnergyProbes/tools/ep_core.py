"""Shared stdlib-only helpers for EnergyProbes Python tools (CSV, JSON, probe labels, NCU)."""

import csv
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess


def number(text):
    """Parse `text` as float, returning math.nan on missing or non-numeric input."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def read_rows(path):
    """Read a run CSV into dicts, repairing unquoted commas in pre-2026-11-11 `note` cells."""
    with open(path, newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None:
            return []
        note = header.index("note") if "note" in header else None
        rows = []
        for fields in reader:
            if not fields:
                continue
            extra = len(fields) - len(header)
            if extra > 0 and note is not None:
                fields = fields[:note] + [",".join(fields[note:note + extra + 1])] + fields[note + extra + 1:]
            row = dict.fromkeys(header)
            row.update(zip(header, fields))
            rows.append(row)
    return rows


def write_rows(path, fieldnames, rows):
    """Write dict `rows` to `path` with LF line endings, ignoring extra keys."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def probe_key(row):
    """Canonical `(level, operation, width_bytes)` key of a probe CSV or fit row."""
    return row["level"], row["operation"], int(row["width_bytes"])


def probe_label(key_or_row):
    """Human-readable probe label `'level operation'` or `'level operation wWIDTH'`."""
    level, operation, width = probe_key(key_or_row) if isinstance(key_or_row, dict) else key_or_row
    return f"{level} {operation}" + (f" w{width}" if width else "")


def launch_s(row):
    """Probe launch GPU duration (s): `duration_s` if positive, else `active_s` for legacy runs."""
    duration = number(row.get("duration_s"))
    return duration if duration > 0 else number(row.get("active_s"))


def sha256_file(path):
    """Hex SHA-256 digest of `path`."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_record(prefix, suffix):
    """Provenance record `{'run', 'file', 'sha256'}` for `prefix + suffix`."""
    path = prefix + suffix
    return {"run": os.path.basename(prefix), "file": os.path.basename(path), "sha256": sha256_file(path)}


def rounded_json(value):
    """Round floats to 6 significant digits and turn NaN into None (recursively in dicts)."""
    if isinstance(value, dict):
        return {key: rounded_json(entry) for key, entry in value.items()}
    if isinstance(value, float):
        return None if math.isnan(value) else float(f"{value:.6g}")
    return value


def dump_compact_json(value, indent=0, width=150):
    """Serialize JSON with one line per list item or wide object entry."""
    text = json.dumps(value)
    if len(text) + indent <= width or not isinstance(value, (dict, list)) or not value:
        return text
    pad = " " * (indent + 1)
    if isinstance(value, dict):
        body = ",\n".join(pad + json.dumps(k) + ": " + dump_compact_json(v, indent + 1, width) for k, v in value.items())
        return "{\n" + body + "\n" + " " * indent + "}"
    return "[\n" + ",\n".join(pad + json.dumps(v) for v in value) + "\n" + " " * indent + "]"


def write_compact_json(path, value):
    """Write `value` to `path` using `dump_compact_json` plus a trailing newline."""
    with open(path, "w") as file:
        file.write(dump_compact_json(value) + "\n")


def load_json_section(path, section, fmt):
    """Load a standalone JSON file of `format == fmt`, or extract `section` from a unified model file."""
    with open(path) as file:
        data = json.load(file)
    return data if data.get("format") == fmt else data.get(section)


def fit_sleep_line(points, min_span_c=2.0):
    """Linear fit of `(temperature_c, power_w)` sleep rows; slope is 0 when temperatures span < `min_span_c`."""
    clean = [(t, p) for t, p in points if not (math.isnan(t) or math.isnan(p))]
    if not clean:
        return math.nan, math.nan, 0.0, math.nan, 0.0, 0.0, 0
    n = len(clean)
    mean_t = sum(t for t, _ in clean) / n
    mean_p = sum(p for _, p in clean) / n
    sxx = sum((t - mean_t) ** 2 for t, _ in clean)
    span = max(t for t, _ in clean) - min(t for t, _ in clean)
    raw_slope = sum((t - mean_t) * (p - mean_p) for t, p in clean) / sxx if sxx > 0 else 0.0
    slope = raw_slope if span >= min_span_c else 0.0
    residual = sum((p - mean_p - raw_slope * (t - mean_t)) ** 2 for t, p in clean)
    line_residual = sum((p - mean_p - slope * (t - mean_t)) ** 2 for t, p in clean)
    return mean_t, mean_p, raw_slope, residual, line_residual, sxx, span


def ncu_env():
    """C-locale environment so Nsight Compute never formats numbers with locale digit separators."""
    return dict(os.environ, LC_ALL="C", LANG="C")


def find_cuda_tool(name, explicit=None, check_cuda_path=True, check_opt_ncu=True, error_hint=None):
    """Locate `ncu` or `nsys` via `explicit`, `PATH`, `CUDA_PATH/bin`, or `/opt/nvidia/nsight-compute`."""
    if explicit:
        return explicit
    found = shutil.which(name)
    if found:
        return found
    if check_cuda_path:
        candidate = os.path.join(os.environ.get("CUDA_PATH", "/usr/local/cuda"), "bin", name)
        if os.path.exists(candidate):
            return candidate
    if name == "ncu" and check_opt_ncu:
        installed = sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"))
        if installed:
            return installed[-1]
    raise SystemExit(error_hint or f"{name} not found (PATH, CUDA_PATH/bin)")


def parse_ncu_metrics(text, require_dunder=True):
    """Extract base metric names from `ncu --query-metrics` stdout."""
    known = set()
    for line in text.splitlines():
        if not line.strip() or line.startswith(("-", "Device", "Metric")):
            continue
        word = line.split()[0]
        if not require_dunder or "__" in word:
            known.add(word)
    return known


def query_ncu_metrics(ncu, chip=None, device=0, require_dunder=True, runner=subprocess.run, env=None):
    """Run `ncu --query-metrics` for `--chip` or `--devices` and return the parsed metric set."""
    target = ["--chip", chip] if chip else ["--devices", str(device)]
    kwargs = {"capture_output": True, "text": True}
    if env is not None:
        kwargs["env"] = env
    result = runner([ncu, "--query-metrics"] + target, **kwargs)
    if getattr(result, "returncode", 0) != 0:
        detail = (getattr(result, "stderr", "") or result.stdout).strip()[:300]
        raise SystemExit(f"{ncu} --query-metrics {' '.join(target)} failed: {detail}")
    known = parse_ncu_metrics(result.stdout, require_dunder=require_dunder)
    if not known:
        where = f"for chip {chip}" if chip else f"on device {device}"
        hint = ": pass --chip (ncu --list-chips shows the names)" if not require_dunder else ""
        raise SystemExit(f"ncu --query-metrics listed no metrics {where}{hint}")
    return known
