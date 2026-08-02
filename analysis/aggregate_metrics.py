#!/usr/bin/env python3
"""Aggregate validation curves into late-window and normalized-AUC metrics."""

from __future__ import annotations

import argparse
import csv
import glob
import math
from pathlib import Path


STEP_CANDIDATES = ("global_step", "trainer/global_step", "step", "_step", "Step")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="CSV files or glob patterns.")
    parser.add_argument("--metric", required=True, help="Metric column name, or a substring to match.")
    parser.add_argument("--step-column", default=None, help="Step/update column. Auto-detected when omitted.")
    parser.add_argument("--late-start", type=float, default=175.0)
    parser.add_argument("--late-end", type=float, default=200.0)
    parser.add_argument("--auc-start", type=float, default=0.0)
    parser.add_argument("--auc-end", type=float, default=200.0)
    parser.add_argument("--first-threshold", type=float, default=None)
    parser.add_argument("--output", default="-", help="Output CSV path, or '-' for stdout.")
    return parser.parse_args()


def expand_inputs(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            paths.extend(Path(match) for match in matches)
        else:
            paths.append(Path(pattern))
    return sorted(dict.fromkeys(paths))


def choose_column(fieldnames: list[str], requested: str | None, candidates: tuple[str, ...] = ()) -> str:
    if requested is not None:
        if requested in fieldnames:
            return requested
        containing = [name for name in fieldnames if requested in name]
        if len(containing) == 1:
            return containing[0]
        if containing:
            raise ValueError(f"{requested!r} matched multiple columns: {containing}")
        raise ValueError(f"Column {requested!r} was not found. Available columns: {fieldnames}")
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise ValueError(f"Could not infer column. Available columns: {fieldnames}")


def read_curve(path: Path, step_column: str | None, metric: str) -> tuple[str, str, list[tuple[float, float]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header.")
        fieldnames = list(reader.fieldnames)
        step_name = choose_column(fieldnames, step_column, STEP_CANDIDATES)
        metric_name = choose_column(fieldnames, metric)
        points = []
        for row in reader:
            raw_step = row.get(step_name, "")
            raw_value = row.get(metric_name, "")
            if raw_step == "" or raw_value == "":
                continue
            try:
                step = float(raw_step)
                value = float(raw_value)
            except ValueError:
                continue
            if math.isfinite(step) and math.isfinite(value):
                points.append((step, value))
    if not points:
        raise ValueError(f"{path} has no finite points for {step_name!r}/{metric_name!r}.")
    points.sort()
    deduped = {}
    for step, value in points:
        deduped[step] = value
    return step_name, metric_name, sorted(deduped.items())


def interpolate(points: list[tuple[float, float]], target: float) -> float | None:
    if not points:
        return None
    if target < points[0][0] or target > points[-1][0]:
        return None
    for step, value in points:
        if step == target:
            return value
    for (left_step, left_value), (right_step, right_value) in zip(points, points[1:]):
        if left_step <= target <= right_step and right_step != left_step:
            ratio = (target - left_step) / (right_step - left_step)
            return left_value + ratio * (right_value - left_value)
    return None


def clip_curve(points: list[tuple[float, float]], start: float, end: float) -> list[tuple[float, float]]:
    clipped = [(step, value) for step, value in points if start <= step <= end]
    for boundary in (start, end):
        if all(step != boundary for step, _ in clipped):
            value = interpolate(points, boundary)
            if value is not None:
                clipped.append((boundary, value))
    return sorted(clipped)


def mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def trapezoid_auc(points: list[tuple[float, float]], start: float, end: float) -> float:
    clipped = clip_curve(points, start, end)
    if len(clipped) < 2 or end <= start:
        return float("nan")
    area = 0.0
    for (left_step, left_value), (right_step, right_value) in zip(clipped, clipped[1:]):
        area += (right_step - left_step) * (left_value + right_value) / 2.0
    return area / (end - start)


def first_crossing(points: list[tuple[float, float]], threshold: float | None) -> float:
    if threshold is None:
        return float("nan")
    for step, value in points:
        if value >= threshold:
            return step
    return float("nan")


def format_float(value: float) -> str:
    if math.isnan(value):
        return ""
    if value.is_integer():
        return str(int(value))
    return f"{value:.6g}"


def main() -> int:
    args = parse_args()
    rows = []
    for path in expand_inputs(args.input):
        step_column, metric_column, points = read_curve(path, args.step_column, args.metric)
        late_points = [value for step, value in points if args.late_start <= step <= args.late_end]
        rows.append(
            {
                "file": str(path),
                "step_column": step_column,
                "metric_column": metric_column,
                "num_points": str(len(points)),
                "late_mean": format_float(mean(late_points)),
                "normalized_auc": format_float(trapezoid_auc(points, args.auc_start, args.auc_end)),
                "final_step": format_float(points[-1][0]),
                "final_value": format_float(points[-1][1]),
                "first_step_at_threshold": format_float(first_crossing(points, args.first_threshold)),
            }
        )

    fieldnames = [
        "file",
        "step_column",
        "metric_column",
        "num_points",
        "late_mean",
        "normalized_auc",
        "final_step",
        "final_value",
        "first_step_at_threshold",
    ]
    if args.output == "-":
        writer = csv.DictWriter(__import__("sys").stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    else:
        with Path(args.output).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
