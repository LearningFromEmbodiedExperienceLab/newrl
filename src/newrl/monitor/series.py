"""Downsample metric rows for the dashboard without loading Trackio."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def metric_names(rows: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for row in rows:
        names.update(key for key, value in row.items() if _number(value) is not None and key != "time")
    return sorted(names)


def _wall_origin(rows: list[dict[str, Any]]) -> datetime | None:
    for row in rows:
        stamp = _parse_time(row.get("time"))
        if stamp is not None:
            return stamp
    return None


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _wall_time(row: dict[str, Any], origin: datetime | None) -> float | None:
    stamp = _parse_time(row.get("time"))
    if stamp is None or origin is None:
        return None
    return (stamp - origin).total_seconds()


def extract_series(
    rows: list[dict[str, Any]],
    keys: list[str] | None = None,
    *,
    max_points: int = 1500,
) -> dict[str, list[list[float | None]]]:
    selected = keys or metric_names(rows)
    series: dict[str, list[list[float | None]]] = {key: [] for key in selected}
    origin = _wall_origin(rows)
    for row in rows:
        x_frames = _number(row.get("env_frames"))
        x_iter = _number(row.get("iteration"))
        x_wall = _wall_time(row, origin)
        for key in selected:
            value = _number(row.get(key))
            if value is None and key in row:
                point: list[float | None] = [x_frames if x_frames is not None else float(len(series[key])), None]
            elif value is None:
                continue
            else:
                point = [x_frames if x_frames is not None else float(len(series[key])), value]
            point.extend([x_iter, x_wall])
            series[key].append(point)
    if max_points > 0:
        for key, points in series.items():
            series[key] = downsample(points, max_points)
    return series


def downsample(points: list[list[float | None]], max_points: int) -> list[list[float | None]]:
    if len(points) <= max_points:
        return points
    if max_points <= 2:
        return [points[0], points[-1]][:max_points]
    bucket_count = max(1, (max_points - 2) // 2)
    body = points[1:-1]
    if not body:
        return [points[0], points[-1]]
    size = max(1, math.ceil(len(body) / bucket_count))
    sampled = [points[0]]
    for start in range(0, len(body), size):
        bucket = [point for point in body[start:start + size] if point[1] is not None]
        if not bucket:
            continue
        low = min(bucket, key=lambda point: point[1])
        high = max(bucket, key=lambda point: point[1])
        for point in (low, high) if low is not high else (low,):
            if point is not sampled[-1]:
                sampled.append(point)
    if sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    return sampled


def latest_scalars(rows: list[dict[str, Any]]) -> dict[str, float]:
    latest: dict[str, float] = {}
    for row in rows:
        for key, value in row.items():
            number = _number(value)
            if number is not None:
                latest[key] = number
    return latest
