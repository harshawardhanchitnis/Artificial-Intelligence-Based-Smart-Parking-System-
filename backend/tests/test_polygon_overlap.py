"""Polygons are prepared once for overlap loops; the results must not change by a single bit."""

from __future__ import annotations

import random

import cv2
import numpy as np

from app.ml.generalized_localizer import polygon_nms
from app.ml.geometry import order_polygon, polygon_iou, polygon_self_intersects
from app.services.auto_calibration import BayTrack

Polygon = list[list[float]]


def _plain_iou(first: Polygon, second: Polygon) -> float:
    """One pair, with nothing prepared and no bounding-box shortcut."""
    a = np.asarray(order_polygon(first), dtype=np.float32)
    b = np.asarray(order_polygon(second), dtype=np.float32)
    area_a, area_b = float(cv2.contourArea(a)), float(cv2.contourArea(b))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = area_a + area_b - float(intersection)
    return float(intersection) / union if union > 0 else 0.0


def _shape(rng: random.Random) -> Polygon:
    """Four random points, a bay on a shared grid (touching edges), or a flat line."""
    x, y = rng.random(), rng.random()
    kind = rng.randrange(4)
    if kind == 0:
        x, y = rng.randrange(6) / 8, rng.randrange(6) / 8
        return [[x, y], [x + 0.125, y], [x + 0.125, y + 0.125], [x, y + 0.125]]
    if kind == 1:
        return [[x + step / 50, y] for step in range(4)]
    reach = rng.choice([0.02, 0.1, 0.4])
    return [[x + rng.uniform(-reach, reach), y + rng.uniform(-reach, reach)] for _ in range(4)]


def test_overlap_matches_the_plain_calculation_exactly() -> None:
    rng = random.Random(1)
    pairs = []
    for _ in range(4000):
        first, second = _shape(rng), _shape(rng)
        if rng.random() < 0.3:  # the same bay seen again, slightly moved
            second = [[x + rng.gauss(0, 0.01), y + rng.gauss(0, 0.01)] for x, y in first]
        pairs.append((first, second))
    expected = [_plain_iou(first, second) for first, second in pairs]
    assert sum(value > 0 for value in expected) > 500
    assert [polygon_iou(first, second) for first, second in pairs] == expected


def test_nms_keeps_what_comparing_every_pair_would_keep() -> None:
    rng = random.Random(2)
    detections: list[dict[str, object]] = []
    for bay in range(60):
        left, top = 0.05 + 0.09 * (bay % 10), 0.05 + 0.15 * (bay // 10)
        for _ in range(4):
            corners = [(left, top), (left + 0.06, top), (left + 0.06, top + 0.1), (left, top + 0.1)]
            polygon = [[x + rng.gauss(0, 0.01), y + rng.gauss(0, 0.01)] for x, y in corners]
            detections.append({"polygon": polygon, "confidence": rng.random()})
    kept: list[dict[str, object]] = []
    for candidate in sorted(detections, key=lambda item: -float(item["confidence"])):  # type: ignore[arg-type]
        if all(_plain_iou(candidate["polygon"], other["polygon"]) < 0.3 for other in kept):  # type: ignore[arg-type]
            kept.append(candidate)
    assert 60 <= len(kept) < len(detections)
    assert polygon_nms(detections, 0.3, len(detections)) == kept


def test_a_track_is_compared_by_its_latest_mean() -> None:
    track = BayTrack()
    track.add([[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]], 0.9)
    before = track.shape()
    assert track.shape() is before
    track.add([[0.3, 0.1], [0.4, 0.1], [0.4, 0.2], [0.3, 0.2]], 0.7)
    assert track.shape().box[0] == np.float32(0.2)  # halfway between the two observations


def test_a_crossed_polygon_is_still_found() -> None:
    assert polygon_self_intersects([[0.1, 0.1], [0.4, 0.4], [0.4, 0.1], [0.1, 0.4]])
    assert not polygon_self_intersects([[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]])
