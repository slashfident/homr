"""Recover wedge outlines lost to horizontal filtering or merged with a staff line."""

import cv2
import numpy as np

from homr.type_definitions import NDArray

Wedge = tuple[int, int, int, str]


def _straight(edge: NDArray, unit: float) -> bool:
    t = np.arange(len(edge))
    return bool(np.std(edge - np.polyval(np.polyfit(t, edge, 1), t)) < 0.06 * unit)


def _outlines(ink: NDArray, unit: float) -> list[Wedge]:
    # Short sloping arms can lose their tips during horizontal opening. Fit
    # their unfiltered central 70%, where both edges are still present.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    wedges = []
    for label, stat in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, stat)
        if not (4 * unit < w < 8 * unit and 0.7 * unit < h < 2 * unit and w > 3 * h):
            continue
        if area > 0.6 * unit * w:
            continue
        margin = round(w * 0.15)
        mask = labels[y : y + h, x + margin : x + w - margin] == label
        top = mask.argmax(0)
        bottom = h - 1 - mask[::-1].argmax(0)
        gap = bottom - top
        if np.mean(gap + 1 - mask.sum(0) > 0.1 * unit) < 0.32:
            continue
        start, end = float(np.median(gap[:margin])), float(np.median(gap[-margin:]))
        if min(start, end) > 0.5 * unit or abs(start - end) < 0.35 * unit:
            continue
        if _straight(top, unit) and _straight(bottom, unit):
            wedges.append((x, x + w, y + h // 2, "crescendo" if start < end else "diminuendo"))
    return wedges


def _on_line(ink: NDArray, unit: float) -> list[Wedge]:
    # A thin staff line may run down the middle of a wedge. Only pair
    # components that flank a long uninterrupted line and diverge from it.
    def horizontal(length: int) -> NDArray:
        return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, length | 1), np.uint8))

    lines = horizontal(round(20 * unit))
    arms = horizontal(round(1.3 * unit)) - lines
    _, labels, stats, _ = cv2.connectedComponentsWithStats(arms)
    candidates = []
    for label, stat in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, stat)
        if 6 * unit < w < 18 * unit and 0.35 * unit < h < unit and area < w * 0.4 * unit:
            candidates.append((x, y, w, h, label))
    wedges = []
    for x, y, w, h, label in candidates:
        for bx, by, bw, bh, other in candidates:
            if not (
                0 < by - y - h < 0.4 * unit and abs(x - bx) + abs(x + w - bx - bw) < 1.5 * unit
            ):
                continue
            left, right = max(x, bx), min(x + w, bx + bw)
            if not lines[y + h : by, left:right].any(axis=0).all():
                continue
            top = (labels[y : y + h, left:right] == label).argmax(0) + y
            bottom = by + bh - 1 - (labels[by : by + bh, left:right][::-1] == other).argmax(0)
            span = (right - left) // 5
            upper = np.median(top[:span]) - np.median(top[-span:])
            lower = np.median(bottom[-span:]) - np.median(bottom[:span])
            if upper * lower <= 0 or min(abs(upper), abs(lower)) < 0.2 * unit:
                continue
            gap = bottom - top
            if np.min(gap) > 0.5 * unit or np.max(gap) < unit:
                continue
            if _straight(top, unit) and _straight(bottom, unit):
                wedges.append((left, right, by - 1, "crescendo" if upper > 0 else "diminuendo"))
    return wedges


def additional_hairpins(image: NDArray, unit: float, existing: list[Wedge]) -> list[Wedge]:
    if not np.isfinite(unit) or unit < 6 or image.size == 0:
        return []
    ink = (image < 170).astype(np.uint8)
    added: list[Wedge] = []
    for left, right, y, kind in _outlines(ink, unit) + _on_line(ink, unit):
        if not any(
            abs(y - cy) < unit and min(right, b) > max(left, a) for a, b, cy, _ in existing + added
        ):
            added.append((left, right, y, kind))
    return added
