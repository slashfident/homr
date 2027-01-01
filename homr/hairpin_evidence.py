"""Verify heavy printed wedges and locate their endpoints on the visible system."""

from itertools import pairwise
from statistics import median
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.small_hairpins import Wedge
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def straight_arms(mask: NDArray, unit: float) -> bool:
    """Require straight, diverging edges before accepting a heavier outline."""
    h, w = mask.shape
    if not (unit >= 6 and w > 6 * unit and h < 2 * unit):
        return False
    t = np.arange(w // 10, w - w // 10)
    slopes = []
    for edge in (mask.argmax(axis=0), h - 1 - mask[::-1].argmax(axis=0)):
        fit = np.polyfit(t, edge[t], 1)
        if abs(fit[0]) > 0.18 or np.std(edge[t] - np.polyval(fit, t)) > 0.045 * unit:
            return False
        slopes.append(fit[0])
    return bool(abs(slopes[0] - slopes[1]) * w > unit)


def _outlines(ink: NDArray, unit: float, existing: list[Wedge]) -> list[Wedge]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    wedges: list[Wedge] = []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not (6 * unit < w < 46 * unit and unit < h < 3 * unit and w > 2.65 * h):
            continue
        if area >= 0.75 * w * unit or any(
            abs(y + h / 2 - cy) < unit and min(x + w, b) > max(x, a)
            for a, b, cy, _ in existing + wedges
        ):
            continue
        mask = labels[y : y + h, x : x + w] == label
        upper = mask.argmax(axis=0)
        lower = h - 1 - mask[::-1].argmax(axis=0)
        gap = lower - upper
        edge = w // 10
        if np.mean(gap - mask.sum(axis=0) > 0.15 * unit) < 0.4:
            continue
        t = np.arange(edge, w - edge)
        if any(
            np.std(line[t] - np.polyval(np.polyfit(t, line[t], 1), t)) > 0.06 * unit
            for line in (upper, lower)
        ):
            continue
        # A steep arm may finish short of its partner. Infer both end
        # separations from the intact middle of the two straight strokes.
        start, end = np.polyval(np.polyfit(t, gap[t], 1), [0, w - 1])
        if not (
            0 <= min(start, end) < 0.5 * unit
            and max(start, end) >= unit
            and abs(start - end) >= 0.8 * unit
        ):
            continue
        wedges.append((x, x + w, y + h // 2, "crescendo" if start < end else "diminuendo"))
    return wedges


def faint_hairpins(image: NDArray, unit: float, existing: list[Wedge]) -> list[Wedge]:
    """Look for steep arms, interrupted tips and wedges crossed by a sloping beam."""
    if not np.isfinite(unit) or unit < 8 or not image.size:
        return []
    ink = (image < 170).astype(np.uint8)
    added = _outlines(ink, unit, existing)
    closed = cv2.morphologyEx(
        (image < 220).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, round(unit / 2) | 1), np.uint8)
    )
    added.extend(_outlines(closed, unit, existing + added))
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, round(2 * unit) | 1), np.uint8))
    added.extend(_outlines(opened, unit, existing + added))
    return added


def _wrapped_system(
    rows: list[list["Anchor"]], row: list["Anchor"], left: int, right: int, y: int, unit: float
) -> list["Anchor"]:
    # A measure following a line break in its middle can retain note
    # coordinates from two systems. Separate those by their printed height.
    first = row[0].measure
    for staff in ("1", "2"):
        ys = [a.y for a in row if a.measure is first and a.staff == staff]
        if len(ys) < 2 or max(ys) - min(ys) <= 24 * unit:
            return row
    near = [a for a in row if abs(a.y - y) < 15 * unit]
    if not near:
        return row
    if min(a.x for a in near) > right:
        # A crop starting above the break can include a wedge from the
        # preceding measure. Check both staves before changing systems.
        index = rows.index(row)
        if not index:
            return row
        previous = [
            a
            for a in rows[index - 1]
            if abs(a.y - y) < 15 * unit and left - 6 * unit < a.x < right + 6 * unit
        ]
        if {a.staff for a in previous} != {"1", "2"}:
            return row
        closest = min(
            ("1", "2"),
            key=lambda staff: abs(median(a.y for a in previous if a.staff == staff) - y),
        )
        return [a for a in previous if a.staff == closest]
    return near


def _reversed_end(
    anchors: list["Anchor"], left: int, right: int, y: int, unit: float
) -> list["Anchor"] | None:
    """A displaced last anchor must not shift a printed swell to a later voice."""
    starts = [
        a
        for a in anchors
        if a.note.findtext("beam") == "begin" and abs(a.x - left) < unit and y < a.y < y + 6 * unit
    ]
    if len(starts) != 1:
        return None
    first = starts[0]
    voice = [
        a
        for a in anchors
        if a.measure is first.measure
        and a.staff == first.staff
        and a.note.findtext("voice") == first.note.findtext("voice")
    ]
    index = voice.index(first)
    if index == 0 or voice[index - 1].note.findtext("beam") != "end":
        return None
    run = [first]
    for a in voice[index + 1 :]:
        run.append(a)
        if a.note.findtext("beam") != "continue":
            break
    last = run[-1]
    if len(run) < 5 or last.note.findtext("beam") != "end" or last.x > run[-2].x:
        return None
    duration = first.note.findtext("duration")
    if not duration or any(a.note.findtext("duration") != duration for a in run):
        return None
    # Estimate the span from earlier equal-duration steps, before the
    # reversed coordinates. Reject irregular spacing and truncated beams.
    steps = [b.x - a.x for a, b in pairwise(run[:-2])]
    step = median(steps)
    if min(steps) < unit or max(steps) - min(steps) > 0.5 * unit:
        return None
    if abs(first.x + (len(run) - 1) * step - right) > 1.5 * unit:
        return None
    if abs(last.x - right) > 5 * unit or last.x <= first.x:
        return None
    return [first, last]


def wedge_anchors(
    rows: list[list["Anchor"]],
    row: list["Anchor"],
    wedges: list[Wedge],
    wedge: Wedge,
    top: int,
    unit: float,
) -> list["Anchor"]:
    """Follow a beamed figure through a paired crescendo and diminuendo."""
    if not row or not np.isfinite(unit) or unit < 6:
        return row
    left, right, y, kind = wedge
    anchors = _wrapped_system(rows, row, left, right, top + y, unit)
    # A long crescendo can sit beneath a separate swell in the upper
    # voice. Assign the two rows independently to avoid doubled wedges.
    if kind == "crescendo" and any(
        k == "crescendo"
        and 3 * unit < y - cy < 8 * unit
        and abs(left - x) < 2 * unit
        and left < end < right - 4 * unit
        and any(
            k2 == "diminuendo"
            and abs(cy - cy2) < unit
            and 0 <= x2 - end < 3 * unit
            and abs(end2 - right) < 2 * unit
            for x2, end2, cy2, k2 in wedges
        )
        for x, end, cy, k in wedges
    ):
        bass = [a for a in anchors if a.staff == "2"]
        if bass and median(a.y for a in bass) > top + y:
            return bass
    if kind != "diminuendo" or not any(
        k == "crescendo" and 0 <= left - end < 3 * unit and abs(y - cy) < 1.5 * unit
        for _, end, cy, k in wedges
    ):
        return anchors
    corrected = _reversed_end(anchors, left, right, y + top, unit)
    if corrected:
        return corrected
    # At a staff change the lower voice can turn into a rest at the
    # midpoint. Do not extend its wedge to the next measure's downbeat.
    rests = [
        a
        for a in anchors
        if a.note.find("rest") is not None
        and a.staff == "2"
        and abs(a.x - left) < 1.5 * unit
        and a.y > top + y
    ]
    if len(rests) != 1:
        return anchors
    measure = rests[0].measure
    upper = [a for a in anchors if a.measure is measure and a.staff == "1"]
    ends = [a for a in upper if abs(a.x - right) < unit and a.note.findtext("beam") == "end"]
    if len(ends) != 1:
        return anchors
    last = ends[0]
    voice = [a for a in upper if a.note.findtext("voice") == last.note.findtext("voice")]
    end = voice.index(last)
    start = end
    while start > 0 and voice[start - 1].note.findtext("beam") == "continue":
        start -= 1
    if start == 0 or end - start < 2 or voice[start - 1].note.findtext("beam") != "begin":
        return anchors
    run = voice[start - 1 : end + 1]
    if abs(run[0].x - left) + abs(last.x - right) > right - left:
        return anchors
    times = _times(measure)
    if median(a.y for a in run) >= top + y or times.get(run[0].note) != times.get(rests[0].note):
        return anchors
    # Interior heads may have inaccurate horizontal coordinates. Use only
    # the confirmed beam endpoints when choosing the two note onsets.
    return [run[0], last]
