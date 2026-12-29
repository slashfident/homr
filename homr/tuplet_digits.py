"""Distinguish a slanted triplet numeral at a beam from an upright fingering."""

from math import isfinite
from statistics import median
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _triplet(group: list["Anchor"]) -> bool:
    first, middle, last = group
    return (
        first.measure is middle.measure is last.measure
        and first.x < middle.x < last.x
        and first.note.find("notations/tuplet[@type='start']") is not None
        and last.note.find("notations/tuplet[@type='stop']") is not None
        and all(
            n.note.findtext("time-modification/actual-notes") == "3"
            and n.note.findtext("time-modification/normal-notes") == "2"
            and n.note.find("pitch") is not None
            and n.note.find("beam") is not None
            and n.note.find("chord") is None
            and n.staff == first.staff
            and n.note.findtext("voice") == first.note.findtext("voice")
            and n.note.findtext("stem") == first.note.findtext("stem")
            for n in group
        )
    )


def _italic_at_beam(
    image: NDArray, x: float, y: float, unit: float, up: bool
) -> tuple[float, float] | None:
    left = max(0, round(x - 2 * unit))
    top = max(0, round(y - (8 if up else 1) * unit))
    bottom = round(y + (1 if up else 8) * unit)
    crop = image[top:bottom, left : round(x + 2 * unit)]
    if not crop.size:
        return None
    ink = (crop < 160).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    matches = []
    for label, (a, b, w, h, area) in enumerate(stats[1:].tolist(), 1):
        cx, cy = a + w / 2, b + h / 2
        distance = y - top - cy if up else cy + top - y
        if not (
            2 * unit < distance < 7 * unit
            and abs(left + cx - x) < unit
            and 0.9 * unit < h < 2 * unit
            and 0.45 * h < w < h
            and 0.22 * w * h < area < 0.7 * w * h
        ):
            continue
        # A right-leaning digit has its upper strokes farther to the right.
        ys, xs = np.nonzero(labels[b : b + h, a : a + w] == label)
        if not -0.6 < np.polyfit(ys, xs, 1)[0] < -0.18:
            continue
        strip = ink[:, max(0, round(cx - 1.15 * unit)) : round(cx + 1.15 * unit)]
        beam = strip[b + h : b + h + round(unit)] if up else strip[max(0, b - round(unit)) : b]
        if beam.size and (beam.mean(axis=1) > 0.85).sum() >= 0.25 * unit:
            matches.append((left + cx, top + cy))
    return matches[0] if len(matches) == 1 else None


def triplet_marks(
    row: list["Anchor"], image: NDArray, top: int, unit: float
) -> tuple[tuple[float, float], ...]:
    """Return image positions, so one OCR box can contain both kinds of 3."""
    if not isfinite(unit) or unit < 8 or image.ndim != 2:
        return ()
    marks = []
    for i, first in enumerate(row[:-2]):
        if first.note.find("notations/tuplet[@type='start']") is None:
            continue
        group = row[i : i + 3]
        stem = first.note.findtext("stem")
        if stem not in ("up", "down") or not _triplet(group):
            continue
        # The middle stem sits to one side of the stored notehead position.
        x = group[1].x + (0.65 if stem == "up" else -0.65) * unit
        y = median(a.y for a in group) - top
        point = _italic_at_beam(image, x, y, unit, stem == "up")
        if point is not None:
            marks.append((point[0], point[1] + top))
    return tuple(marks)
