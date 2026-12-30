"""Verify unassigned fingerings against printed heads beyond the normal search radius."""

import re
import xml.etree.ElementTree as ET
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.chord_digits import _distribute, _read, _templates
from homr.digit_check import _heads, _pitch, digit_target, is_footnote
from homr.fingering_placement import _chords
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _opposite_endings(
    heads: list["Anchor"],
    ink: NDArray,
    top: int,
    unit: float,
    samples: dict[str, list[NDArray]],
    runs: list[tuple[float, float, str]],
    points: set[tuple[int, int]],
) -> None:
    """Keep the repeated final digit of two separately verified fingering rows."""
    for a in heads:
        fingers = a.note.findall("notations/technical/fingering")
        if (
            len(fingers) != 1
            or fingers[0].attrib != {"placement": "above"}
            or (a.x, a.y) not in points
        ):
            continue
        digit = fingers[0].text
        offsets = [
            top + y - a.y
            for x, y, d in runs
            if d == digit
            and abs(a.x - x) < 0.8 * unit
            and 1.5 * unit < abs(a.y - top - y) < 6 * unit
            and _read(ink, samples, x, y, unit) == d
        ]
        if len(offsets) == 2 and min(offsets) < 0 < max(offsets):
            tech = a.note.find("notations/technical")
            if tech is not None:
                ET.SubElement(tech, "fingering", placement="below").text = digit


def _match(
    row: list["Anchor"],
    heads: list["Anchor"],
    points: set[tuple[int, int]],
    x: float,
    y: float,
    unit: float,
) -> tuple["Anchor", int] | None:
    """Require one printed head whose pitch agrees with others on the same staff."""
    matches = []
    for a in row:
        if (
            abs(a.x - x) >= 2 * unit
            or abs(a.y - y) >= 9 * unit
            or a.note.find("pitch") is None
            or a.note.find("grace") is not None
        ):
            continue
        refs = [
            _pitch(h) + 2 * h.y / unit
            for h in heads
            if h.measure is a.measure
            and h.staff == a.staff
            and h.note.find("pitch") is not None
            and (h.x, h.y) in points
        ]
        if len(refs) < 3 or max(refs) - min(refs) > 0.75:
            continue
        expected = (median(refs) - _pitch(a)) * unit / 2
        for px, py in points:
            if (
                abs(px - x) < 0.8 * unit
                and abs(py - expected) < 0.24 * unit
                and abs(py - a.y) < 4.5 * unit
                and 1.5 * unit < abs(y - py) < 9 * unit
            ):
                matches.append((a, py))
    return matches[0] if len(matches) == 1 else None


def place_distant_digits(
    row: list["Anchor"],
    heads: list["Anchor"],
    image: NDArray,
    top: int,
    unit: float,
    result: RapidOCROutput,
    triplets: tuple[tuple[float, float], ...] = (),
) -> None:
    """Recover isolated digits and complete a printed stack below a two-note chord."""
    if (
        not isfinite(unit)
        or unit < 8
        or not image.size
        or result.boxes is None
        or result.txts is None
        or result.scores is None
    ):
        return
    singles = []
    missed = []
    runs = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        left, upper = box.min(axis=0)
        w, h = np.ptp(box, axis=0)
        x, y = float(left + w / 2), float(upper + h / 2)
        if not 0.8 * unit < h < 3.2 * unit:
            continue
        if score > 0.85 and re.fullmatch(r"[1-5](?:[ /]?[1-5]){1,7}", text):
            count = sum(d.isdigit() for d in text)
            runs.append((float(left + w - w / (2 * count)), y, text[-1]))
        if score < 0.98:
            continue
        digit = text[1:-1] if text.startswith("(") and text.endswith(")") else text
        if digit not in tuple("12345"):
            continue
        if digit_target(row, None, x, top + y, unit) is not None:
            if digit == text:
                singles.append((x, y, digit))
            continue
        if digit == "3" and any(
            abs(x - tx) < 0.8 * unit and abs(top + y - ty) < 0.8 * unit for tx, ty in triplets
        ):
            continue
        if not is_footnote(
            text, image[int(upper) : int(upper + h), int(left) : int(left + w)], unit
        ):
            missed.append((x, y, digit, text != digit))
    if not missed and len(runs) < 2:
        return
    ink = (image < 160).astype(np.uint8)
    samples = _templates(ink, singles, unit)
    points = set(_heads(image, top, unit))
    if len(runs) >= 2:
        _opposite_endings(heads, ink, top, unit, samples, runs, points)
    groups = {a: group for group in _chords(row) for a in group}
    for x, y, digit, parenthesized in missed:
        hit = _match(row, heads, points, x, y + top, unit)
        if hit is None or _read(ink, samples, x, y, unit) != digit:
            continue
        a, py = hit
        side = "above" if top + y < py else "below"
        group = groups.get(a)
        if group:
            if parenthesized or len(group) != 2 or side != "below":
                continue
            high, low = sorted(group, key=_pitch, reverse=True)
            if low != a or _pitch(high) == _pitch(low) or abs(high.x - x) > unit:
                continue
            # Only complete a vertical pair if the upper reading was already
            # placed on this chord and the lower reading is visibly distinct.
            above = [
                (sx, sy, d)
                for sx, sy, d in singles
                if abs(x - sx) < 0.5 * unit and 1.5 * unit < y - sy < 2.5 * unit and d != digit
            ]
            if len(above) == 1:
                sx, sy, d = above[0]
                if (
                    low.note.findtext("notations/technical/fingering[@placement='below']") == d
                    and _read(ink, samples, sx, sy, unit) == d
                ):
                    _distribute(high, low, side, d + digit, True)
            continue
        if abs(top + y - py) > 7.5 * unit:
            continue
        fingers = a.note.findall("notations/technical/fingering")
        if any(f.get("placement") == side or f.text == digit for f in fingers):
            continue
        if (parenthesized or abs(top + y - py) > 7 * unit) and not fingers:
            continue
        container = a.note
        for name in ("notations", "technical"):
            child = container.find(name)
            container = child if child is not None else ET.SubElement(container, name)
        fingering = ET.SubElement(container, "fingering", placement=side)
        fingering.text = digit
        if parenthesized:
            fingering.set("alternate", "yes")
