"""Reconcile fingering runs against printed heads and page-wide digit samples."""

import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from itertools import pairwise
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.chord_digits import _distribute, _read, _templates
from homr.digit_check import _heads, _pitch, is_footnote
from homr.direction_placement import _times
from homr.small_digits import _add, match_digit
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor

_Digit = tuple[float, float, str]
_Reading = tuple[int, float, RapidOCROutput]
_PATH = "notations/technical/fingering"


def _locate(group: list["Anchor"], points: list[tuple[int, int]], unit: float) -> list["Anchor"]:
    # A measure can wrap onto the next system. Estimate a separate staff
    # origin locally, requiring at least four notes at the same clef.
    choices = [
        (a, _pitch(a) + 2 * y / unit)
        for a in group
        for x, y in points
        if abs(a.x - x) < 1.7 * unit and abs(a.y - y) < 4 * unit
    ]
    heads = []
    for a in group:
        nearby = [(b, v) for b, v in choices if abs(a.y - b.y) < 12 * unit]
        if not nearby:
            continue
        votes = max(({b: z for b, z in nearby if abs(z - w) < 0.48} for _, w in nearby), key=len)
        if len(votes) < 4:
            continue
        yp = (median(votes.values()) - _pitch(a)) * unit / 2
        options = [
            (abs(a.x - x), x, y)
            for x, y in points
            if abs(y - yp) < 0.32 * unit
            and abs(a.x - x) < 7 * unit
            and abs(a.y - y) < 8 * unit
            and not any(
                _pitch(a) == _pitch(b) and abs(b.y - y) < 4 * unit and abs(b.x - x) < abs(a.x - x)
                for b in group
            )
        ]
        if options:
            _, x, y = min(options)
            heads.append(replace(a, x=x, y=y))
        elif a.note.findtext("type") in ("half", "whole") and abs(a.y - yp) < unit:
            heads.append(a)
    return heads


def _remove(a: "Anchor", finger: ET.Element) -> None:
    marks = a.note.find("notations")
    tech = a.note.find("notations/technical")
    if marks is None or tech is None or finger not in tech:
        return
    tech.remove(finger)
    if not len(tech):
        marks.remove(tech)
    if not len(marks):
        a.note.remove(marks)


def _find_digits(
    ink: NDArray,
    samples: dict[str, list[NDArray]],
    unit: float,
    boxes: list[tuple[float, float, float, float, str]],
) -> list[_Digit]:
    verified = []
    for x, y, w, h, text in boxes:
        digits = re.findall("[1-5]", text)
        if len(digits) == 2 and 2.8 * unit < h < 5 * unit and h > 1.45 * w:
            pair = [(x + w / 2, y + (i + 0.5) * h / 2, d) for i, d in enumerate(digits)]
            if all(_read(ink, samples, cx, cy, unit) == d for cx, cy, d in pair):
                verified.extend(pair)
        elif len(digits) == 1 and text.isdigit():
            if _read(ink, samples, x + w / 2, y + h / 2, unit) == text:
                verified.append((x + w / 2, y + h / 2, text))
        elif w > h:
            for i, d in enumerate(digits):
                cx = x + (i + 0.5) * w / len(digits)
                left = max(0, int(cx - 1.6 * unit))
                crop = ink[int(y) : int(y + h), left : int(cx + 1.6 * unit)]
                hit = match_digit(crop, samples, left, int(y), 0.77, 0.1)
                if hit and hit[3] == d:
                    verified.append((hit[1], hit[2], d))
    return verified


def _stack(heads: list["Anchor"], digits: list[_Digit], unit: float) -> None:
    by_time: dict[int, list[Anchor]] = {}
    if not heads:
        return
    times = _times(heads[0].measure)
    for a in heads:
        by_time.setdefault(times[a.note], []).append(a)
    for group in by_time.values():
        if len(group) != 2 or any(a.note.find("time-modification") is not None for a in group):
            continue
        high, low = sorted(group, key=lambda a: a.y)
        if not 0.75 * unit < low.y - high.y < 6 * unit or abs(low.x - high.x) > unit:
            continue
        above = sorted(
            (y, d)
            for x, y, d in digits
            if abs(x - high.x) < 0.8 * unit and unit < high.y - y < 10 * unit
        )
        if len(above) != 2 or not 1.4 * unit < above[1][0] - above[0][0] < 2.7 * unit:
            continue
        pair = above[0][1] + above[1][1]
        if pair[0] == pair[1]:
            continue
        if all(a.note.find(_PATH) is None for a in group):
            _add(high, "above", pair[0])
            _add(low, "above", pair[1])
        else:
            _distribute(high, low, "above", pair, False)


def _inside_staff(
    lines: NDArray,
    y: float,
    unit: float,
) -> bool:
    """Require three consecutive staff lines, with one crossing this digit."""
    centers = np.flatnonzero(lines & ~np.r_[False, lines[:-1]])
    return any(
        abs(middle - first - unit) < 0.15 * unit
        and abs(last - middle - unit) < 0.15 * unit
        and first - 0.5 * unit < y < last + 0.5 * unit
        for first, middle, last in zip(centers, centers[1:], centers[2:], strict=False)
    )


def _runs(
    group: list["Anchor"],
    confirmed: set[ET.Element],
    digits: list[_Digit],
    ink: NDArray,
    samples: dict[str, list[NDArray]],
    unit: float,
) -> None:
    # Inside a staff the lines often touch the type. Only extend a run
    # supported by two existing digits in this voice and on this side.
    for side in ("above", "below"):
        path = _PATH + f"[@placement='{side}']"
        marked = [a for a in group if a.note.find(path) is not None]
        if len(marked) < 2:
            continue
        for a in group:
            if (
                a.note.find(path) is not None
                or (side == "above" and a.note.find(_PATH) is None)
                or a.note.find("beam") is None
                or a.note.find("time-modification") is not None
            ):
                continue
            peers = [
                b
                for b in marked
                if b.note.findtext("voice") == a.note.findtext("voice")
                and abs(a.x - b.x) < 14 * unit
                and abs(a.y - b.y) < 6 * unit
            ]
            if len(peers) < 2 or not any(
                unit < abs(b.x - c.x) < 4 * unit for b in peers for c in peers
            ):
                continue
            left = max(0, round(a.x - 1.6 * unit))
            start, end = (-6, -0.55) if side == "above" else (0.55, 6)
            top = max(0, round(a.y + start * unit))
            crop = ink[top : max(0, round(a.y + end * unit)), left : round(a.x + 1.6 * unit)]
            if not crop.size:
                continue
            hit = match_digit(crop, samples, left, top, 0.77, 0.1)
            # Single vertical strokes can also be stems. Normally require
            # OCR confirmation for a 1 or an otherwise unmarked note.
            inside = False
            if side == "below" and (hit is None or a.note.find(_PATH) is None):
                cleaned = crop.copy()
                lines = cleaned.mean(axis=1) > 0.75
                cleaned[lines] = 0
                hit = match_digit(cleaned, samples, left, top, 0.61, 0.09)
                check = match_digit(crop, samples, left, top, 0.54, 0.04)
                if (
                    not hit
                    or not check
                    or hit[3] != check[3]
                    or abs(hit[1] - check[1]) > 0.25 * unit
                    or abs(hit[2] - check[2]) > 0.25 * unit
                ):
                    continue
                # OCR can miss type touching the staff entirely. The clean and
                # raw glyphs must both match directly under the confirmed head.
                inside = (
                    a.note in confirmed
                    and hit[0] >= 0.72
                    and check[0] >= 0.65
                    and abs(hit[1] - a.x) < 0.35 * unit
                    and hit[2] - a.y < 3 * unit
                    and _inside_staff(lines, hit[2] - top, unit)
                )
            if hit and abs(a.x - hit[1]) < unit and 1.25 * unit < abs(a.y - hit[2]) < 5.4 * unit:
                if a.note.find(_PATH) is None and (
                    a.note not in confirmed or abs(a.x - hit[1]) > 0.65 * unit
                ):
                    continue
                if (
                    not inside
                    and (hit[3] == "1" or a.note.find(_PATH) is None)
                    and not any(
                        abs(x - hit[1]) < 0.6 * unit and abs(y - hit[2]) < unit and d == hit[3]
                        for x, y, d in digits
                    )
                ):
                    continue
                # The first pass may have put this same digit on the wrong
                # side. Only repeat it if both glyphs are actually visible.
                if a.note.find(_PATH + f"[.='{hit[3]}']") is not None:
                    start, end = (0.55, 9) if side == "above" else (-9, -0.55)
                    y0 = max(0, round(a.y + start * unit))
                    y1 = max(0, round(a.y + end * unit))
                    other = ink[y0:y1, left : round(a.x + 1.6 * unit)]
                    opposite = match_digit(other, samples, left, y0, 0.65, 0.07)
                    if (
                        not opposite
                        or opposite[3] != hit[3]
                        or abs(opposite[1] - a.x) > unit
                        or abs(opposite[1] - hit[1]) > 0.8 * unit
                    ):
                        continue
                _add(a, side, hit[3])


def _shared(group: list["Anchor"], digits: list[_Digit], unit: float) -> None:
    # A single printed head may start two voices. Assign an upper
    # fingering to the up-stem run rather than the held lower voice.
    times = _times(group[0].measure)
    for lower in group:
        fingers = lower.note.findall(_PATH)
        if (
            len(fingers) != 1
            or fingers[0].attrib != {"placement": "above"}
            or lower.note.findtext("stem") != "down"
            or lower.note.find("beam") is not None
        ):
            continue
        for upper in group:
            if (
                times[upper.note] != times[lower.note]
                or _pitch(upper) != _pitch(lower)
                or abs(upper.x - lower.x) > unit
                or upper.note.findtext("stem") != "up"
                or upper.note.findtext("beam") != "begin"
                or upper.note.find(_PATH) is not None
                or upper.note.findtext("voice") == lower.note.findtext("voice")
            ):
                continue
            for x, y, d in digits:
                if d == fingers[0].text and abs(x - upper.x) < unit < upper.y - y < 7 * unit:
                    _remove(lower, fingers[0])
                    _add(upper, "above", d)
                    break
            if lower.note.find(_PATH) is None:
                break


def _cross(
    row: list["Anchor"],
    heads: list["Anchor"],
    points: list[tuple[int, int]],
    digits: list[_Digit],
    unit: float,
) -> None:
    # At a staff change a digit printed just above the beam can be
    # much closer vertically to the preceding note on the upper staff.
    for a, b in pairwise(row):
        if (
            a.staff == b.staff
            or a.measure != b.measure
            or b.y - a.y < 8 * unit
            or a.note.findtext("voice") != b.note.findtext("voice")
            or a.note.findtext("beam") != "continue"
            or b.note.findtext("beam") != "end"
            or b.note.find(_PATH) is not None
        ):
            continue
        fingers = a.note.findall(_PATH)
        head = next((h for h in heads if h.note == a.note), None)
        if len(fingers) != 1 or fingers[0].attrib != {"placement": "below"} or head is None:
            continue
        for x, y, d in digits:
            if (
                fingers[0].text == d
                and 1.5 * unit < x - head.x < 4 * unit
                and abs(x - b.x) < 1.5 * unit
                and head.y + unit < y < b.y - unit
                and any(abs(x - px) < 0.5 * unit and abs(b.y - py) < 3 * unit for px, py in points)
            ):
                _remove(a, fingers[0])
                _add(b, "above", d)
                break


def _place(row: list["Anchor"], heads: list["Anchor"], digits: list[_Digit], unit: float) -> None:
    for x, y, d in digits:
        near = [
            a
            for a in heads
            if abs(a.x - x) < 0.9 * unit and 1.25 * unit < abs(a.y - y) < 9.5 * unit
        ]
        if not near:
            continue
        a = min(near, key=lambda a: abs(a.x - x) + 0.32 * abs(a.y - y))
        if a.note.find("time-modification") is not None or a.note.find(_PATH) is not None:
            continue
        side = "above" if y < a.y else "below"
        # A high ledger note can approach the previous system's lower
        # digit row. Without a stem, do not bridge that gap.
        if (
            a.y - y > 7 * unit
            and a.staff == "1"
            and a.note.find("stem") is None
            and any(
                b.measure is a.measure and b.staff == a.staff and b.y - a.y > 2 * unit
                for b in heads
            )
        ):
            continue
        # At a system boundary the next staff's fingering row may be
        # within the search window. Require a local continuation at range.
        if (
            y - a.y > 7 * unit
            and not (
                a.note.findtext("beam") == "end"
                and a.staff == "2"
                and any(
                    b.staff == a.staff
                    and b.measure is a.measure
                    and 0 < a.x - b.x < 9 * unit
                    and b.y - a.y > unit
                    for b in heads
                )
            )
            and not (
                a.note.findtext("beam") == "begin"
                and a.note.findtext("stem") == "down"
                and any(
                    b.staff != a.staff
                    and b.measure is a.measure
                    and b.note.findtext("voice") == a.note.findtext("voice")
                    for b in row
                )
            )
        ):
            continue
        existing = [
            b
            for b in row + heads
            if abs(b.x - x) < 1.55 * unit
            and abs(b.y - y) < 10 * unit
            and b.note.find(_PATH + f"[.='{d}']") is not None
        ]
        if existing:
            # A decoder position can land on the preceding beamed head.
            # Only move a single mark when both heads are resolved.
            if len(existing) != 1 or abs(a.x - x) > 0.5 * unit:
                continue
            old = existing[0]
            other = next((b for b in heads if b.note == old.note), None)
            fingers = old.note.findall(_PATH)
            if (
                other is None
                or other.measure != a.measure
                or other.staff != a.staff
                or other.note.findtext("voice") != a.note.findtext("voice")
                or a.note.findtext("beam") not in ("begin", "continue")
                or other.note.findtext("beam") not in ("continue", "end")
                or not 1.5 * unit < other.x - x < 4 * unit
                or len(fingers) != 1
                or fingers[0].attrib != {"placement": side}
                or any(
                    abs(u - other.x) < unit and v == d and abs(w - y) < 4 * unit
                    for u, w, v in digits
                )
            ):
                continue
            _remove(old, fingers[0])
        _add(a, side, d)


def recover_inner_fingerings(
    rows: list[list["Anchor"]], page: NDArray, readings: list[_Reading]
) -> None:
    """Check isolated OCR digits against samples from systems at the same scale."""
    if not readings or not page.size or page.ndim != 2:
        return
    unit = median(u for _, u, _ in readings)
    if (
        not isfinite(unit)
        or unit < 8
        or any(not isfinite(u) or abs(u - unit) > 0.1 * unit for _, u, _ in readings)
    ):
        return
    boxes = []
    singles = []
    for top, _, result in readings:
        if result.boxes is None or result.txts is None or result.scores is None:
            continue
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
            if not re.fullmatch(r"[-( ]?[1-5](?: ?[1-5]){0,6}\)?", text) or score < 0.5:
                continue
            x, y = map(float, box.min(axis=0))
            w, h = map(float, np.ptp(box, axis=0))
            y += top
            if not unit < h < 6 * unit or min(x, y) < 0 or not w:
                continue
            crop = page[int(y) : int(y + h), int(x) : int(x + w)]
            if is_footnote(text, crop, unit) or (text.endswith(")") and not text.startswith("(")):
                continue
            boxes.append((x, y, w, h, text))
            if text in tuple("12345") and score >= 0.98:
                singles.append((x + w / 2, y + h / 2, text))
    row = [
        a
        for r in rows
        for a in r
        if a.note.findtext("pitch/step") in tuple("CDEFGAB")
        and a.note.findtext("pitch/octave", "").isdecimal()
        and a.note in a.measure
    ]
    ink = (page < 160).astype(np.uint8)
    samples = _templates(ink, singles, unit)
    if len(samples) < 3:
        return
    digits = _find_digits(ink, samples, unit, boxes)
    groups: dict[tuple[ET.Element, str], list[Anchor]] = {}
    for a in row:
        groups.setdefault((a.measure, a.staff), []).append(a)
    points = _heads(page, 0, unit)
    heads = []
    for group in groups.values():
        located = _locate(group, points, unit)
        _stack(located, digits, unit)
        heads.extend(located)
        _shared(group, digits, unit)
        _runs(
            [next((h for h in located if h.note == a.note), a) for a in group],
            {h.note for h in located if h.note.findtext("type") not in ("half", "whole")},
            digits + singles,
            ink,
            samples,
            unit,
        )
    _cross(row, heads, points, digits, unit)
    _place(row, heads, digits, unit)
