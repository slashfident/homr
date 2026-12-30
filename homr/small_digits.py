"""Use verified noteheads to recover isolated and staff-obscured fingerings."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.chord_digits import _read, _templates
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor

_Box = tuple[float, float, str]


def _add(a: "Anchor", side: str, digit: str) -> None:
    marks = a.note.find("notations")
    if marks is None:
        marks = ET.SubElement(a.note, "notations")
    tech = marks.find("technical")
    if tech is None:
        tech = ET.SubElement(marks, "technical")
    if tech.find(f"fingering[@placement='{side}']") is None:
        ET.SubElement(tech, "fingering", placement=side).text = digit


def _below(
    row: list["Anchor"],
    heads: list["Anchor"],
    top: int,
    unit: float,
    singles: list[_Box],
    ink: NDArray,
    samples: dict[str, list[NDArray]],
) -> None:
    # A row of digits below the bass can lie beyond the attachment window
    # when the decoder points high up the stem. Between staves another
    # voice can own that row, so only extend the bottom staff's window.
    bottom = max((int(a.staff) for a in row if a.staff.isdecimal()), default=1)
    for x, cy, digit in singles:
        y = cy + top
        if not any(
            1.45 * unit < abs(x - bx) < 8 * unit and abs(cy - by) < unit for bx, by, _ in singles
        ):
            continue
        if any(
            abs(a.x - x) < 1.55 * unit
            and abs(a.y - y) < 7 * unit
            and a.note.find("pitch") is not None
            for a in row
        ):
            continue
        targets = [
            b
            for a, b in zip(row, heads, strict=True)
            if a != b
            and b.staff == str(bottom)
            and abs(x - a.x) < 1.55 * unit
            and y - a.y >= 7 * unit
            and abs(x - b.x) < 0.8 * unit
            and 4 * unit < y - b.y < 10 * unit
            and b.note.find("time-modification") is None
        ]
        if len(targets) != 1 or _read(ink, samples, x, cy, unit) != digit:
            continue
        b = targets[0]
        if not any(abs(x - c.x) < unit and b.y < c.y < y for c in heads):
            _add(b, "below", digit)


def _above(
    ink: NDArray, samples: dict[str, list[NDArray]], x: int, y: int, unit: float
) -> tuple[float, float, float, str] | None:
    left = max(0, x - round(1.4 * unit))
    top = max(0, y - round(5 * unit))
    crop = ink[top : max(0, y - round(0.8 * unit)), left : x + round(1.4 * unit)]
    return match_digit(crop, samples, left, top, 0.64, 0.16)


def match_digit(
    crop: NDArray,
    samples: dict[str, list[NDArray]],
    left: int,
    top: int,
    min_score: float,
    min_margin: float,
) -> tuple[float, float, float, str] | None:
    """Locate a printed digit only if it clearly beats the other candidate glyphs."""
    scores = []
    for digit, glyphs in samples.items():
        best = (0.0, 0.0, 0.0, digit)
        for glyph in glyphs:
            h, w = glyph.shape
            if h > crop.shape[0] or w > crop.shape[1]:
                continue
            result = cv2.matchTemplate(crop, glyph, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(result)
            best = max(best, (score, left + dx + w / 2, top + dy + h / 2, digit))
        scores.append(best)
    scores.sort(reverse=True)
    if len(scores) < 3 or scores[0][0] < min_score or scores[0][0] - scores[1][0] < min_margin:
        return None
    return scores[0]


def _obscured_run(group: list["Anchor"], matches: dict["Anchor", str], unit: float) -> None:
    # On a staff line require a whole beamed sequence and distinct digits.
    for i in range(len(group) - 2):
        run = group[i : i + 3]
        if any(a not in matches for a in run) or len({matches[a] for a in run}) < 2:
            continue
        if any(
            a.note.findtext("beam") not in ("begin", "continue")
            or b.note.findtext("beam") not in ("continue", "end")
            or not 1.1 * unit < b.x - a.x < 4 * unit
            for a, b in pairwise(run)
        ):
            continue
        for a in run:
            _add(a, "above", matches[a])


def _one_has_flag(ink: NDArray, x: float, y: float, glyphs: list[NDArray]) -> bool:
    """Distinguish a printed 1 from a note stem or the upright of a capital letter."""
    height = round(float(np.median([len(g) for g in glyphs])))
    cx, cy = round(x), round(y)
    radius = height // 2
    if height < 8 or cx < radius or cy < radius or cy + radius > len(ink):
        return False
    # Measure ink continuously connected to the upright, looking left.
    # A crossing staff line spans the entire strip and cannot be the flag.
    strip = ink[cy - radius : cy + radius, cx - radius : cx + 1]
    widths = np.argmax(np.pad(strip[:, ::-1], ((0, 0), (0, 1))) == 0, axis=1)
    stem = np.median(widths[round(0.6 * height) : round(0.8 * height)])
    upper = widths[height // 6 : radius]
    flag = (upper >= max(0.22 * height, stem + 0.075 * height)) & (upper < 0.45 * height)
    return bool(np.any(flag[:-1] & flag[1:]))


def recover_small_digits(
    row: list["Anchor"],
    heads: list["Anchor"],
    image: NDArray,
    top: int,
    unit: float,
    boxes: list[_Box],
) -> None:
    """Use only the system's own high-confidence OCR digits as glyph samples."""
    if not isfinite(unit) or unit < 8 or not image.size or len(row) != len(heads):
        return
    singles = [(x, y, d) for x, y, d in boxes if len(d) == 1 and d in "12345"]
    if len(singles) < 4:
        return
    ink = (image < 160).astype(np.uint8)
    samples = _templates(ink, singles, unit)
    if len(samples) < 3:
        return
    _below(row, heads, top, unit, singles, ink, samples)
    fingered = {(a.measure, a.staff) for a in row if a.note.find(".//fingering") is not None}
    groups: dict[tuple[ET.Element, str, str], list[Anchor]] = {}
    weak: dict[Anchor, str] = {}
    for a, b in zip(row, heads, strict=True):
        key = (b.measure, b.staff, b.note.findtext("voice", "1"))
        groups.setdefault(key, []).append(b)
        if (
            a == b
            or (b.measure, b.staff) not in fingered
            or b.note.find(".//fingering") is not None
            or b.note.find("time-modification") is not None
        ):
            continue
        hit = _above(ink, samples, b.x, b.y - top, unit)
        if hit is None:
            continue
        score, x, y, digit = hit
        if abs(x - b.x) > 0.65 * unit or any(
            abs(x - bx) < unit and abs(y - by) < unit for bx, by, _ in boxes
        ):
            continue
        if any(
            c is not b and abs(c.x - x) < 0.55 * unit and abs(c.y - top - y) < b.y - top - y
            for c in heads
        ):
            continue
        if score >= 0.77:
            if digit == "1" and not _one_has_flag(ink, x, y, samples[digit]):
                continue
            _add(b, "above", digit)
        elif abs(x - b.x) < 0.33 * unit:
            strip = ink[
                max(0, round(y - unit / 2)) : round(y + unit / 2),
                max(0, round(x - 2 * unit)) : round(x + 2 * unit),
            ]
            if strip.size and np.any(strip.mean(axis=1) > 0.8):
                weak[b] = digit
    for group in groups.values():
        _obscured_run(group, weak, unit)
