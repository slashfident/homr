"""Verify a missing fingering at the end of a beamed scale."""

import xml.etree.ElementTree as ET
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from homr.chord_digits import _templates
from homr.digit_check import _heads, _pitch
from homr.small_digits import _add, _one_has_flag, match_digit
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor

_Box = tuple[float, float, str]


def _scale(run: list["Anchor"], unit: float) -> bool:
    if any(
        a.note.findtext("pitch/step") not in tuple("CDEFGAB")
        or not a.note.findtext("pitch/octave", "").isdecimal()
        or a.note.find("time-modification") is not None
        or a.note.find("chord") is not None
        or a.note.find("grace") is not None
        for a in run
    ):
        return False
    a, b, c = run
    return (
        c.note.find(".//fingering") is None
        and a.note.findtext("beam") in ("begin", "continue")
        and b.note.findtext("beam") == "continue"
        and c.note.findtext("beam") == "end"
        and len({n.note.findtext("duration") for n in run}) == 1
        and abs(_pitch(b) - _pitch(a)) == 1
        and _pitch(c) - _pitch(b) == _pitch(b) - _pitch(a)
        and unit < b.x - a.x < 4 * unit
        and unit < c.x - b.x < 4 * unit
    )


def _baseline(a: "Anchor", b: "Anchor", boxes: list[_Box], unit: float) -> tuple[float, str] | None:
    fingers = [n.note.findall("notations/technical/fingering") for n in (a, b)]
    if any(len(group) != 1 for group in fingers):
        return None
    first, second = fingers[0][0], fingers[1][0]
    side = first.get("placement")
    if side not in ("above", "below") or side != second.get("placement"):
        return None
    if not first.text or not second.text or first.text == second.text:
        return None
    # OCR may return two isolated digits or a single horizontal pair.
    ys = [
        y
        for x, y, d in boxes
        if d == first.text + second.text and abs(x - (a.x + b.x) / 2) < 0.6 * unit
    ]
    ys.extend(
        (y + yy) / 2
        for x, y, d in boxes
        if d == first.text and abs(x - a.x) < 1.4 * unit
        for xx, yy, e in boxes
        if e == second.text and abs(xx - b.x) < 0.7 * unit and x < xx and abs(y - yy) < unit
    )
    return (ys[0], side) if len(ys) == 1 else None


def _last_digit(
    ink: NDArray, samples: dict[str, list[NDArray]], x: int, y: float, unit: float
) -> str:
    left = max(0, round(x - 1.3 * unit))
    top = max(0, round(y - 2 * unit))
    crop = ink[top : round(y + 2 * unit), left : round(x + 1.3 * unit)]
    match = match_digit(crop, samples, left, top, 0.7, 0.2)
    if match is None:
        return ""
    _, cx, cy, digit = match
    if abs(cx - x) > 0.4 * unit or abs(cy - y) > 1.2 * unit:
        return ""
    if digit == "1" and not _one_has_flag(ink, cx, cy, samples[digit]):
        return ""
    return digit


def recover_staff_digits(
    heads: list["Anchor"], image: NDArray, top: int, unit: float, boxes: list[_Box]
) -> None:
    """Only add a glyph with an unambiguous head, OCR baseline and template match."""
    if not isfinite(unit) or unit < 8 or not image.size:
        return
    groups: dict[tuple[ET.Element, str, str], list[Anchor]] = {}
    for a in heads:
        groups.setdefault((a.measure, a.staff, a.note.findtext("voice", "1")), []).append(a)
    points = None
    ink = (image < 160).astype(np.uint8)
    singles = [(x, y, d) for x, y, d in boxes if len(d) == 1 and d in "12345"]
    for notes in groups.values():
        for i in range(len(notes) - 2):
            run = notes[i : i + 3]
            if not _scale(run, unit):
                continue
            a, b, c = run
            baseline = _baseline(a, b, boxes, unit)
            if baseline is None:
                continue
            y, side = baseline
            if points is None:
                points = _heads(image, top, unit)
                samples = _templates(ink, singles, unit)
            # The decoder can point at the digit itself. Project the next
            # diatonic step from the previous head, then require actual ink.
            if (b.x, b.y) not in points:
                continue
            expected = b.y + (_pitch(b) - _pitch(c)) * unit / 2
            options = [
                (x, cy)
                for x, cy in points
                if abs(cy - expected) < 0.35 * unit and abs(x - c.x) < unit
            ]
            if len(options) != 1:
                continue
            x, cy = options[0]
            offset = (cy - top - y) if side == "above" else (y + top - cy)
            if not 1.5 * unit < offset < 6.5 * unit:
                continue
            if any(abs(x - bx) < unit and abs(y - by) < 2 * unit for bx, by, _ in boxes):
                continue
            digit = _last_digit(ink, samples, x, y, unit)
            if digit:
                _add(c, side, digit)
