"""Reconcile printed fingering columns with independently stemmed piano voices."""

import xml.etree.ElementTree as ET
from dataclasses import replace
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.chord_digits import _templates
from homr.digit_check import _heads
from homr.direction_placement import _times
from homr.fingering_placement import _chords, _pitch
from homr.small_digits import _add, match_digit
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor

_Digit = tuple[float, float, str]
_PATH = "notations/technical/fingering"


def _remove(note: ET.Element, finger: ET.Element) -> None:
    for parent in note.findall("notations"):
        for technical in parent.findall("technical"):
            if finger in technical:
                technical.remove(finger)
                if not len(technical):
                    parent.remove(technical)
                if not len(parent):
                    note.remove(parent)
                return


def _column(up: "Anchor", down: "Anchor", digits: list[_Digit], unit: float) -> None:
    if up.staff != "1" or abs(up.x - down.x) > 3.5 * unit or _pitch(up.note) == _pitch(down.note):
        return
    x, y = (up.x + down.x) / 2, (up.y + down.y) / 2
    column = sorted(
        (cy, cx, text) for cx, cy, text in digits if abs(cx - x) < unit and abs(cy - y) < 9 * unit
    )
    if len(column) != 2:
        return
    (y1, x1, high), (y2, x2, low) = column
    if high == low or abs(x1 - x2) > unit or y1 > min(up.y, down.y) - unit:
        return
    first = up.note.findall(_PATH)
    second = down.note.findall(_PATH)
    if first and second:
        return
    found = first or second
    if (
        not found
        or len(found) > 2
        or any(f.get("substitution") == "yes" or f.get("alternate") == "yes" for f in found)
    ):
        return
    if y2 > max(up.y, down.y) + unit:
        # With one digit on each side, follow stem direction even when
        # the two voices cross in pitch.
        side = "below"
    elif y2 < y - unit and 1.4 * unit < y2 - y1 < 3 * unit and _pitch(up.note) > _pitch(down.note):
        side = "above"
    else:
        return
    expected = {(high, "above"), (low, side)}
    if any((f.text, f.get("placement")) not in expected for f in found):
        return
    if len(found) == 1 and side == "below" and found[0].text == (high if first else low):
        return
    source = up if first else down
    for finger in found:
        _remove(source.note, finger)
    _add(up, "above", high)
    _add(down, side, low)


def _columns(heads: list["Anchor"], digits: list[_Digit], unit: float) -> None:
    for pair in _chords(heads):
        if len(pair) != 2 or {a.note.findtext("stem") for a in pair} != {"up", "down"}:
            continue
        if pair[0].note.findtext("voice") == pair[1].note.findtext("voice"):
            continue
        up, down = pair if pair[0].note.findtext("stem") == "up" else pair[::-1]
        _column(up, down, digits, unit)


def _positions(
    heads: list["Anchor"], image: NDArray, top: int, unit: float
) -> dict["Anchor", "Anchor"]:
    """Find head positions consistent with both pitch height and voice order."""
    points = _heads(image, top, unit)
    groups: dict[tuple[ET.Element, str], list[Anchor]] = {}
    for a in heads:
        if (
            a.note.findtext("pitch/step") in tuple("CDEFGAB")
            and a.note.findtext("pitch/octave", "").isdecimal()
        ):
            groups.setdefault((a.measure, a.staff), []).append(a)
    aligned = {}
    for group in groups.values():
        refs = [a.y + _pitch(a.note) * unit / 2 for a in group if (a.x, a.y) in points]
        if len(refs) < 3:
            continue
        ref = median(refs)
        if sum(abs(z - ref) < 0.25 * unit for z in refs) < 3:
            continue
        last: dict[str, int] = {}
        for a in group:
            voice = a.note.findtext("voice", "1")
            height = ref - _pitch(a.note) * unit / 2
            matches = [
                (x, y)
                for x, y in points
                if abs(height - y) < 0.30 * unit
                and abs(a.x - x) < 12 * unit
                and x > last.get(voice, 0) + unit
            ]
            if not matches:
                continue
            x, y = min(matches, key=lambda point: abs(point[0] - a.x))
            if abs(a.x - x) > 4 * unit:
                if a.note.find("beam") is None or (
                    len(matches) > 1 and x - last.get(voice, 0) > 5 * unit
                ):
                    continue
                if not any(
                    n.note.findtext("voice") == voice and unit < abs(n.x - x) < 5 * unit
                    for n in group
                ):
                    continue
            aligned[a] = replace(a, x=x, y=y)
            last[voice] = x
    return aligned


def _scan(
    ink: NDArray, samples: dict[str, list[NDArray]], a: "Anchor", top: int, unit: float, side: str
) -> tuple[float, float, float, str] | None:
    # Look beyond the beam. A cross-staff beam can return directly
    # above the staff, with the two fingerings just below the heads.
    direction = -1 if side == "above" else 1
    near = 2.8 if side == "above" else 4.45
    if a.staff == "1" and side == "below":
        near = 3.4
    if (
        side == "below"
        and a.staff == "2"
        and a.note.findtext("stem") == "down"
        and a.note.findtext("type") == "16th"
    ):
        near = 1.3
    y1, y2 = sorted(round(a.y - top + direction * d * unit) for d in (near, 9.5))
    left = max(0, round(a.x - 1.3 * unit))
    crop = ink[max(0, y1) : max(0, y2), left : round(a.x + 1.3 * unit)]
    return match_digit(crop, samples, left, top + max(0, y1), 0.71, 0.10)


def _move(a: "Anchor", b: "Anchor", digit: str, side: str) -> None:
    if a.note is b.note or b.note.find(_PATH) is not None:
        return
    marks = a.note.findall(_PATH)
    if any(f.get("substitution") == "yes" or f.get("alternate") == "yes" for f in marks):
        return
    found = [f for f in marks if f.text == digit]
    if len(found) == 1:
        _remove(a.note, found[0])
        _add(b, side, digit)


def _between(aligned: dict["Anchor", "Anchor"], digits: list[_Digit], unit: float) -> None:
    # Between staves a digit can be closer to the wrong staff. Require
    # the surrounding printed row to agree with the intended voice.
    plain = [a for a in aligned.values() if a.note.find("time-modification") is None]
    for x, y, d in digits:
        near = [
            a for a in plain if abs(a.x - x) < 0.8 * unit and 1.5 * unit < abs(a.y - y) < 11 * unit
        ]
        if (
            len(near) != 2
            or near[0].measure is not near[1].measure
            or near[0].staff == near[1].staff
        ):
            continue
        times = _times(near[0].measure)
        if times[near[0].note] != times[near[1].note] or (near[0].y - y) * (near[1].y - y) >= 0:
            continue
        for source, target in (near, near[::-1]):
            side = "above" if y < target.y else "below"
            if target.note.find(_PATH) is not None or not any(
                f.text == d for f in source.note.findall(_PATH)
            ):
                continue
            peers = [
                b
                for b in plain
                if b.measure is target.measure
                and b.staff == target.staff
                and b.note.findtext("voice") == target.note.findtext("voice")
                and any(
                    abs(b.x - xx) < 0.85 * unit
                    and unit < abs(xx - x) < 40 * unit
                    and abs(y - yy) < 1.25 * unit
                    and any(
                        f.text == v and f.get("placement") == side for f in b.note.findall(_PATH)
                    )
                    for xx, yy, v in digits
                )
            ]
            radius = 13 if len(source.note.findall(_PATH)) == 2 else 8
            if len(peers) >= 2 and any(abs(b.x - x) < radius * unit for b in peers):
                _move(source, target, d, side)
                break


def _paired(
    aligned: dict["Anchor", "Anchor"],
    hits: dict[tuple["Anchor", str], tuple[float, float, float, str]],
    unit: float,
) -> None:
    for (a, side), (_, x, y, d) in hits.items():
        if a.note.find("beam") is None:
            continue
        nearby = [
            b
            for (b, other), (_, xx, yy, dd) in hits.items()
            if other == side
            and b.measure is a.measure
            and b.staff == a.staff
            and a.note.findtext("voice") == b.note.findtext("voice")
            and unit < abs(xx - x) < 7 * unit
            and abs(yy - y) < 1.4 * unit
            and dd != d
            and b.note.find("beam") is not None
        ]
        if not nearby:
            continue
        line = [
            b
            for b in aligned.values()
            if b.measure is a.measure
            and b.staff == a.staff
            and a.note.findtext("voice") == b.note.findtext("voice")
        ]
        idx = line.index(a)
        if idx and a.note.findtext("beam") == "continue" and (line[idx - 1], side) not in hits:
            before = line[idx - 1]
            if (
                unit < x - before.x < 2 * unit
                and before.note.findtext("beam") == "continue"
                and a.x < x + 0.5 * unit
            ):
                _move(before, a, d, side)
        if idx + 1 < len(line) and a.note.findtext("beam") == "end":
            after = line[idx + 1]
            paired = hits.get((after, side))
            if (
                after in nearby
                and paired
                and _pitch(after.note) == _pitch(a.note)
                and paired[3] != d
            ):
                _move(after, a, d, side)
        # A unison with a sustained note has only one visible head. Two
        # consecutive digits belong to the moving, beamed voice.
        for b in aligned.values():
            if b.measure is not a.measure or b.staff != a.staff or b.note is a.note:
                continue
            shared = (
                b.x == a.x
                and b.y == a.y
                and b.note.find("beam") is None
                and _pitch(b.note) == _pitch(a.note)
            )
            if (
                shared
                and a.note.findtext("beam") == "begin"
                and side == "above"
                and a.note.findtext("stem") == "up"
            ):
                _move(b, a, d, side)
            if (
                a.note.findtext("voice") == b.note.findtext("voice")
                and _pitch(b.note) == _pitch(a.note)
                and abs(b.x - x) > 2 * unit
                and abs(b.x - x) < 9 * unit
                and (b, side) not in hits
            ):
                if any(old.note is b.note and abs(old.x - x) < unit for old in aligned):
                    _move(b, a, d, side)
        if a.note.find(_PATH) is not None:
            continue
        # A large correction can jump to a later occurrence of the same
        # pitch. Do not copy its digit to an earlier note in the run.
        if a.note.findtext("type") in ("32nd", "64th", "128th"):
            continue
        if a.note.findtext("stem") == "up" and any(
            old.note is a.note and abs(old.x - x) > 4 * unit for old in aligned
        ):
            continue
        if side == "below" and a.staff == "2" and a.note.findtext("stem") == "down":
            if any(
                b.staff == "2"
                and b.note.findtext("voice") != a.note.findtext("voice")
                and abs(b.x - x) < unit
                and b.y > a.y
                for b in aligned.values()
            ):
                continue
        elif side == "above" and a.staff == "1":
            if a.note.findtext("stem") != "up" and not any(
                _pitch(b.note) == _pitch(a.note) for b in nearby
            ):
                continue
        else:
            continue
        if not any(
            abs(b.x - x) < unit and any(f.text == d for f in b.note.findall(_PATH))
            for b in aligned.values()
        ):
            _add(a, side, d)


def _recover_run(
    heads: list["Anchor"],
    image: NDArray,
    top: int,
    unit: float,
    digits: list[_Digit],
    samples: dict[str, list[NDArray]],
) -> None:
    ink = (image < 160).astype(np.uint8)
    aligned = _positions(heads, image, top, unit)
    _between(aligned, digits, unit)
    hits = {}
    for a in aligned.values():
        if a.note.find("beam") is None or a.note.find("time-modification") is not None:
            continue
        for side in ("above", "below"):
            direction = -1 if side == "above" else 1
            hit = _scan(ink, samples, a, top, unit, side)
            if hit is None:
                continue
            score, x, y, digit = hit
            if abs(a.x - x) > 0.7 * unit or (
                side == "below" and a.staff == "1" and y - a.y > 7 * unit
            ):
                continue
            hits[a, side] = hit
            if a.note.find(_PATH) is not None:
                continue
            neighbors = [
                (xx, yy, d)
                for xx, yy, d in digits
                if unit < abs(x - xx) < 10 * unit and abs(y - yy) < 1.5 * unit
            ]
            if not neighbors:
                continue
            if not any(
                b.staff == a.staff
                and abs(xx - b.x) < unit
                and 1.3 * unit < direction * (yy - b.y) < 10 * unit
                and any(f.text == d and f.get("placement") == side for f in b.note.findall(_PATH))
                for xx, yy, d in neighbors
                for b in aligned.values()
            ):
                continue
            if any(
                abs(x - b.x) < 2 * unit
                and abs(y - b.y) < 10 * unit
                and any(
                    f.text == digit and f.get("placement") == ("above" if y < b.y else "below")
                    for f in b.note.findall(_PATH)
                )
                for b in heads
            ):
                continue
            if score < 0.81 and digit == "1":
                continue
            # A row just above the bass staff can be directly below the
            # treble run. Do not copy it to a head with no stem evidence.
            if (
                side == "below"
                and a.staff == "1"
                and a.note.find("stem") is None
                and y - a.y > 5 * unit
            ):
                continue
            if side == "below" and any(
                b.staff == a.staff
                and b.note.findtext("voice") != a.note.findtext("voice")
                and abs(b.x - x) < unit
                and b.y > a.y
                for b in aligned.values()
            ):
                continue
            _add(a, side, digit)
    _paired(aligned, hits, unit)


def recover_upper_fingerings(
    systems: list[tuple[list["Anchor"], NDArray, int, float, RapidOCROutput]],
) -> None:
    """Read each system with glyphs independently confirmed on this page."""
    if not systems:
        return
    scale = median(u for _, _, _, u, _ in systems)
    samples: dict[str, list[NDArray]] = {}
    prepared = []
    for anchors, image, top, unit, result in systems:
        if (
            not isfinite(unit)
            or unit < 8
            or abs(scale - unit) > 0.1 * scale
            or not image.size
            or image.ndim != 2
            or result.boxes is None
            or result.txts is None
            or result.scores is None
        ):
            continue
        heads = [a for a in anchors if a.note in a.measure]
        singles = [
            (float(box[:, 0].mean()), float(box[:, 1].mean()), text)
            for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
            if text in ("1", "2", "3", "4", "5") and score >= 0.98
        ]
        digits = [(x, y + top, d) for x, y, d in singles]
        _columns(heads, digits, unit)
        for digit, glyphs in _templates((image < 160).astype(np.uint8), singles, unit).items():
            for glyph in glyphs:
                if digit != "1" or glyph[-5:].sum(axis=1).max() > 0.65 * unit:
                    samples.setdefault(digit, []).append(glyph)
        prepared.append((heads, image, top, unit, digits))
    if len(samples) == 5:
        for heads, image, top, unit, digits in prepared:
            _recover_run(heads, image, top, unit, digits, samples)
