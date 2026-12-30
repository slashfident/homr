"""Align an enclosed alternative fingering run with its polyphonic staff."""

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.chord_digits import _DIGITS, _read, _templates
from homr.direction_placement import _times
from homr.fingering_placement import _chords, _pitch
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor

Digit = tuple[float, float, str]


def _enclosures(ink: NDArray, singles: list[Digit], unit: float) -> Iterator[list[Digit]]:
    """Find facing parentheses around a stack followed by a horizontal row."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    left, right, centers = [], [], []
    for label, (x, y, w, h, _) in enumerate(stats[1:].tolist(), 1):
        cx, cy = x + w / 2, y + h / 2
        if unit < h < 1.7 * unit and 0.4 * h < w < h:
            centers.append((cx, cy))
        if not (2.2 * unit < h < 3.8 * unit and 0.18 * h < w < 0.4 * h):
            continue
        mask = labels[y : y + h, x : x + w] == label
        start, middle, end = [float(np.nonzero(part)[1].mean()) for part in np.array_split(mask, 3)]
        if min(start, end) - middle > 0.16 * w:
            left.append((cx, cy))
        if middle - max(start, end) > 0.16 * w:
            right.append((cx, cy))
    for x1, y1 in left:
        for x2, y2 in right:
            if not (6 * unit < x2 - x1 < 24 * unit and abs(y2 - y1) < unit):
                continue
            points = sorted(
                (x, y) for x, y in centers if x1 < x < x2 and abs(y - (y1 + y2) / 2) < 1.7 * unit
            )
            if len(points) < 4 or abs(points[0][0] - points[1][0]) > 0.6 * unit:
                continue
            points[:2] = sorted(points[:2], key=lambda p: p[1])
            if not (1.35 * unit < points[1][1] - points[0][1] < 2.7 * unit):
                continue
            if any(
                abs(y - points[1][1]) > 0.55 * unit or not 1.4 * unit < x - prev < 3.5 * unit
                for (prev, _), (x, y) in zip(points[1:], points[2:], strict=False)
            ):
                continue
            samples = _templates(ink, singles, unit)
            digits = [(x, y, _read(ink, samples, x, y, unit)) for x, y in points]
            if all(value for _, _, value in digits):
                yield digits


def _move(
    sources: list["Anchor"],
    targets: list["Anchor"],
    digits: list[Digit],
    unit: float,
    alternate: bool,
) -> None:
    """Only move an unambiguous set of existing fingerings. Keep other markings."""
    moves = []
    for x, y, digit in digits:
        options = [
            (tech, finger)
            for a in sources
            if abs(a.x - x) < 1.55 * unit and abs(a.y - y) < 8 * unit
            for tech in a.note.findall("notations/technical")
            for finger in tech.findall("fingering")
            if finger.text == digit
            and finger.get("placement") == ("above" if y < a.y else "below")
            and finger.get("substitution") != "yes"
            and finger.get("alternate") != "yes"
        ]
        if len(options) != 1 or options[0] in moves:
            return
        moves.append(options[0])
    side = "below" if alternate else "above"
    if any(
        (tech, f) not in moves
        for a in targets
        for tech in a.note.findall("notations/technical")
        for f in tech.findall(f"fingering[@placement='{side}']")
    ):
        return
    if not alternate and all(
        tech in target.note.findall("notations/technical")
        for target, (tech, _) in zip(targets, moves, strict=True)
    ):
        return
    for tech, finger in moves:
        tech.remove(finger)
    for target, (_, finger) in zip(targets, moves, strict=True):
        finger.set("placement", side)
        if alternate:
            finger.set("alternate", "yes")
        notes = target.note.find("notations")
        if notes is None:
            notes = ET.SubElement(target.note, "notations")
        dest = notes.find("technical")
        if dest is None:
            dest = ET.SubElement(notes, "technical")
        if alternate:
            dest.append(finger)
        else:
            dest.insert(0, finger)
    for tech, _ in moves:
        if not len(tech):
            for source in sources:
                for notes in source.note.findall("notations"):
                    if tech in notes:
                        notes.remove(tech)
                        if not len(notes):
                            source.note.remove(notes)


def place_voice_digits(
    row: list["Anchor"], image: NDArray, top: int, unit: float, result: RapidOCROutput
) -> None:
    """A stacked opening identifies both voices. Follow the moving voice by onset."""
    if (
        not image.size
        or result.boxes is None
        or result.txts is None
        or result.scores is None
        or unit < 8
    ):
        return
    chords = [
        g
        for g in _chords(row)
        if len(g) == 2 and g[0].note.findtext("voice") != g[1].note.findtext("voice")
    ]
    if not chords:
        return
    singles = [
        (float(box[:, 0].mean()), float(box[:, 1].mean()), text)
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
        if text in _DIGITS and score >= 0.98
    ]
    for run in _enclosures((image < 160).astype(np.uint8), singles, unit):
        digits = [(x, y + top, v) for x, y, v in run]
        first, y, _ = digits[0]
        candidates = [
            g
            for g in chords
            if all(abs(a.x - first) < 1.55 * unit and 0 < y - a.y < 10 * unit for a in g)
        ]
        if len(candidates) != 1:
            continue
        high, low = sorted(candidates[0], key=lambda a: _pitch(a.note), reverse=True)
        if _pitch(high.note) == _pitch(low.note):
            continue
        times = _times(low.measure)
        sources = [a for a in row if a.measure is low.measure]
        voice = sorted(
            [
                a
                for a in sources
                if a.staff == low.staff
                and a.note.findtext("voice") == low.note.findtext("voice")
                and times[a.note] >= times[low.note]
            ],
            key=lambda a: times[a.note],
        )[: len(run) - 1]
        if len(voice) != len(run) - 1 or any(a.note.find("pitch") is None for a in voice):
            continue
        gaps = {times[b.note] - times[a.note] for a, b in zip(voice, voice[1:], strict=False)}
        if len(gaps) != 1 or 0 in gaps or abs(voice[-1].x - digits[-1][0]) > 1.55 * unit:
            continue
        # A sustained upper note rules out a competing melody for the same columns.
        if int(high.note.findtext("duration", "0")) < times[voice[-1].note] - times[low.note]:
            continue
        _move(sources, [high, *voice], digits, unit, True)
        # A mislocated inner voice note can also pull two adjacent upper digits
        # onto the same pitch. Use the same horizontal columns as the lower row.
        upper = sorted(
            (x, y + top, v)
            for x, y, v in singles
            if digits[2][0] - unit < x < digits[-1][0] + unit
            and high.y - 2 * unit < y + top < low.y
            and y + top < digits[0][1] - 2 * unit
        )
        if (
            len(upper) >= 3
            and len(upper) <= len(voice) - 1
            and all(
                abs(x - column) < unit and abs(y - upper[0][1]) < 0.7 * unit
                for (x, y, _), (column, _, _) in zip(upper, digits[2:], strict=False)
            )
        ):
            _move(voice[1:], voice[1 : 1 + len(upper)], upper, unit, False)
