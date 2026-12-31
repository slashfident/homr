"""Reconcile overlapping voices, ledger notes and isolated dots with their context."""

import xml.etree.ElementTree as ET
from copy import copy
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.digit_check import _heads, _pitch
from homr.music_xml.tokens import length
from homr.rereading import Measure, split_into_measures
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _overlap(measure: Measure) -> list[EncodedSymbol]:
    """A dotted hold cannot continue across a new attack on the same piano key."""
    groups = measure.groups
    for i, group in enumerate(groups):
        for hold in group.timed():
            if hold.rhythm != "note_4." or "slurStop" not in hold.slur:
                continue
            lower = is_lower_position(hold.position)
            # Two complete beams follow in the moving voice. A wrong dot
            # can cause the second beam to zigzag between decoder voices.
            if len(groups) - i != 6:
                continue
            attacks = [
                [n for n in g.timed() if n is not hold and is_lower_position(n.position) == lower]
                for g in groups[i:]
            ]
            if any(len(a) != 1 for a in attacks):
                continue
            notes = [a[0] for a in attacks]
            moving = notes[0].position
            if (
                moving == hold.position
                or notes[2].pitch != hold.pitch
                or notes[2].lift != hold.lift
            ):
                continue
            if [n.position for n in notes] != [moving] * 3 + [hold.position, moving, hold.position]:
                continue
            if any(
                n.rhythm != "note_8" or beam not in n.slur
                for n, beam in zip(
                    notes, ("beamStart", "beamContinue", "beamStop") * 2, strict=True
                )
            ):
                continue
            shorter = copy(hold)
            shorter.rhythm = "note_4"
            shorter._duration = None
            if groups[i + 2].start != group.start + length(shorter):
                continue
            fixes = {id(hold): shorter}
            for n in notes[3:]:
                moved = copy(n)
                moved.position = moving
                fixes[id(n)] = moved
            trial = Measure([fixes.get(id(s), s) for s in measure.symbols], measure.clefs)
            if trial.breaks < measure.breaks and [g.start for g in groups] == [
                g.start for g in trial.groups
            ]:
                return trial.symbols
    return measure.symbols


def repair_overlapping_beams(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    return [s for m in split_into_measures(symbols) for s in _overlap(m)]


def _missing_ledger(image: NDArray, x: float, y: float, unit: float) -> bool:
    """Require one real head on the top line, with no ledger through the digit."""
    left, top = round(x - 3 * unit), round(y - 2 * unit)
    if left < 0 or top < 0:
        return False
    crop = image[top : round(y + 8 * unit), left : round(x + 3 * unit)]
    if not crop.size:
        return False
    heads = [
        (cx, cy)
        for cx, cy in _heads(crop, 0, unit)
        if abs(cx + left - x) < 0.6 * unit and 0.95 * unit < cy + top - y < 2.2 * unit
    ]
    if len(heads) != 1:
        return False
    cx, cy = heads[0]
    ink = crop < 160
    if cy + 4.5 * unit >= len(crop):
        return False
    for i in range(5):
        line = round(cy + i * unit)
        if np.max(ink[line - 2 : line + 3].mean(axis=1)) < 0.7:
            return False
    above = ink[
        round(cy - 1.25 * unit) : round(cy - 0.75 * unit),
        round(cx - 1.3 * unit) : round(cx + 1.3 * unit),
    ]
    return bool(above.size and np.max(above.mean(axis=1)) < 0.6)


def _remove_false_tone(
    high: "Anchor",
    low: "Anchor",
    image: NDArray,
    top: int,
    unit: float,
    digits: list[tuple[float, float, str]],
) -> None:
    a, b = high.note, low.note
    chord = b.find("chord")
    if (
        chord is None
        or high.measure is not low.measure
        or high.staff != low.staff
        or a.find("chord") is not None
        or a.find("notations") is not None
        or a.find("tie") is not None
        or a.find("accidental") is not None
        or a.findtext("voice") != b.findtext("voice")
        or a.findtext("duration") != b.findtext("duration")
        or a.findtext("type") != "eighth"
        or b.findtext("type") != "eighth"
        or a.find("beam") is None
        or b.find("beam") is not None
        or b.find("staff") is None
        or _pitch(high) - _pitch(low) != 2
    ):
        return
    measure = high.measure
    k = list(measure).index(a)
    if (
        k + 1 >= len(measure)
        or measure[k + 1] is not b
        or (k + 2 < len(measure) and measure[k + 2].find("chord") is not None)
    ):
        return
    if not any(
        abs(x - low.x) < unit
        and abs(x - high.x) < 1.5 * unit
        and abs(y + top - high.y) < 1.5 * unit
        and b.findtext("notations/technical/fingering[@placement='above']") == text
        and _missing_ledger(image, x, y, unit)
        for x, y, text in digits
    ):
        return
    b.remove(chord)
    staff = next(b.iter("staff"))
    for beam in a.findall("beam"):
        b.insert(list(b).index(staff) + 1, beam)
    measure.remove(a)


def _three_dots(image: NDArray, top: int, unit: float, run: list["Anchor"]) -> bool:
    left = max(0, round(min(a.x for a in run) - 2 * unit))
    right = round(max(a.x for a in run) + 3 * unit)
    start = max(0, round(min(a.y for a in run) - top - 6 * unit))
    end = round(max(a.y for a in run) - top + 2 * unit)
    ink = (image[start:end, left:right] < 160).astype(np.uint8)
    if not ink.size:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    dots = []
    for x, y, w, h, area in stats[1:].tolist():
        if not (0.25 * unit < min(w, h) <= max(w, h) < 0.7 * unit and area > 0.5 * w * h):
            continue
        # Check the beam immediately below, allowing its slope to vary.
        strip = ink[y + h : y + h + round(unit), x : x + w]
        if strip.size and np.max(strip.mean(axis=1)) > 0.8:
            dots.append((x + w / 2 + left, y + h / 2))
    dots.sort()
    if len(dots) != 3 or any(abs(x - a.x) > 2 * unit for (x, _), a in zip(dots, run, strict=True)):
        return False
    (x1, y1), (x2, y2), (x3, y3) = dots
    return (
        min(x2 - x1, x3 - x2) > 1.5 * unit
        and abs(y3 - y1) < unit
        and abs(y2 - y1 - (x2 - x1) * (y3 - y1) / (x3 - x1)) < 0.2 * unit
    )


def check_note_evidence(
    row: list["Anchor"], image: NDArray, top: int, unit: float, result: RapidOCROutput
) -> None:
    if not np.isfinite(unit) or unit < 8 or not image.size:
        return
    if result.boxes is not None and result.txts is not None and result.scores is not None:
        digits = [
            (float(box[:, 0].mean()), float(box[:, 1].mean()), text)
            for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
            if score > 0.99 and text in ("1", "2", "3", "4", "5")
        ]
        for a, b in zip(row, row[1:], strict=False):
            _remove_false_tone(a, b, image, top, unit, digits)
    for i in range(len(row) - 2):
        run = row[i : i + 3]
        a, b, c = run
        if (
            a.note.find("notations/articulations/staccato") is None
            or c.note.find("notations/articulations/staccato") is None
            or b.note.find("notations/articulations") is not None
            or not all(
                n.measure is a.measure
                and n.staff == a.staff
                and n.note.findtext("voice") == a.note.findtext("voice")
                and n.note.findtext("stem") == "up"
                for n in run
            )
            or [n.note.findtext("beam") for n in run] != ["begin", "continue", "end"]
            or not _three_dots(image, top, unit, run)
        ):
            continue
        notes = b.note.find("notations")
        if notes is None:
            notes = ET.SubElement(b.note, "notations")
        ET.SubElement(ET.SubElement(notes, "articulations"), "staccato")
