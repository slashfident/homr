"""Reconcile printed staccato dots and accents with the two voices of a staff."""

import xml.etree.ElementTree as ET
from statistics import median
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.digit_check import _pitch
from homr.shared_stem import _onsets
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor

Point = tuple[float, float]


def _marks(image: NDArray, top: int, unit: float) -> tuple[list[Point], list[Point]]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats((image < 160).astype(np.uint8))
    dots, accents = [], []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        center = x + w / 2, top + y + h / 2
        if (
            0.23 * unit <= min(w, h) <= max(w, h) <= 0.46 * unit
            and min(w, h) >= 0.7 * max(w, h)
            and area >= 0.58 * w * h
        ):
            dots.append(center)
        if not (1.9 * unit < w < 3 * unit and 0.7 * unit < h < 1.4 * unit):
            continue
        # A short > opens on the left and narrows to a single tip. Longer
        # shapes spanning several notes are handled by the hairpin pass.
        glyph = labels[y : y + h, x : x + w] == label
        left, right = glyph[:, : w // 4], glyph[:, -w // 4 :]
        if (
            left[: h // 3].any()
            and left[-h // 3 :].any()
            and not left[2 * h // 5 : 3 * h // 5].any()
            and right[h // 3 : 2 * h // 3].any()
            and not right[: h // 5].any()
            and not right[-(h // 5) :].any()
        ):
            accents.append(center)
    return dots, accents


def _add(note: ET.Element, tag: str) -> None:
    parent = note
    for name in ("notations", "articulations", tag):
        child = parent.find(name)
        parent = child if child is not None else ET.SubElement(parent, name)


def _move_accent(
    high: "Anchor", low: "Anchor", marks: list[Point], unit: float, base: float
) -> None:
    if (
        high.note.findtext("stem") != "up"
        or low.note.findtext("stem") != "down"
        or _pitch(low) >= _pitch(high)
        or abs(low.x - high.x) > unit
        or low.note.find("notations/articulations") is not None
    ):
        return
    parent = high.note.find("notations/articulations")
    if parent is None or (accent := parent.find("accent")) is None:
        return
    upper = base - _pitch(high) * unit / 2
    lower = base - _pitch(low) * unit / 2
    if any(abs(x - high.x) < unit and 0 < upper - y < 7 * unit for x, y in marks):
        return
    if not any(abs(x - low.x) < unit and 2.5 * unit < y - lower < 5 * unit for x, y in marks):
        return
    parent.remove(accent)
    if not len(parent):
        notes = high.note.find("notations")
        if notes is not None:
            notes.remove(parent)
            if not len(notes):
                high.note.remove(notes)
    _add(low.note, "accent")


def _stem_at_dot(image: NDArray, x: float, y: float, unit: float, up: bool) -> bool:
    """Require a stem immediately inside a dot beyond a flag or beam."""
    first, last = (0.4, 2.3) if up else (-2.3, -0.4)
    strip = image[
        max(0, round(y + first * unit)) : max(0, round(y + last * unit)),
        max(0, round(x - 0.55 * unit)) : round(x + 0.55 * unit),
    ]
    return bool(strip.size and np.max((strip < 160).mean(axis=0)) > 0.5)


def _next_staccato(a: "Anchor") -> bool:
    """Avoid adding a lone articulation from a speck or the period in a word."""
    for next_note in list(a.measure)[list(a.measure).index(a.note) + 1 :]:
        if next_note.tag == "note" and next_note.findtext("voice") == a.note.findtext("voice"):
            return (
                next_note.findtext("staff", "1") == a.staff
                and next_note.findtext("type") == a.note.findtext("type")
                and next_note.find("notations/articulations/staccato") is not None
            )
    return False


def _check_dot(
    a: "Anchor",
    together: list["Anchor"],
    marks: list[Point],
    image: NDArray,
    top: int,
    unit: float,
    base: float,
) -> None:
    note = a.note
    if note.findtext("type") not in ("eighth", "16th"):
        return
    stem, beam = note.findtext("stem"), note.findtext("beam")
    center = base - _pitch(a) * unit / 2
    dots = [(x, y) for x, y in marks if abs(x - a.x) < 0.55 * unit]
    close = any(unit < abs(y - center) < 2 * unit for x, y in dots)
    tip = any(
        3.8 * unit < (center - y) * (1 if stem == "up" else -1) < 6.2 * unit
        and _stem_at_dot(image, x, y - top, unit, stem == "up")
        for x, y in dots
    )
    existing = note.find("notations/articulations")
    if existing is not None:
        wedge = existing.find("staccatissimo")
        if wedge is not None and (close or (stem and tip)):
            existing.remove(wedge)
            _add(note, "staccato")
        return
    # A single voice can put a dot near the head. In two voices, use
    # the stem direction to avoid sharing one dot across both notes.
    if close and len(together) == 1 and not stem and not beam and _next_staccato(a):
        _add(note, "staccato")
    elif (
        tip
        and stem
        and (
            (not beam and len(together) == 2)
            or (beam == "end" and note.find("notations/slur[@type='stop']") is not None)
            or (
                beam
                and len(together) == 2
                and any(
                    b.note.findtext("stem") != stem
                    and b.note.find("notations/articulations/staccato") is not None
                    for b in together
                )
            )
        )
    ):
        _add(note, "staccato")


def check_printed_articulations(
    heads: list["Anchor"], image: NDArray, top: int, unit: float
) -> None:
    if not np.isfinite(unit) or unit < 8 or not image.size:
        return
    dots, accents = _marks(image, top, unit)
    for measure in {a.measure for a in heads}:
        times = _onsets(measure)
        for staff in {a.staff for a in heads if a.measure is measure}:
            notes = [
                a
                for a in heads
                if a.measure is measure
                and a.staff == staff
                and a.note in times
                and a.note.findtext("pitch/step") in tuple("CDEFGAB")
                and a.note.findtext("pitch/octave", "").isdigit()
            ]
            if len(notes) < 4:
                continue
            # Some decoder coordinates land on a beam rather than the notehead.
            base = median(a.y + _pitch(a) * unit / 2 for a in notes)
            attacks: dict[int, list[Anchor]] = {}
            for a in notes:
                attacks.setdefault(times[a.note], []).append(a)
            for together in attacks.values():
                if len(together) == 2:
                    high, low = sorted(together, key=_pitch, reverse=True)
                    # The shared-head pass already checks each stem against
                    # nearby digits. Do not retry with pitch height alone.
                    if _pitch(high) == _pitch(low):
                        continue
                    _move_accent(high, low, accents, unit, base)
                for a in together:
                    _check_dot(a, together, dots, image, top, unit, base)
