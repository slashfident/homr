"""Verify printed naturals against two staggered strokes and an adjacent notehead."""

import xml.etree.ElementTree as ET
from statistics import median

import cv2
import numpy as np

from homr.accidental_evidence import restore_carried_naturals
from homr.performance import Anchor, spacing, systems
from homr.type_definitions import NDArray


def _staff_top(ink: NDArray, unit: float) -> float | None:
    """Require five regularly spaced lines before interpreting a head's height."""
    rows = np.flatnonzero(ink.mean(axis=1) > 0.6)
    if not len(rows):
        return None
    centers = [np.mean(g) for g in np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)]
    if len(centers) != 5 or np.max(np.abs(np.diff(centers) - unit)) > 0.15 * unit:
        return None
    return float(centers[0])


def _signs(ink: NDArray, unit: float) -> list[tuple[float, float]]:
    """A natural has a longer left stem above and a longer right stem below."""
    kernel = np.ones((round(1.7 * unit) | 1, 1), np.uint8)
    stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    stats = cv2.connectedComponentsWithStats(stems)[2]
    strokes = [
        (x + w / 2, y, h)
        for x, y, w, h, _ in stats[1:].tolist()
        if 2.0 * unit < h < 2.8 * unit and 0.06 * unit < w < 0.33 * unit
    ]
    signs = []
    for x, y, h in strokes:
        for x2, y2, h2 in strokes:
            if not (0.36 * unit < x2 - x < 0.73 * unit and 0.48 * unit < y2 - y < unit):
                continue
            if abs(h - h2) > 0.22 * unit:
                continue
            # Two crossbars surround a white center. A staff line may pass
            # through it, so allow a small offset for the white pixels.
            cx, cy = (x + x2) / 2, (y + y2 + h2) / 2
            if ink[int(cy), int(cx)] and ink[int(cy + 0.32 * unit), int(cx)]:
                continue
            middle = ink[:, round(cx - 0.15 * unit) : round(cx + 0.15 * unit)]
            for offset in (-0.55, 0.55):
                stripe = middle[
                    round(cy + (offset - 0.25) * unit) : round(cy + (offset + 0.25) * unit)
                ]
                if stripe.all(axis=1).sum() < 0.18 * unit:
                    break
            else:
                signs.append((cx, cy))
    return signs


def _heads(ink: NDArray, unit: float) -> list[tuple[float, float]]:
    size = round(0.75 * unit) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    stats = cv2.connectedComponentsWithStats(solid)[2]
    return [
        (x + w / 2, y + h / 2)
        for x, y, w, h, _ in stats[1:].tolist()
        if 0.9 * unit < w < 1.65 * unit and 0.7 * unit < h < 1.45 * unit
    ]


def _correct(measure: ET.Element, note: ET.Element) -> None:
    """Carry the correction only until the next written sign in the same bar."""
    printed = note.find("accidental")
    if printed is None:
        if note.findtext("pitch/alter", "0") != "0":
            return
        # A courtesy natural may not alter playback. Keep it as printed.
        index = next(
            (
                i
                for i, child in enumerate(note)
                if child.tag in {
                    "time-modification",
                    "stem",
                    "notehead",
                    "staff",
                    "beam",
                    "notations",
                }
            ),
            len(note),
        )
        printed = ET.Element("accidental")
        note.insert(index, printed)
        printed.text = "natural"
        return
    if printed.text != "flat" or note.findtext("pitch/alter") != "-1":
        return
    fields = ("staff", "pitch/step", "pitch/octave")
    same = [
        n
        for n in measure.findall("note")
        if all(n.findtext(field) == note.findtext(field) for field in fields)
    ]
    if any(n.findtext("voice") != note.findtext("voice") for n in same):
        return
    targets = []
    for n in same[same.index(note) :]:
        if n is not note and n.find("accidental") is not None:
            break
        alter = n.find("pitch/alter")
        if n.find("tie") is not None or alter is None or alter.text != "-1":
            return
        targets.append(alter)
    for target in targets:
        target.text = "0"
    printed.text = "natural"


def _check_staff(notes: list[Anchor], page: NDArray, unit: float, top_pitch: int) -> None:
    center = round(median(n.y for n in notes))
    top = max(0, center - round(6 * unit))
    left = max(0, min(n.x for n in notes) - round(4 * unit))
    right = max(n.x for n in notes) + round(2 * unit)
    ink = (page[top : center + round(6 * unit), left:right] < 165).astype(np.uint8)
    if not ink.size:
        return
    line = _staff_top(ink, unit)
    if line is None:
        return
    signs = _signs(ink, unit)
    if not signs and not any(a.note.findtext("accidental") == "flat" for a in notes):
        return
    heads = _heads(ink, unit)
    restore_carried_naturals(notes, ink, heads, unit, (left, top), line, top_pitch)
    for sx, sy in signs:
        matches = [
            (x, y)
            for x, y in heads
            if 1.2 * unit < x - sx < 2.4 * unit and abs(y - sy) < 0.3 * unit
        ]
        if len(matches) != 1:
            continue
        hx, hy = matches[0]
        position = (line - hy) * 2 / unit
        if abs(position - round(position)) > 0.35:
            continue
        octave, step = divmod(top_pitch + round(position), 7)
        candidates = [
            a
            for a in notes
            if abs(a.x - left - hx) < unit
            and abs(a.y - top - hy) < 4 * unit
            and a.note.findtext("pitch/step") == "CDEFGAB"[step]
            and a.note.findtext("pitch/octave") == str(octave)
        ]
        if len(candidates) == 1:
            _correct(candidates[0].measure, candidates[0].note)


def check_naturals(xml: ET.Element, page: NDArray) -> None:
    for part in xml.findall("part"):
        clefs: dict[str, int | None] = {}
        for row in systems(part):
            changed = set()
            for measure in dict.fromkeys(a.measure for a in row):
                for clef in measure.findall("attributes/clef"):
                    staff = clef.get("number", "1")
                    if measure is not row[0].measure:
                        changed.add(staff)
                    if clef.find("clef-octave-change") is not None:
                        clefs[staff] = None
                        continue
                    key = (clef.findtext("sign", ""), clef.findtext("line", ""))
                    clefs[staff] = {("G", "2"): 38, ("F", "4"): 26}.get(key)
            unit = spacing(page, row)
            if not np.isfinite(unit) or unit < 10:
                continue
            for staff, top_pitch in clefs.items():
                notes = [a for a in row if a.staff == staff]
                if top_pitch is not None and notes and staff not in changed:
                    _check_staff(notes, page, unit, top_pitch)
