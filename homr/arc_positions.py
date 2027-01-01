"""Verify outgoing slurs when two voices open curves near a system break."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.phrase_check import _bowed, _remove
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _single(note: ET.Element, kind: str, number: str) -> bool:
    marks = note.findall("notations/slur")
    return len(marks) == 1 and marks[0].get("type") == kind and marks[0].get("number") == number


def _outgoing_arc(
    page: NDArray, source: "Anchor", target: "Anchor", last_x: int, unit: float
) -> bool:
    left = max(0, round(source.x - 2 * unit))
    right = min(page.shape[1], round(last_x + 12 * unit))
    top = max(0, round(min(source.y, target.y) - 9 * unit))
    bottom = round(target.y - 2 * unit)
    if bottom <= top or bottom > len(page) or left >= right:
        return False
    ink = (page[top:bottom, left:right] < 160).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    arcs = []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if w < 8 * unit or not 0.1 * unit < area / w < 0.5 * unit:
            continue
        if y == 0 or y + h == len(ink) or x == 0 or x + w == ink.shape[1]:
            continue
        mask = labels[y : y + h, x : x + w] == label
        if _bowed(mask[::-1], unit):
            arcs.append((left + x, left + x + w))
    # A separate short tie remains below this long, upper curve.
    return len(arcs) == 1 and abs(arcs[0][0] - target.x) < 2 * unit and arcs[0][1] > last_x + unit


def _move_upper(notes: list["Anchor"], page: NDArray, unit: float) -> None:
    times = _times(notes[0].measure)
    opening = [
        a for a in notes if not times[a.note] and a.staff == "1" and _single(a.note, "start", "1")
    ]
    if len(opening) != 2 or {a.note.findtext("stem") for a in opening} != {"up", "down"}:
        return
    source = next(a for a in opening if a.note.findtext("stem") == "up")
    if source.note.find("tie") is not None:
        return
    line = [a for a in notes if a.note.findtext("voice") == source.note.findtext("voice")]
    if any(a.note.find("notations/slur") is not None for a in line if a is not source):
        return
    ties = [
        a
        for a, b in pairwise(line)
        if a.staff == b.staff == "1"
        and a.x > source.x + 8 * unit
        and a.note.findtext("stem") == "up"
        and a.note.find("tie[@type='start']") is not None
        and b.note.find("tie[@type='stop']") is not None
        and a.note.find("notations/tied[@type='start']") is not None
    ]
    if len(ties) != 1 or not _outgoing_arc(page, source, ties[0], max(a.x for a in notes), unit):
        return
    parent = ties[0].note.find("notations")
    mark = source.note.find("notations/slur")
    if parent is not None and mark is not None:
        _remove(source)
        parent.append(mark)


def _bare_staff(page: NDArray, a: "Anchor", unit: float) -> bool:
    # Look beyond the stem and fingerings. Only the five staff lines may
    # cross this strip, including the space below them.
    left, right = round(a.x + 5.25 * unit), round(a.x + 10 * unit)
    top, bottom = round(a.y - 1.25 * unit), round(a.y + 7.5 * unit)
    if left < 0 or top < 0 or right > page.shape[1] or bottom > len(page):
        return False
    ink = page[top:bottom, left:right] < 160
    rows = np.flatnonzero(ink.any(axis=1))
    if not len(rows) or not rows[0] or rows[-1] == len(ink) - 1:
        return False
    lines = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    if len(lines) != 5 or any(len(g) > 0.5 * unit or not ink[g].any(axis=0).all() for g in lines):
        return False
    return bool(np.max(np.abs(np.diff([g.mean() for g in lines]) - unit)) < 0.15 * unit)


def _rising_phrase(notes: list["Anchor"], a: "Anchor", unit: float) -> bool:
    for i, b in enumerate(notes):
        voice = b.note.findtext("voice")
        if (
            b.staff != "2"
            or voice == a.note.findtext("voice")
            or b.note.findtext("beam") != "begin"
            or not a.x < b.x < a.x + 5 * unit
            or b.note.find("notations/slur[@type='start']") is None
        ):
            continue
        for n in notes[i + 1 :]:
            if n.note.findtext("voice") != voice:
                continue
            if n.note.findtext("beam") not in ("continue", "end"):
                break
            if n.staff == "1":
                return True
            if n.note.findtext("beam") == "end":
                break
    return False


def _check_lower(notes: list["Anchor"], following: ET.Element, page: NDArray, unit: float) -> None:
    for a in notes:
        if (
            a.staff != "2"
            or a.note.findtext("stem") != "down"
            or a.note.find("dot") is None
            or a.note.find("tie") is not None
            or not _single(a.note, "start", "2")
        ):
            continue
        voice = a.note.findtext("voice")
        line = [n for n in a.measure.findall("note") if n.findtext("voice") == voice]
        if len(line) < 2 or line[-1] is not a.note or not _single(line[-2], "stop", "2"):
            continue
        # A new phrase starts on the next downbeat of the same voice.
        following_times = _times(following)
        downbeat = [n for n in following.findall("note") if not following_times[n]]
        if any(n.find("notations/slur[@type='stop'][@number='2']") is not None for n in downbeat):
            continue
        if not any(n.findtext("voice") == voice and _single(n, "start", "2") for n in downbeat):
            continue
        # The real arc belongs to a different voice crossing up out of
        # this staff. Keep its assigned number and all other notations.
        if _rising_phrase(notes, a, unit) and _bare_staff(page, a, unit):
            _remove(a)


def check_arc_positions(row: list["Anchor"], page: NDArray, unit: float, xml: ET.Element) -> None:
    if not row or not np.isfinite(unit) or unit < 8 or page.ndim != 2:
        return
    measure = row[-1].measure
    notes = [a for a in row if a.measure is measure]
    _move_upper(notes, page, unit)
    for part in xml.findall("part"):
        for bar, following in pairwise(part.findall("measure")):
            if bar is measure:
                _check_lower(notes, following, page, unit)
                return
