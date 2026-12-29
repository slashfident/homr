"""Verify ambiguous slur endpoints against the printed curves."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.small_hairpins import additional_hairpins
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _bowed(mask: NDArray, unit: float) -> bool:
    """Single thin stroke curving below the line between the endpoints."""
    h, w = mask.shape
    top = mask.argmax(axis=0)
    bottom = h - 1 - mask[::-1].argmax(axis=0)
    # A crossing with a ledger line or digit can thicken a few columns.
    thin = bottom - top < 0.6 * unit
    if thin.mean() < 0.85:
        return False
    x = np.linspace(-1, 1, w)[thin]
    middle = ((top + bottom) / 2)[thin]
    curve = np.polyfit(x, middle, 2)
    error = np.std(middle - np.polyval(curve, x))
    return bool(-curve[0] > 0.25 * unit and error < 0.2 * unit)


def _arc(page: NDArray, a: "Anchor", b: "Anchor", unit: float) -> bool:
    if b.x - a.x < 8 * unit:
        return False
    left, right = round(a.x - 2 * unit), round(b.x + 2 * unit)
    top, bottom = round(min(a.y, b.y) - 4 * unit), round(max(a.y, b.y) + 7 * unit)
    if left < 0 or top < 0 or right > page.shape[1] or bottom > page.shape[0]:
        return False
    ink: NDArray = (page[top:bottom, left:right] < 160).astype(np.uint8)
    if a.measure is not b.measure:
        # Bridge the small gap left where we remove a vertical barline.
        bar = np.ones((round(unit), 1), np.uint8)
        ink -= cv2.morphologyEx(ink, cv2.MORPH_OPEN, bar)
        bridge = np.ones((1, round(unit / 2) | 1), np.uint8)
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, bridge)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if abs(left + x - a.x) > 1.5 * unit or abs(left + x + w - b.x) > 1.5 * unit:
            continue
        if not (0.1 * unit < area / w < 0.5 * unit and 0 < y < len(ink) - h):
            continue
        mask = labels[y : y + h, x : x + w] == label
        dy1 = top + y + mask[:, 0].argmax() - a.y
        dy2 = top + y + mask[:, -1].argmax() - b.y
        if -2 * unit < dy1 < 5 * unit and 0 < dy2 < 5 * unit and _bowed(mask, unit):
            return True
    return False


def _mark(a: "Anchor") -> str | None:
    slurs = a.note.findall("notations/slur")
    if len(slurs) == 1 and slurs[0].get("number") == "1":
        return slurs[0].get("type")
    return None


def _remove(a: "Anchor") -> None:
    for parent in a.note.findall("notations"):
        for slur in parent.findall("slur"):
            parent.remove(slur)
            if len(parent) == 0:
                a.note.remove(parent)


def _cross_staff(notes: list["Anchor"], page: NDArray, unit: float) -> None:
    if any(a.note.find("notations/slur[@number='1']") is not None for a in notes):
        return
    # The same voice crosses to the upper staff within one beam, then
    # continues there under a different voice number.
    crossings = [
        b
        for a, b in pairwise(notes)
        if a.staff == "2"
        and b.staff == "1"
        and a.note.findtext("voice") == b.note.findtext("voice")
        and a.note.findtext("beam") in ("begin", "continue")
        and b.note.findtext("beam") in ("continue", "end")
    ]
    if len(crossings) != 1:
        return
    cross = crossings[0]
    end = max((a for a in notes if a.staff == "1"), key=lambda a: a.x)
    if (
        end.note.findtext("stem") != "down"
        or end.note.findtext("beam") != "end"
        or end.note.findtext("voice") == cross.note.findtext("voice")
        or end.note.find("tie") is not None
        or end.note.find("notations/slur") is not None
    ):
        return
    starts = [
        a
        for a in notes
        if a.staff == "2"
        and a.note.findtext("voice") == cross.note.findtext("voice")
        and a.note.findtext("beam") == "begin"
        and a.note.find("tie") is None
        and a.note.find("notations/slur") is None
        and a.x < cross.x < end.x
        and a.y > end.y + 3 * unit
        and _arc(page, a, end, unit)
    ]
    if len(starts) == 1:
        for anchor, kind in ((starts[0], "start"), (end, "stop")):
            parent = anchor.note.find("notations")
            if parent is None:
                parent = ET.SubElement(anchor.note, "notations")
            ET.SubElement(parent, "slur", type=kind, number="1")


def _unclosed(xml: ET.Element, note: ET.Element) -> bool:
    """Look past intervening paired curves, including those on later systems."""
    for part in xml.findall("part"):
        depth = 0
        for candidate in part.iter("note"):
            if candidate is note:
                depth = 1
            elif depth:
                for curve in candidate.findall("notations/slur[@number='1']"):
                    depth += 1 if curve.get("type") == "start" else -1
                    if depth == 0:
                        return False
        if depth:
            return depth == 1
    return False


def _wedge(notes: list["Anchor"], index: int, page: NDArray, unit: float, xml: ET.Element) -> bool:
    # A wedge under the beam can be mistaken for an opening slur. Keep
    # real slurs that close later, or could continue onto the next page.
    a = notes[index]
    if index == 0 or a.note.findtext("beam") != "continue":
        return False
    previous = notes[index - 1]
    if previous.measure is not a.measure or previous.note.find("tie[@type='stop']") is None:
        return False
    later = [n for n in notes[index + 1 :] if n.measure is a.measure]
    if not later or later[-1].note.find("tie[@type='start']") is None:
        return False
    ends = [n for n in later if n.note.findtext("beam") == "end"]
    if len(ends) != 1 or notes[-1].measure is a.measure or not _unclosed(xml, a.note):
        return False
    left, right = round(a.x - 2 * unit), round(ends[0].x + 2 * unit)
    bottom = round(a.y + 5 * unit)
    if left < 0 or a.y < 0 or right > page.shape[1] or bottom > page.shape[0]:
        return False
    wedges = additional_hairpins(page[a.y : bottom, left:right], unit, [])
    return any(
        unit < y < 3 * unit and abs(left + x - a.x) < unit and abs(left + x2 - ends[0].x) < unit
        for x, x2, y, _ in wedges
    )


def check_phrases(row: list["Anchor"], page: NDArray, unit: float, xml: ET.Element) -> None:
    if not np.isfinite(unit) or unit < 8 or page.ndim != 2:
        return
    measures: dict[ET.Element, list[Anchor]] = {}
    voices: dict[str, list[Anchor]] = {}
    for a in row:
        measures.setdefault(a.measure, []).append(a)
        if a.staff == "1" and a.note.find("pitch") is not None:
            voices.setdefault(a.note.findtext("voice", ""), []).append(a)
    for group in measures.values():
        _cross_staff(group, page, unit)
    for notes in voices.values():
        marks = [n for n in notes if n.note.find("notations/slur") is not None]
        open_curves = 0
        for a, b, c in zip(marks, marks[1:], marks[2:], strict=False):
            if (
                not open_curves
                and [_mark(n) for n in (a, b, c)] == ["start", "stop", "stop"]
                and a.measure is not b.measure is c.measure
                and b.note.findtext("beam") == "begin"
                and a.x + 2 * unit < b.x < c.x - 2 * unit
                and _arc(page, a, c, unit)
            ):
                _remove(b)
            for slur in a.note.findall("notations/slur[@number='1']"):
                open_curves = max(0, open_curves + (1 if slur.get("type") == "start" else -1))
        for i, n in enumerate(notes):
            if _mark(n) == "start" and _wedge(notes, i, page, unit, xml):
                _remove(n)
