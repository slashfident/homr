"""Reconcile a sixteenth rest read on one staff and as a trill on the other."""

import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _two_flags(ink: NDArray, unit: float) -> bool:
    """Two distinct bulbs on the left, a narrow shaft sloping down to the left."""
    h, w = ink.shape
    if not (1.1 * unit < w < 1.9 * unit and 2.5 * unit < h < 3.5 * unit):
        return False
    bulbs = ink[:, : w // 2].sum(axis=1) > 0.23 * unit
    edges = np.flatnonzero(np.diff(np.r_[False, bulbs, False]))
    if len(edges) != 4:
        return False
    a, b, c, d = edges
    if not (
        a < 0.35 * unit
        and 0.4 * unit < b - a < unit
        and 0.4 * unit < d - c < unit
        and 0.75 * unit < c - a < 1.3 * unit
    ):
        return False
    tail = ink[round(0.7 * h) :]
    if tail.sum(axis=1).max() > 0.35 * unit:
        return False
    top = np.flatnonzero(tail[0]).mean()
    bottom = np.flatnonzero(tail[-1]).mean()
    return bool(0.1 * unit < top - bottom < 0.6 * unit)


def _isolated_rest(page: NDArray, anchor: "Anchor", rest: "Anchor", unit: float) -> bool:
    x, y = anchor.x, anchor.y
    left, right = round(x - 2 * unit), round(x + 2 * unit)
    top, bottom = round(y - 8 * unit), round(y - 2.5 * unit)
    if top < 0 or left < 0 or right > page.shape[1] or bottom > page.shape[0]:
        return False
    ink = (page[top:bottom, left:right] < 160).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    found = False
    for label, (bx, by, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if area < 0.08 * unit**2:
            continue
        if bx == 0 and by + h == len(ink) and h < unit and w > 1.5 * unit:
            continue  # incoming slur at the bottom left
        if found or not (0 < bx < right - left - w and 0 < by < bottom - top - h):
            return False
        if abs(left + bx + w / 2 - rest.x) > unit or abs(top + by + h / 2 - rest.y) > unit:
            return False
        found = _two_flags(labels[by : by + h, bx : bx + w] == label, unit)
        if not found:
            return False
    return found


def _openings(measure: ET.Element) -> list[int]:
    """Indices of notes and forwards on the downbeat in MusicXML cursor order."""
    result = []
    time = 0
    for i, item in enumerate(measure):
        length = int(item.findtext("duration", "0"))
        if item.tag == "backup":
            time -= length
        elif item.tag in ("note", "forward") and item.find("chord") is None:
            if time == 0:
                result.append(i)
            time += length
    return result


def _sixteenth(note: ET.Element) -> bool:
    return (
        note.tag == "note"
        and note.findtext("type") == "16th"
        and all(note.find(tag) is None for tag in ("dot", "time-modification", "chord", "grace"))
    )


def _move_rest(anchor: "Anchor", row: list["Anchor"], page: NDArray, unit: float) -> bool:
    measure = anchor.measure
    openings = _openings(measure)
    if not any(measure[i] is anchor.note for i in openings):
        return False
    rests = [
        a
        for a in row
        if a.measure is measure
        and a.staff == "1"
        and a.note.find("rest") is not None
        and _sixteenth(a.note)
        and any(measure[i] is a.note for i in openings)
    ]
    if len(rests) != 1:
        return False
    source = rests[0]
    rest = source.note
    index = list(measure).index(rest)
    if (
        index + 2 >= len(measure)
        or measure[index + 1].tag != "forward"
        or rest.find("notations") is not None
        or rest.find("beam") is not None
    ):
        return False
    gap = measure[index + 1].find("duration")
    length = int(rest.findtext("duration", "0"))
    if gap is None or not gap.text or not 0 < length < int(gap.text):
        return False
    if measure[index + 2].findtext("voice") != rest.findtext("voice"):
        return False
    # The other voice starts after exactly one missing sixteenth.
    matches = [
        i
        for i in openings
        if measure[i].tag == "forward"
        and i + 1 < len(measure)
        and measure[i].findtext("duration") == str(length)
        and _sixteenth(measure[i + 1])
        and measure[i + 1].findtext("duration") == str(length)
        and measure[i + 1].findtext("staff") == anchor.staff
        and measure[i + 1].findtext("stem") == "up"
        and measure[i + 1].findtext("beam") == "begin"
        and measure[i + 1].findtext("voice") != anchor.note.findtext("voice")
    ]
    if len(matches) != 1 or not _isolated_rest(page, anchor, source, unit):
        return False
    offset = matches[0]
    voice = measure[offset + 1].findtext("voice")
    old_voice, old_staff = rest.find("voice"), rest.find("staff")
    if not voice or old_voice is None or old_staff is None:
        return False
    # Replace the lower forward with the original note (including its image
    # coordinates). Extend the upper forward to keep every attack in place.
    gap.text = str(int(gap.text) + length)
    old_voice.text = voice
    old_staff.text = anchor.staff
    measure[offset] = rest
    del measure[index]
    return True


def restore_printed_rests(row: list["Anchor"], page: NDArray, unit: float) -> None:
    """Correct a double reading only if both timing and glyph agree."""
    if not np.isfinite(unit) or unit < 8 or page.ndim != 2:
        return
    for anchor in row:
        if anchor.staff != "2" or anchor.note.findtext("stem") != "down":
            continue
        notations = anchor.note.find("notations")
        if notations is None:
            continue
        ornaments = notations.find("ornaments")
        if (
            ornaments is not None
            and len(ornaments) == 1
            and ornaments[0].tag == "trill-mark"
            and not ornaments[0].attrib
            and _move_rest(anchor, row, page, unit)
        ):
            notations.remove(ornaments)
            if len(notations) == 0:
                anchor.note.remove(notations)
