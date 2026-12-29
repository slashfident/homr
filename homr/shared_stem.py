"""Recover a shared head between two beamed voices in a score image."""

import xml.etree.ElementTree as ET
from copy import deepcopy
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _shared_head(page: NDArray, x: int, y: int, unit: float) -> bool:
    # Decoder attention may fall on either edge of a notehead. Locate the
    # actual center between the left (down) and right (up) stems.
    r = round(3 * unit)
    if unit < 8 or min(x, y, page.shape[0] - y, page.shape[1] - x) < r:
        return False
    ink = (page[y - r : y + r, x - r : x + r] < 160).astype(np.uint8)
    gap = round(0.7 * unit)
    reach = round(2.4 * unit)
    up = np.flatnonzero(ink[r - reach : r - gap].mean(axis=0) > 0.9)
    down = np.flatnonzero(ink[r + gap : r + reach].mean(axis=0) > 0.9)
    if not len(up) or not len(down):
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    dot_centers = [
        a + w / 2
        for a, b, w, h, area in stats[1:]
        if 0.14 * unit <= min(w, h) <= max(w, h) <= 0.38 * unit
        and min(w, h) >= 0.65 * max(w, h)
        and area > 0.55 * w * h
        and abs(b + h / 2 - r) < 0.7 * unit
    ]
    half = round(0.3 * unit)
    for left in down:
        for right in up:
            if not 0.8 * unit < right - left < 1.4 * unit:
                continue
            center = (left + right) / 2
            if abs(center - r) > 0.85 * unit:
                continue
            # A solid head must bridge the two stems, and the isolated dot
            # must be to its right, not above/below like a staccato.
            if ink[r - half : r + half, left : right + 1].mean() < 0.78:
                continue
            if any(0.85 * unit < dx - center < 1.45 * unit for dx in dot_centers):
                return True
    return False


def _beamed_note(note: ET.Element, voice: str, staff: str, duration: int, beam: str) -> bool:
    return (
        note.tag == "note"
        and note.find("pitch") is not None
        and note.findtext("staff") == staff
        and note.findtext("voice") == voice
        and note.findtext("duration") == str(duration)
        and note.findtext("type") == "16th"
        and note.findtext("stem") == "down"
        and all(
            note.find(tag) is None for tag in ("chord", "dot", "grace", "time-modification", "tie")
        )
        and [b.text for b in note.findall("beam")] == [beam, beam]
    )


def _set(note: ET.Element, tag: str, value: str) -> None:
    child = note.find(tag)
    if child is None:
        raise ValueError(f"Missing {tag}")
    child.text = value


def _split(measure: ET.Element, rest: ET.Element, run: list[ET.Element]) -> None:
    # The lower voice retains the first pair and its original primary beam.
    # Its second note now lasts as long as all three fast notes together.
    first, shared, middle, last = run
    first.findall("beam")[1].text = "forward hook"
    shared.remove(shared.findall("beam")[1])
    _set(shared, "duration", str(3 * int(shared.findtext("duration", "0"))))
    _set(shared, "type", "eighth")
    shared.insert(next(i for i, e in enumerate(shared) if e.tag == "type") + 1, ET.Element("dot"))

    # Fill the other voice's rest + forward with the three sixteenths.
    # Keep both image anchors and put the existing notes in their new voice.
    rest[0] = deepcopy(next(shared.iter("pitch")))
    staff_index = next(i for i, e in enumerate(rest) if e.tag == "staff")
    rest.insert(staff_index, ET.Element("stem"))
    rest[staff_index + 2 : staff_index + 2] = [
        ET.Element("beam", number="1"),
        ET.Element("beam", number="2"),
    ]
    # The cross-staff slur follows the moving voice, not its held unison.
    slur = shared.find("notations")
    if slur is not None:
        shared.remove(slur)
        rest.append(slur)
    measure.remove(middle)
    measure.remove(last)
    i = list(measure).index(rest)
    measure[i + 1 : i + 2] = [middle, last]
    for note, beam in zip((rest, middle, last), ("begin", "continue", "end"), strict=True):
        _set(note, "voice", rest.findtext("voice", ""))
        _set(note, "stem", "up")
        for b in note.findall("beam"):
            b.text = beam


def _onsets(measure: ET.Element) -> dict[ET.Element, int]:
    start = cursor = 0
    times = {}
    for item in measure:
        length = int(item.findtext("duration", "0"))
        if item.tag == "backup":
            cursor -= length
        elif item.tag == "forward":
            cursor += length
        elif item.tag == "note":
            if item.find("chord") is None:
                start = cursor
                cursor += length
            times[item] = start
    return times


def repair_shared_stems(row: list["Anchor"], page: NDArray, unit: float) -> None:
    """Only split a pair of beams if an independent voice has exactly enough space."""
    for a in tuple(row):
        rest = a.note
        if not len(rest) or rest[0].tag != "rest" or rest.findtext("type") != "16th":
            continue
        measure = a.measure
        i = list(measure).index(rest)
        duration = int(rest.findtext("duration", "0"))
        if (
            duration <= 0
            or i + 1 >= len(measure)
            or measure[i + 1].tag != "forward"
            or measure[i + 1].findtext("duration") != str(2 * duration)
            or not rest.findtext("voice")
            or not rest.findtext("staff")
            or any(
                isinstance(c.tag, str)
                and c.tag not in ("rest", "duration", "voice", "type", "staff")
                for c in rest
            )
        ):
            continue
        times = _onsets(measure)
        same = [
            n
            for n, t in times.items()
            if t == times[rest] and n is not rest and n.findtext("staff") == a.staff
        ]
        if len(same) != 1:
            continue
        note = same[0]
        voice = note.findtext("voice", "")
        marks = note.findall("notations")
        if marks and not (
            len(marks) == 1
            and len(marks[0]) == 1
            and marks[0][0].tag == "slur"
            and marks[0][0].get("type") == "start"
        ):
            continue
        j = list(measure).index(note)
        run = list(measure)[j - 1 : j + 3]
        if (
            not voice
            or voice == rest.findtext("voice")
            or len(run) != 4
            or (j + 3 < len(measure) and measure[j + 3].find("chord") is not None)
            or not all(
                _beamed_note(n, voice, a.staff, duration, beam)
                for n, beam in zip(run, ("begin", "end", "begin", "end"), strict=True)
            )
        ):
            continue
        b = next((p for p in row if p.note is note), None)
        if (
            b
            and max(abs(a.x - b.x), abs(a.y - b.y)) < 0.7 * unit
            and _shared_head(page, (a.x + b.x) // 2, (a.y + b.y) // 2, unit)
        ):
            _split(measure, rest, run)
            # The performance pass also traverses anchors in document order.
            order = {n: i for i, n in enumerate(measure)}
            indices = [i for i, anchor in enumerate(row) if anchor.measure is measure]
            anchors = sorted((row[i] for i in indices), key=lambda p: order[p.note])
            for i, anchor in zip(indices, anchors, strict=True):
                row[i] = anchor
