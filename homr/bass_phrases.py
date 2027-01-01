"""Verify a lower voice's slur across a system break inside a measure."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.phrase_check import _bowed
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _printed(page: NDArray, unit: float, start: "Anchor", last: "Anchor", end: "Anchor") -> bool:
    # Crop just below the outgoing staff to separate the curve from
    # the stem it touches. It must continue beyond the final note.
    x0 = round(start.x - unit)
    y0 = round(start.y + 0.5 * unit)
    left = round(end.x - 6 * unit)
    if min(x0, y0, left) < 0:
        return False
    strip = page[y0 : round(y0 + 7 * unit), x0 : round(last.x + 10 * unit)]
    if not strip.size:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats((strip < 160).astype(np.uint8))
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (
            w > 8 * unit
            and abs(x0 + x - start.x) < 4.5 * unit
            and unit < x0 + x + w - last.x < 9 * unit
            and 0.1 * unit < area / w < 0.5 * unit
            and _bowed(labels[y : y + h, x : x + w] == label, unit)
        ):
            break
    else:
        return False
    # A short, detached continuation hooks up toward the first note of
    # the new line, immediately before the next printed phrase starts.
    strip = page[round(end.y + unit) : round(end.y + 11 * unit), left : round(end.x + 2 * unit)]
    if not strip.size:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats((strip < 160).astype(np.uint8))
    return any(
        1.5 * unit < w < 4.5 * unit
        and 0.4 * unit < h < 1.5 * unit
        and 0 < y < strip.shape[0] - h
        and abs(left + x + w - end.x) < unit
        and 0.1 * unit < area / w < 0.5 * unit
        and _bowed(labels[y : y + h, x : x + w] == label, unit)
        for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1)
    )


def close_bass_phrases(row: list["Anchor"], page: NDArray, unit: float, xml: ET.Element) -> None:
    """Close an orphaned lower arc only where the two voices merge at a line break."""
    if not isfinite(unit) or unit < 8 or page.ndim != 2:
        return
    for measure in dict.fromkeys(a.measure for a in row):
        times = _times(measure)
        bass = [a for a in row if a.measure is measure and a.staff == "2" and a.note in times]
        marked = sorted(
            (a for a in bass if a.note.find("notations/slur[@number='2']") is not None),
            key=lambda a: times[a.note],
        )
        for start, following in pairwise(marked):
            if not all(
                len(a.note.findall("notations/slur")) == 1
                and a.note.find("notations/slur[@type='start']") is not None
                for a in (start, following)
            ):
                continue
            if (
                start.note.findtext("stem") != "down"
                or following.note.findtext("beam") != "continue"
            ):
                continue
            outgoing = [a for a in bass if a.note.findtext("voice") == start.note.findtext("voice")]
            last = max(outgoing, key=lambda a: times[a.note])
            boundary = times[last.note] + int(last.note.findtext("duration", "0"))
            targets = [a for a in bass if times[a.note] == boundary]
            if len(targets) != 1 or last.x - start.x < 8 * unit:
                continue
            end = targets[0]
            if (
                end.note.findtext("voice") != following.note.findtext("voice")
                or end.note.findtext("beam") != "begin"
                or end.note.find("pitch") is None
                or any(
                    end.note.find(tag) is not None
                    for tag in ("tie", "grace", "chord", "notations/slur")
                )
                or boundary + int(end.note.findtext("duration", "0")) != times[following.note]
                or end.y - last.y < 15 * unit
                or start.x - end.x < 8 * unit
                or following.x <= end.x
                or not _printed(page, unit, start, last, end)
            ):
                continue
            # The destination may precede the source in document order
            # after a voice backup. Keep the pair independent of both
            # adjacent phrases, even in readers processing notes in order.
            used = {s.get("number", "1") for s in xml.iter("slur")}
            number = next((str(i) for i in range(3, 17) if str(i) not in used), None)
            mark = start.note.find("notations/slur")
            if number is None or mark is None:
                return
            mark.set("number", number)
            parent = end.note.find("notations")
            if parent is None:
                parent = ET.SubElement(end.note, "notations")
            ET.SubElement(parent, "slur", type="stop", number=number)
