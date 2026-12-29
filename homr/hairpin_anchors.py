"""Verify short hairpins and their musical endpoints on a piano system."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.small_hairpins import Wedge
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _shift(item: ET.Element, delta: int) -> None:
    # Keep directions in document order across voice backups. Both offsets
    # are measured from their own MusicXML cursor, never from each other.
    offset = ET.Element("offset", sound="yes")
    offset.text = str(delta)
    item.insert(1, offset)


def _crossing(
    notes: list["Anchor"], times: dict[ET.Element, int], left: int, right: int, unit: float
) -> tuple[int, int] | None:
    starts = [
        a
        for a in notes
        if a.staff == "2"
        and abs(a.x - left) < 1.5 * unit
        and a.note.findtext("beam") == "begin"
        and a.note.find("notations/slur[@type='start']") is not None
    ]
    if len(starts) != 1:
        return None
    start = starts[0]
    onset = times[start.note]
    step = int(start.note.findtext("duration", "0"))
    # At a shared head the fast voice and its sustained unison have
    # opposite stems. Only the former crosses the staff gap.
    if (
        step <= 0
        or start.note.find("pitch") is None
        or not any(
            a.staff == start.staff
            and times[a.note] == onset
            and abs(a.x - start.x) < unit
            and a.note.findtext("stem") == "down"
            and start.note.findtext("stem") == "up"
            and int(a.note.findtext("duration", "0")) > step
            and a.note.findtext("pitch/step") == start.note.findtext("pitch/step")
            and a.note.findtext("pitch/octave") == start.note.findtext("pitch/octave")
            and a.note.findtext("pitch/alter", "0") == start.note.findtext("pitch/alter", "0")
            for a in notes
        )
    ):
        return None
    end = [
        a
        for a in notes
        if a.staff == "1" and abs(a.x - right) < unit and a.note.findtext("beam") == "end"
    ]
    if len(end) != 1:
        return None
    stop = times[end[0].note]
    if stop <= onset or (stop - onset) % step:
        return None
    run = sorted(
        (
            a
            for a in notes
            if onset <= times[a.note] <= stop
            and a.note.findtext("duration") == str(step)
            and a.note.find("beam") is not None
        ),
        key=lambda a: times[a.note],
    )
    if len(run) != (stop - onset) // step + 1 or any(
        times[a.note] + step != times[b.note] for a, b in pairwise(run)
    ):
        return None
    if not any(
        a.staff == "2"
        and b.staff == "1"
        and a.note.findtext("voice") == b.note.findtext("voice")
        and a.note.findtext("beam") in ("begin", "continue")
        and b.note.findtext("beam") in ("continue", "end")
        for a, b in pairwise(run)
    ):
        return None
    return onset, stop


def _align(
    notes: list["Anchor"], times: dict[ET.Element, int], wedges: list[Wedge], unit: float, top: int
) -> None:
    group = [d for d in times if d.find("direction-type/wedge") is not None]
    if len(group) != 2:
        return
    start, stop = group
    wedge = start.find("direction-type/wedge[@type='crescendo']")
    end = stop.find("direction-type/wedge[@type='stop']")
    if wedge is None or end is None or wedge.get("number") != end.get("number"):
        return
    labels = [
        d
        for d in times
        if times[d] == times[start] and d.find("direction-type/dynamics") is not None
    ]
    if len(labels) != 1:
        return
    dynamic = labels[0]
    if any(
        d.get("placement") != "above"
        or d.findtext("staff") != "2"
        or len(d) != 2
        or d[0].tag != "direction-type"
        or len(d[0]) != 1
        or d[1].tag != "staff"
        for d in (start, stop, dynamic)
    ):
        return
    upper = [a.y for a in notes if a.staff == "1"]
    lower = [a.y for a in notes if a.staff == "2"]
    if not upper or not lower:
        return
    for left, right, y, kind in wedges:
        if kind != "crescendo" or not max(upper) < y + top < min(lower):
            continue
        span = _crossing(notes, times, left, right, unit)
        if span is not None and times[start] < span[0] < span[1] < times[stop]:
            _shift(dynamic, span[0] - times[dynamic])
            _shift(start, span[0] - times[start])
            _shift(stop, span[1] - times[stop])
            return


def _short_arm_pair(ink: NDArray, unit: float) -> bool:
    """Check that the two arms are straight and converge at the right."""
    h, w = ink.shape
    if not (3 * unit < w < 4 * unit and 0.8 * unit < h < 1.5 * unit and w > 2.5 * h):
        return False
    t = np.arange(w // 8, w - w // 8)
    upper = ink.argmax(axis=0)[t]
    lower = h - 1 - ink[::-1].argmax(axis=0)[t]
    if np.mean(lower - upper + 1 - ink[:, t].sum(axis=0) > 0.1 * unit) < 0.4:
        return False
    for edge in (upper, -lower):
        line = np.polyfit(t, edge, 1)
        if not (0.08 < line[0] < 0.23) or np.std(edge - np.polyval(line, t)) > 0.06 * unit:
            return False
    return bool(lower[0] - upper[0] > 0.75 * unit and lower[-1] - upper[-1] < 0.5 * unit)


def _before_piano(
    notes: list["Anchor"], times: dict[ET.Element, int], image: NDArray, top: int, unit: float
) -> None:
    piano = [
        d
        for d in times
        if d.find("direction-type/dynamics/p") is not None
        and d.findtext("staff") == "2"
        and d.get("placement") == "below"
    ]
    if len(piano) != 1:
        return
    bass = [a for a in notes if a.staff == "2" and a.note.find("pitch") is not None]
    ends = [
        a for a in bass if times[a.note] == times[piano[0]] and a.note.findtext("beam") == "end"
    ]
    if len(ends) != 1:
        return
    last = ends[0]
    voice = [a for a in bass if a.note.findtext("voice") == last.note.findtext("voice")]
    i = voice.index(last)
    if i < 2:
        return
    a, b = voice[i - 2 : i]
    if a.note.findtext("beam") != "begin" or b.note.findtext("beam") != "continue":
        return
    step = int(last.note.findtext("duration", "0"))
    if (
        step <= 0
        or any(n.note.find("chord") is not None for n in (a, b, last))
        or not a.x < b.x < last.x
        or any(
            times[n.note] + step != times[m.note] or n.note.findtext("duration") != str(step)
            for n, m in ((a, b), (b, last))
        )
    ):
        return
    # A short wedge can resemble an accent. Require it to be well below the
    # beam, at the same height as the adjacent printed piano dynamic.
    x = round(a.x - 3 * unit)
    y = round(max(a.y, b.y, last.y) - top + unit)
    if min(x, y) < 0:
        return
    crop = image[y : y + round(10 * unit), x : round(last.x + 2 * unit)]
    if not crop.size:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((crop < 170).astype(np.uint8))
    for label, (left, dy, w, h, _) in enumerate(stats[1:].tolist(), 1):
        if abs(x + left - a.x) > 2 * unit or abs(x + left + w - b.x) > unit:
            continue
        if not _short_arm_pair(labels[dy : dy + h, left : left + w] == label, unit):
            continue
        if not any(
            0 < px - left - w < unit
            and 1.5 * unit < ph < 3 * unit
            and unit < pw < 3 * unit
            and abs(py + ph / 2 - dy - h / 2) < 0.5 * unit
            for px, py, pw, ph, _ in stats[1:].tolist()
        ):
            continue
        for anchor, kind in ((a, "diminuendo"), (b, "stop")):
            d = ET.Element("direction", placement="below")
            ET.SubElement(ET.SubElement(d, "direction-type"), "wedge", type=kind, number="2")
            ET.SubElement(d, "staff").text = "2"
            anchor.measure.insert(list(anchor.measure).index(anchor.note), d)
        return


def reconcile_hairpins(
    row: list["Anchor"], image: NDArray, top: int, unit: float, wedges: list[Wedge]
) -> None:
    """After direction placement, refine only unambiguous single-measure pairs."""
    if not np.isfinite(unit) or unit < 8 or image.ndim != 2:
        return
    for measure in dict.fromkeys(a.measure for a in row):
        notes = [a for a in row if a.measure is measure]
        times = _times(measure)
        if measure.find("direction/direction-type/wedge") is not None:
            _align(notes, times, wedges, unit, top)
        else:
            _before_piano(notes, times, image, top, unit)
