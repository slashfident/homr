"""Follow a printed hairpin past a voice transfer to the lower staff."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING

from homr.digit_check import _heads, _pitch
from homr.direction_placement import _times
from homr.small_hairpins import Wedge
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _under_tip(
    lower: list["Anchor"], image: NDArray, top: int, right: int, unit: float
) -> "Anchor | None":
    # Decoder positions can land on the preceding note or its accidental.
    # Match the entire figure to printed heads in order, even after a clef change.
    pad = round(3 * unit)
    left = max(0, min(a.x for a in lower) - pad)
    y = max(0, min(a.y for a in lower) - top - pad)
    patch = image[y : max(a.y for a in lower) - top + pad, left : max(a.x for a in lower) + pad]
    if not patch.size:
        return None
    heads = sorted(_heads(patch, top + y, unit))
    if len(heads) != len(lower):
        return None
    heights = []
    covered = []
    for (x, cy), anchor in zip(heads, lower, strict=True):
        if (
            abs(left + x - anchor.x) > 2.5 * unit
            or anchor.note.findtext("pitch/step") not in tuple("CDEFGAB")
            or not anchor.note.findtext("pitch/octave", "").isdecimal()
        ):
            return None
        heights.append(2 * cy / unit + _pitch(anchor))
        if left + x <= right + 0.5 * unit:
            covered.append(anchor)
    if max(heights) - min(heights) > 0.65 or len(covered) < 2:
        return None
    if right - left - heads[len(covered) - 1][0] > 2.5 * unit:
        return None
    return covered[-1]


def _transfer(
    notes: list["Anchor"], times: dict[ET.Element, int], start: int, stop: int, y: int
) -> list["Anchor"]:
    """Require one continuous beamed phrase with a matching cross-staff slur."""
    starts = [
        (a, s.get("number"))
        for a in notes
        if times[a.note] == start and a.staff == "1" and a.note.findtext("beam") == "begin"
        for s in a.note.findall("notations/slur[@type='start']")
    ]
    if len(starts) != 1:
        return []
    first, number = starts[0]
    ends = [
        a
        for a in notes
        if a.staff == "2"
        and times[a.note] > stop
        and a.note.findtext("beam") == "end"
        and any(s.get("number") == number for s in a.note.findall("notations/slur[@type='stop']"))
    ]
    if len(ends) != 1:
        return []
    step = int(first.note.findtext("duration", "0"))
    run = sorted(
        (
            a
            for a in notes
            if start <= times[a.note] <= times[ends[0].note]
            and a.note.findtext("duration") == str(step)
            and a.note.find("beam") is not None
        ),
        key=lambda a: times[a.note],
    )
    if (
        step <= 0
        or len(run) < 4
        or run[0] is not first
        or run[-1] is not ends[0]
        or any(times[a.note] + step != times[b.note] for a, b in pairwise(run))
        or any(
            a.note.find("chord") is not None
            or a.staff not in ("1", "2")
            or a.y == y
            or (a.staff == "1") != (a.y < y)
            for a in run
        )
        or sum(a.staff != b.staff for a, b in pairwise(run)) != 1
    ):
        return []
    upper = [a for a in run if a.staff == "1"]
    lower = [a for a in run if a.staff == "2"]
    # The original stop is on the last upper note of a beam that
    # continues onto the lower staff in the same voice.
    if (
        times[upper[-1].note] != stop
        or upper[-1].note.findtext("beam") != "continue"
        or lower[0].note.findtext("beam") not in ("continue", "end")
        or not upper[-1].note.findtext("voice")
        or upper[-1].note.findtext("voice") != lower[0].note.findtext("voice")
    ):
        return []
    return lower


def extend_transfer_wedges(
    row: list["Anchor"], image: NDArray, top: int, unit: float, wedges: list[Wedge]
) -> None:
    """Retain the original staff, side and XML order. Change only the stop time."""
    if not wedges or not isfinite(unit) or unit < 8 or image.ndim != 2:
        return
    for measure in dict.fromkeys(a.measure for a in row):
        times = _times(measure)
        marks = [(d, w) for d in times for w in d.findall("direction-type/wedge")]
        for (start, a), (stop, b) in pairwise(marks):
            if (
                a.get("type") != "diminuendo"
                or b.get("type") != "stop"
                or a.get("number") != b.get("number")
                or times[start] >= times[stop]
                or any(
                    d.get("placement") != "below"
                    or d.findtext("staff") != "1"
                    or len(d) != 2
                    or d[0].tag != "direction-type"
                    or len(d[0]) != 1
                    or d[1].tag != "staff"
                    for d in (start, stop)
                )
            ):
                continue
            notes = [n for n in row if n.measure is measure]
            matches = [
                (right, y)
                for left, right, y, kind in wedges
                if kind == a.get("type")
                and any(
                    n.staff == "1"
                    and times[n.note] == times[start]
                    and abs(n.x - left) < 2 * unit
                    and n.y < top + y
                    for n in notes
                )
            ]
            if len(matches) != 1:
                continue
            right, y = matches[0]
            lower = _transfer(notes, times, times[start], times[stop], y + top)
            if not lower:
                continue
            target = _under_tip(lower, image, top, right, unit)
            if target is None or any(
                times[stop] < times[d] <= times[target.note] for d, _ in marks
            ):
                continue
            offset = ET.Element("offset", sound="yes")
            offset.text = str(times[target.note] - times[stop])
            stop.insert(1, offset)
