"""Use the side of the stem and beam to disambiguate printed articulations."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _replace(note: ET.Element, before: set[str], after: str | None) -> None:
    notes = note.find("notations")
    group = note.find("notations/articulations")
    if group is None:
        if before or not after:
            return
        if notes is None:
            notes = ET.SubElement(note, "notations")
        group = ET.SubElement(notes, "articulations")
    if len(group) != len(before) or {e.tag for e in group if not e.attrib} != before:
        return
    group[:] = [ET.Element(after)] if after else []
    if not len(group) and notes is not None:
        notes.remove(group)
        if not len(notes):
            note.remove(notes)


def _accent(mask: NDArray) -> bool:
    """The two strokes enclose an open gap on the left and meet on the right."""
    h, w = mask.shape
    gap = h - mask.argmax(axis=0) - mask[::-1].argmax(axis=0) - mask.sum(axis=0)
    return bool(
        np.median(gap[w // 10 : w // 4]) > 0.32 * h
        and np.median(gap[3 * w // 4 :]) < 0.08 * h
        and mask[h // 3 : 2 * h // 3, -w // 5 :].any()
    )


def _marks(image: NDArray, top: int, unit: float) -> dict[str, list[tuple[float, float]]]:
    ink = (image < 160).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    marks: dict[str, list[tuple[float, float]]] = {
        "accent": [],
        "tenuto": [],
        "dot": [],
        "up": [],
        "down": [],
    }
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        point = (x + w / 2, top + y + h / 2)
        if 1.8 * unit < w < 3 * unit and 0.75 * unit < h < 1.5 * unit:
            if _accent(labels[y : y + h, x : x + w] == label):
                marks["accent"].append(point)
        elif unit < w < 1.8 * unit and 0.1 * unit < h < 0.35 * unit and area > 0.6 * w * h:
            marks["tenuto"].append(point)
        elif (
            0.3 * unit < min(w, h) <= max(w, h) < 0.7 * unit
            and abs(w - h) < 0.25 * unit
            and area > 0.55 * w * h
        ):
            marks["dot"].append(point)
            # A beam is thicker than a staff line. Check which side of the dot it is on.
            span = round(1.5 * unit)
            left, right = max(0, x - span), x + w + span
            for side, strip in (
                ("down", ink[max(0, y - span) : y, left:right]),
                ("up", ink[y + h : y + h + span, left:right]),
            ):
                # The last stem may put the dot just beyond the end of the beam.
                if (strip.sum(axis=1) > unit).sum() > 0.38 * unit:
                    marks[side].append(point)
    return marks


def _same_pitch(a: "Anchor", b: "Anchor") -> bool:
    return all(
        a.note.findtext("pitch/" + f, "0") == b.note.findtext("pitch/" + f, "0")
        for f in ("step", "octave", "alter")
    )


def _held(notes: list["Anchor"], marks: dict[str, list[tuple[float, float]]], u: float) -> None:
    for i, a in enumerate(notes):
        n = a.note
        if (
            n.findtext("stem") != "up"
            or n.findtext("type") != "half"
            or n.find("dot") is None
            or n.find("tie[@type='start']") is None
        ):
            continue
        accents = [
            x for x, y in marks["accent"] if a.x - u < x < a.x + 3 * u and 0 < a.y - y < 6 * u
        ]
        if len(accents) != 1:
            continue
        if n.find("notations/articulations/accent") is None:
            # At a system break a fingering can push the accent to the right of the stem.
            # A measure split over two systems may already have been joined
            # by the meter-aware page writer. Check the image wrap as well.
            starts_line = i == 0 or (notes[i - 1].x - a.x > 6 * u and a.y - notes[i - 1].y > 6 * u)
            if starts_line and n.find("notations/slur[@type='stop']") is not None:
                _replace(n, set(), "accent")
            continue
        if abs(accents[0] - a.x) > 1.5 * u:
            continue
        if not any(abs(x - a.x) < 1.5 * u and 0 < a.y - y < 6 * u for x, y in marks["tenuto"]):
            _replace(n, {"accent", "tenuto"}, "accent")
        if i:
            prev = notes[i - 1]
            if (
                _same_pitch(prev, a)
                and prev.note.findtext("beam") == "end"
                and prev.note.findtext("stem") == "up"
                and 2 * u < a.x - prev.x < 6 * u
                and not any(
                    abs(x - prev.x) < 1.5 * u and 0 < prev.y - y < 7 * u for x, y in marks["accent"]
                )
            ):
                _replace(prev.note, {"accent"}, None)


def _terminal_digit(image: NDArray, x: int, y: int, u: float) -> bool:
    """A printed 1 has a continuous upright through the staff and a broader foot."""
    radius = round(2 * u)
    if x < radius or y < 0 or y + radius > len(image) or x + radius > image.shape[1]:
        return False
    ink = image[y : y + radius, x - radius : x + radius] < 160
    stems = np.all(ink[round(0.65 * u) : round(1.6 * u)], axis=0)
    for k in np.flatnonzero(stems):
        left, right = k - round(0.5 * u), k + round(0.5 * u)
        if left < 0 or right >= ink.shape[1]:
            continue
        foot = ink[round(1.5 * u) : round(1.8 * u), left:right]
        neck = ink[round(0.9 * u) : round(1.15 * u), left:right]
        if np.max(foot.mean(axis=1)) > 0.7 and neck.mean() < 0.45:
            return True
    return False


def _check_system(row: list["Anchor"], image: NDArray, top: int, unit: float) -> None:
    if not np.isfinite(unit) or unit < 8 or not image.size:
        return
    marks = _marks(image, top, unit)
    voices: dict[tuple[ET.Element, str, str], list[Anchor]] = {}
    for a in row:
        if a.note in a.measure:
            voices.setdefault((a.measure, a.staff, a.note.findtext("voice", "")), []).append(a)
    for notes in voices.values():
        _held(notes, marks, unit)
        last = notes[-1]
        n = last.note
        if (
            n.find("notations/articulations/staccato") is not None
            and [b.text for b in n.findall("beam")] == ["end", "end"]
            and n.find("notations/slur[@type='stop']") is not None
            and n.findtext("notations/technical/fingering[@placement='below']") == "1"
            and not any(
                abs(x - last.x) < 2 * unit and abs(y - last.y) < 6 * unit for x, y in marks["dot"]
            )
            and _terminal_digit(image, last.x, last.y - top, unit)
        ):
            _replace(n, {"staccato"}, None)
        for a, b in pairwise(notes):
            if (
                a.note.find("notations/articulations/tenuto") is not None
                and b.x - a.x > 3 * unit
                and all(
                    v.note.find("pitch") is not None
                    and v.note.find("dot") is not None
                    and v.note.findtext("stem") == "up"
                    and v.note.findtext("type") == "quarter"
                    for v in (a, b)
                )
                and all(
                    any(
                        abs(x - v.x) < 1.5 * unit and 0 < y - v.y < 2 * unit
                        for x, y in marks["tenuto"]
                    )
                    for v in (a, b)
                )
            ):
                _replace(b.note, set(), "tenuto")
            if (
                [v.note.findtext("beam") for v in (a, b)] == ["begin", "end"]
                and all(
                    v.note.find("pitch") is not None
                    and v.note.findtext("stem") == "down"
                    and v.note.findtext("type") == "eighth"
                    and v.note.find("dot") is None
                    for v in (a, b)
                )
                and b.x - a.x > 2 * unit
            ):
                dots = [
                    (x, y)
                    for x, y in marks["down"]
                    if a.x - unit < x < b.x + unit and max(a.y, b.y) < y < min(a.y, b.y) + 5 * unit
                ]
                if (
                    len(dots) == 2
                    and abs(dots[0][1] - dots[1][1]) < unit
                    and all(
                        abs(x - v.x) < unit for (x, _), v in zip(sorted(dots), (a, b), strict=True)
                    )
                ):
                    for v in (a, b):
                        _replace(v.note, set(), "staccato")
    for a in row:
        group = a.note.find("notations/articulations")
        if (
            group is None
            or {e.tag for e in group} != {"staccato", "staccatissimo"}
            or len(group) != 2
            or any(e.attrib for e in group)
            or a.note.findtext("stem") != "down"
            or a.note not in a.measure
        ):
            continue
        times = _times(a.measure)
        shared = [
            b
            for b in row
            if b.measure is a.measure
            and b.staff == a.staff
            and b.note in times
            and times[b.note] == times[a.note]
            and _same_pitch(a, b)
            and b.note.findtext("stem") == "up"
            and b.note.findtext("beam") == "begin"
            and b.note.find("notations/articulations") is None
            and abs(a.x - b.x) < unit
        ]
        if len(shared) == 1 and any(
            abs(x - a.x) < unit < a.y - y < 6 * unit for x, y in marks["up"]
        ):
            _replace(a.note, {"staccato", "staccatissimo"}, None)
            _replace(shared[0].note, set(), "staccato")


def check_stem_articulations(rows: list[list["Anchor"]], page: NDArray) -> None:
    """Recheck stem-side marks after the last fingering pass."""
    from homr.performance import spacing  # noqa: PLC0415

    for row in rows:
        if not row:
            continue
        unit = spacing(page, row)
        if not np.isfinite(unit) or unit < 8:
            continue
        top = max(0, round(min(a.y for a in row) - 8 * unit))
        end = round(max(a.y for a in row) + 8 * unit)
        _check_system(row, page[top:end], top, unit)
