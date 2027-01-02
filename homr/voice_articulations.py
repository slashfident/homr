"""Resolve ambiguous articulation marks on simultaneous voices of one staff."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.digit_check import _heads
from homr.direction_placement import _times
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


@dataclass(frozen=True)
class _Stem:
    x: int
    y: int
    tip: int
    down: bool


@dataclass(frozen=True)
class _Mark:
    kind: str
    x: float
    y: float


def _marks(ink: NDArray, unit: float) -> list[_Mark]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    marks = []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        cx, cy = x + w / 2, y + h / 2
        if (
            0.26 * unit < min(w, h) <= max(w, h) < 0.65 * unit
            and area > 0.55 * w * h
            and min(w, h) > 0.67 * max(w, h)
        ):
            marks.append(_Mark("staccato", cx, cy))
        elif unit < w < 1.8 * unit and 0.12 * unit < h < 0.44 * unit and area > 0.65 * w * h:
            marks.append(_Mark("tenuto", cx, cy))
        elif (
            0.9 * unit < h < 1.7 * unit
            and 0.4 * h < w < 0.95 * h
            and 0.25 * w * h < area < 0.8 * w * h
        ):
            marks.append(_Mark("digit-top", cx, y))
        elif 1.8 * unit < w < 3 * unit and 0.65 * unit < h < 1.55 * unit:
            mask = labels[y : y + h, x : x + w] == label
            # The accent's two arms reach the left corners, leaving a gap
            # in between, and converge near the middle of the right edge.
            left = mask[:, : w // 4]
            right = mask[:, -w // 6 :]
            if (
                0.2 * w * h < area < 0.58 * w * h
                and left[: h // 4].any()
                and left[-h // 4 :].any()
                and not left[2 * h // 5 : 3 * h // 5].any()
                and right[h // 3 : 2 * h // 3].any()
                and not right[: h // 4].any()
                and not right[-(h // 5) :].any()
            ):
                marks.append(_Mark("accent", cx, cy))
            # A half rest on a short ledger has a thick central block
            # and a wide baseline. It is not a second articulation.
            elif (
                mask[:, w // 3 : 2 * w // 3].mean() > 0.85
                and mask[: h // 2, : w // 8].mean() < 0.1
                and mask[: h // 2, -w // 8 :].mean() < 0.1
                and mask[h // 2 :].mean(axis=1).max() > 0.85
            ):
                marks.append(_Mark("half-rest", cx, cy))
    return marks


def _stems(image: NDArray, ink: NDArray, unit: float) -> list[_Stem]:
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((round(2 * unit), 1), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(vertical)
    heads = _heads(image, 0, unit)
    stems = []
    for x, y, w, h, _ in stats[1:].tolist():
        if w > 0.45 * unit or not 1.95 * unit < h < 8 * unit:
            continue
        for down in (True, False):
            end, tip = (y, y + h) if down else (y + h, y)
            for hx, hy in heads:
                offset = (hx - x - w / 2) * (1 if down else -1)
                # An eighth flag can touch the opposite stem and extend its projection.
                extension = (hy - end) * (1 if down else -1)
                if (
                    0.22 * unit < offset < 0.8 * unit
                    and -unit < extension < 2.5 * unit
                    and 2.25 * unit < abs(hy - tip) < 5.6 * unit
                ):
                    stems.append(_Stem(hx, hy, tip, down))
    return stems


def _find(a: "Anchor", stems: list[_Stem], top: int, unit: float) -> _Stem | None:
    down = a.note.findtext("stem") == "down"
    matches = [
        s
        for s in stems
        if s.down == down
        and abs(s.x - a.x) < 1.55 * unit
        and min(s.tip, s.y) - 3 * unit < a.y - top < max(s.tip, s.y) + 3 * unit
    ]
    return min(matches, key=lambda s: abs(s.x - a.x) + 0.2 * abs(s.y - a.y + top), default=None)


def _near(stem: _Stem, marks: list[_Mark], unit: float) -> set[str]:
    return {
        m.kind
        for m in marks
        if m.kind not in ("digit-top", "half-rest")
        and abs(m.x - stem.x) < 0.8 * unit
        and 0.1 * unit < (m.y - stem.tip) * (1 if stem.down else -1) < 1.9 * unit
        # A detached serif inside a fingering can look just like a dot.
        and not (
            m.kind == "staccato"
            and any(
                d.kind == "digit-top"
                and abs(d.x - m.x) < 0.55 * unit
                and 0 <= m.y - d.y < 1.5 * unit
                for d in marks
            )
        )
    }


def _remove(note: ET.Element, kind: str, group: str = "articulations") -> None:
    notes = note.find("notations")
    if notes is None:
        return
    container = notes.find(group)
    if container is None:
        return
    mark = container.find(kind)
    if mark is not None:
        container.remove(mark)
    if not len(container):
        notes.remove(container)
    if not len(notes):
        note.remove(notes)


def _add(note: ET.Element, kind: str, side: str) -> None:
    notes = note.find("notations")
    if notes is None:
        notes = ET.SubElement(note, "notations")
    arts = notes.find("articulations")
    if arts is None:
        arts = ET.SubElement(notes, "articulations")
    if arts.find(kind) is None:
        ET.SubElement(arts, kind, placement=side)


def _same_pitch(a: ET.Element, b: ET.Element) -> bool:
    return all(
        a.findtext("pitch/" + tag) == b.findtext("pitch/" + tag)
        for tag in ("step", "alter", "octave")
    )


def _opposed(up: ET.Element, down: ET.Element, above: set[str], below: set[str]) -> None:
    # Restrict additions to shared heads where two independent beams or
    # flags make the decoder especially likely to drop the lower marking.
    if _same_pitch(up, down) and up.find("beam") is not None and down.find("beam") is None:
        if (
            len(below) == 1
            and below <= {"staccato", "accent"}
            and down.find("notations/articulations") is None
        ):
            _add(down, next(iter(below)), "below")
        return
    if "accent" in above and up.find("notations/ornaments/inverted-turn") is not None:
        _remove(up, "inverted-turn", "ornaments")
        _add(up, "accent", "above")
    for kind in ("accent", "tenuto"):
        if (kind in above) == (kind in below):
            continue
        source, target, place = (down, up, "above") if kind in above else (up, down, "below")
        if (
            source.find("notations/articulations/" + kind) is not None
            and target.find("notations/articulations/" + kind) is None
        ):
            _remove(source, kind)
            _add(target, kind, place)


def _rest_conflict(
    note: ET.Element, rest: ET.Element, stem: _Stem, marks: list[_Mark], unit: float
) -> bool:
    if note.find("notations/articulations/staccato") is None:
        return False
    if not stem.down and rest.findtext("type") == "half" and rest.find("dot") is not None:
        if _near(stem, marks, unit) == {"staccato"} and any(
            m.kind == "half-rest"
            and abs(m.x - stem.x) < unit
            and unit < m.y - stem.y < 3 * unit
            and any(
                d.kind == "staccato"
                and 1.25 * unit < d.x - m.x < 2.1 * unit
                and abs(d.y - m.y) < 0.45 * unit
                for d in marks
            )
            for m in marks
        ):
            _remove(note, "tenuto")
    # Flag candidates only. A single silent voice is insufficient evidence
    # to delete a staccato. Require a repeated pitch across the beam break.
    return (
        stem.down
        and note.findtext("type") == "eighth"
        and note.find("notations/technical/fingering[@placement='below']") is not None
        and any(
            m.kind == "digit-top" and abs(m.x - stem.x) < unit and 0 <= m.y - stem.tip < 0.5 * unit
            for m in marks
        )
        and not any(
            m.kind == "staccato"
            and abs(m.x - stem.x) < unit
            and stem.y - 4 * unit < m.y < stem.tip + 2 * unit
            for m in marks
        )
    )


def check_voice_articulations(row: list["Anchor"], image: NDArray, top: int, unit: float) -> None:
    """Check stem-end markings only at simultaneous attacks in different voices."""
    if not np.isfinite(unit) or unit < 8 or not image.size:
        return
    ink = (image < 160).astype(np.uint8)
    marks = _marks(ink, unit)
    stems = _stems(image, ink, unit)
    by_note = {a.note: a for a in row}
    for measure in dict.fromkeys(a.measure for a in row):
        times = _times(measure)
        groups: dict[tuple[str, int], list[Anchor]] = {}
        for n in measure.findall("note"):
            if n in by_note and n.find("grace") is None:
                a = by_note[n]
                groups.setdefault((a.staff, times[n]), []).append(a)
        candidates = []
        for pair in groups.values():
            if len(pair) != 2:
                continue
            a, b = pair
            if a.note.findtext("voice") == b.note.findtext("voice"):
                continue
            if a.note.find("rest") is not None:
                a, b = b, a
            if a.note.find("pitch") is None or a.note.find("stem") is None:
                continue
            first = _find(a, stems, top, unit)
            if first is None:
                continue
            if b.note.find("rest") is not None:
                if _rest_conflict(a.note, b.note, first, marks, unit):
                    candidates.append(a.note)
                continue
            second = _find(b, stems, top, unit)
            if second is None or first.down == second.down or abs(first.x - second.x) > 1.3 * unit:
                continue
            if first.down:
                first, second = second, first
                a, b = b, a
            if _same_pitch(a.note, b.note) and abs(first.y - second.y) > 0.4 * unit:
                continue
            _opposed(a.note, b.note, _near(first, marks, unit), _near(second, marks, unit))
        for left, right in zip(candidates, candidates[1:], strict=False):
            if (
                left.findtext("beam") == "end"
                and right.findtext("beam") == "begin"
                and left.findtext("voice") == right.findtext("voice")
                and _same_pitch(left, right)
                and times[left] + int(left.findtext("duration", "0")) == times[right]
            ):
                _remove(left, "staccato")
                _remove(right, "staccato")
