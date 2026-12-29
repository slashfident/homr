"""Anchor an expressive modifier printed directly beneath a hairpin."""

import xml.etree.ElementTree as ET
from math import isfinite
from typing import TYPE_CHECKING

from rapidocr.utils.output import RapidOCROutput

from homr.direction_placement import _times

if TYPE_CHECKING:
    from homr.performance import Anchor


def _agrees(text: str, kind: str) -> bool:
    words = text.casefold().rstrip(".").split()
    if not words or kind not in ("crescendo", "diminuendo"):
        return False
    modifiers = {"molto", "poco", "assai", "più", "meno"}
    if len(words) == 1 and words[0] in modifiers:
        return True
    signs = ("cresc", "crescendo") if kind == "crescendo" else ("dim", "diminuendo")
    return words[-1] in signs and all(w in modifiers for w in words[:-1])


def align_word_wedges(
    row: list["Anchor"],
    unit: float,
    result: RapidOCROutput,
    wedges: list[tuple[int, int, int, str]],
) -> None:
    """Keep the original timing unless the staff or side contradicts the hairpin."""
    if not wedges or not isfinite(unit) or unit <= 0:
        return
    if result.boxes is None or result.txts is None or result.scores is None:
        return
    pairs = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        if score < 0.9:
            continue
        x, y = box.min(axis=0)
        w, h = box.max(axis=0) - box.min(axis=0)
        for left, right, center, kind in wedges:
            if (
                _agrees(text, kind)
                and abs(left - x) <= 2.5 * unit
                and 0.5 * unit < y + h / 2 - center < 3 * unit
                and min(x + w, right) - max(x, left) > 0.5 * min(w, right - left)
            ):
                pairs.append((text.strip(), left, kind))
    for text, left, kind in pairs:
        if sum(name == text or pos == left for name, pos, _ in pairs) != 1:
            continue
        for measure in dict.fromkeys(a.measure for a in row):
            notes = [a for a in row if a.measure is measure]
            _align(measure, notes, text, left, kind, unit)


def _align(
    measure: ET.Element, notes: list["Anchor"], text: str, left: int, kind: str, unit: float
) -> None:
    directions = [
        d
        for d in measure.findall("direction")
        if len(d) == 2 and len(d[0]) == 1 and d.find("staff") is not None
    ]
    words = [d for d in directions if d.findtext("direction-type/words") == text]
    if len(words) != 1:
        return
    word = words[0]
    staff = word.findtext("staff")
    times = _times(measure)
    starts = [
        d
        for d in directions
        if d.findtext("staff") == staff
        and d.find(f"direction-type/wedge[@type='{kind}']") is not None
        and any(
            n.staff == staff and times[n.note] == times[d] and abs(n.x - left) < 2 * unit
            for n in notes
        )
    ]
    if len(starts) != 1:
        return
    start = starts[0]
    side = start.get("placement")
    if side not in ("above", "below"):
        return
    # A reassigned word can still be timed to a note on the opposite staff.
    # Do not disturb a distinct note printed on the intended staff and side.
    if word.get("placement") == side and any(
        n.staff == staff and times[n.note] == times[word] for n in notes
    ):
        return
    if not any(times[n.note] == times[word] and abs(n.x - left) < 3 * unit for n in notes):
        return
    word.set("placement", side)
    measure.remove(word)
    measure.insert(list(measure).index(start), word)
