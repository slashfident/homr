"""Reconcile competing dynamics with the printed phrase or fingering at that beat."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.direction_placement import _times
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


@dataclass(frozen=True)
class _Box:
    text: str
    score: float
    left: float
    top: float
    right: float
    bottom: float

    @property
    def x(self) -> float:
        return (self.left + self.right) / 2

    @property
    def y(self) -> float:
        return (self.top + self.bottom) / 2


def _plain(direction: ET.Element, symbol: str) -> bool:
    return (
        [e.tag for e in direction] == ["direction-type", "staff"]
        and len(direction[0]) == 1
        and direction[0][0].tag == "dynamics"
        and [s.tag for s in direction[0][0]] == [symbol]
    )


def _conflicting_compound(
    extra: ET.Element,
    plain: ET.Element,
    words: set[str],
    boxes: list[_Box],
    anchors: list["Anchor"],
    top: int,
    unit: float,
) -> bool:
    """Keep the plain dynamic and its printed word over a conflicting compound."""
    if [e.tag for e in extra] != ["direction-type", "staff"] or len(extra[0]) != 1:
        return False
    dynamics = extra[0][0]
    if len(dynamics) != 2 or dynamics[1].tag != "other-dynamics" or not dynamics[1].text:
        return False
    symbol, guessed = dynamics[0].tag, dynamics[1].text
    if symbol not in ("p", "f") or not _plain(plain, symbol) or guessed in words:
        return False
    if any(guessed in box.text for box in boxes):
        return False
    phrases = {f"{symbol} {word}" for word in words if word}
    return any(
        box.score >= 0.97
        and box.text in phrases
        and any(
            abs(box.left - a.x) < 2 * unit and 0 < top + box.y - a.y < 8 * unit for a in anchors
        )
        for box in boxes
    )


def _phrase_duplicate(
    boxes: list[_Box], words: set[str], xs: list[int], ends: list[int], unit: float
) -> bool:
    # A model prediction centered on a word and an OCR prediction on its
    # trailing forte refer to one marking when the text spans both positions.
    for word in boxes:
        if (
            word.text not in words
            or word.text not in ("sempre", "meno", "più")
            or word.score < 0.97
        ):
            continue
        if not any(word.left < x < word.right for x in xs):
            continue
        symbols = [
            b
            for b in boxes
            if b.text == "f"
            and abs(b.y - word.y) < unit
            and word.left - 4 * unit < b.x < word.right + 3 * unit
        ]
        if len(symbols) == 1:
            f = symbols[0]
            if (
                f.score >= 0.97
                and abs(f.left - word.right) < 2 * unit
                and min(abs(x - f.x) for x in xs) > 4 * unit
                and min(abs(x - f.x) for x in ends) < 2 * unit
            ):
                return True
    return False


def _only_fingering(
    boxes: list[_Box],
    image: NDArray,
    top: int,
    unit: float,
    piano: list["Anchor"],
    forte: list["Anchor"],
) -> bool:
    # An isolated 4 at the predicted forte onset can resemble an italic f.
    # Require the preceding piano to establish the dynamic's printed band.
    digits = [
        b
        for b in boxes
        if b.text == "4"
        and b.score >= 0.98
        and any(
            abs(a.x - b.x) < unit
            and 0 < top + b.y - a.y < 5 * unit
            and a.note.findtext("notations/technical/fingering[@placement='below']") == "4"
            for a in forte
        )
    ]
    if len(digits) != 1:
        return False
    digit = digits[0]
    marks = [
        b
        for b in boxes
        if re.fullmatch(r"[pP][1-5]?", b.text)
        and b.score > 0.75
        and abs(b.y - digit.y) < 2 * unit
        and b.x < digit.x
        and any(abs(a.x - b.x) < 3 * unit and a.y < top + b.y for a in piano)
    ]
    if len(marks) != 1 or any(b.text == "f" and abs(b.x - digit.x) < 6 * unit for b in boxes):
        return False
    left, right = round(digit.x - 4 * unit), round(digit.x + 4 * unit)
    upper = round(min(digit.top, marks[0].top))
    lower = round(max(digit.bottom, marks[0].bottom))
    if left < 0 or right > image.shape[1] or lower - upper < 3 * unit:
        return False
    ink = (image[upper:lower, left:right] < 160).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(ink)[2]
    if len(stats) != 2:
        return False
    x, y, w, h, _ = stats[1]
    return bool(
        0 < y < lower - upper - h
        and 1.1 * unit < h < 1.7 * unit
        and abs(left + x + w / 2 - digit.x) < 0.5 * unit
        and abs(upper + y + h / 2 - digit.y) < 0.5 * unit
    )


def reconcile_dynamic_evidence(
    row: list["Anchor"], image: NDArray, top: int, unit: float, result: RapidOCROutput
) -> None:
    """Remove only conflicting plain dynamics corroborated by the printed system."""
    if (
        result.boxes is None
        or result.txts is None
        or result.scores is None
        or not isfinite(unit)
        or unit < 8
        or not image.size
    ):
        return
    boxes = [
        _Box(text, score, *box.min(axis=0).tolist(), *box.max(axis=0).tolist())
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
    ]
    for measure in dict.fromkeys(a.measure for a in row):
        times = _times(measure)
        for staff in {a.staff for a in row if a.measure is measure}:
            ds = [
                d
                for d in measure.findall("direction")
                if d.get("placement") == "below"
                and d.findtext("staff") == staff
                and d.find("direction-type/dynamics") is not None
            ]
            if len(ds) != 2:
                continue
            first, last = sorted(ds, key=times.__getitem__)
            notes = [a for a in row if a.measure is measure and a.staff == staff]
            before = [a for a in notes if times.get(a.note) == times[first]]
            after = [a for a in notes if times.get(a.note) == times[last]]
            if not before or not after:
                continue
            xs, ends = [a.x for a in before], [a.x for a in after]
            words = {
                d.findtext("direction-type/words", "")
                for d in measure.findall("direction")
                if d.get("placement") == "below"
                and d.findtext("staff") == staff
                and times[d] <= times[first]
                and (times[first] != times[last] or times[d] == times[first])
            }
            if times[first] == times[last]:
                for extra, plain in ((first, last), (last, first)):
                    if _conflicting_compound(extra, plain, words, boxes, before, top, unit):
                        measure.remove(extra)
            elif (
                _plain(first, "f")
                and _plain(last, "f")
                and _phrase_duplicate(boxes, words, xs, ends, unit)
            ):
                measure.remove(first)
            elif (
                _plain(first, "p")
                and _plain(last, "f")
                and _only_fingering(boxes, image, top, unit, before, after)
            ):
                measure.remove(last)
