"""Use the printed row to locate a dynamic and its preceding modifier."""

import xml.etree.ElementTree as ET
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr import RapidOCR
from rapidocr.utils.output import RapidOCROutput

from homr.direction_placement import _lines, _times
from homr.dynamic_evidence import _Box, _plain
from homr.transformer.vocabulary import DYNAMICS
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _join_modifiers(
    measure: ET.Element,
    notes: list["Anchor"],
    times: dict[ET.Element, int],
    boxes: list[_Box],
    unit: float,
) -> None:
    """Keep the text and glyph together even when their boxes span several notes."""
    for word in measure.findall("direction"):
        text = word.findtext("direction-type/words")
        if (
            text not in ("meno", "sempre", "più", "piu", "subito", "molto", "poco")
            or [e.tag for e in word] != ["direction-type", "staff"]
            or len(word[0]) != 1
        ):
            continue
        staff = word.findtext("staff")
        xs = [n.x for n in notes if n.staff == staff and times.get(n.note) == times[word]]
        words = [b for b in boxes if b.text == text and any(abs(x - b.left) < 4 * unit for x in xs)]
        if len(words) != 1 or words[0].score < 0.97:
            continue
        printed = words[0]
        symbols = [
            b
            for b in boxes
            if b.text in DYNAMICS
            and abs(b.y - printed.y) < 0.6 * unit
            and abs(b.left - printed.right) < 2 * unit
        ]
        if len(symbols) != 1 or symbols[0].score < 0.97:
            continue
        symbol = symbols[0]
        dynamics = [
            d
            for d in measure.findall("direction")
            if d.findtext("staff") == staff
            and d.get("placement") == word.get("placement")
            and d.find("direction-type/dynamics") is not None
        ]
        if len(dynamics) != 1:
            continue
        dynamic = dynamics[0]
        if (
            times[dynamic] <= times[word]
            or dynamic.attrib != word.attrib
            or not _plain(dynamic, symbol.text)
            or not any(
                n.staff == staff
                and times.get(n.note) == times[dynamic]
                and abs(n.x - symbol.x) < 2 * unit
                for n in notes
            )
        ):
            continue
        # Multiple direction-types share a baseline and a musical onset.
        word.insert(1, dynamic[0])
        measure.remove(dynamic)


def _lower_dynamic(
    image: NDArray, center: int, unit: float, x: int, label: str, reader: RapidOCR
) -> bool:
    """Verify an isolated, joined pair of letters below the bottom staff."""
    # performance imports this pass before it defines the shared glyph reader.
    from homr.performance import confirmed_dynamic  # noqa: PLC0415

    left = max(0, round(x - 6 * unit))
    strip = image[round(center + 2.5 * unit) : round(center + 9 * unit), left : round(x + 6 * unit)]
    if not strip.size:
        return False
    stats = cv2.connectedComponentsWithStats((strip < 160).astype(np.uint8))[2]
    candidates = []
    for sx, sy, w, h, area in stats[1:].tolist():
        pad = max(1, round(h / 12))
        if (
            1.7 * unit < h < 3.2 * unit
            and 1.15 * h < w < 2 * h
            and 0.2 * w * h < area < 0.55 * w * h
            and abs(left + sx + w / 2 - x) < 3 * unit
            and pad <= sx <= strip.shape[1] - w - pad
            and pad <= sy <= strip.shape[0] - h - pad
        ):
            candidates.append(strip[sy - pad : sy + h + pad, sx - pad : sx + w + pad])
    return len(candidates) == 1 and confirmed_dynamic(reader, candidates[0], label)


def place_expressions(
    row: list["Anchor"],
    image: NDArray,
    top: int,
    unit: float,
    result: RapidOCROutput,
    reader: RapidOCR,
) -> None:
    """Resolve split modifiers and missed lower-staff dynamics on the original system."""
    if (
        not isfinite(unit)
        or unit < 8
        or not image.size
        or result.boxes is None
        or result.txts is None
        or result.scores is None
    ):
        return
    boxes = [
        _Box(text, score, *box.min(axis=0).tolist(), *box.max(axis=0).tolist())
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
    ]
    for measure in dict.fromkeys(n.measure for n in row):
        notes = [n for n in row if n.measure is measure]
        times = _times(measure)
        _join_modifiers(measure, notes, times, boxes, unit)
        if {n.staff for n in row} != {"1", "2"}:
            continue
        for d in measure.findall("direction"):
            if d.findtext("staff") != "1" or d.get("placement") != "below":
                continue
            if not (_plain(d, "mf") or _plain(d, "mp")):
                continue
            label = d[0][0][0].tag
            if any(
                other is not d
                and times[other] == times[d]
                and other.find("direction-type/dynamics") is not None
                for other in measure.findall("direction")
            ):
                continue
            xs = {n.x for n in notes if n.staff == "2" and times.get(n.note) == times[d]}
            if len(xs) != 1:
                continue
            x = xs.pop()
            if any(b.text == label and abs(b.x - x) < 4 * unit for b in boxes):
                continue
            expected = median(a.y for a in row if a.staff == "2") - top
            center = _lines((image < 160).mean(axis=1), expected, round(unit))
            if center is not None and _lower_dynamic(image, center, unit, x, label, reader):
                d[1].text = "2"
