"""Verify stacked fingerings that OCR grouped with another character."""

import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.fingering_placement import _chords, _pitch
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor

_DIGITS = frozenset("12345")


def _templates(
    ink: NDArray, singles: list[tuple[float, float, str]], unit: float
) -> dict[str, list[NDArray]]:
    """Use isolated digits from this system to identify the printer's glyphs."""
    templates: dict[str, list[NDArray]] = {}
    for x, y, digit in singles:
        left, top = max(0, round(x - unit)), max(0, round(y - 1.4 * unit))
        crop = ink[top : round(y + 1.4 * unit), left : round(x + unit)]
        if not crop.size:
            continue
        _, _, stats, _ = cv2.connectedComponentsWithStats(crop)
        for dx, dy, w, h, _ in stats[1:]:
            if (
                0.95 * unit < h < 1.7 * unit
                and 0.4 * h < w < h
                and abs(left + dx + w / 2 - x) < 0.6 * unit
                and abs(top + dy + h / 2 - y) < 0.6 * unit
                and 0 < dx < dx + w < crop.shape[1]
                and 0 < dy < dy + h < crop.shape[0]
            ):
                templates.setdefault(digit, []).append(crop[dy : dy + h, dx : dx + w])
    return templates


def _read(ink: NDArray, samples: dict[str, list[NDArray]], x: float, y: float, unit: float) -> str:
    crop = ink[
        max(0, round(y - 1.35 * unit)) : round(y + 1.35 * unit),
        max(0, round(x - 1.1 * unit)) : round(x + 1.1 * unit),
    ]
    scores = []
    for digit, glyphs in samples.items():
        best = 0.0
        for glyph in glyphs:
            h, w = glyph.shape
            if h <= crop.shape[0] and w <= crop.shape[1]:
                score = cv2.matchTemplate(crop, glyph, cv2.TM_CCOEFF_NORMED)
                best = max(best, cv2.minMaxLoc(score)[1])
        scores.append((best, digit))
    scores.sort(reverse=True)
    if len(scores) >= 2 and scores[0][0] >= 0.77 and scores[0][0] - scores[1][0] >= 0.1:
        return scores[0][1]
    return ""


def _distribute(high: "Anchor", low: "Anchor", side: str, pair: str, recover: bool) -> None:
    path = f"notations/technical/fingering[@placement='{side}']"
    first, second = high.note.findall(path), low.note.findall(path)
    if first and second:
        return
    fingers = first or second
    if len(fingers) != 2 and not (recover and len(fingers) == 1):
        return
    if any(f.get("substitution") == "yes" or f.get("alternate") == "yes" for f in fingers):
        return
    by_value = {f.text: f for f in fingers}
    if len(by_value) != len(fingers) or not set(by_value).issubset(pair):
        return
    source = (high if first else low).note.find("notations/technical")
    if source is None or any(f not in source for f in fingers):
        return
    for existing in fingers:
        source.remove(existing)
    for target, digit in zip((high, low), pair, strict=True):
        finger = by_value.get(digit)
        if finger is None:
            finger = ET.Element("fingering", placement=side)
            finger.text = digit
        notations = target.note.find("notations")
        if notations is None:
            notations = ET.SubElement(target.note, "notations")
        dest = notations.find("technical")
        if dest is None:
            dest = ET.SubElement(notations, "technical")
        dest.append(finger)


def place_chord_digits(
    row: list["Anchor"], image: NDArray, top: int, unit: float, result: RapidOCROutput
) -> None:
    """Confirm both glyphs before moving digits or restoring one obscured by a curve."""
    if result.boxes is None or result.txts is None or result.scores is None or unit < 8:
        return
    groups = [
        g
        for g in _chords(row)
        if len(g) == 2 and any(a.note.find("notations/technical/fingering") is not None for a in g)
    ]
    if not groups:
        return
    singles = []
    stacks = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        x, y = map(float, box.mean(axis=0))
        w, h = np.ptp(box, axis=0)
        if text in _DIGITS and score >= 0.98:
            singles.append((x, y, text))
        elif (
            len(text) == 2
            and text[0] in _DIGITS
            and score >= 0.5
            and 2.8 * unit < h < 5 * unit
            and h > 1.45 * w
        ):
            stacks.append((x, y - h / 4, y + h / 4, text, True))
    # A horizontal OCR run can absorb the upper digit of a vertical pair.
    # In that case only redistribute digits that have already been found.
    stacks.extend((x, y - 2 * unit, y, text, False) for x, y, text in singles)
    ink = (image < 160).astype(np.uint8)
    samples = _templates(ink, singles, unit)
    for group in groups:
        high, low = sorted(group, key=lambda a: _pitch(a.note), reverse=True)
        if _pitch(high.note) == _pitch(low.note):
            continue
        for x, y1, y2, text, recover in stacks:
            if max(abs(x - high.x), abs(x - low.x)) > 1.55 * unit or y1 < 0:
                continue
            if high.y - 7 * unit < top + y1 < top + y2 < high.y:
                side = "above"
            elif low.y < top + y1 < top + y2 < low.y + 7 * unit:
                side = "below"
            else:
                continue
            pair = _read(ink, samples, x, y1, unit) + _read(ink, samples, x, y2, unit)
            if len(set(pair)) != 2:
                continue
            if recover:
                if pair[0] != text[0] or (text[1] in _DIGITS and pair != text):
                    continue
            elif pair[1] != text:
                continue
            _distribute(high, low, side, pair, recover)
