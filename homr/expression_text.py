"""Verify small dynamics, joined expressive words and directions across system breaks."""

import re
from itertools import pairwise
from statistics import median
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr import RapidOCR
from rapidocr.ch_ppocr_rec.typings import TextRecOutput

from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def rejoin_wrapped_rows(rows: list[list["Anchor"]]) -> None:
    """Keep both halves of a measure in their printed systems for OCR only."""
    for previous, current in pairwise(rows):
        if not current or {a.staff for a in previous} != {"1", "2"}:
            continue
        first = current[0].measure
        if {a.staff for a in current if a.measure is not first} != {"1", "2"}:
            continue
        centers = {s: median(a.y for a in previous if a.staff == s) for s in ("1", "2")}
        gap = centers["2"] - centers["1"]
        if gap <= 0:
            continue
        # A continuation has notes at the right of the previous row and
        # at the left of the current row on both staves. Never split the XML.
        wrapped = [a for a in current if a.measure is first]
        if any(a.staff not in centers for a in wrapped):
            continue
        tail = [a for a in wrapped if abs(a.y - centers[a.staff]) < gap / 2]
        head = [a for a in wrapped if a not in tail]
        if {a.staff for a in tail} != {"1", "2"} or {a.staff for a in head} != {"1", "2"}:
            continue
        if min(a.x for a in tail) <= max(a.x for a in previous + head):
            continue
        if min(a.y for a in head) <= max(a.y for a in previous + tail):
            continue
        previous.extend(tail)
        current[:] = [a for a in current if a not in tail]


def _read(reader: RapidOCR, crop: NDArray) -> tuple[str, float]:
    result = reader(crop, use_det=False, use_cls=False)
    if isinstance(result, TextRecOutput) and result.txts and result.scores:
        return result.txts[0], float(result.scores[0])
    return "", 0.0


def refine_expression(
    text: str,
    score: float,
    crop: NDArray,
    unit: float,
    reader: RapidOCR,
    cyrillic: RapidOCR | None,
) -> tuple[str, float, float]:
    """Return a verified reading, its confidence and any glyph centering correction."""
    original = text, score, 0.0
    if not crop.size or unit < 8:
        return original
    if text == "()" and cyrillic is not None and crop.shape[1] > 3 * crop.shape[0]:
        word, confidence = _read(cyrillic, crop)
        if confidence >= 0.95 and re.fullmatch(r"\([А-яЁё]{3,}(?: [А-яЁё]+)*\)", word):
            return word, confidence, 0.0
    if re.fullmatch(r"(?:mf|mp|ff|pp|p|f)r[a-z]{2,9}to", text):
        # A narrow gap after a dynamic may disappear in line recognition.
        word, confidence = (text, score) if score >= 0.95 else _read(reader, crop)
        match = re.fullmatch(r"(mf|mp|ff|pp|p|f)(risoluto)", word)
        if match and confidence >= 0.95:
            # The prefix parser assumes a one-space dynamic. Center that
            # interval on the actual f to keep the direction on its beat.
            shift = 0.0
            if match[1] == "f":
                stats = cv2.connectedComponentsWithStats((crop < 160).astype(np.uint8))[2]
                for left, _, width, height, _ in stats[1:]:
                    if left < unit and 1.5 * unit < height < 3.5 * unit and width < height:
                        shift = float(left + (width - unit) / 2)
                        break
            return f"{match[1]} {match[2]}", confidence, shift
    if not (text == "P" and score >= 0.90 or text == "mf" and 0.75 < score < 0.90):
        return original
    x, y, w, h = cv2.boundingRect((crop < 160).astype(np.uint8))
    if not 0.9 * unit < h < 1.6 * unit:
        return original
    glyph = crop[y : y + h, x : x + w]
    if text == "mf" and 1.2 * h < w < 2 * h:
        enlarged = cv2.resize(glyph, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        label, confidence = _read(reader, enlarged)
        if label == text and confidence >= 0.97:
            return label, confidence, 0.0
    if text == "P" and 0.7 * h < w < 1.2 * h:
        # Require a visibly sloped stem rather than an upright letter.
        edge = (glyph < 160).argmax(axis=1)
        if np.median(edge[: h // 5]) - np.median(edge[-h // 5 :]) < 0.1 * h:
            return original
        label, confidence = _read(reader, glyph)
        if label in ("p", "P") and confidence >= 0.97:
            return "p", confidence, x + (w - crop.shape[1]) / 2
    return original
