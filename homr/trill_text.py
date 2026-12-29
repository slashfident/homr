"""Reconcile ambiguous transformer trills with independently read text."""

from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _alternatives(
    x: int, y: int, unit: float, result: RapidOCROutput
) -> list[tuple[float, float, float, float]]:
    """Only trust a single piano digit or a printed tenuto instruction."""
    if result.boxes is None or result.txts is None or result.scores is None:
        return []
    boxes = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        left, upper = box.min(axis=0)
        right, lower = box.max(axis=0)
        dx = (left + right) / 2 - x
        dy = (upper + lower) / 2 - y
        if abs(dx) > 3 * unit or not -8 * unit < dy < 2 * unit:
            continue
        if text.strip().lower().rstrip(".") in {"tr", "fr", "trill", "trillo"}:
            return []
        if score < 0.99 or not -5 * unit < dy < -0.5 * unit:
            continue
        if text == "ten." and left < x < right and 3 * unit < right - left < 8 * unit:
            boxes.append((left, upper, right, lower))
        elif (
            text in ("1", "2", "3", "4", "5")
            and abs(dx) < 0.65 * unit
            and right - left < 2.2 * unit
        ):
            boxes.append((left, upper, right, lower))
    return boxes


def _explained(
    image: NDArray,
    x: int,
    y: int,
    unit: float,
    boxes: list[tuple[float, float, float, float]],
) -> bool:
    """Retain the trill if there is another printed mark above this note."""
    left, right = round(x - 2 * unit), round(x + 2 * unit)
    top, bottom = max(0, round(y - 8 * unit)), round(y + 2 * unit)
    if left < 0 or y < 6 * unit or right > image.shape[1] or bottom > image.shape[0]:
        return False
    ink = (image[top:bottom, left:right] < 170).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    matched = 0
    for bx, by, w, h, area in stats[1:].tolist():
        if area < 0.07 * unit * unit:
            continue
        if by + h == bottom - top and by + top >= y - 2.5 * unit:
            # Staff, stem or flag continuing into the music below the annotation.
            continue
        if not any(
            x1 <= bx + left and bx + left + w <= x2 and y1 <= by + top and by + top + h <= y2
            for x1, y1, x2, y2 in boxes
        ):
            return False
        if 0.7 * unit < h < 2 * unit and 0.3 * unit < w < 1.6 * unit:
            matched += 1
    # A word needs multiple visible letters. Stacked digits need one each.
    required = sum(2 if x2 - x1 > 3 * unit else 1 for x1, _, x2, _ in boxes)
    return matched >= required


def check_trills(
    row: list["Anchor"], image: NDArray, top: int, unit: float, result: RapidOCROutput
) -> None:
    """Remove a bare trill only if text accounts for all isolated ink above its note."""
    if not np.isfinite(unit) or unit < 6:
        return
    for anchor in row:
        notations = anchor.note.find("notations")
        if notations is None:
            continue
        ornaments = notations.find("ornaments")
        if (
            ornaments is None
            or len(ornaments) != 1
            or ornaments[0].tag != "trill-mark"
            or ornaments[0].attrib
        ):
            continue
        x, y = anchor.x, anchor.y - top
        boxes = _alternatives(x, y, unit, result)
        if boxes and _explained(image, x, y, unit, boxes):
            notations.remove(ornaments)
            if len(notations) == 0:
                anchor.note.remove(notations)
