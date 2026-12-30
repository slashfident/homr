"""Verify section labels made of a Roman numeral, letter and raised index."""

import re
import xml.etree.ElementTree as ET
from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.fermata_check import _upright
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _index(glyph: NDArray) -> str:
    """Distinguish a straight upright from the open curve above a 2's foot."""
    h, w = glyph.shape
    crest = glyph[h // 5 : h // 2]
    split = crest[:, : w // 3].any(axis=1) & crest[:, 2 * w // 3 :].any(axis=1) & ~crest[:, w // 2]
    if w >= 0.75 * h and split.sum() >= 0.1 * h and np.any(glyph[2 * h // 3 :].mean(axis=1) >= 0.7):
        return "²"
    if 0.35 * h < w < 0.8 * h and np.any(glyph.mean(axis=0) > 0.85) and not split.any():
        return "¹"
    return ""


def _confirm(ink: NDArray, count: int, unit: float) -> tuple[float, float, str] | None:
    """Require the printed initials, then check for one smaller raised glyph."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    capitals = sorted(
        (int(x), int(y), int(w), int(h), i)
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
        if 1.65 * unit < h < 2.8 * unit
        and 0.32 * h < w < 1.3 * h
        and 0.2 * w * h < area < 0.85 * w * h
    )
    if len(capitals) != count + 1:
        return None
    x, y, w, h, _ = capitals[-1]
    if w < 0.7 * h:
        return None
    for j, (cx, cy, cw, ch, label) in enumerate(capitals[:-1]):
        if (
            abs(cy - y) > 0.15 * h
            or abs(ch - h) > 0.15 * h
            or not 0.35 * ch < cw < 0.7 * ch
            or not -0.1 * h < capitals[j + 1][0] - cx - cw < 0.4 * h
        ):
            return None
        stem = labels[cy : cy + ch, cx : cx + cw] == label
        if stem.mean(axis=0).max() < 0.85:
            return None
    indices = [
        (dx + dw, _index(labels[dy : dy + dh, dx : dx + dw] == label))
        for label, (dx, dy, dw, dh, _) in enumerate(stats[1:], 1)
        if -0.2 * h < dx - x - w < 0.35 * h and abs(dy - y) < 0.2 * h and 0.4 * h < dh < 0.72 * h
    ]
    if len(indices) != 1 or not indices[0][1]:
        return None
    right, number = indices[0]
    return float(right), float(y + h), number


def section_label(
    row: list["Anchor"],
    image: NDArray,
    top: int,
    unit: float,
    box: NDArray,
    text: str,
    score: float,
) -> tuple["Anchor", str] | None:
    """Return a verified label and the upper note at the indicated entrance."""
    match = re.fullmatch(r"(I{1,4})([A-H])([¹²12?]?)", text.strip())
    if not match or score < 0.8 or not isfinite(unit) or unit < 8:
        return None
    x, y = box.min(axis=0)
    right, bottom = box.max(axis=0)
    left = max(0, round(x - 0.4 * unit))
    start = max(0, round(y - 0.4 * unit))
    # Text detection can crop the raised digit off the right edge.
    crop = image[start : round(bottom + 0.2 * unit), left : round(right + 1.4 * unit)]
    if not crop.size:
        return None
    hit = _confirm((crop < 160).astype(np.uint8), len(match[1]), unit)
    if hit is None:
        return None
    dx, dy, index = hit
    if match[3] not in ("", "?", index, "1" if index == "¹" else "2"):
        return None
    targets = [
        a
        for a in row
        if a.staff == "1"
        and a.note.find("pitch") is not None
        and a.note.find("chord") is None
        and a.note.find("grace") is None
        and abs(a.x - left - dx) < 3.5 * unit
        and unit < a.y - top - start - dy < 8 * unit
    ]
    if not targets:
        return None
    target = min(targets, key=lambda a: abs(a.x - left - dx) + 0.3 * abs(a.y - top - start - dy))
    marks = target.note.find("notations")
    if marks is not None and marks.find("articulations/accent") is not None:
        # A section number over an accent can be decoded as a second mark.
        # Preserve the accent and any real arch with its own centered dot.
        fermata = marks.find("fermata")
        if (
            fermata is not None
            and not fermata.attrib
            and not fermata.text
            and abs(target.x - (x + right) / 2) < unit
            and not _upright(image, target.x, target.y - top, unit)
        ):
            marks.remove(fermata)
    return target, match[1] + match[2] + index


def _finger_arc(image: NDArray, box: NDArray, unit: float) -> bool:
    """A finger change has a small arc over the gap between two digits, without a dot."""
    x, y = box.min(axis=0)
    right, bottom = box.max(axis=0)
    left = max(0, round(x - 0.3 * unit))
    top = max(0, round(y - 2 * unit))
    crop = image[top : round(bottom), left : round(right + 0.3 * unit)]
    if not crop.size:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats((crop < 160).astype(np.uint8))
    digits = sorted(
        (a, b, w, h)
        for a, b, w, h, area in stats[1:].tolist()
        if x <= left + a
        and left + a + w <= right
        and y <= top + b
        and top + b + h <= bottom
        and unit < h < 1.8 * unit
        and 0.4 * h < w < h
        and area > 0.22 * w * h
    )
    if len(digits) != 2:
        return False
    (x1, y1, w1, _), (x2, y2, _, _) = digits
    if abs(y1 - y2) > 0.4 * unit or not 0 < x2 - x1 - w1 < unit:
        return False
    isolated = [
        (i, a, b, w, h)
        for i, (a, b, w, h, area) in enumerate(stats[1:].tolist(), 1)
        if b < min(y1, y2) and area > 0.03 * unit * unit and a < x2 and a + w > x1 + w1
    ]
    if len(isolated) != 1:
        return False
    i, a, b, w, h = isolated[0]
    if not (
        1.1 * unit < w < 1.8 * unit
        and 0.3 * w < h < 0.7 * w
        and 0 < min(y1, y2) - b - h < unit
        and x1 + w1 < a + w / 2 < x2
    ):
        return False
    curve = labels[b : b + h, a : a + w] == i
    ceiling = curve.argmax(axis=0)
    return bool(min(ceiling[0], ceiling[-1]) > 0.3 * h and ceiling[w // 2] < 0.25 * h)


def check_finger_fermatas(
    row: list["Anchor"], image: NDArray, top: int, unit: float, result: RapidOCROutput
) -> None:
    """Remove a bare fermata only when its apparent arc belongs to two fingerings."""
    if (
        result.boxes is None
        or result.txts is None
        or result.scores is None
        or not isfinite(unit)
        or unit < 8
    ):
        return
    for a in row:
        marks = a.note.find("notations")
        if marks is None:
            continue
        fermata = marks.find("fermata")
        if fermata is None or fermata.attrib or fermata.text:
            continue
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
            if not re.fullmatch(r"[1-5]{2}", text) or text[0] == text[1] or score < 0.99:
                continue
            x, y = box.min(axis=0)
            right, bottom = box.max(axis=0)
            if not (
                x < a.x < right
                and 2.5 * unit < right - x < 4.8 * unit
                and 1.5 * unit < bottom - y < 3.2 * unit
                and unit < a.y - top - bottom < 5 * unit
            ):
                continue
            tech = marks.find("technical")
            if tech is None:
                continue
            digits = tech.findall("fingering[@placement='above']")
            if [f.text for f in digits] not in ([text[0]], list(text)) or any(
                f.get("alternate") == "yes" or f.get("substitution") == "yes" for f in digits
            ):
                continue
            if any(
                b is not a
                and x < b.x < right
                and b.staff == a.staff
                and b.note.find(f".//fingering[@placement='above'][.='{text[1]}']") is not None
                for b in row
            ):
                continue
            if _finger_arc(image, box, unit) and not _upright(image, a.x, a.y - top, unit):
                marks.remove(fermata)
                if len(digits) == 1:
                    replacement = ET.Element("fingering", placement="above", substitution="yes")
                    replacement.text = text[1]
                    tech.insert(list(tech).index(digits[0]) + 1, replacement)
                else:
                    digits[1].set("substitution", "yes")
                break
