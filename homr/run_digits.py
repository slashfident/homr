"""Resolve isolated fingering collisions using consecutive printed noteheads."""

from dataclasses import replace
from itertools import combinations, pairwise
from math import isfinite
from typing import TYPE_CHECKING

from rapidocr.utils.output import RapidOCROutput

from homr.digit_check import _heads, _pitch, digit_target
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _neighbors(a: "Anchor", b: "Anchor") -> bool:
    return (
        a.measure is b.measure
        and a.staff == b.staff
        and a.note.findtext("voice", "1") == b.note.findtext("voice", "1")
        and a.note.findtext("type") == b.note.findtext("type")
        and b.note.find("beam") is not None
        and all(
            n.find("chord") is None
            and n.find("grace") is None
            and n.findtext("pitch/step") in tuple("CDEFGAB")
            and n.findtext("pitch/octave", "").isdecimal()
            for n in (a.note, b.note)
        )
    )


def align_digit_pairs(
    row: list["Anchor"],
    heads: list["Anchor"],
    image: NDArray,
    top: int,
    unit: float,
    result: RapidOCROutput,
) -> tuple[list["Anchor"], list["Anchor"]]:
    """Correct digit positions only where two readings compete for one note."""
    if (
        not isfinite(unit)
        or unit < 8
        or not image.size
        or result.boxes is None
        or result.txts is None
        or result.scores is None
    ):
        return row, heads
    digits = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        x, y = box.min(axis=0)
        w, h = box.max(axis=0) - box.min(axis=0)
        # A weaker reading may locate the pair. The existing OCR and template
        # checks still decide independently whether to export each digit.
        if text in tuple("12345") and score > 0.6 and 0.65 * unit < h < 2.5 * unit:
            digits.append((float(x + w / 2), float(top + y + h / 2), score))
    points = None
    fixes = {}
    for (x, y, score1), (u, v, score2) in combinations(sorted(digits), 2):
        if max(score1, score2) <= 0.98 or not (
            1.4 * unit < u - x < 3.2 * unit and abs(y - v) < 0.5 * unit
        ):
            continue
        first = digit_target(row, None, x, y, unit)
        second = digit_target(row, None, u, v, unit)
        if first is None or second not in (first, None):
            continue
        # A match for the first digit establishes the clef. Check for the
        # next pitch even beyond the usual search radius of its anchor.
        matches = []
        for i, (a, b) in enumerate(pairwise(heads)):
            if first not in (row[i], row[i + 1]) or not _neighbors(a, b):
                continue
            if abs(a.x - x) > 0.8 * unit or not 1.5 * unit < abs(a.y - y) < 7 * unit:
                continue
            if points is None:
                points = _heads(image, top, unit)
            if (a.x, a.y) not in points:
                continue
            expected = a.y + (_pitch(a) - _pitch(b)) * unit / 2
            for px, py in points:
                if (
                    abs(px - u) < 0.8 * unit
                    and abs(py - expected) < 0.24 * unit
                    and abs(b.x - px) < 3 * unit
                    and abs(b.y - py) < 4 * unit
                    and (a.y - y) * (py - v) > 0
                    and 1.5 * unit < abs(py - v) < 7 * unit
                ):
                    matches.append((i, a, replace(b, x=px, y=py)))
        if len(matches) == 1:
            idx, left, right = matches[0]
            fixes[idx] = left
            fixes[idx + 1] = right
    if not fixes:
        return row, heads
    # Both single digits and groups consult the refined heads. An obsolete
    # head at the same column can otherwise undo the verified pair alignment.
    return (
        [fixes.get(i, a) for i, a in enumerate(row)],
        [fixes.get(i, a) for i, a in enumerate(heads)],
    )
