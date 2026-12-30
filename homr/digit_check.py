"""Locate filled noteheads for positioning printed fingering numbers."""

from dataclasses import replace
from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def is_footnote(text: str, crop: NDArray, unit: float) -> bool:
    """Look for a large raised digit joined to a closing parenthesis."""
    if text not in ("1", "2", "3", "4", "5") or unit < 8 or min(crop.shape[:2]) < 2 * unit:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats((crop < 160).astype(np.uint8))
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not (2 * unit < h < 3.5 * unit and 0.75 * h < w < 1.3 * h):
            continue
        # A tall digit and its parenthesis can touch at the baseline.
        # Above it, the two strokes are separated by a white channel.
        glyph = labels[y : y + h, x : x + w] == label
        middle = glyph[h // 3 : 2 * h // 3]
        ends = np.vstack((glyph[: h // 8], glyph[-h // 8 :]))
        if (
            middle[:, : w // 2].any(axis=1).all()
            and (~middle[:, w // 2 : 3 * w // 4].any(axis=0)).sum() > 0.1 * w
            and middle[:, 3 * w // 4 :].any(axis=1).all()
            and not ends[:, 9 * w // 10 :].any()
        ):
            return True
    return False


def _heads(image: NDArray, top: int, unit: float) -> list[tuple[int, int]]:
    # Erode thin features (including stems and beams) to leave a compact
    # core inside each solid head. Reject merged cores and fragments.
    r = round(0.44 * unit)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    cores = cv2.erode((image < 160).astype(np.uint8), disk)
    _, _, stats, centers = cv2.connectedComponentsWithStats(cores)
    return [
        (round(x), round(y) + top)
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:], strict=True)
        if 0.1 * unit <= min(w, h) <= max(w, h) < 0.75 * unit and area >= 0.03 * unit**2
    ]


def _pitch(anchor: "Anchor") -> int:
    note = anchor.note
    return 7 * int(note.findtext("pitch/octave", "0")) + "CDEFGAB".index(
        note.findtext("pitch/step", "C")
    )


def digit_anchors(row: list["Anchor"], image: NDArray, top: int, unit: float) -> list["Anchor"]:
    """Refine positions for digit placement only. Do not edit the decoder's anchors."""
    if not isfinite(unit) or unit < 8 or not image.size:
        return row
    heads = _heads(image, top, unit)
    groups: dict[tuple[object, str], list[Anchor]] = {}
    for a in row:
        if (
            a.note.findtext("pitch/step") in tuple("CDEFGAB")
            and a.note.findtext("pitch/octave", "").isdecimal()
            and a.note.findtext("type") in ("quarter", "eighth", "16th", "32nd", "64th")
        ):
            groups.setdefault((a.measure, a.staff), []).append(a)
    refined = {}
    for group in groups.values():
        if len(group) < 4:
            continue
        # The vertical coordinate plus half a staff space per pitch step
        # is constant within one clef. Estimate it from the image to avoid
        # assuming the clef, even when the measure follows a staff change.
        choices = [
            (a, x, y, 2 * y / unit + _pitch(a))
            for a in group
            for x, y in heads
            if abs(a.x - x) < 1.65 * unit and abs(a.y - y) < 4 * unit
        ]
        if not choices:
            continue
        ref = max(
            (z for _, _, _, z in choices),
            key=lambda v: len({a for a, _, _, z in choices if abs(v - z) < 0.48}),
        )
        matches: dict[Anchor, list[tuple[int, int]]] = {}
        for a, x, y, z in choices:
            if abs(ref - z) < 0.48:
                matches.setdefault(a, []).append((x, y))
        if len(matches) < max(4, 0.65 * len(group)):
            continue
        for a, points in matches.items():
            if (
                len(points) == 1
                and sum(points[0] in candidates for candidates in matches.values()) == 1
            ):
                x, y = points[0]
                refined[a] = replace(a, x=x, y=y)
    return [refined.get(a, a) for a in row]


def digit_target(
    row: list["Anchor"],
    heads: list["Anchor"] | None,
    x: float,
    y: float,
    unit: float,
    *,
    isolated: bool = False,
) -> "Anchor | None":
    """Keep the original placement if the printed heads give no clear alternative."""

    def nearby(anchors: list["Anchor"]) -> list["Anchor"]:
        return [
            a
            for a in anchors
            if a.note.find("pitch") is not None
            and abs(a.x - x) < 1.55 * unit
            and abs(a.y - y) < 7 * unit
        ]

    def distance(a: "Anchor") -> float:
        return abs(a.x - x) + 0.29 * abs(a.y - y)

    original = min(nearby(row), key=distance, default=None)
    if not heads or original is None:
        return original
    candidates = nearby(heads)
    best = min(candidates, key=distance, default=None)
    if best is None or best.measure is not original.measure:
        return original
    if best.staff != original.staff and any(
        a.staff == original.staff and distance(a) - distance(best) < 0.4 * unit for a in candidates
    ):
        return original
    if isolated:
        # A long leap can put the next head beyond the vertical search
        # window. Do not stack its digit onto an already fingered neighbor.
        side = "above" if y < original.y else "below"
        if (
            abs(original.x - x) > unit
            and original.note.find(f".//fingering[@placement='{side}']") is not None
            and any(
                a.staff == original.staff
                and a.measure is original.measure
                and a.note.find("pitch") is not None
                and abs(a.x - x) < 0.5 * unit
                and 7 * unit <= abs(a.y - y) < 9 * unit
                for a in heads
            )
        ):
            return None
        # A single digit should sit directly above or below its head. An
        # unverified decoder position must not displace a confirmed head.
        if (
            abs(best.x - x) > 0.5 * unit
            or best.staff != original.staff
            or best.note.findtext("voice", "1") != original.note.findtext("voice", "1")
            or abs(_pitch(best) - _pitch(original)) > 7
        ):
            return original
        if best in row and best is not original and len(row) == len(heads):
            refined = heads[row.index(original)]
            if abs(refined.x - x) <= 0.5 * unit and abs(refined.y - y) < 7 * unit:
                return refined
            return original
    return best
