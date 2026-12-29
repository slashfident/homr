"""Confirm a missed upright fermata on the other staff of a grand staff."""

import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _upright(image: NDArray, x: int, y: int, unit: float) -> bool:
    # Search a narrow strip centered on the target note. Remove long staff
    # lines first as the dot or arc can just touch the top line.
    left = max(0, x - round(3 * unit))
    strip = image[
        max(0, y - round(10 * unit)) : max(0, y - round(unit)), left : x + round(3 * unit)
    ]
    if not strip.size or unit < 4:
        return False
    ink = (strip < 170).astype(np.uint8)
    kernel = np.ones((1, round(4 * unit)), np.uint8)
    ink[cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel) != 0] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for label, stat in enumerate(stats[1:], 1):
        a, b, w, h, area = map(int, stat)
        if abs(left + a + w / 2 - x) > unit or not 1.8 * unit < w < 3.6 * unit:
            continue
        if not (0.45 * w < h < 0.82 * w and 0.1 * w * h < area < 0.48 * w * h):
            continue
        # The arch rises steeply at each end and is nearly level at the crown.
        arc = labels[b : b + h, a : a + w] == label
        ceiling = arc.argmax(axis=0)
        if min(ceiling[0], ceiling[-1]) < 0.4 * h or max(ceiling[w // 3 : 2 * w // 3]) > 0.25 * h:
            continue
        for dx, dy, dw, dh, size in stats[1:]:
            if (
                abs(dx + dw / 2 - a - w / 2) < 0.12 * w
                and 0.58 * h < dy + dh / 2 - b < 1.04 * h
                and 0.12 * w < dw < 0.31 * w
                and 0.12 * w < dh < 0.31 * w
                and size > 0.5 * dw * dh
            ):
                return True
    return False


def check_fermatas(row: list["Anchor"], image: NDArray, top: int, unit: float) -> None:
    """Require both a matching onset on another staff and an arc with a dot."""
    notes = {a.note: a for a in row}
    for measure in dict.fromkeys(a.measure for a in row):
        if measure.find("note/notations/fermata") is None:
            continue
        chords: dict[int, dict[str, list[Anchor]]] = {}
        time = onset = 0
        for item in measure:
            length = int(item.findtext("duration", "0"))
            if item.tag == "backup":
                time -= length
            elif item.tag == "forward":
                time += length
            elif item.tag == "note":
                if item.find("chord") is None:
                    onset = time
                    time += length
                a = notes.get(item)
                if a and item.find("grace") is None:
                    chords.setdefault(onset, {}).setdefault(a.staff, []).append(a)
        for group in chords.values():
            if len(group) != 2:
                continue
            marked = [
                a
                for staff in group.values()
                for a in staff
                if a.note.find("notations/fermata") is not None
            ]
            if len({a.staff for a in marked}) != 1:
                continue
            others = [
                a
                for a in group[next(s for s in group if s != marked[0].staff)]
                if a.note.find("pitch") is not None
            ]
            if not others:
                continue
            target = min(others, key=lambda n: n.y)
            if min(abs(target.x - a.x) for a in marked) > 2 * unit:
                continue
            if _upright(image, target.x, target.y - top, unit):
                notations = target.note.find("notations")
                if notations is None:
                    notations = ET.SubElement(target.note, "notations")
                ET.SubElement(notations, "fermata")
