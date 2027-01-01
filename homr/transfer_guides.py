"""Distinguish a straight hand-transfer guide from a curved phrase mark."""

import xml.etree.ElementTree as ET
from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _straight(page: NDArray, lower: "Anchor", upper: "Anchor", unit: float) -> bool:
    # Leave space for the heads and staff lines at both ends.
    top, bottom = round(upper.y + unit), round(lower.y - unit)
    span = upper.x - lower.x
    if not (4 * unit < span < 20 * unit and 5 * unit < bottom - top < 18 * unit):
        return False
    if top < 0 or bottom > len(page) or lower.x < 0 or upper.x > page.shape[1]:
        return False
    ink = (page[top:bottom, lower.x : upper.x] < 160).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if h < 0.95 * len(ink) or not 0.08 * unit < area / h < 0.4 * unit:
            continue
        mask = labels[y : y + h, x : x + w] == label
        center = x + (mask.argmax(axis=1) + w - 1 - mask[:, ::-1].argmax(axis=1)) / 2
        if center[0] < 0.68 * span or center[-1] > 0.32 * span:
            continue
        rows = np.arange(h)
        line = np.polyval(np.polyfit(rows, center, 1), rows)
        if np.std(center - line) < 0.08 * unit:
            return True
    return False


def _drop(note: ET.Element, slur: ET.Element) -> None:
    for parent in note.findall("notations"):
        if slur in parent:
            parent.remove(slur)
            if not len(parent):
                note.remove(parent)
            return


def check_transfer_guides(row: list["Anchor"], page: NDArray, unit: float) -> None:
    """Keep the incoming phrase and outgoing tie at a printed hand transfer."""
    if not isfinite(unit) or unit < 8 or page.ndim != 2:
        return
    for lower in row:
        starts = lower.note.findall("notations/slur[@type='start']")
        incoming = lower.note.find("notations/slur[@type='stop']")
        if len(starts) != 1 or incoming is None or starts[0].get("number") != lower.staff:
            continue
        if incoming.get("number") == lower.staff:
            continue
        times = _times(lower.measure)
        end = times[lower.note] + int(lower.note.findtext("duration", "0"))
        for upper in row:
            if (
                upper.measure is not lower.measure
                or lower.staff == upper.staff
                or times[upper.note] != end
                or upper.note.find("tie[@type='start']") is None
            ):
                continue
            stops = upper.note.findall("notations/slur[@type='stop']")
            if (
                len(stops) == 1
                and stops[0].get("number") == upper.staff
                and _straight(page, lower, upper, unit)
            ):
                _drop(lower.note, starts[0])
                _drop(upper.note, stops[0])
                break
