"""Reconcile printed staff positions with directions already present in MusicXML."""

import xml.etree.ElementTree as ET
from statistics import median
from typing import TYPE_CHECKING

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.transformer.vocabulary import DYNAMICS
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _lines(ink: NDArray, expected: float, space: int) -> int | None:
    """Find five parallel lines near this staff's notes. Skip faint or skewed systems."""
    centers = np.arange(
        max(2 * space, round(expected - 4 * space)),
        min(len(ink) - 2 * space, round(expected + 4 * space)),
    )
    if not centers.size:
        return None
    lines = ink[centers[:, None] + np.arange(-2, 3) * space]
    best = int(lines.mean(axis=1).argmax())
    return int(centers[best]) if lines[best].min() > 0.30 else None


def _times(measure: ET.Element) -> dict[ET.Element, int]:
    time = start = 0
    times = {}
    for item in measure:
        duration = int(item.findtext("duration", "0"))
        if item.tag == "note":
            if item.find("chord") is None:
                start = time
                time += duration
            times[item] = start
        elif item.tag == "backup":
            time -= duration
        elif item.tag == "forward":
            time += duration
        elif item.tag == "direction":
            times[item] = time + int(item.findtext("offset", "0"))
    return times


def _sf_boxes(image: NDArray, unit: float) -> list[tuple[str, float, float]]:
    """Check for a small s tucked under the rising stroke of an italic f."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((image < 160).astype(np.uint8))
    result = []
    shapes = stats[1:].tolist()
    for label, (x, y, w, h, area) in enumerate(shapes, 1):
        if not (1.8 * unit < h < 3.3 * unit and 0.7 * h < w < 1.15 * h):
            continue
        if not 0.17 < area / (w * h) < 0.45:
            continue
        mask = labels[y : y + h, x : x + w] == label
        top = np.where(mask[: h // 3])[1]
        bottom = np.where(mask[-h // 3 :])[1]
        if top.mean() - bottom.mean() < 0.35 * w:
            continue
        for sx, sy, sw, sh, _ in shapes:
            if (
                0.35 * h < sh < 0.65 * h
                and 0.6 * sh < sw < 1.1 * sh
                and x - 0.65 * sw < sx < x
                and abs(sy + sh / 2 - y - h / 2) < 0.15 * h
            ):
                result.append(("sf", (sx + x + w) / 2, y + h / 2))
                break
    return result


def _match_dynamic(glyph: NDArray, samples: list[tuple[str, NDArray]]) -> str | None:
    """Resolve uncertain lettering against clear dynamics printed in the same system."""
    x, y, w, h = cv2.boundingRect((glyph < 160).astype(np.uint8))
    if w < 3 or h < 3:
        return None
    template = glyph[y : y + h, x : x + w]
    if template.max() < 160:
        return None
    matches = set()
    for name, sample in samples:
        if sample.shape[0] < h or sample.shape[1] < w:
            continue
        score = cv2.matchTemplate(sample, template, cv2.TM_CCOEFF_NORMED)
        if cv2.minMaxLoc(score)[1] > 0.75:
            matches.add(name)
    return matches.pop() if len(matches) == 1 else None


def _align_hairpin(start: ET.Element, dynamic: ET.Element, times: dict[ET.Element, int]) -> bool:
    """Keep both ends of an isolated hairpin with the lower voice's dynamic."""
    if dynamic.findtext("staff") != "2" or dynamic.get("placement") != "above":
        return False
    wedges = [d for d in times if d.find("direction-type/wedge") is not None]
    if len(wedges) != 2 or start not in wedges:
        return False
    stop = next(d for d in wedges if d is not start)
    if times[stop] <= times[start] or stop.find("direction-type/wedge[@type='stop']") is None:
        return False
    if any(
        d is not dynamic and t == times[start] and d.find("direction-type/dynamics") is not None
        for d, t in times.items()
    ):
        return False
    pair = [d.find("direction-type/wedge") for d in wedges]
    if len({w.get("number", "1") for w in pair if w is not None}) != 1:
        return False
    if any(
        d.findtext("staff") != "1" or d.get("placement") != "below" or d.find("voice") is not None
        for d in wedges
    ):
        return False
    for d in wedges:
        d.set("placement", "above")
        next(d.iter("staff")).text = "2"
    return True


def place_directions(
    row: list["Anchor"], image: NDArray, top: int, unit: float, result: RapidOCROutput
) -> None:
    """Reassign staff and side only. Preserve the existing XML order and musical time."""
    if not row or result.boxes is None or result.txts is None or result.scores is None:
        return
    if not np.isfinite(unit) or unit < 3 or {n.staff for n in row} != {"1", "2"}:
        return
    ink = (image < 160).mean(axis=1)
    centers = {}
    for staff in ("1", "2"):
        expected = median(a.y for a in row if a.staff == staff) - top
        center = _lines(ink, expected, round(unit))
        if center is None:
            return
        centers[staff] = center
    if centers["2"] - centers["1"] < 6 * unit:
        return

    boxes = []
    samples = []
    uncertain = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        x, y = box.min(axis=0)
        w, h = box.max(axis=0) - box.min(axis=0)
        if 2 * unit < h < 4.4 * unit and h < w < 2 * h and text.isalpha():
            crop = image[int(y) : int(y + h), int(x) : int(x + w)]
            if score >= 0.97 and text in DYNAMICS:
                samples.append((text, crop))
            elif score < 0.75:
                uncertain.append((crop, float(x + w / 2), float(y + h / 2)))
        if score >= 0.75 and 0.65 * unit < h < 4.4 * unit:
            # Long directions are anchored by their left edge in add_marks.
            anchor_x = x + w / 2 if w < 6 * unit else x
            boxes.append((text.strip(), float(anchor_x), float(y + h / 2)))
    for crop, cx, cy in uncertain:
        match = _match_dynamic(crop, samples)
        if match:
            boxes.append((match, cx, cy))
    measures = {n.measure for n in row}
    if not any(label == "sf" for label, _, _ in boxes) and any(
        m.find(".//dynamics/sf") is not None for m in measures
    ):
        boxes.extend(_sf_boxes(image, unit))

    for measure in measures:
        times = _times(measure)
        for item in measure.findall("direction"):
            node = item.find("staff")
            if node is None or item.find("voice") is not None:
                continue
            words = item.findtext("direction-type/words")
            dynamics = item.findall("direction-type/dynamics/*")
            if words is None and len(dynamics) != 1:
                continue
            name = words if words is not None else dynamics[0].tag
            # One OCR box cannot decide between simultaneous markings on both hands.
            if any(
                d is not item
                and times[d] == times[item]
                and (
                    d.findtext("direction-type/words") == name
                    or any(v.tag == name for v in d.findall("direction-type/dynamics/*"))
                )
                for d in measure.findall("direction")
            ):
                continue
            anchors = [n for n in row if n.measure is measure and times[n.note] == times[item]]
            matches = [
                y
                for label, x, y in boxes
                if label == name and any(abs(a.x - x) <= 4 * unit for a in anchors)
            ]
            if len(matches) != 1:
                continue
            y = matches[0]
            if min(abs(c - y) for c in centers.values()) < 2.5 * unit:
                continue
            staff = min(centers, key=lambda s: abs(centers[s] - y))
            if centers["1"] < y < centers["2"]:
                # The start of a hairpin on the same beat identifies which hand
                # the dynamic applies to, even in the middle of the staff gap.
                starts = [
                    d
                    for d in measure.findall("direction")
                    if times[d] == times[item]
                    and any(
                        w.get("type") in ("crescendo", "diminuendo")
                        for w in d.findall("direction-type/wedge")
                    )
                ]
                if (
                    not words
                    and len(starts) == 1
                    and abs(y - (centers["1"] + centers["2"]) / 2) < 2 * unit
                ):
                    wedge = starts[0]
                    if _align_hairpin(wedge, item, times):
                        staff = "2"
                    elif wedge.findtext("staff") == "2" and wedge.get("placement") == "above":
                        staff = "2"
                    elif wedge.findtext("staff") == "1" and wedge.get("placement") == "below":
                        staff = "1"
                elif abs(y - (centers["1"] + centers["2"]) / 2) < 0.35 * unit:
                    continue
            node.text = staff
            item.set("placement", "above" if y < centers[staff] else "below")
