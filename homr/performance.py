"""Read performance marks from the original page, before joining pages."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np
from rapidocr import RapidOCR
from rapidocr.utils.output import RapidOCROutput

from homr.simple_logging import eprint
from homr.transformer.vocabulary import DYNAMICS
from homr.type_definitions import NDArray


@dataclass(frozen=True)
class Anchor:
    measure: ET.Element
    note: ET.Element
    x: int
    y: int

    @property
    def staff(self) -> str:
        return self.note.findtext("staff", "1")


def systems(part: ET.Element) -> list[list[Anchor]]:
    """Use the writer's input-image coordinates, not duration-based spacing."""
    rows: list[list[Anchor]] = [[]]
    for measure in part.findall("measure"):
        if rows[-1] and any(
            p.get("new-system") == "yes" or p.get("new-page") == "yes"
            for p in measure.findall("print")
        ):
            rows.append([])
        for note in measure.findall("note"):
            for child in note:
                if not isinstance(child.tag, str):
                    match = re.fullmatch(r"\s*imgpos: (\d+), (\d+)\s*", child.text or "")
                    if match:
                        rows[-1].append(Anchor(measure, note, int(match[1]), int(match[2])))
    return [row for row in rows if row]


def spacing(page: NDArray, row: list[Anchor]) -> float:
    """Five parallel staff lines produce four repeated peaks one space apart."""
    height, width = page.shape
    middle = int(median(a.y for a in row if a.staff == row[0].staff))
    radius = width // 12
    strip = page[max(0, middle - radius) : middle + radius]
    ink = np.mean(strip < 160, axis=1)
    if len(ink) < 32:
        return width / 120
    peaks = np.maximum(ink - np.median(ink), 0)
    candidates = range(max(4, width // 300), min(width // 28, len(ink) // 4))
    return float(
        max(candidates, key=lambda d: float(np.dot(peaks[d:], peaks[:-d])), default=width / 120)
    )


def container(parent: ET.Element, tag: str) -> ET.Element:
    existing = parent.find(tag)
    return ET.SubElement(parent, tag) if existing is None else existing


def direction(a: Anchor, placement: str) -> ET.Element:
    # Insert before the first note of a chord, never between chord members.
    index = list(a.measure).index(a.note)
    while index and a.measure[index].find("chord") is not None:
        index -= 1
    element = ET.Element("direction", placement=placement)
    a.measure.insert(index, element)
    kind = ET.SubElement(element, "direction-type")
    ET.SubElement(element, "staff").text = a.staff
    return kind


def attach(row: list[Anchor], text: str, x: float, y: float, width: float, unit: float) -> None:
    # Footnote numbers sometimes follow a direction in the same OCR box.
    text = re.sub(r"(?<=[a-z.])\s+\d+\)$", "", text.rstrip("_ -"))
    if text.startswith("(") and text.endswith(")") and text[1:-1].replace(" ", "").isdigit():
        text = text[1:-1]
    digits = re.fullmatch(r"[1-5](?:[-– ]?[1-5]){0,7}", text)
    if digits:
        values = re.findall("[1-5]", text)
        substitution = "-" in text or "–" in text
        for i, value in enumerate(values):
            center = x + width * (0.5 if substitution else (i + 0.5) / len(values))
            notes = [
                a
                for a in row
                if a.note.find("pitch") is not None
                and abs(a.x - center) < 1.55 * unit
                and abs(a.y - y) < 7 * unit
            ]
            if not notes:
                continue
            a = min(notes, key=lambda n: abs(n.x - center) + 0.29 * abs(n.y - y))
            technical = container(container(a.note, "notations"), "technical")
            if value not in [f.text for f in technical.findall("fingering")]:
                finger = ET.SubElement(
                    technical, "fingering", placement="above" if y < a.y else "below"
                )
                finger.text = value
                if substitution and i:
                    finger.set("substitution", "yes")
        return
    prefix = re.fullmatch(
        r"(mf|mp|ff|pp|fz|p|f)(?: |(?=sostenuto|energico|subito|legg|tranquillo|egualmente))(.+)",
        text,
    )
    if prefix:
        attach(row, prefix[1], x, y, unit, unit)
        text = prefix[2]
        x += unit
    if text.endswith((" f", " p")):
        attach(row, text[-1], x + width - unit, y, unit, unit)
        text = text[:-2].strip()
    dynamic = text.strip(".") in DYNAMICS and text.strip(".") != "empty"
    rehearsal = bool(re.fullmatch(r"[A-H]", text))
    words = bool(re.fullmatch(r"[A-Za-zÀ-ž(][A-Za-zÀ-ž .,'’()\-]*", text))
    if not (
        dynamic
        or rehearsal
        or text.lower().rstrip(".") == "tr"
        or (words and 3 <= len(text.strip(".")) <= 85)
    ):
        return
    center = x + width / 2 if dynamic else x
    a = min(row, key=lambda n: abs(n.x - center) + 0.35 * abs(n.y - y))
    if abs(a.y - y) > 11 * unit or abs(a.x - center) > 8 * unit:
        return
    placement = "above" if y < a.y else "below"
    if dynamic:
        value = text.strip(".")
        if a.measure.find(f"direction/direction-type/dynamics/{value}") is None:
            ET.SubElement(ET.SubElement(direction(a, placement), "dynamics"), value)
    elif text.lower().rstrip(".") == "tr":
        if a.note.find("pitch") is not None:
            container(container(container(a.note, "notations"), "ornaments"), "trill-mark")
    else:
        tag = (
            "rehearsal"
            if rehearsal and placement == "above" and y < min(n.y for n in row)
            else "words"
        )
        if text not in [e.text for e in a.measure.iter(tag)]:
            ET.SubElement(direction(a, placement), tag).text = text


def hairpins(image: NDArray, unit: float) -> list[tuple[int, int, int, str]]:
    """A wedge has two thin, straight arms with linearly changing separation."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((image < 170).astype(np.uint8))
    result = []
    arms: list[tuple[int, int, float, float]] = []
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if not (4 * unit < w and 0.6 * unit < h < 3 * unit and w > 4 * h and area < 0.6 * w * unit):
            continue
        mask = labels[y : y + h, x : x + w] == label
        top = mask.argmax(axis=0)
        bottom = h - 1 - mask[::-1].argmax(axis=0)
        gap = bottom - top
        edge = w // 10
        start, end = np.median(gap[:edge]), np.median(gap[-edge:])
        if max(start, end) < 0.45 * unit and np.median(gap) < 0.32 * unit:
            # Thin arms can be disconnected at the tip in a scan.
            line = (top + bottom) / 2
            t = np.arange(w)
            slope, intercept = np.polyfit(t, line, 1)
            if np.std(line - (slope * t + intercept)) < 0.08 * unit and abs(slope) < 0.2:
                arms.append((x, x + w, float(y + intercept), float(y + intercept + w * slope)))
            continue
        if min(start, end) > 0.55 * unit or max(start, end) < 0.7 * unit:
            continue
        if np.mean(gap - mask.sum(axis=0) > 0.15 * unit) < 0.45:
            continue
        t = np.arange(edge, w - edge)
        top, bottom = top[t], bottom[t]
        if any(
            np.std(line - np.polyval(np.polyfit(t, line, 1), t)) > 0.12 * unit
            for line in (top, bottom)
        ):
            continue
        result.append((x, x + w, y + h // 2, "crescendo" if start < end else "diminuendo"))
    for i, (x, end, y1, y2) in enumerate(arms):
        for other, right, z1, z2 in arms[i + 1 :]:
            if abs(x - other) + abs(end - right) > 2 * unit:
                continue
            closed, opened = sorted((abs(z1 - y1), abs(z2 - y2)))
            if closed < 0.65 * unit and unit < opened < 2.8 * unit and (y1 - z1) * (y2 - z2) > 0:
                kind = "crescendo" if abs(z1 - y1) < abs(z2 - y2) else "diminuendo"
                result.append((x, end, round((y1 + y2 + z1 + z2) / 4), kind))
                break
    return result


def add_wedge(row: list[Anchor], left: int, right: int, y: int, kind: str) -> None:
    centers = {s: median(n.y for n in row if n.staff == s) for s in sorted({n.staff for n in row})}
    # A hairpin between the hands usually belongs below the upper staff.
    staff = min(centers, key=lambda s: abs(centers[s] - y) * (1.4 if centers[s] > y else 1))
    notes = [a for a in row if a.staff == staff and a.note.find("chord") is None]
    if not notes:
        return
    start = min(notes, key=lambda a: abs(a.x - left))
    stop = min(notes, key=lambda a: abs(a.x - right))
    if notes.index(start) >= notes.index(stop):
        return
    placement = "above" if y < median(a.y for a in notes) else "below"
    for a, value in ((start, kind), (stop, "stop")):
        ET.SubElement(direction(a, placement), "wedge", type=value, number=staff)


def add_pedals(row: list[Anchor], symbols: list[tuple[float, float, str]], unit: float) -> None:
    """Require a paired release star below the low staff, including for OCR lookalikes."""
    lower = max(row, key=lambda a: int(a.staff)).staff
    notes = [a for a in row if a.staff == lower and a.note.find("chord") is None]
    if not notes:
        return
    baseline = median(a.y for a in notes)
    pending = None
    for x, y, text in sorted(symbols):
        if y < baseline + unit:
            continue
        anchor = min(notes, key=lambda a: abs(a.x - x))
        if text in ("Ped", "Ped.", "Red.", "Sed."):
            pending = (anchor, y)
        elif (
            pending
            and abs(pending[1] - y) < 1.5 * unit
            and notes.index(anchor) > notes.index(pending[0])
        ):
            for a, value in ((pending[0], "start"), (anchor, "stop")):
                ET.SubElement(direction(a, "below"), "pedal", type=value, line="no", sign="yes")
            pending = None


def add_dashes(row: list[Anchor], image: NDArray, top: int, x: int, y: int, unit: float) -> None:
    """Look along the baseline after a printed crescendo or ritardando."""
    strip = image[max(0, y - round(unit)) : y + round(unit), x:]
    if not strip.size:
        return
    _, _, stats, _ = cv2.connectedComponentsWithStats((strip < 170).astype(np.uint8))
    end = 0
    count = 0
    for left, _, w, h, _ in sorted(stats[1:].tolist()):
        if not (0.4 * unit < w < 2.8 * unit and h < 0.35 * unit and w > 2 * h):
            continue
        if left - end > 5 * unit:
            break
        end = left + w
        count += 1
    if count < 3:
        return
    first = min(row, key=lambda a: abs(a.x - x) + 0.4 * abs(a.y - top - y))
    last = min((a for a in row if a.staff == first.staff), key=lambda a: abs(a.x - x - end))
    if row.index(first) < row.index(last):
        placement = "above" if top + y < first.y else "below"
        for a, value in ((first, "start"), (last, "stop")):
            ET.SubElement(direction(a, placement), "dashes", type=value, number=a.staff)


def recover_digits(
    row: list[Anchor], image: NDArray, top: int, unit: float, boxes: list[tuple[float, float, str]]
) -> None:
    """Find missed digits using the typeface of confidently read digits on this system."""
    if len(boxes) < 4:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((image < 160).astype(np.uint8))
    examples: list[tuple[str, NDArray]] = []
    candidates: list[tuple[float, float, NDArray]] = []
    for label, stat in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, stat)
        if not (
            0.9 * unit < h < 1.6 * unit
            and 0.4 * h < w < 0.92 * h
            and 0.21 * w * h < area < 0.8 * w * h
        ):
            continue
        cx, cy = x + w / 2, y + h / 2
        glyph = cv2.resize(
            (labels[y : y + h, x : x + w] == label).astype(np.float32),
            (12, 16),
            interpolation=cv2.INTER_AREA,
        )
        nearby = [
            text
            for bx, by, text in boxes
            if abs(cx - bx) < 0.6 * unit and abs(cy - by) < 0.5 * unit
        ]
        if len(nearby) == 1 and nearby[0] in ("1", "2", "3", "4", "5"):
            examples.append((nearby[0], glyph))
        elif not nearby:
            candidates.append((cx, cy, glyph))
    if not examples:
        return
    templates = np.stack([g for _, g in examples])
    for cx, cy, glyph in candidates:
        distances = np.mean(np.abs(templates - glyph), axis=(1, 2))
        closest = int(np.argmin(distances))
        if distances[closest] < 0.16:
            attach(row, examples[closest][0], cx, top + cy, 0, unit)


def add_marks(xml: ET.Element, page: NDArray, reader: RapidOCR) -> None:
    rows = [row for part in xml.findall("part") for row in systems(part)]
    rows.sort(key=lambda row: median(a.y for a in row))
    for i, row in enumerate(rows):
        unit = spacing(page, row)
        centers = [median(a.y for a in row if a.staff == s) for s in {a.staff for a in row}]
        top = max(0, int(min(centers) - 11 * unit))
        bottom = min(len(page), int(max(centers) + 8 * unit))
        if i:
            top = max(top, int((max(a.y for a in rows[i - 1]) + min(a.y for a in row)) / 2))
        if i + 1 < len(rows):
            bottom = min(bottom, int((max(a.y for a in row) + min(a.y for a in rows[i + 1])) / 2))
        if bottom <= top:
            continue
        image = page[top:bottom]
        for left, right, y, kind in hairpins(image, unit):
            add_wedge(row, left, right, y + top, kind)
        result = reader(image)
        if (
            not isinstance(result, RapidOCROutput)
            or result.boxes is None
            or result.txts is None
            or result.scores is None
        ):
            continue
        pedal_symbols = []
        digit_boxes = []
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
            x, y = box.min(axis=0)
            w, h = box.max(axis=0) - box.min(axis=0)
            if text in ("Ped.", "Ped", "Red.", "Sed.", "*", "✻", "米", "✱") and score > 0.5:
                pedal_symbols.append((float(x + w / 2), float(top + y + h / 2), text))
                continue
            if score < 0.90 or not 0.65 * unit < h < 4.4 * unit:
                continue
            if score > 0.98 and text.isdigit():
                digit_boxes.append((float(x + w / 2), float(y + h / 2), text))
            attach(row, text.strip(), float(x), float(top + y + h / 2), float(w), unit)
            if re.search(r"cresc|dim\.|rit\.|rall\.", text):
                add_dashes(row, image, top, int(x + w), int(y + h / 2), unit)
        recover_digits(row, image, top, unit, digit_boxes)
        add_pedals(row, pedal_symbols, unit)
    eprint("Performance pass:", len(rows), "staff systems")
