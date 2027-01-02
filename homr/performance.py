"""Read performance marks from the original page, before joining pages."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np
from rapidocr import RapidOCR
from rapidocr.ch_ppocr_rec.typings import TextRecOutput
from rapidocr.utils.output import RapidOCROutput

from homr.arc_positions import check_arc_positions
from homr.bass_digits import align_digit_runs
from homr.bass_phrases import close_bass_phrases
from homr.below_chord import place_distant_digits
from homr.chord_digits import place_chord_digits
from homr.cross_staff_digits import place_cross_staff_digits
from homr.digit_check import digit_anchors, digit_target, is_footnote
from homr.direction_placement import place_directions
from homr.dynamic_evidence import reconcile_dynamic_evidence
from homr.expression_placement import place_expressions
from homr.expression_text import refine_expression, rejoin_wrapped_rows
from homr.fermata_check import check_fermatas
from homr.fingering_placement import place_stacked_fingerings
from homr.hairpin_anchors import reconcile_hairpins
from homr.hairpin_evidence import faint_hairpins, straight_arms, wedge_anchors
from homr.inner_fingerings import recover_inner_fingerings
from homr.label_digits import hide_label_index
from homr.multilingual_tempo import place_multilingual_tempo
from homr.note_evidence import check_note_evidence
from homr.phrase_check import check_phrases
from homr.printed_articulations import check_printed_articulations
from homr.printed_rest import restore_printed_rests
from homr.run_digits import align_digit_pairs
from homr.section_marks import check_finger_fermatas, section_label
from homr.shared_stem import repair_shared_stems
from homr.simple_logging import eprint
from homr.small_digits import recover_small_digits
from homr.small_hairpins import additional_hairpins
from homr.staff_digits import recover_staff_digits
from homr.stem_articulations import check_stem_articulations
from homr.transfer_guides import check_transfer_guides
from homr.transfer_wedges import extend_transfer_wedges
from homr.transformer.vocabulary import DYNAMICS
from homr.trill_text import check_trills
from homr.tuplet_digits import triplet_marks
from homr.type_definitions import NDArray
from homr.upper_fingerings import recover_upper_fingerings
from homr.voice_articulations import check_voice_articulations
from homr.voice_digits import place_voice_digits
from homr.word_anchors import align_word_wedges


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


def nearby_dynamics(
    row: list[Anchor], target: Anchor, x: float, tolerance: float
) -> list[ET.Element]:
    """Route directions by musical onset, including those between a backup and forward."""
    notes = {n.note: n for n in row if n.measure is target.measure}
    onsets: dict[int, list[Anchor]] = {}
    events = []
    time = 0
    start = 0
    for index, item in enumerate(target.measure):
        length = int(item.findtext("duration", "0"))
        if item.tag == "backup":
            time -= length
        elif item.tag == "forward":
            time += length
        elif item.tag == "note":
            if item.find("chord") is None:
                start = time
                time += length
            if item in notes:
                onsets.setdefault(start, []).append(notes[item])
        elif item.find("direction-type/dynamics") is not None:
            events.append((time + int(item.findtext("offset", "0")), index, item))
    near = []
    for onset, index, direction_xml in events:
        anchors = onsets.get(onset, [])
        staff = direction_xml.findtext("staff", "1")
        same = [n for n in anchors if n.staff == staff]
        # Grace notes and simultaneous voices can share an onset. Prefer
        # the immediately following note when it is on the expected staff.
        following = next((notes[n] for n in target.measure[index + 1 :] if n in notes), None)
        if following is not None and following in same:
            same = [following]
        if any(abs(n.x - x) <= tolerance for n in same or anchors):
            near.append(direction_xml)
    return near


def confirmed_dynamic(reader: RapidOCR, image: NDArray, label: str) -> bool:
    """Verify an isolated dynamic against the full-system reading."""
    if image.size == 0:
        return False
    result = reader(image, use_det=False, use_cls=False)
    return bool(
        isinstance(result, TextRecOutput)
        and result.txts
        and result.scores
        and result.txts[0] == label
        and result.scores[0] >= 0.97
    )


def check_forte(row: list[Anchor], image: NDArray, top: int, unit: float, reader: RapidOCR) -> None:
    """Recheck a possible forte missed by the line OCR but classified as sf."""
    measures = {n.measure for n in row if n.measure.find(".//dynamics/sf") is not None}
    if not measures:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((image < 160).astype(np.uint8))
    for label, stat in enumerate(stats[1:], 1):
        x, y, w, h, _ = map(int, stat)
        if not (1.7 * unit < h < 3.5 * unit and 0.6 * h < w < 1.15 * h):
            continue
        cx, cy = x + w / 2, top + y + h / 2
        target = min(row, key=lambda a: abs(a.x - cx) + 0.35 * abs(a.y - cy))
        if target.measure not in measures or abs(target.y - cy) > 8 * unit:
            continue
        placement = "above" if cy < target.y else "below"
        candidates = [
            d
            for d in nearby_dynamics(row, target, cx, 4 * unit)
            if d.findtext("staff") == target.staff
            and d.get("placement") == placement
            and d.find("direction-type/dynamics/sf") is not None
        ]
        if len(candidates) != 1:
            continue
        # A separate s can overlap the bounding rectangle of an italic f.
        # Require clear space on the left before classifying a single glyph.
        margin = max(1, round(0.5 * unit))
        region = labels[y : y + h, max(0, x - margin) : x + w]
        if x < margin or np.any((region != 0) & (region != label)):
            continue
        pad = max(1, round(h / 14))
        glyph = np.pad(image[y : y + h, x : x + w], pad, constant_values=255)
        if confirmed_dynamic(reader, glyph, "f"):
            sf = candidates[0].find("direction-type/dynamics/sf")
            if sf is not None:
                sf.tag = "f"


def attach(
    row: list[Anchor],
    text: str,
    x: float,
    y: float,
    width: float,
    unit: float,
    verified: bool = False,
    heads: list[Anchor] | None = None,
    triplets: tuple[tuple[float, float], ...] = (),
) -> None:
    # Footnote numbers sometimes follow a direction in the same OCR box.
    text = re.sub(r"(?<=[a-z.])\s+\d+\)$", "", text.rstrip("_ -").lstrip("'’"))
    if text.startswith("(") and text.endswith(")") and text[1:-1].replace(" ", "").isdigit():
        text = text[1:-1]
    digits = re.fullmatch(r"[1-5](?:[-– ]?[1-5]){0,7}", text)
    if digits:
        values = re.findall("[1-5]", text)
        substitution = "-" in text or "–" in text
        for i, value in enumerate(values):
            center = x + width * (0.5 if substitution else (i + 0.5) / len(values))
            if value == "3" and any(
                abs(center - mx) < 0.8 * unit and abs(y - my) < 0.8 * unit for mx, my in triplets
            ):
                continue
            a = digit_target(row, heads, center, y, unit, isolated=len(values) == 1 and width > 0)
            if a is None:
                continue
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
        r"(mf|mp|ff|pp|fz|p|f)(?:[ '’]|"
        r"(?=sostenuto|energico|subito|legg|tranquillo|egualmente))(.+)",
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
    words = bool(re.fullmatch(r"[A-Za-zÀ-žА-яЁё(\[][A-Za-zÀ-žА-яЁё .,'’()\[\]\-]*", text))
    if not (
        dynamic
        or rehearsal
        or text.lower().rstrip(".") == "tr"
        or (words and 3 <= len(text.strip(".")) <= 85)
    ):
        return
    center = x + width / 2 if dynamic or width < 6 * unit else x
    a = min(row, key=lambda n: abs(n.x - center) + 0.35 * abs(n.y - y))
    if abs(a.y - y) > 19 * unit or abs(a.x - center) > 8 * unit:
        return
    placement = "above" if y < a.y else "below"
    if dynamic:
        value = text.strip(".")
        nearby = nearby_dynamics(row, a, center, 4 * unit)
        if any(d.find(f"direction-type/dynamics/{value}") is not None for d in nearby):
            if verified and value == "mf":
                # Two incompatible dynamics in a single printed box. Preserve
                # the symbol corroborated by the independent recognition pass.
                inside = nearby_dynamics(row, a, center, width / 2)
                if len(inside) == 2 and all(d.findtext("staff") == a.staff for d in inside):
                    if any(d.find("direction-type/dynamics/mf") is not None for d in inside):
                        for d in inside:
                            if (
                                d.find("direction-type/dynamics/sf") is not None
                                and len(d) == 2
                                and len(d[0]) == 1
                                and len(d[0][0]) == 1
                            ):
                                a.measure.remove(d)
            return
        if verified and value == "mf":
            inside = nearby_dynamics(row, a, center, width / 2)
            if len(inside) == 1 and inside[0].findtext("staff") == a.staff:
                symbols = inside[0].findall("direction-type/dynamics/*")
                if len(symbols) == 1 and symbols[0].tag == "mp":
                    symbols[0].tag = "mf"
                    inside[0].set("placement", placement)
                    return
        if value == "f":
            for d in nearby:
                sf = d.find("direction-type/dynamics/sf")
                if sf is not None and d.findtext("staff") == a.staff:
                    sf.tag = "f"
                    return
        ET.SubElement(ET.SubElement(direction(a, placement), "dynamics"), value)
    elif text.lower().rstrip(".") == "tr":
        if a.note.find("pitch") is not None:
            container(container(container(a.note, "notations"), "ornaments"), "trill-mark")
    else:
        # A printed "più" is sometimes split into a dynamic p and a word.
        # Keep distinct directions outside the independently confirmed box.
        if verified and text == "più":
            for d in nearby_dynamics(row, a, x + width / 2, width / 2):
                if (
                    d.get("placement") == placement
                    and d.findtext("staff") == a.staff
                    and d.find("direction-type/dynamics/p") is not None
                    and len(d) == 2
                    and len(d[0]) == 1
                    and len(d[0][0]) == 1
                ):
                    a.measure.remove(d)
        tag = (
            "rehearsal"
            if rehearsal and placement == "above" and y < min(n.y for n in row)
            else "words"
        )
        if text not in [e.text for e in a.measure.iter(tag)]:
            ET.SubElement(direction(a, placement), tag).text = text


def hairpins(image: NDArray, unit: float) -> list[tuple[int, int, int, str]]:
    """A wedge has two thin, straight arms with linearly changing separation."""
    # Remove vertical stems crossing the wedge before measuring the two arms.
    kernel = np.ones((1, max(1, round(1.3 * unit))), np.uint8)
    ink = cv2.morphologyEx((image < 170).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    result = []
    arms: list[tuple[int, int, float, float]] = []
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if not (
            4 * unit < w < 90 * unit
            and 0.6 * unit < h < 3 * unit
            and w > 4 * h
            and area < 0.66 * w * unit
        ):
            continue
        mask = labels[y : y + h, x : x + w] == label
        if area >= 0.6 * w * unit and not straight_arms(mask, unit):
            continue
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
        if np.mean(gap - mask.sum(axis=0) > 0.15 * unit) < 0.40:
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
    result.extend(additional_hairpins(image, unit, result))
    result.extend(faint_hairpins(image, unit, result))
    result.sort(key=lambda wedge: wedge[0])
    return result


def add_wedge(row: list[Anchor], left: int, right: int, y: int, kind: str) -> None:
    centers = {s: median(n.y for n in row if n.staff == s) for s in sorted({n.staff for n in row})}
    # A hairpin between the hands usually belongs below the upper staff.
    staff = min(centers, key=lambda s: abs(centers[s] - y) * (1.4 if centers[s] > y else 1))
    notes = [a for a in row if a.staff == staff and a.note.find("chord") is None]
    if not notes:
        return
    # Keep both ends in a single voice. MusicXML can rewind time using a
    # backup between the voices and the nearest notes may occur in reverse.
    voices = {a.note.findtext("voice", "1") for a in notes}
    pairs = []
    for voice in sorted(voices):
        anchors = [n for n in notes if n.note.findtext("voice", "1") == voice]
        start = min(anchors, key=lambda a: abs(a.x - left))
        stop = min(anchors, key=lambda a: abs(a.x - right))
        if anchors.index(start) < anchors.index(stop):
            pairs.append((start, stop))
    if not pairs:
        return
    start, stop = min(pairs, key=lambda pair: abs(pair[0].x - left) + abs(pair[1].x - right))
    if abs(start.x - left) + abs(stop.x - right) > right - left:
        return
    placement = "above" if y < median(a.y for a in notes) else "below"
    for a, value in ((start, kind), (stop, "stop")):
        ET.SubElement(direction(a, placement), "wedge", type=value, number=staff)


def pedal_shapes(
    page: NDArray, baseline: int, bottom: int, unit: float
) -> list[tuple[float, float, str]]:
    """Find ornate Ped. signs and release stars below the lowest staff."""
    # A release star can straddle the midpoint between two systems.
    strip = page[baseline : bottom + round(1.5 * unit)]
    if not strip.size:
        return []
    ink = (strip < 170).astype(np.uint8)
    starts: list[tuple[float, float, str]] = []
    stars: list[tuple[float, float, str]] = []
    # A pedal may touch a staff line. Try again with long lines removed.
    for remove_lines in (False, True):
        if remove_lines:
            if not stars:
                break
            kernel = np.ones((1, max(1, round(4 * unit))), np.uint8)
            ink[cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel) != 0] = 0
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        for label, stat in enumerate(stats[1:], 1):
            x, y, w, h, area = map(int, stat)
            if y < unit or not 1.25 * unit < h < 3.3 * unit or not 0.25 < area / (w * h) < 0.62:
                continue
            star = not remove_lines and 0.84 * h < w < 1.17 * h and h < 2.1 * unit
            word = 2.7 * unit < w < 4 * unit and 1.65 * unit < h and 1.02 * h < w < 1.8 * h
            if not (star or word):
                continue
            mask = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            outline = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(outline, True) / h
            holes = sum(cv2.contourArea(c) > 0.01 * unit**2 for c in contours) - 1
            center = (x + w / 2, baseline + y + h / 2)
            if star and holes > 0 and 5.9 < perimeter < 8.5:
                stars.append((*center, "*"))
            if word and holes >= 2 and perimeter > 7.5:
                # Require the small period directly after the script letters.
                dots = stats[1:]
                if np.any(
                    (np.abs(dots[:, 0] - x - w) < 0.35 * unit)
                    & (np.abs(dots[:, 1] + dots[:, 3] - y - h) < 0.25 * unit)
                    & (dots[:, 2] < 0.6 * unit)
                    & (dots[:, 3] < 0.6 * unit)
                    & (dots[:, 4] > 0.04 * unit**2)
                ) and not any(abs(cx - center[0]) < unit for cx, _, _ in starts):
                    starts.append((*center, "Ped."))
    return starts + stars if starts and stars else []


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
        if text in ("Ped", "Ped.", "Red.", "Sed."):
            pending = (min(notes, key=lambda a: abs(a.x - x)), y)
        elif pending and abs(pending[1] - y) < 1.5 * unit:
            start = pending[0]
            # A second voice can rewind the MusicXML cursor. Keep both
            # endpoints on one timeline even when bass notes are shared.
            voice = [n for n in notes if n.note.findtext("voice") == start.note.findtext("voice")]
            stop = min(voice, key=lambda n: abs(n.x - x))
            following = voice.index(stop) + 1
            if following < len(voice):
                next_note = voice[following]
                # A star between the last note and the next bar releases
                # the pedal after the last note has sounded.
                if (
                    next_note.measure is not stop.measure
                    and stop.x < x < next_note.x
                    and next_note.x - x <= 3 * unit
                ):
                    stop = next_note
            if voice.index(start) >= voice.index(stop) or abs(stop.x - x) > 5 * unit:
                pending = None
                continue
            for a, value in ((start, "start"), (stop, "stop")):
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
    row: list[Anchor],
    image: NDArray,
    top: int,
    unit: float,
    boxes: list[tuple[float, float, str]],
    heads: list[Anchor] | None = None,
    triplets: tuple[tuple[float, float], ...] = (),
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
            attach(row, examples[closest][0], cx, top + cy, 0, unit, heads=heads, triplets=triplets)


def translated_words(text: str, crop: NDArray, cyrillic: RapidOCR | None) -> str:
    """Keep the original direction when a bracketed translation is unreadable."""
    original, _, translation = text.partition("[")
    if not original.strip() or not translation:
        return text
    if cyrillic is None:
        return original.strip()
    # Approximate where the bracket starts by character count, then trim
    # blank margins. Recognize this fragment independently of the Latin text.
    tail = crop[:, round(crop.shape[1] * len(original) / len(text)) :]
    if not tail.size:
        return original.strip()
    x, y, w, h = cv2.boundingRect((tail < 160).astype(np.uint8))
    if not w or not h:
        return original.strip()
    ink = tail[y : y + h, x : x + w]
    fragment = np.pad(ink, 1, constant_values=255)
    result = cyrillic(fragment, use_det=False, use_cls=False)
    if (
        isinstance(result, TextRecOutput)
        and result.txts
        and result.scores
        and result.scores[0] > 0.85
        and re.fullmatch(r"\[[А-яЁё .,'’\-]+\]", result.txts[0])
    ):
        return original.strip() + " " + result.txts[0]
    return original.strip()


def _fingered_measures(row: list[Anchor]) -> list[Anchor]:
    """Keep stem-end corrections local to measures with printed fingering rows."""
    fingered = {a.measure for a in row if a.note.find("notations/technical/fingering") is not None}
    return [a for a in row if a.measure in fingered and a.note in a.measure]


def add_marks(
    xml: ET.Element, page: NDArray, reader: RapidOCR, cyrillic: RapidOCR | None = None
) -> None:
    rows = [row for part in xml.findall("part") for row in systems(part)]
    rows.sort(key=lambda row: median(a.y for a in row))
    rejoin_wrapped_rows(rows)
    readings = []
    finger_systems = []
    for i, row in enumerate(rows):
        unit = spacing(page, row)
        restore_printed_rests(row, page, unit)
        repair_shared_stems(row, page, unit)
        check_phrases(row, page, unit, xml)
        check_arc_positions(row, page, unit, xml)
        close_bass_phrases(row, page, unit, xml)
        check_transfer_guides(row, page, unit)
        centers = [median(a.y for a in row if a.staff == s) for s in {a.staff for a in row}]
        top = max(0, int(min(centers) - 17 * unit))
        bottom = min(len(page), int(max(centers) + 11 * unit))
        if i:
            top = max(top, int((max(a.y for a in rows[i - 1]) + min(a.y for a in row)) / 2))
        if i + 1 < len(rows):
            bottom = min(bottom, int((max(a.y for a in row) + min(a.y for a in rows[i + 1])) / 2))
        if bottom <= top:
            continue
        image = page[top:bottom]
        check_fermatas(row, image, top, unit)
        wedges = hairpins(image, unit)
        for wedge in wedges:
            left, right, y, kind = wedge
            anchors = wedge_anchors(rows, row, wedges, wedge, top, unit)
            add_wedge(anchors, left, right, y + top, kind)
        pedal_symbols = pedal_shapes(page, int(max(centers)), bottom, unit)
        # Recognition-only calls on a glyph change the reader settings.
        result = reader(image, use_det=True, use_cls=True)
        if (
            not isinstance(result, RapidOCROutput)
            or result.boxes is None
            or result.txts is None
            or result.scores is None
        ):
            check_forte(row, image, top, unit, reader)
            add_pedals(row, pedal_symbols, unit)
            continue
        if i == 0 and cyrillic is not None:
            place_multilingual_tempo(xml, row, result, top, unit)
        check_trills(row, image, top, unit, result)
        digit_row = align_digit_runs(row, image, top, unit)
        heads = digit_anchors(digit_row, image, top, unit)
        digit_row, heads = align_digit_pairs(digit_row, heads, image, top, unit, result)
        triplets = triplet_marks(row, image, top, unit)
        digit_boxes = []
        digit_image = image
        for box, raw_text, confidence in zip(result.boxes, result.txts, result.scores, strict=True):
            x, y = box.min(axis=0)
            section = section_label(row, image, top, unit, box, raw_text, confidence)
            if section is not None:
                target, label = section
                digit_image = hide_label_index(digit_image, box, label, unit)
                ET.SubElement(direction(target, "above"), "rehearsal").text = label
                continue
            w, h = box.max(axis=0) - box.min(axis=0)
            if (
                raw_text in ("Ped.", "Ped", "Red.", "Sed.", "*", "✻", "米", "✱")
                and confidence > 0.5
            ):
                pedal_symbols.append((float(x + w / 2), float(top + y + h / 2), raw_text))
                continue
            if not 0.65 * unit < h < 4.4 * unit:
                continue
            crop = image[int(y) : int(y + h), int(x) : int(x + w)]
            text, score, dx = refine_expression(raw_text, confidence, crop, unit, reader, cyrillic)
            verified = (text == "mf" and score >= 0.99) or (
                text in ("mf", "più") and score > 0.70 and confirmed_dynamic(reader, crop, text)
            )
            if score < 0.90 and not verified:
                continue
            if is_footnote(text, crop, unit):
                continue
            if score > 0.98 and text.isdigit():
                digit_boxes.append((float(x + w / 2), float(y + h / 2), text))
            reading = text.strip()
            if "[" in text and "]" in text:
                reading = translated_words(text, crop, cyrillic)
            targets = heads if reading == "p" and dx else row
            attach(
                digit_row if reading.isdigit() else targets,
                reading,
                float(x) + dx,
                float(top + y + h / 2),
                float(w),
                unit,
                verified,
                heads,
                triplets,
            )
            if re.search(r"cresc|dim\.|rit\.|rall\.", text):
                add_dashes(row, image, top, int(x + w), int(y + h / 2), unit)
        readings.append((top, unit, result))
        finger_systems.append((heads, digit_image, top, unit, result))
        recover_digits(digit_row, digit_image, top, unit, digit_boxes, heads, triplets)
        place_stacked_fingerings(row, result, top, unit)
        place_chord_digits(row, image, top, unit, result)
        place_voice_digits(row, image, top, unit, result)
        place_cross_staff_digits(row, heads, image, top, unit, result)
        recover_small_digits(digit_row, heads, image, top, unit, digit_boxes)
        recover_staff_digits(heads, image, top, unit, digit_boxes)
        place_distant_digits(digit_row, heads, image, top, unit, result, triplets)
        check_finger_fermatas(row, image, top, unit, result)
        add_pedals(row, pedal_symbols, unit)
        check_forte(row, image, top, unit, reader)
        place_directions(row, image, top, unit, result)
        reconcile_hairpins(row, image, top, unit, wedges)
        extend_transfer_wedges(row, image, top, unit, wedges)
        align_word_wedges(row, unit, result, wedges)
        reconcile_dynamic_evidence(row, image, top, unit, result)
        place_expressions(row, image, top, unit, result, reader)
        check_note_evidence(row, image, top, unit, result)
        # Without a fingering row, dots near beams may be punctuation or
        # part of a dashed octave line. Leave those measures to the decoder.
        if fingered := _fingered_measures(row):
            check_voice_articulations(fingered, image, top, unit)
            check_printed_articulations(_fingered_measures(heads), image, top, unit)
    recover_inner_fingerings(rows, page, readings)
    recover_upper_fingerings(finger_systems)
    check_stem_articulations([_fingered_measures(row) for row in rows], page)
    eprint("Performance pass:", len(rows), "staff systems")
