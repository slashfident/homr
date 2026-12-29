"""Place a vertical stack of printed fingerings on simultaneous pitches."""

import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

from rapidocr.utils.output import RapidOCROutput

if TYPE_CHECKING:
    from homr.performance import Anchor


def _pitch(note: ET.Element) -> int:
    return 7 * int(note.findtext("pitch/octave", "0")) + "CDEFGAB".index(
        note.findtext("pitch/step", "C")
    )


def _chords(row: list["Anchor"]) -> list[list["Anchor"]]:
    """Group notes by sounding onset, including voices written after a backup."""
    by_note = {a.note: a for a in row}
    result: list[list[Anchor]] = []
    for measure in dict.fromkeys(a.measure for a in row):
        time = onset = 0
        groups: dict[tuple[str, int], list[Anchor]] = {}
        for element in measure:
            length = int(element.findtext("duration", "0"))
            if element.tag == "backup":
                time -= length
            elif element.tag == "forward":
                time += length
            elif element.tag == "note":
                if element.find("chord") is None:
                    onset = time
                    time += length
                anchor = by_note.get(element)
                if anchor and element.find("pitch") is not None and element.find("grace") is None:
                    groups.setdefault((anchor.staff, onset), []).append(anchor)
        result.extend(group for group in groups.values() if len(group) > 1)
    return result


def place_stacked_fingerings(
    row: list["Anchor"], result: RapidOCROutput, top: int, unit: float
) -> None:
    """Redistribute existing fingerings only when a stack accounts for every pitch."""
    if result.boxes is None or result.txts is None or result.scores is None:
        return
    digits = [
        (float(box[:, 0].mean()), float(box[:, 1].mean()) + top, text)
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
        if score >= 0.95 and text.strip("()") in ("1", "2", "3", "4", "5")
    ]
    for group in _chords(row):
        group.sort(key=lambda a: _pitch(a.note), reverse=True)
        if len({_pitch(a.note) for a in group}) != len(group):
            continue
        for source in group:
            technical = source.note.find("notations/technical")
            if technical is None:
                continue
            for placement in ("above", "below"):
                fingers = technical.findall(f"fingering[@placement='{placement}']")
                if len(fingers) != len(group) or any(
                    f.get("substitution") == "yes" for f in fingers
                ):
                    continue
                by_value = {f.text: f for f in fingers}
                if len(by_value) != len(group):
                    continue
                stack = sorted(
                    (
                        (y, x, v)
                        for x, y, v in digits
                        if v in by_value
                        and abs(source.x - x) < 1.55 * unit
                        and abs(source.y - y) < 7 * unit
                        and (y < source.y) == (placement == "above")
                    ),
                    key=lambda item: item[0],
                )
                if len(stack) != len(group) or {v for _, _, v in stack} != set(by_value):
                    continue
                if any(
                    abs(x - x2) > 0.6 * unit or not 0.75 * unit < y2 - y < 3 * unit
                    for (y, x, _), (y2, x2, _) in zip(stack, stack[1:], strict=False)
                ):
                    continue
                if any(
                    abs(a.x - x) > 2 * unit
                    or (
                        a != source
                        and a.note.find(f"notations/technical/fingering[@placement='{placement}']")
                        is not None
                    )
                    for a, (_, x, _) in zip(group, stack, strict=True)
                ):
                    continue
                for target, (_, x, value) in zip(group, stack, strict=True):
                    if target == source:
                        continue
                    finger = by_value[value]
                    technical.remove(finger)
                    notations = target.note.find("notations")
                    if notations is None:
                        notations = ET.SubElement(target.note, "notations")
                    dest = notations.find("technical")
                    if dest is None:
                        dest = ET.SubElement(notations, "technical")
                    for other in dest.findall("fingering"):
                        if other.get("substitution") != "yes" and any(
                            v == f"({other.text})"
                            and abs(x - x2) < unit
                            and abs(target.y - y2) < 7 * unit
                            for x2, y2, v in digits
                        ):
                            other.set("alternate", "yes")
                    dest.insert(0, finger)
