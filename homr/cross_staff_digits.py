"""Use beamed voices and printed heads to disambiguate fingering columns."""

import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

from rapidocr.utils.output import RapidOCROutput

from homr.chord_digits import _DIGITS
from homr.digit_check import _heads, _pitch
from homr.direction_placement import _times
from homr.type_definitions import NDArray
from homr.voice_digits import Digit, _move

if TYPE_CHECKING:
    from homr.performance import Anchor


def _crossing(
    group: list["Anchor"], heads: list["Anchor"], digits: list[Digit], unit: float
) -> None:
    """Follow a beamed lower voice that finishes on the upper staff."""
    first, last = group[0], group[-1]
    if first.staff == last.staff or first.y - last.y < 5 * unit:
        return
    times = _times(first.measure)
    for lower in group:
        others = [
            a
            for a in heads
            if a.measure is first.measure
            and a.staff == last.staff
            and a.note.findtext("voice") != first.note.findtext("voice")
            and a.note.find("pitch") is not None
            and times[a.note] == times[lower.note]
            and _pitch(a) > _pitch(lower)
            and abs(a.x - lower.x) < unit
        ]
        if len(others) != 1 or lower.note.find("notations/technical/fingering") is not None:
            continue
        upper = others[0]
        column = sorted(
            (y, v)
            for x, y, v in digits
            if abs(x - lower.x) < 0.6 * unit and upper.y - 8.5 * unit < y < lower.y
        )
        if len(column) != 2:
            continue
        (y1, d1), (y2, d2) = column
        tech = upper.note.find("notations/technical")
        if tech is None:
            continue
        # A digit between the staves beside the first upward stem belongs
        # above the lower beam, even if the upper note is slightly closer.
        if lower is first and y1 < upper.y < y2 and 2 * unit < lower.y - y2 < 7 * unit:
            if tech.findtext("fingering[@placement='above']") != d1:
                continue
            side = "below"
        # Further along the beam both voices may share the upper staff.
        # The top digit can fall outside the ordinary single-mark radius.
        elif (
            lower.staff == upper.staff
            and 1.4 * unit < y2 - y1 < 2.7 * unit
            and y1 < upper.y - 7 * unit < y2 < upper.y
            and d1 != d2
        ):
            side = "above"
        else:
            continue
        matches = tech.findall(f"fingering[@placement='{side}']")
        if len(matches) != 1 or matches[0].text != d2:
            continue
        finger = matches[0]
        if finger.get("substitution") == "yes" or finger.get("alternate") == "yes":
            continue
        tech.remove(finger)
        if side == "above":
            ET.SubElement(tech, "fingering", placement="above").text = d1
        finger.set("placement", "above")
        notes = lower.note.find("notations")
        if notes is None:
            notes = ET.SubElement(lower.note, "notations")
        dest = notes.find("technical")
        if dest is None:
            dest = ET.SubElement(notes, "technical")
        dest.append(finger)


def _merged(
    group: list["Anchor"],
    originals: dict[ET.Element, "Anchor"],
    digits: list[Digit],
    points: list[tuple[int, int]],
    unit: float,
) -> None:
    """Confirm a merged OCR run against the printed pitch contour."""
    for i in range(len(group) - len(digits) + 1):
        run = group[i : i + len(digits)]
        if len({a.staff for a in run}) != 1 or abs(run[0].x - digits[0][0]) > 0.6 * unit:
            continue
        if (run[0].x, run[0].y) not in points or (run[-1].x, run[-1].y) not in points:
            continue
        counts = [
            len(a.note.findall("notations/technical/fingering[@placement='above']")) for a in run
        ]
        if 0 not in counts or max(counts) < 2:
            continue
        for anchor, (x, y, _) in zip(run, digits, strict=True):
            expected = run[0].y + (_pitch(run[0]) - _pitch(anchor)) * unit / 2
            if not (unit < expected - y < 7 * unit and abs(x - anchor.x) < 1.55 * unit):
                break
            if (
                sum(
                    abs(px - x) < 0.6 * unit and abs(py - expected) < 0.25 * unit
                    for px, py in points
                )
                != 1
            ):
                break
        else:
            _move([originals[a.note] for a in run], run, digits, unit, False)


def place_cross_staff_digits(
    row: list["Anchor"],
    heads: list["Anchor"],
    image: NDArray,
    top: int,
    unit: float,
    result: RapidOCROutput,
) -> None:
    if (
        result.boxes is None
        or result.txts is None
        or result.scores is None
        or unit < 8
        or not image.size
    ):
        return
    singles = []
    runs = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        if score < 0.98 or not set(text).issubset(_DIGITS):
            continue
        left, upper = box.min(axis=0)
        width, height = box.max(axis=0) - box.min(axis=0)
        y = float(upper + height / 2) + top
        if len(text) == 1:
            singles.append((float(left + width / 2), y, text))
        elif (
            3 <= len(text) <= 6
            and 1.5 * unit < width / len(text) < 3.5 * unit
            and height < 3 * unit
        ):
            runs.append(
                [(float(left + width * (i + 0.5) / len(text)), y, d) for i, d in enumerate(text)]
            )
    points = None
    originals = {a.note: a for a in row}
    groups: dict[tuple[ET.Element, str], list[Anchor]] = {}
    for a in heads:
        key = a.measure, a.note.findtext("voice", "1")
        beam = a.note.findtext("beam")
        if beam == "begin":
            groups[key] = []
        if (
            beam not in ("begin", "continue", "end")
            or a.note.find("pitch") is None
            or a.note.find("chord") is not None
            or a.note.find("grace") is not None
        ):
            groups.pop(key, None)
            continue
        if key not in groups:
            continue
        group = groups[key]
        group.append(a)
        if beam != "end":
            continue
        groups.pop(key)
        if len(group) < 3:
            continue
        _crossing(group, heads, singles, unit)
        for digits in runs:
            if group[0].x - unit <= digits[0][0] < digits[-1][0] <= group[-1].x + unit:
                if points is None:
                    points = _heads(image, top, unit)
                _merged(group, originals, digits, points, unit)
