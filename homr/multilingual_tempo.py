"""Reconcile a tempo heading with a translated subtitle mistaken for the title."""

import re
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from rapidocr.utils.output import RapidOCROutput

if TYPE_CHECKING:
    from homr.performance import Anchor

_LATIN = r"([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ .,'’-]+?)"
_MARK = r"\s*\*+\s*\)?\s*"
_TRANSLATION = r"\(([А-Яа-яЁё][А-Яа-яЁё .,'’-]+)\)"


def place_multilingual_tempo(
    xml: ET.Element, row: list["Anchor"], result: RapidOCROutput, top: int, unit: float
) -> None:
    """Keep the Latin reader's first line and the Cyrillic reader's translation."""
    title = xml.find("work/work-title")
    if (
        title is None
        or not title.text
        or not row
        or result.boxes is None
        or result.txts is None
        or result.scores is None
    ):
        return
    # The Cyrillic reader can misread Latin letters inside the same word.
    # Only use its parenthesized translation, never the mixed-script prefix.
    original = re.fullmatch(r"(.+?)" + _MARK + _TRANSLATION, title.text.strip())
    if original is None:
        return
    first = row[0]
    headings = []
    subtitles = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        x = float(box[:, 0].min())
        y = float(box[:, 1].mean()) + top
        if score < 0.9 or abs(x - first.x) > 8 * unit or y >= min(a.y for a in row):
            continue
        heading = re.fullmatch(_LATIN + _MARK, text.strip())
        subtitle = re.fullmatch(_LATIN + _MARK + r"\(.+\)", text.strip())
        if heading:
            headings.append((x, y, heading[1]))
        if subtitle and SequenceMatcher(None, original[1], subtitle[1]).ratio() >= 0.7:
            subtitles.append((x, y, subtitle[1]))
    if len(headings) != 1 or len(subtitles) != 1:
        return
    left, start, tempo = headings[0]
    x, y, words = subtitles[0]
    # A translated second line starts directly beneath the marked heading.
    if abs(left - x) > 1.5 * unit or not 1.5 * unit < y - start < 5 * unit:
        return
    title.text = tempo
    for line in (tempo, f"{words} ({original[2]})"):
        if any(e.text == line for e in first.measure.iter("words")):
            continue
        direction = ET.Element("direction", placement="above")
        ET.SubElement(ET.SubElement(direction, "direction-type"), "words").text = line
        ET.SubElement(direction, "staff").text = first.staff
        first.measure.insert(list(first.measure).index(first.note), direction)
