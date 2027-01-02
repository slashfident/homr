import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.performance import Anchor
from homr.printed_articulations import check_printed_articulations
from homr.type_definitions import NDArray


def _note(measure: ET.Element, x: int, voice: int, stem: str = "") -> Anchor:
    note = ET.SubElement(measure, "note")
    pitch = ET.SubElement(note, "pitch")
    ET.SubElement(pitch, "step").text = "C"
    ET.SubElement(pitch, "octave").text = str(6 - voice)
    ET.SubElement(note, "duration").text = "1"
    ET.SubElement(note, "voice").text = str(voice)
    ET.SubElement(note, "type").text = "eighth"
    if stem:
        ET.SubElement(note, "stem").text = stem
    return Anchor(measure, note, x, 100 + 56 * (voice - 1))


def _pair() -> list[Anchor]:
    measure = ET.Element("measure")
    notes = [_note(measure, x, 1, "up") for x in (60, 120, 180)]
    ET.SubElement(ET.SubElement(measure, "backup"), "duration").text = "3"
    return [*notes, _note(measure, 60, 2, "down")]


def _art(a: Anchor, *marks: str) -> None:
    arts = ET.SubElement(ET.SubElement(a.note, "notations"), "articulations")
    for tag in marks:
        ET.SubElement(arts, tag)


def _marks(a: Anchor) -> list[str]:
    return [n.tag for n in a.note.findall("notations/articulations/*")]


def _accent(image: NDArray, y: int, width: int = 36) -> None:
    for dy in (-8, 8):
        cv2.line(image, (60 - width // 2, y + dy), (60 + width // 2, y), 0, 1)


class TestPrintedArticulations(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((270, 240), 255, np.uint8)
        self.row = _pair()
        self.high, self.low = self.row[0], self.row[-1]

    def check(self) -> None:
        check_printed_articulations(self.row, self.image, 20, 16)

    def test_accent_follows_lower_stem_at_same_onset(self) -> None:
        _art(self.high, "accent")
        _accent(self.image, 196)
        self.check()
        self.assertIsNone(self.high.note.find("notations"))
        self.assertEqual(_marks(self.low), ["accent"])

    def test_leaves_wide_hairpins_and_ambiguous_pairs_alone(self) -> None:
        _art(self.high, "accent")
        _accent(self.image, 196, 60)
        self.check()
        self.assertEqual(_marks(self.high), ["accent"])
        self.image.fill(255)
        _accent(self.image, 196)
        _accent(self.image, 20)
        self.check()
        self.assertEqual(_marks(self.high), ["accent"])
        self.assertEqual(_marks(self.low), [])

    def test_round_dot_resolves_duplicate_or_wrong_wedge(self) -> None:
        _art(self.row[1], "staccatissimo", "staccato")
        _art(self.row[2], "staccatissimo")
        self.check()
        self.assertEqual(_marks(self.row[1]), ["staccatissimo", "staccato"])
        for x in (120, 180):
            cv2.circle(self.image, (x, 55), 3, 0, -1)
        self.check()
        self.assertEqual(_marks(self.row[1]), ["staccato"])
        self.assertEqual(_marks(self.row[2]), ["staccato"])

    def test_do_not_retry_an_ambiguous_dot_on_a_shared_head(self) -> None:
        self.low.note.findall("pitch/octave")[0].text = "5"
        cv2.circle(self.image, (55, 152), 3, 0, -1)
        cv2.line(self.image, (55, 80), (55, 142), 0, 2)
        self.check()
        self.assertEqual(_marks(self.low), [])

    def test_duet_requires_the_dot_and_its_stem(self) -> None:
        _art(self.high, "staccato")
        ET.SubElement(self.low.note, "beam").text = "begin"
        cv2.circle(self.image, (55, 208), 3, 0, -1)
        self.check()
        self.assertEqual(_marks(self.low), [])
        cv2.line(self.image, (55, 136), (55, 198), 0, 2)
        self.check()
        self.check()
        self.assertEqual(_marks(self.low), ["staccato"])
        self.assertEqual(_marks(self.high), ["staccato"])

    def test_stem_dot_at_slur_end_keeps_the_slur(self) -> None:
        a = self.row[1]
        ET.SubElement(a.note, "beam").text = "end"
        notation = ET.SubElement(a.note, "notations")
        ET.SubElement(notation, "slur", type="stop")
        cv2.circle(self.image, (124, 12), 3, 0, -1)
        cv2.line(self.image, (125, 22), (125, 80), 0, 2)
        self.check()
        self.assertEqual(_marks(a), ["staccato"])
        self.assertIsNotNone(notation.find("slur"))

    def test_dot_near_unbeamed_head_needs_a_matching_neighbour(self) -> None:
        measure = ET.Element("measure")
        self.row = [_note(measure, x, 1) for x in (60, 100, 140, 180)]
        cv2.circle(self.image, (60, 55), 3, 0, -1)
        self.check()
        self.assertEqual(_marks(self.row[0]), [])
        _art(self.row[1], "staccato")
        self.check()
        self.assertEqual(_marks(self.row[0]), ["staccato"])
