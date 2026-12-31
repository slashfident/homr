import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.dynamic_evidence import reconcile_dynamic_evidence
from homr.performance import Anchor


class TestDynamicEvidence(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.image = np.full((220, 540), 255, dtype=np.uint8)
        self.row: list[Anchor] = []

    def direction(self, name: str, other: str = "") -> ET.Element:
        element = ET.SubElement(self.measure, "direction", placement="below")
        kind = ET.SubElement(element, "direction-type")
        if name in ("p", "f"):
            dynamics = ET.SubElement(kind, "dynamics")
            ET.SubElement(dynamics, name)
            if other:
                ET.SubElement(dynamics, "other-dynamics").text = other
        else:
            ET.SubElement(kind, "words").text = name
        ET.SubElement(element, "staff").text = "1"
        return element

    def note(self, x: int, finger: str = "") -> None:
        note = ET.SubElement(self.measure, "note")
        ET.SubElement(note, "duration").text = "1"
        if finger:
            tech = ET.SubElement(ET.SubElement(note, "notations"), "technical")
            ET.SubElement(tech, "fingering", placement="below").text = finger
        self.row.append(Anchor(self.measure, note, x, 180))

    def check(self, *boxes: tuple[str, int, int, int, int]) -> None:
        result = Mock(
            spec=RapidOCROutput,
            boxes=np.array([[[x, y], [x + w, y + h]] for _, x, y, w, h in boxes]),
            txts=tuple(b[0] for b in boxes),
            scores=(0.99,) * len(boxes),
        )
        reconcile_dynamic_evidence(self.row, self.image, 100, 16, result)

    def test_confirm_explicit_word_before_dropping_conflicting_compound(self) -> None:
        guessed = self.direction("p", "dolce")
        plain = self.direction("p")
        word = self.direction("subito")
        self.note(100)
        self.check(("p dolce", 80, 120, 160, 40))
        self.assertIn(guessed, self.measure)
        self.check(("p subito", 80, 120, 160, 40))
        self.assertNotIn(guessed, self.measure)
        self.assertIn(plain, self.measure)
        self.assertIn(word, self.measure)

    def test_preserve_two_distinct_printed_dynamics(self) -> None:
        self.direction("sempre")
        first = self.direction("f")
        self.note(180)
        second = self.direction("f")
        self.note(280)
        word = ("sempre", 100, 120, 145, 44)
        trailing = ("f", 254, 121, 40, 45)
        self.check(word, trailing, ("f", 46, 120, 39, 43))
        self.assertIn(first, self.measure)
        self.check(word, trailing)
        self.assertNotIn(first, self.measure)
        self.assertIn(second, self.measure)

    def test_protect_forte_beside_fingering(self) -> None:
        self.direction("p")
        self.note(100)
        forte = self.direction("f")
        self.note(380, finger="4")
        piano = ("P2", 53, 134, 71, 50)
        four = ("4", 367, 120, 30, 34)
        self.image[125:149, 372:391] = 0
        self.image[132:176, 409:439] = 0
        self.check(piano, four)
        self.assertIn(forte, self.measure)
        self.image[132:176, 409:439] = 255
        self.check(piano, four)
        self.assertNotIn(forte, self.measure)
        self.assertEqual(self.row[1].note.findtext(".//fingering"), "4")

    def test_keep_direction_with_playback_data(self) -> None:
        self.direction("sempre")
        first = self.direction("f")
        ET.SubElement(first, "sound", dynamics="80")
        self.note(180)
        self.direction("f")
        self.note(280)
        self.check(("sempre", 100, 120, 145, 44), ("f", 254, 121, 40, 45))
        self.assertIn(first, self.measure)
