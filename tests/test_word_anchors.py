import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.direction_placement import _times
from homr.performance import Anchor, direction
from homr.word_anchors import align_word_wedges


class TestWordAnchors(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.row = []
        for staff, lengths in (("1", [4, 4]), ("2", [3, 5])):
            if staff == "2":
                ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "8"
            for x, length in zip((60, 100 if staff == "1" else 80), lengths, strict=True):
                note = ET.SubElement(self.measure, "note")
                ET.SubElement(note, "duration").text = str(length)
                ET.SubElement(note, "staff").text = staff
                self.row.append(Anchor(self.measure, note, x, 30 if staff == "1" else 160))
        ET.SubElement(direction(self.row[1], "below"), "wedge", type="crescendo")
        self.text = ET.SubElement(direction(self.row[3], "below"), "words")
        self.text.text = "più cresc."
        self.word = self.measure.findall("direction")[1]
        next(self.word.iter("staff")).text = "1"
        self.wedges = [(100, 160, 50, "crescendo")]
        self.box = [[80, 60], [170, 60], [170, 80], [80, 80]]

    def check(self, count: int = 1) -> None:
        result = Mock(
            spec=RapidOCROutput,
            boxes=np.array([self.box] * count),
            txts=(self.text.text or "",) * count,
            scores=(0.99,) * count,
        )
        align_word_wedges(self.row, 10.0, result, self.wedges)

    def test_move_from_opposite_voice_to_same_staff_start(self) -> None:
        before = _times(self.measure)
        self.assertEqual(before[self.word], 3)
        self.check()
        self.check()
        before[self.word] = 4
        self.assertEqual(_times(self.measure), before)
        self.assertEqual(len(self.measure.findall("direction")), 2)

    def test_modifier_keeps_the_placement_of_its_hairpin(self) -> None:
        self.text.text = "molto"
        self.measure.findall("direction")[0].set("placement", "above")
        self.check()
        self.assertEqual(self.word.get("placement"), "above")
        self.assertEqual(_times(self.measure)[self.word], 4)

    def unchanged(self, count: int = 1) -> None:
        original = ET.tostring(self.measure)
        self.check(count)
        self.assertEqual(ET.tostring(self.measure), original)

    def test_skip_ambiguous_boxes(self) -> None:
        self.unchanged(2)

    def test_skip_different_expression(self) -> None:
        self.text.text = "dim."
        self.unchanged()

    def test_skip_separate_word(self) -> None:
        self.wedges = [(100, 160, 25, "crescendo")]
        self.unchanged()

    def test_skip_unrelated_voice(self) -> None:
        ET.SubElement(self.word, "voice").text = "2"
        self.unchanged()

    def test_keep_existing_attack_on_intended_staff(self) -> None:
        self.measure.remove(self.word)
        self.measure.insert(0, self.word)
        self.unchanged()
