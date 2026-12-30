import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.below_chord import place_distant_digits
from homr.performance import Anchor


class TestDistantDigits(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.image = np.full((250, 300), 255, dtype=np.uint8)
        self.row = []
        for i, (step, x, y) in enumerate(
            [("A", 100, 56), ("E", 100, 80), ("F", 160, 72), ("G", 220, 64)]
        ):
            note = ET.SubElement(measure, "note")
            if i == 1:
                ET.SubElement(note, "chord")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "3"
            ET.SubElement(note, "duration").text = "1"
            cv2.ellipse(self.image, (x, y), (11, 9), 0, 0, 360, 0, -1)
            self.row.append(Anchor(measure, note, x, y + 100))

    def finger(self, index: int, value: str, side: str) -> None:
        tech = ET.SubElement(ET.SubElement(self.row[index].note, "notations"), "technical")
        ET.SubElement(tech, "fingering", placement=side).text = value

    def run_pass(self, boxes: list[tuple[int, int, int, str]], readings: list[str]) -> None:
        result = Mock(
            spec=RapidOCROutput,
            boxes=np.array([[[x - w, y - 16], [x, y + 16]] for x, y, w, _ in boxes]),
            txts=tuple(t for _, _, _, t in boxes),
            scores=(0.99,) * len(boxes),
        )
        with patch("homr.below_chord._read", side_effect=readings):
            place_distant_digits(self.row, self.row, self.image, 100, 16, result)

    def test_complete_vertical_pair(self) -> None:
        self.finger(1, "1", "below")
        self.run_pass([(110, 180, 20, "1"), (110, 212, 20, "5")], ["5", "1"])
        self.assertEqual(self.row[0].note.findtext(".//fingering"), "1")
        self.assertEqual(self.row[1].note.findtext(".//fingering"), "5")

    def test_require_matching_upper_reading(self) -> None:
        self.finger(1, "1", "below")
        self.run_pass([(110, 180, 20, "2"), (110, 212, 20, "5")], ["5"])
        self.assertIsNone(self.row[0].note.find(".//fingering"))
        self.assertEqual(self.row[1].note.findtext(".//fingering"), "1")

    def test_distant_parenthesized_digit_needs_opposite_fingering(self) -> None:
        self.run_pass([(180, 188, 40, "(3)")], ["3"])
        self.assertIsNone(self.row[2].note.find(".//fingering"))
        self.finger(2, "4", "above")
        self.run_pass([(180, 188, 40, "(3)")], ["3"])
        self.assertEqual(
            self.row[2].note.findtext(".//fingering[@placement='below'][@alternate='yes']"), "3"
        )

    def test_require_both_printed_run_endings(self) -> None:
        self.finger(2, "2", "above")
        boxes = [(180, 25, 80, "3 2"), (180, 150, 120, "43/2")]
        self.run_pass(boxes, ["2", "3"])
        self.assertEqual(len(self.row[2].note.findall(".//fingering")), 1)
        self.run_pass(boxes, ["2", "2"])
        self.assertEqual(self.row[2].note.findtext(".//fingering[@placement='below']"), "2")

    def test_isolated_reading_needs_a_matching_head_and_glyph(self) -> None:
        self.row[3] = replace(self.row[3], x=194)
        self.run_pass([(230, 25, 20, "2")], ["1"])
        self.assertIsNone(self.row[3].note.find(".//fingering"))
        self.run_pass([(230, 25, 20, "2")], ["2"])
        self.assertEqual(self.row[3].note.findtext(".//fingering[@placement='above']"), "2")
