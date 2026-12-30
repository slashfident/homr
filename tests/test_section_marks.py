import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.performance import Anchor
from homr.section_marks import check_finger_fermatas, section_label


class TestSectionMarks(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((220, 230), 255, dtype=np.uint8)
        self.measure = ET.Element("measure")
        self.note = ET.SubElement(self.measure, "note")
        ET.SubElement(self.note, "pitch")
        self.marks = ET.SubElement(self.note, "notations")
        ET.SubElement(ET.SubElement(self.marks, "articulations"), "accent")
        ET.SubElement(self.marks, "fermata")
        self.row = [Anchor(self.measure, self.note, 91, 170)]
        self.box = np.array([[45, 34], [137, 34], [137, 84], [45, 84]])
        self.image[42:78, 50:68] = 0
        self.image[46:74, 50:54] = 255
        self.image[46:74, 64:68] = 255
        self.image[42:78, 74:110] = 0
        self.image[42:54, 74:85] = 255
        self.image[63:78, 84:99] = 255

    def label(self, text: str) -> tuple[Anchor, str] | None:
        return section_label(self.row, self.image, 40, 16.0, self.box, text, 0.98)

    def one(self) -> None:
        self.image[40:60, 118:124] = 0
        self.image[42:45, 113:124] = 0
        self.image[56:60, 113:127] = 0

    def two(self) -> None:
        self.image[40:45, 114:132] = 0
        self.image[40:50, 114:119] = 0
        self.image[40:53, 127:132] = 0
        self.image[50:55, 115:132] = 0
        self.image[51:62, 113:118] = 0
        self.image[57:62, 113:132] = 0

    def test_require_the_printed_index(self) -> None:
        self.assertIsNone(self.label("IA"))
        self.assertIsNotNone(self.marks.find("fermata"))

    def test_raised_one_outside_ocr_box(self) -> None:
        self.one()
        self.box[:, 0] = np.minimum(self.box[:, 0], 114)
        self.assertEqual(self.label("IA"), (self.row[0], "IA¹"))

    def test_two_preserves_accent(self) -> None:
        self.two()
        self.assertEqual(self.label("IA?"), (self.row[0], "IA²"))
        self.assertIsNone(self.marks.find("fermata"))
        self.assertIsNotNone(self.marks.find("articulations/accent"))

    def test_roman_numeral_must_match(self) -> None:
        self.one()
        self.assertIsNone(self.label("IIA"))

    def test_exclude_conflicting_index(self) -> None:
        self.one()
        self.assertIsNone(self.label("IA²"))

    def test_keep_confirmed_fermata(self) -> None:
        self.two()
        with patch("homr.section_marks._upright", return_value=True):
            self.assertEqual(self.label("IA²"), (self.row[0], "IA²"))
        self.assertIsNotNone(self.marks.find("fermata"))

    def finger_change(self) -> None:
        self.image.fill(255)
        self.image[67:90, 80:97] = 0
        self.image[68:91, 106:126] = 0
        cv2.ellipse(self.image, (101, 57), (11, 9), 0, 180, 360, 0, 2)
        self.box = np.array([[74, 62], [133, 62], [133, 99], [74, 99]])
        tech = ET.SubElement(self.marks, "technical")
        ET.SubElement(tech, "fingering", placement="above").text = "3"

    def verify_change(self, text: str = "34") -> None:
        result = RapidOCROutput(boxes=np.array([self.box]), txts=(text,), scores=(1.0,))
        check_finger_fermatas(self.row, self.image, 40, 16.0, result)

    def test_finger_change(self) -> None:
        self.finger_change()
        self.verify_change()
        self.verify_change()
        self.assertIsNone(self.marks.find("fermata"))
        fingers = self.marks.findall("technical/fingering")
        self.assertEqual([f.text for f in fingers], ["3", "4"])
        self.assertEqual(fingers[1].get("substitution"), "yes")

    def test_keep_dot_inside_arc(self) -> None:
        self.finger_change()
        self.image[54:59, 99:104] = 0
        self.verify_change()
        self.assertIsNotNone(self.marks.find("fermata"))

    def test_skip_conflicting_finger(self) -> None:
        self.finger_change()
        self.verify_change("24")
        self.assertIsNotNone(self.marks.find("fermata"))

    def test_skip_fingering_already_on_neighbor(self) -> None:
        self.finger_change()
        other = ET.SubElement(self.measure, "note")
        ET.SubElement(other, "fingering", placement="above").text = "4"
        self.row.append(Anchor(self.measure, other, 116, 194))
        self.verify_change()
        self.assertIsNotNone(self.marks.find("fermata"))
