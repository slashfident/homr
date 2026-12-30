import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace

import cv2
import numpy as np

from homr.performance import Anchor
from homr.staff_digits import recover_staff_digits


class TestStaffDigits(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.row = []
        self.image = np.full((300, 320), 255, dtype=np.uint8)
        self.boxes = []
        for i, step in enumerate("CDE"):
            note = ET.SubElement(measure, "note")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "4"
            ET.SubElement(note, "duration").text = "6"
            ET.SubElement(note, "beam").text = ("begin", "continue", "end")[i]
            x, y = 60 + i * 40, 136 - i * 8
            cv2.ellipse(self.image, (x, y), (11, 9), 0, 0, 360, 0, -1)
            self.row.append(Anchor(measure, note, x, y + 50))
            if i < 2:
                tech = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                ET.SubElement(tech, "fingering", placement="above").text = "43"[i]
                self.boxes.append((float(x), 55.0, "43"[i]))
        for i, digit in enumerate("1234"):
            x = 40 + 40 * i
            self.glyph(x, 255, digit)
            self.boxes.append((float(x), 255.0, digit))

    def glyph(self, x: int, y: int, digit: str) -> None:
        cv2.putText(self.image, digit, (x - 10, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 3)

    def read(self) -> list[tuple[str | None, str | None]]:
        recover_staff_digits(self.row, self.image, 50, 16.0, self.boxes)
        return [(f.get("placement"), f.text) for f in self.row[-1].note.iter("fingering")]

    def test_move_from_stem_to_confirmed_head(self) -> None:
        self.row[-1] = replace(self.row[-1], y=106)
        self.glyph(140, 55, "2")
        self.assertEqual(self.read(), [("above", "2")])
        self.assertEqual(self.read(), [("above", "2")])

    def test_horizontal_pair_below_staff(self) -> None:
        for a in self.row[:2]:
            next(a.note.iter("fingering")).set("placement", "below")
        self.boxes[:2] = [(80.0, 170.0, "43")]
        self.glyph(140, 174, "2")
        self.assertEqual(self.read(), [("below", "2")])

    def test_no_inferred_finger_without_ink(self) -> None:
        self.assertEqual(self.read(), [])

    def test_broken_beam(self) -> None:
        self.glyph(140, 55, "2")
        next(self.row[-1].note.iter("beam")).text = "begin"
        self.assertEqual(self.read(), [])

    def test_missing_head(self) -> None:
        self.glyph(140, 55, "2")
        self.image[100:140, 122:158] = 255
        self.assertEqual(self.read(), [])

    def test_competing_ocr(self) -> None:
        self.glyph(140, 55, "2")
        self.boxes.append((140.0, 55.0, "3"))
        self.assertEqual(self.read(), [])

    def test_reject_mismatched_fingering_run(self) -> None:
        self.glyph(140, 55, "2")
        self.boxes[1] = (100.0, 55.0, "4")
        self.assertEqual(self.read(), [])
