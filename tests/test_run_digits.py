import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.performance import Anchor, attach
from homr.run_digits import align_digit_pairs


class TestDigitPairs(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.heads = []
        self.image = np.full((150, 150), 255, dtype=np.uint8)
        for i, step in enumerate("ED"):
            note = ET.SubElement(measure, "note")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "4"
            ET.SubElement(note, "type").text = "16th"
            ET.SubElement(note, "beam").text = ("begin", "end")[i]
            x, y = 50 + 36 * i, 90 + 8 * i
            cv2.ellipse(self.image, (x, y), (11, 9), 0, 0, 360, 0, -1)
            self.heads.append(Anchor(measure, note, x, y + 100))
        self.result = Mock(
            spec=RapidOCROutput,
            boxes=np.array([[[40, 20], [60, 44]], [[76, 20], [96, 44]]]),
            txts=("4", "3"),
            scores=(0.63, 0.99),
        )
        self.row = [replace(self.heads[0], x=66, y=160), replace(self.heads[1], x=106)]

    def test_colliding_digits_and_weak_reading(self) -> None:
        digits, heads = align_digit_pairs(self.row, self.heads, self.image, 100, 16, self.result)
        self.assertEqual(digits, self.heads)
        attach(digits, "3", 76, 132, 20, 16, heads=heads)
        self.assertIsNone(self.row[0].note.find(".//fingering"))
        self.assertEqual(self.row[1].note.findtext(".//fingering"), "3")

    def test_recover_displaced_last_head(self) -> None:
        last = replace(self.heads[1], x=54, y=175)
        row = [replace(self.heads[0], x=38), last]
        digits, heads = align_digit_pairs(
            row, [self.heads[0], last], self.image, 100, 16, self.result
        )
        self.assertEqual(digits, self.heads)
        self.assertEqual(heads, self.heads)
        attach(digits, "1", 44, 132, 20, 16, heads=heads)
        attach(digits, "2", 76, 132, 20, 16, heads=heads)
        self.assertEqual([a.note.findtext(".//fingering") for a in row], ["1", "2"])
        self.assertEqual(row[1].x, 54)

    def test_require_matching_pitch(self) -> None:
        self.image[:, 70:] = 255
        cv2.ellipse(self.image, (86, 82), (11, 9), 0, 0, 360, 0, -1)
        self.assertIs(
            align_digit_pairs(self.row, self.heads, self.image, 100, 16, self.result)[0], self.row
        )

    def test_exclude_chords(self) -> None:
        ET.SubElement(self.row[1].note, "chord")
        self.assertIs(
            align_digit_pairs(self.row, self.heads, self.image, 100, 16, self.result)[0], self.row
        )
