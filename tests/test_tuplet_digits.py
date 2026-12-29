import unittest
import xml.etree.ElementTree as ET

import numpy as np

from homr.performance import Anchor
from homr.tuplet_digits import triplet_marks


class TestTupletDigits(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.row = []
        for i, step in enumerate("ABA"):
            note = ET.SubElement(measure, "note")
            ET.SubElement(ET.SubElement(note, "pitch"), "step").text = step
            ET.SubElement(note, "staff").text = "1"
            ET.SubElement(note, "voice").text = "1"
            ET.SubElement(note, "stem").text = "up"
            ET.SubElement(note, "beam").text = ("begin", "continue", "end")[i]
            timing = ET.SubElement(note, "time-modification")
            ET.SubElement(timing, "actual-notes").text = "3"
            ET.SubElement(timing, "normal-notes").text = "2"
            if i != 1:
                ET.SubElement(
                    ET.SubElement(note, "notations"), "tuplet", type="start" if i == 0 else "stop"
                )
            self.row.append(Anchor(measure, note, 40 + i * 32, 200))
        self.image = np.full((160, 180), 255, dtype=np.uint8)
        self.image[51:59, 40:123] = 0
        self._digit(82, 0.32)

    def _digit(self, center: int, slope: float) -> None:
        for row in range(24):
            x = center + round((12 - row) * slope)
            self.image[row + 20, x - 4 : x + 4] = 0

    def test_find_only_the_slanted_digit_in_a_pair(self) -> None:
        self._digit(55, 0)
        marks = triplet_marks(self.row, self.image, 100, 16)
        self.assertEqual(len(marks), 1)
        self.assertAlmostEqual(marks[0][0], 82, delta=1)
        self.assertEqual(marks[0][1], 132)

    def test_retain_upright_fingering(self) -> None:
        self.image[:48] = 255
        self._digit(82, 0)
        self.assertFalse(triplet_marks(self.row, self.image, 100, 16))

    def test_retain_digit_far_from_beam(self) -> None:
        self.image[51:59] = 255
        self.image[78:86, 40:123] = 0
        self.assertFalse(triplet_marks(self.row, self.image, 100, 16))

    def test_retain_digit_on_wrong_voice(self) -> None:
        next(self.row[1].note.iter("voice")).text = "2"
        self.assertFalse(triplet_marks(self.row, self.image, 100, 16))

    def test_require_complete_triplet(self) -> None:
        next(self.row[2].note.iter("tuplet")).set("type", "start")
        self.assertFalse(triplet_marks(self.row, self.image, 100, 16))

    def test_require_correct_ratio(self) -> None:
        next(self.row[0].note.iter("actual-notes")).text = "5"
        self.assertFalse(triplet_marks(self.row, self.image, 100, 16))

    def test_bad_image_or_spacing(self) -> None:
        self.assertFalse(triplet_marks(self.row, self.image[:0], 100, 16))
        self.assertFalse(triplet_marks(self.row, self.image, 100, float("nan")))
