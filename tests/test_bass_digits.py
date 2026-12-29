import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.bass_digits import align_digit_runs
from homr.performance import Anchor, attach


class TestDigitRuns(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.row = []
        self.image = np.full((160, 440), 255, dtype=np.uint8)
        for i, step in enumerate("CDFEGFED"):
            note = ET.SubElement(measure, "note")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "3"
            ET.SubElement(note, "duration").text = "1"
            ET.SubElement(note, "staff").text = "2"
            ET.SubElement(note, "beam").text = "continue"
            x, y = 40 + 50 * i, 100 - 8 * "CDEFGAB".index(step)
            cv2.ellipse(self.image, (x, y), (11, 9), 0, 0, 360, 0, -1)
            # The fourth anchor lies on the second head. The fifth falls
            # between two heads, outside the ordinary digit search radius.
            self.row.append(Anchor(measure, note, {1: 102, 3: 90, 4: 215}.get(i, x), y + 100))

    def test_follow_printed_heads_without_changing_original_anchors(self) -> None:
        digits = align_digit_runs(self.row, self.image, 100, 16)
        self.assertEqual([a.x for a in digits], list(range(40, 440, 50)))
        self.assertEqual(self.row[3].x, 90)
        attach(digits, "5", 84, 150, 12, 16)
        attach(digits, "3", 84, 248, 12, 16)
        attach(digits, "1", 234, 120, 12, 16)
        self.assertEqual([f.text for f in self.row[1].note.findall(".//fingering")], ["5", "3"])
        self.assertIsNone(self.row[3].note.find(".//fingering"))
        self.assertEqual(self.row[4].note.findtext(".//fingering"), "1")

    def test_require_complete_unambiguous_scan(self) -> None:
        self.image[:, :60] = 255
        self.assertIs(align_digit_runs(self.row, self.image, 100, 16), self.row)
        cv2.ellipse(self.image, (40, 92), (11, 9), 0, 0, 360, 0, -1)
        self.assertIs(align_digit_runs(self.row, self.image, 100, 16), self.row)

    def test_leave_polyphony_alone(self) -> None:
        voice = ET.SubElement(self.row[1].note, "voice")
        voice.text = "2"
        self.assertIs(align_digit_runs(self.row, self.image, 100, 16), self.row)
        voice.text = "1"
        ET.SubElement(self.row[3].note, "chord")
        self.assertIs(align_digit_runs(self.row, self.image, 100, 16), self.row)
