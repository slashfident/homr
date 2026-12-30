import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.cross_staff_digits import place_cross_staff_digits
from homr.performance import Anchor


class TestCrossStaffDigits(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((320, 300), 255, np.uint8)
        self.measure = ET.Element("measure")
        self.row: list[Anchor] = []
        self.readings: list[tuple[int, int, str]] = []

    def note(
        self,
        pitch: str,
        voice: int,
        staff: int,
        x: int,
        y: int,
        beam: str,
        above: str = "",
        below: str = "",
    ) -> Anchor:
        note = ET.SubElement(self.measure, "note")
        p = ET.SubElement(note, "pitch")
        ET.SubElement(p, "step").text = pitch[0]
        ET.SubElement(p, "octave").text = pitch[1]
        ET.SubElement(note, "duration").text = "1"
        ET.SubElement(note, "voice").text = str(voice)
        ET.SubElement(note, "staff").text = str(staff)
        ET.SubElement(note, "beam").text = beam
        if above or below:
            tech = ET.SubElement(ET.SubElement(note, "notations"), "technical")
            for side, digits in [("above", above), ("below", below)]:
                for d in digits:
                    ET.SubElement(tech, "fingering", placement=side).text = d
        anchor = Anchor(self.measure, note, x, y + 20)
        self.row.append(anchor)
        return anchor

    def apply(self, heads: list[Anchor] | None = None) -> None:
        boxes = np.array([
            [[x - w, y - 15], [x + w, y - 15], [x + w, y + 15], [x - w, y + 15]]
            for x, y, text in self.readings
            for w in [len(text) * 16]
        ])
        result = Mock(
            spec=RapidOCROutput,
            boxes=boxes,
            txts=[s[2] for s in self.readings],
            scores=[1.0] * len(self.readings),
        )
        place_cross_staff_digits(self.row, heads or self.row, self.image, 20, 16, result)

    def crossing(self) -> None:
        self.note("D5", 1, 1, 100, 148, "begin", "1", "3")
        self.note("C5", 1, 1, 140, 156, "continue", "2")
        self.note("D5", 1, 1, 180, 148, "end", "1")
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "3"
        self.note("G4", 2, 2, 100, 288, "begin")
        self.note("A4", 2, 2, 140, 280, "continue")
        self.note("B4", 2, 1, 180, 164, "end")
        self.readings = [(100, 70, "1"), (100, 198, "3"), (180, 26, "3"), (180, 58, "1")]

    def test_interstaff_mark_and_distant_stack(self) -> None:
        self.crossing()
        self.apply()
        self.apply()
        self.assertEqual(
            [[f.text for f in a.note.iter("fingering")] for a in self.row],
            [["1"], ["2"], ["3"], ["3"], [], ["1"]],
        )
        self.assertIsNone(self.measure.find(".//fingering[@placement='below']"))

    def test_no_staff_change_preserves_original(self) -> None:
        self.crossing()
        next(self.row[-1].note.iter("staff")).text = "2"
        old = ET.tostring(self.measure)
        self.apply()
        self.assertEqual(ET.tostring(self.measure), old)

    def test_preserve_substitution_and_skip_incomplete_stack(self) -> None:
        self.crossing()
        list(self.row[0].note.iter("fingering"))[-1].set("substitution", "yes")
        self.readings.pop()
        old = ET.tostring(self.measure)
        self.apply()
        self.assertEqual(ET.tostring(self.measure), old)

    def run_heads(self) -> list[Anchor]:
        self.note("C5", 1, 1, 108, 140, "begin", "2")
        self.note("D5", 1, 1, 117, 185, "continue")
        self.note("E5", 1, 1, 152, 125, "end", "13")
        self.readings = [(132, 85, "213")]
        for x, y in [(100, 132), (132, 124), (164, 116)]:
            cv2.ellipse(self.image, (x, y), (11, 9), -20, 0, 360, 0, -1)
        return [replace(self.row[0], x=100, y=152), self.row[1], replace(self.row[2], x=164, y=136)]

    def test_merged_digits_follow_printed_pitch_order(self) -> None:
        self.apply(self.run_heads())
        self.assertEqual([a.note.findtext(".//fingering") for a in self.row], list("213"))

    def test_skip_missing_middle_head(self) -> None:
        heads = self.run_heads()
        self.image[:, 120:145] = 255
        old = ET.tostring(self.measure)
        self.apply(heads)
        self.assertEqual(ET.tostring(self.measure), old)
