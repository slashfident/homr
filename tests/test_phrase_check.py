import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.performance import Anchor
from homr.phrase_check import check_phrases


class TestPhraseCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.xml = ET.Element("score-partwise")
        part = ET.SubElement(self.xml, "part")
        self.measures = [ET.SubElement(part, "measure") for _ in range(3)]
        self.image = np.full((400, 500), 255, dtype=np.uint8)
        self.row: list[Anchor] = []

    def add(
        self,
        measure: int,
        x: int,
        y: int = 100,
        beam: str = "",
        voice: int = 2,
        staff: int = 1,
        mark: str = "",
        tie: str = "",
    ) -> ET.Element:
        parent = self.measures[measure]
        note = ET.SubElement(parent, "note")
        ET.SubElement(note, "pitch")
        ET.SubElement(note, "voice").text = str(voice)
        ET.SubElement(note, "staff").text = str(staff)
        ET.SubElement(note, "stem").text = "down" if staff == 1 else "up"
        if beam:
            ET.SubElement(note, "beam").text = beam
        if mark:
            ET.SubElement(ET.SubElement(note, "notations"), "slur", type=mark, number="1")
        if tie:
            ET.SubElement(note, "tie", type=tie)
        self.row.append(Anchor(parent, note, x, y))
        return note

    def stroke(self, left: int, right: int, height: int = 20) -> None:
        x = np.arange(60, 361)
        t = (x - 60) / 300
        y = left + (right - left) * t + 4 * height * t * (1 - t)
        cv2.polylines(self.image, [np.column_stack((x, y)).astype(np.int32)], False, 0, 3)

    def check(self) -> None:
        check_phrases(self.row, self.image, 12, self.xml)

    def unchanged(self) -> None:
        before = ET.tostring(self.xml)
        self.check()
        self.assertEqual(ET.tostring(self.xml), before)

    def test_interior_stop_under_one_continuous_arc(self) -> None:
        self.add(0, 60, mark="start")
        extra = self.add(1, 180, beam="begin", mark="stop")
        self.add(1, 260, beam="end")
        self.add(1, 360, mark="stop")
        self.unchanged()
        self.stroke(120, 120)
        cv2.line(self.image, (140, 80), (140, 170), 0, 3)
        self.check()
        self.assertIsNone(extra.find("notations"))
        self.assertEqual(len(self.xml.findall(".//slur")), 2)
        self.unchanged()

    def test_nested_curves_keep_both_stops(self) -> None:
        self.add(0, 30, mark="start")
        self.add(0, 60, mark="start")
        self.add(1, 180, beam="begin", mark="stop")
        self.add(1, 360, mark="stop")
        self.stroke(120, 120)
        self.unchanged()

    def crossing(self) -> ET.Element:
        self.add(0, 360, beam="end")
        start = self.add(0, 60, 180, beam="begin", staff=2, voice=5)
        self.add(0, 140, 160, beam="continue", staff=2, voice=5)
        self.add(0, 220, 100, beam="end", voice=5)
        return start

    def test_visible_curve_between_staves(self) -> None:
        start = self.crossing()
        self.stroke(200, 125)
        self.check()
        self.assertIsNotNone(start.find("notations/slur[@type='start']"))
        self.assertIsNotNone(self.row[0].note.find("notations/slur[@type='stop']"))
        self.unchanged()

    def test_straight_line_is_not_a_slur(self) -> None:
        self.crossing()
        self.stroke(200, 125, height=0)
        self.unchanged()

    def test_independent_voices(self) -> None:
        self.crossing()
        self.row[-1].note.findall("voice")[0].text = "3"
        self.stroke(200, 125)
        self.unchanged()

    def wedge(self) -> ET.Element:
        self.add(0, 50, beam="begin", tie="stop")
        start = self.add(0, 100, beam="continue", mark="start")
        self.add(0, 166, beam="end")
        self.add(0, 200, tie="start")
        self.add(1, 240, tie="stop")
        cv2.line(self.image, (100, 124), (166, 117), 0, 2)
        cv2.line(self.image, (100, 124), (166, 131), 0, 2)
        return start

    def test_unclosed_start_over_hairpin(self) -> None:
        start = self.wedge()
        self.check()
        self.assertIsNone(start.find("notations"))
        self.assertEqual(len(self.xml.findall(".//tie")), 3)
        self.unchanged()

    def test_later_closure_over_hairpin(self) -> None:
        self.wedge()
        self.add(2, 300, mark="stop")
        self.unchanged()

    def test_no_hairpin(self) -> None:
        self.wedge()
        self.image.fill(255)
        self.unchanged()
