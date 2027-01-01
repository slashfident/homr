import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.arc_positions import check_arc_positions
from homr.performance import Anchor


class TestArcPositions(unittest.TestCase):
    def setUp(self) -> None:
        self.xml = ET.Element("score-partwise")
        part = ET.SubElement(self.xml, "part")
        self.measure = ET.SubElement(part, "measure")
        self.following = ET.SubElement(part, "measure")
        self.row: list[Anchor] = []
        self.page = np.full((300, 540), 255, np.uint8)

    def add(
        self, x: int, voice: int, mark: str = "", staff: int = 1, stem: str = "up"
    ) -> ET.Element:
        n = ET.SubElement(self.measure, "note")
        ET.SubElement(n, "duration").text = "1"
        ET.SubElement(n, "staff").text = str(staff)
        ET.SubElement(n, "voice").text = str(voice)
        ET.SubElement(n, "stem").text = stem
        if mark:
            ET.SubElement(ET.SubElement(n, "notations"), "slur", type=mark, number=str(staff))
        self.row.append(Anchor(self.measure, n, x, 125))
        return n

    def upper(self) -> tuple[ET.Element, ET.Element]:
        source = self.add(50, 1, "start")
        first = self.add(270, 1)
        second = self.add(340, 1)
        for n, kind in ((first, "start"), (second, "stop")):
            ET.SubElement(n, "tie", type=kind)
            ET.SubElement(ET.SubElement(n, "notations"), "tied", type=kind)
        self.add(390, 1)
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "4"
        self.add(55, 2, "start", stem="down")
        self.add(160, 2, "stop", stem="down")
        cv2.ellipse(self.page, (305, 119), (30, 8), 0, 180, 360, 0, 2)
        return source, first

    def lower(self) -> ET.Element:
        self.add(35, 6, "stop", 2, "down")
        dotted = self.add(70, 6, "start", 2, "down")
        ET.SubElement(dotted, "dot")
        start = self.add(100, 5, "start", 2)
        ET.SubElement(start, "beam").text = "begin"
        ET.SubElement(self.add(190, 5), "beam").text = "end"
        again = ET.SubElement(self.following, "note")
        ET.SubElement(again, "voice").text = "6"
        ET.SubElement(again, "staff").text = "2"
        ET.SubElement(ET.SubElement(again, "notations"), "slur", type="start", number="2")
        for y in range(120, 169, 12):
            self.page[y : y + 2] = 0
        return dotted

    def check(self) -> None:
        check_arc_positions(self.row, self.page, 12.0, self.xml)

    def assert_unchanged(self) -> None:
        before = ET.tostring(self.xml)
        self.check()
        self.assertEqual(ET.tostring(self.xml), before)

    def test_move_only_long_upper_arc_and_preserve_both_kinds_of_tie(self) -> None:
        source, target = self.upper()
        cv2.ellipse(self.page, (370, 77), (94, 29), 0, 180, 360, 0, 2)
        self.check()
        self.assertIsNone(source.find("notations"))
        self.assertIsNotNone(target.find("notations/slur[@type='start']"))
        self.assertIsNotNone(target.find("tie[@type='start']"))
        self.assertIsNotNone(target.find("notations/tied[@type='start']"))
        self.assertEqual(len(self.xml.findall(".//slur")), 3)
        self.assert_unchanged()

    def test_short_tie_and_competing_curves_do_not_identify_a_new_start(self) -> None:
        self.upper()
        self.assert_unchanged()
        for x in (145, 370):
            cv2.ellipse(self.page, (x, 77), (94, 29), 0, 180, 360, 0, 2)
        self.assert_unchanged()

    def test_preserve_correct_bass_and_crossing_marks(self) -> None:
        dotted = self.lower()
        self.check()
        self.assertIsNone(dotted.find("notations"))
        self.assertEqual(len(self.xml.findall(".//slur")), 3)
        self.assert_unchanged()

    def test_no_deletion_with_ink_below_the_staff_or_unreadable_staff(self) -> None:
        self.lower()
        self.page[190, 90:220] = 140
        self.assert_unchanged()
        self.page.fill(255)
        self.assert_unchanged()

    def test_keep_possible_incoming_stop_on_next_system(self) -> None:
        self.lower()
        ET.SubElement(self.following, "backup")
        other = ET.SubElement(self.following, "note")
        ET.SubElement(ET.SubElement(other, "notations"), "slur", type="stop", number="2")
        self.assert_unchanged()

    def test_no_change_without_beam_crossing(self) -> None:
        self.lower()
        self.row[-1].note.findall("staff")[0].text = "2"
        self.assert_unchanged()
