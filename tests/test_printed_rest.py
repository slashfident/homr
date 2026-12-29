import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.performance import Anchor
from homr.printed_rest import restore_printed_rests


class TestPrintedRest(unittest.TestCase):
    def setUp(self) -> None:
        data = """<measure>
            <note><rest/><duration>6</duration><voice>2</voice><type>16th</type><staff>1</staff></note>
            <forward><duration>42</duration></forward>
            <note><pitch/><duration>48</duration><voice>2</voice><staff>1</staff></note>
            <backup><duration>96</duration></backup>
            <forward><duration>6</duration></forward>
            <note><pitch/><duration>6</duration><voice>5</voice><type>16th</type>
                <stem>up</stem><staff>2</staff><beam number="1">begin</beam></note>
            <backup><duration>12</duration></backup>
            <note><pitch/><duration>24</duration><voice>6</voice><type>quarter</type>
                <stem>down</stem><staff>2</staff><notations><slur type="stop" number="2"/>
                <ornaments><trill-mark/></ornaments></notations></note>
            </measure>"""
        self.measure = ET.fromstring(data)  # noqa: S314
        self.rest = Anchor(self.measure, self.measure[0], 80, 58)
        self.trill = Anchor(self.measure, self.measure[-1], 80, 128)
        self.row = [self.rest, self.trill]
        self.image = np.full((180, 160), 255, dtype=np.uint8)
        cv2.line(self.image, (101, 30), (90, 74), 0, 2)
        self.add_flag(89, 36)
        self.add_flag(85, 52)

    def add_flag(self, x: int, y: int) -> None:
        cv2.circle(self.image, (x, y), 5, 0, -1)
        cv2.line(self.image, (x, y + 3), (x + 11, y - 2), 0, 2)

    def assert_unchanged(self, unit: float = 16) -> None:
        original = ET.tostring(self.measure)
        restore_printed_rests(self.row, self.image, unit)
        self.assertEqual(ET.tostring(self.measure), original)

    def test_move_rest_once_and_preserve_slur(self) -> None:
        restore_printed_rests(self.row, self.image, 16)
        self.assertIsNone(self.trill.note.find(".//trill-mark"))
        self.assertIsNotNone(self.trill.note.find("notations/slur"))
        self.assertIs(self.measure[3], self.rest.note)
        self.assertEqual(self.rest.staff, "2")
        self.assertEqual(self.rest.note.findtext("voice"), "5")
        self.assertEqual(self.rest.note.findtext("duration"), "6")
        self.assertEqual(self.measure[0].tag, "forward")
        self.assertEqual(self.measure[0].findtext("duration"), "48")
        self.assertEqual(len(self.measure.findall("forward")), 1)
        self.assertEqual(len(self.measure.findall("note/rest")), 1)
        self.assert_unchanged()

    def test_missing_second_flag(self) -> None:
        self.image[45:60, 75:94] = 255
        self.assert_unchanged()

    def test_other_mark_above_note(self) -> None:
        cv2.rectangle(self.image, (67, 25), (76, 35), 0, -1)
        self.assert_unchanged()

    def test_different_gap(self) -> None:
        self.measure[4][0].text = "12"
        self.assert_unchanged()

    def test_different_onset(self) -> None:
        self.measure[3][0].text = "90"
        self.measure[6][0].text = "18"
        self.assert_unchanged()

    def test_rest_printed_elsewhere(self) -> None:
        self.row[0] = Anchor(self.measure, self.rest.note, 80, 15)
        self.assert_unchanged()

    def test_ornament_with_attributes(self) -> None:
        self.trill.note.findall(".//trill-mark")[0].set("placement", "above")
        self.assert_unchanged()

    def test_existing_rest_notation(self) -> None:
        ET.SubElement(ET.SubElement(self.rest.note, "notations"), "fermata")
        self.assert_unchanged()

    def test_clipped_crop(self) -> None:
        self.image = self.image[:, :99]
        self.assert_unchanged()

    def test_unreliable_spacing(self) -> None:
        for unit in (0, float("nan"), float("inf")):
            self.assert_unchanged(unit)
