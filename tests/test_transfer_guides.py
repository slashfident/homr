import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.performance import Anchor
from homr.transfer_guides import check_transfer_guides


class TestTransferGuides(unittest.TestCase):
    def setUp(self) -> None:
        self.page = np.full((300, 300), 255, np.uint8)
        self.measure = ET.Element("measure")
        self.lower = self.note("2", 60, 240)
        self.upper = self.note("1", 220, 60)
        self.tie = ET.SubElement(self.upper.note, "tie", type="start")
        self.incoming = self.slur(self.lower, "stop", "4")
        self.start = self.slur(self.lower, "start", "2")
        self.stop = self.slur(self.upper, "stop", "1")

    def note(self, staff: str, x: int, y: int) -> Anchor:
        note = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = "G"
        ET.SubElement(pitch, "octave").text = "4" if staff == "1" else "3"
        ET.SubElement(note, "duration").text = "4"
        ET.SubElement(note, "staff").text = staff
        ET.SubElement(note, "notations")
        return Anchor(self.measure, note, x, y)

    def slur(self, anchor: Anchor, kind: str, number: str) -> ET.Element:
        return ET.SubElement(next(anchor.note.iter("notations")), "slur", type=kind, number=number)

    def apply(self) -> None:
        check_transfer_guides([self.lower, self.upper], self.page, 16)

    def test_only_drop_guide_endpoints(self) -> None:
        cv2.line(self.page, (80, 240), (200, 60), 0, 2)
        self.apply()
        self.apply()
        self.assertEqual(self.measure.findall(".//slur"), [self.incoming])
        self.assertIs(self.upper.note.find("tie"), self.tie)
        self.assertIsNone(self.upper.note.find("notations"))

    def test_require_visible_guide(self) -> None:
        before = ET.tostring(self.measure)
        self.apply()
        self.assertEqual(ET.tostring(self.measure), before)

    def test_protect_bowed_stroke(self) -> None:
        y = np.arange(60, 241)
        x = 200 - (y - 60) * 2 / 3 - 19 * np.sin((y - 60) * np.pi / 180)
        cv2.polylines(self.page, [np.column_stack((x, y)).astype(np.int32)], False, 0, 2)
        before = ET.tostring(self.measure)
        self.apply()
        self.assertEqual(ET.tostring(self.measure), before)

    def test_protect_real_crossing_beside_guide(self) -> None:
        cv2.line(self.page, (80, 240), (200, 60), 0, 2)
        self.stop.set("number", "2")
        before = ET.tostring(self.measure)
        self.apply()
        self.assertEqual(ET.tostring(self.measure), before)

    def test_require_outgoing_tie_and_adjacent_onsets(self) -> None:
        cv2.line(self.page, (80, 240), (200, 60), 0, 2)
        forward = ET.Element("forward")
        ET.SubElement(forward, "duration").text = "3"
        self.measure.insert(1, forward)
        self.apply()
        self.assertIn(self.start, self.measure.findall(".//slur"))
        self.measure.remove(forward)
        self.upper.note.remove(self.tie)
        self.apply()
        self.assertIn(self.start, self.measure.findall(".//slur"))
