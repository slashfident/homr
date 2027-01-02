import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.performance import Anchor
from homr.small_hairpins import Wedge
from homr.transfer_wedges import extend_transfer_wedges


class TestTransferWedges(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.row: list[Anchor] = []
        self.image = np.full((300, 420), 255, np.uint8)
        self.wedges: list[Wedge] = [(50, 332, 120, "diminuendo")]
        self.start = self._mark("diminuendo")
        self._note("G", "1", "2", "begin", 48)
        self._note("F", "1", "2", "continue", 86)
        self.stop = self._mark("stop")
        self._note("E", "1", "2", "continue", 127)
        self._note("D", "2", "2", "end", 162)
        # A separate voice resumes the phrase after a backup.
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "8"
        ET.SubElement(ET.SubElement(self.measure, "forward"), "duration").text = "8"
        self._note("C", "2", "5", "begin", 201)
        self._note("D", "2", "5", "continue", 240)
        self._note("C", "2", "5", "continue", 265)
        self._note("B", "2", "5", "continue", 289)
        self._note("A", "2", "5", "end", 333)
        for i, typ in ((0, "start"), (-1, "stop")):
            ET.SubElement(
                ET.SubElement(self.row[i].note, "notations"), "slur", type=typ, number="3"
            )
        for x, y in [(160, 200), (200, 208), (240, 200), (274, 208), (308, 216), (356, 224)]:
            cv2.ellipse(self.image, (x, y), (11, 9), 0, 0, 360, 0, -1)

    def _mark(self, kind: str) -> ET.Element:
        d = ET.SubElement(self.measure, "direction", placement="below")
        ET.SubElement(ET.SubElement(d, "direction-type"), "wedge", type=kind, number="1")
        ET.SubElement(d, "staff").text = "1"
        return d

    def _note(self, step: str, staff: str, voice: str, beam: str, x: int) -> None:
        n = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(n, "pitch")
        ET.SubElement(pitch, "step").text = step
        ET.SubElement(pitch, "octave").text = "3" if step in ("A", "B") else "4"
        ET.SubElement(n, "duration").text = "2"
        ET.SubElement(n, "voice").text = voice
        ET.SubElement(n, "staff").text = staff
        ET.SubElement(n, "beam").text = beam
        self.row.append(Anchor(self.measure, n, x, 100 if staff == "1" else 260))

    def _apply(self) -> None:
        extend_transfer_wedges(self.row, self.image, 48, 16, self.wedges)

    def test_follow_the_last_printed_head_before_the_tip(self) -> None:
        before = _times(self.measure)
        self._apply()
        self._apply()
        before[self.stop] = before[self.row[-2].note]
        self.assertEqual(_times(self.measure), before)
        self.assertEqual(self.stop.findtext("staff"), "1")
        self.assertEqual(self.stop.get("placement"), "below")
        self.assertEqual([item.tag for item in self.stop], ["direction-type", "offset", "staff"])

    def _unchanged(self) -> None:
        before = ET.tostring(self.measure)
        self._apply()
        self.assertEqual(before, ET.tostring(self.measure))

    def test_same_pitch_contour_required(self) -> None:
        next(self.row[-2].note.iter("step")).text = "D"
        self._unchanged()

    def test_missing_head_is_ambiguous(self) -> None:
        self.image[:, 290:324] = 255
        self._unchanged()

    def test_requires_beam_crossing(self) -> None:
        next(self.row[3].note.iter("voice")).text = "5"
        self._unchanged()

    def test_unrelated_slur(self) -> None:
        next(self.row[-1].note.iter("slur")).set("number", "4")
        self._unchanged()

    def test_no_interference_with_other_wedges(self) -> None:
        mark = self._mark("crescendo")
        self.measure.remove(mark)
        self.measure.insert(list(self.measure).index(self.row[-3].note), mark)
        self._unchanged()

    def test_no_reassignment_above_treble(self) -> None:
        self.start.set("placement", "above")
        self.stop.set("placement", "above")
        self._unchanged()

    def test_two_possible_wedges(self) -> None:
        self.wedges.append((52, 336, 140, "diminuendo"))
        self._unchanged()
