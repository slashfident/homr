import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.direction_placement import _times
from homr.hairpin_anchors import reconcile_hairpins
from homr.performance import Anchor


class TestHairpinAnchors(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.row: list[Anchor] = []
        self.image = np.full((300, 360), 255, np.uint8)

    def _note(self, step: str, beam: str, x: int, staff: str = "2", length: int = 2) -> ET.Element:
        note = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = step
        ET.SubElement(pitch, "octave").text = "4"
        ET.SubElement(note, "duration").text = str(length)
        ET.SubElement(note, "voice").text = "5" if length == 2 else "6"
        ET.SubElement(note, "stem").text = "up" if length == 2 else "down"
        ET.SubElement(note, "staff").text = staff
        ET.SubElement(note, "beam").text = beam
        self.row.append(Anchor(self.measure, note, x, 140 if staff == "2" else 60))
        return note

    def _mark(self, kind: str, side: str = "above") -> ET.Element:
        item = ET.SubElement(self.measure, "direction", placement=side)
        group = ET.SubElement(item, "direction-type")
        if kind in ("mf", "p"):
            ET.SubElement(ET.SubElement(group, "dynamics"), kind)
        else:
            ET.SubElement(group, "wedge", type=kind, number="2")
        ET.SubElement(item, "staff").text = "2"
        return item

    def _crossing(self) -> None:
        self._mark("crescendo")
        self._mark("mf")
        ET.SubElement(ET.SubElement(self.measure, "forward"), "duration").text = "2"
        first = self._note("A", "begin", 100)
        ET.SubElement(ET.SubElement(first, "notations"), "slur", type="start")
        self._note("B", "continue", 140)
        self._note("C", "continue", 180, "1")
        self._note("D", "end", 220, "1")
        self._mark("stop")
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "8"
        self._note("A", "end", 100, length=6)

    def _check(self) -> None:
        for _ in range(2):
            reconcile_hairpins(self.row, self.image, 20, 16, [(102, 224, 80, "crescendo")])

    def test_move_both_ends_and_dynamic_without_reordering_voices(self) -> None:
        self._crossing()
        original = list(self.measure)
        self._check()
        self.assertEqual(list(self.measure), original)
        times = _times(self.measure)
        directions = self.measure.findall("direction")
        self.assertEqual([times[d] for d in directions], [2, 2, 8])
        for d in directions:
            self.assertEqual(d.findtext("staff"), "2")
            self.assertEqual(d.get("placement"), "above")
            self.assertEqual([n.tag for n in d], ["direction-type", "offset", "staff"])

    def _unchanged(self) -> None:
        original = ET.tostring(self.measure)
        self._check()
        self.assertEqual(ET.tostring(self.measure), original)

    def test_requires_shared_pitch(self) -> None:
        self._crossing()
        ET.SubElement(next(self.row[-1].note.iter("pitch")), "alter").text = "1"
        self._unchanged()

    def test_requires_continuous_beam_across_staves(self) -> None:
        self._crossing()
        next(self.row[2].note.iter("beam")).text = "begin"
        self._unchanged()

    def test_does_not_replace_preexisting_offsets(self) -> None:
        self._crossing()
        self.measure[0].insert(1, ET.Element("offset"))
        self.measure[0][1].text = "1"
        self._unchanged()

    def _descending(self) -> None:
        self._note("E", "begin", 110)
        self._note("D", "continue", 151)
        self._mark("p", "below")
        self._note("C", "end", 187)
        cv2.line(self.image, (86, 196), (138, 204), 0, 2)
        cv2.line(self.image, (86, 212), (138, 204), 0, 2)
        cv2.rectangle(self.image, (145, 188), (176, 219), 0, 3)

    def test_short_diminuendo_before_piano(self) -> None:
        self._descending()
        self._check()
        times = _times(self.measure)
        directions = self.measure.findall("direction")
        self.assertEqual([times[d] for d in directions], [0, 2, 4])
        self.assertEqual(
            [w.get("type") for w in self.measure.iter("wedge")], ["diminuendo", "stop"]
        )
        for d in directions:
            self.assertEqual(d.findtext("staff"), "2")
            self.assertEqual(d.get("placement"), "below")

    def test_accent_without_adjacent_dynamic(self) -> None:
        self._descending()
        self.image[:, 142:] = 255
        self._unchanged()

    def test_filled_beam_does_not_count_as_hairpin(self) -> None:
        self._descending()
        self.image[196:213, 86:139] = 0
        self._unchanged()

    def test_does_not_split_chord(self) -> None:
        self._descending()
        self.row[0].note.insert(0, ET.Element("chord"))
        self._unchanged()
