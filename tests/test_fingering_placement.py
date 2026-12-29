import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.fingering_placement import place_stacked_fingerings
from homr.performance import Anchor


class TestFingeringPlacement(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.high = self.note("C", 5, 1, 150)
        backup = ET.SubElement(self.measure, "backup")
        ET.SubElement(backup, "duration").text = "4"
        self.low = self.note("E", 4, 2, 175)
        self.row = [self.high, self.low]
        for a, digits, side in [(self.high, "15", "above"), (self.low, "2", "below")]:
            technical = ET.SubElement(ET.SubElement(a.note, "notations"), "technical")
            for digit in digits:
                ET.SubElement(technical, "fingering", placement=side).text = digit

    def note(self, step: str, octave: int, voice: int, y: int) -> Anchor:
        note = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = step
        ET.SubElement(pitch, "octave").text = str(octave)
        ET.SubElement(note, "duration").text = "4"
        ET.SubElement(note, "staff").text = "1"
        ET.SubElement(note, "voice").text = str(voice)
        return Anchor(self.measure, note, 100, y)

    def apply(self, dx: int = 0, dy: int = 20) -> None:
        boxes = np.array([
            [[x - 5, y - 7], [x + 5, y - 7], [x + 5, y + 7], [x - 5, y + 7]]
            for x, y in [(100, 20), (100 + dx, 20 + dy), (100, 102)]
        ])
        result = Mock(
            spec=RapidOCROutput, boxes=boxes, txts=("5", "1", "(2)"), scores=(1.0, 1.0, 1.0)
        )
        place_stacked_fingerings(self.row, result, 90, 10)

    def test_stack_uses_pitch_order_across_voices(self) -> None:
        self.apply()
        self.assertEqual([f.text for f in self.high.note.iter("fingering")], ["5"])
        primary, optional = self.low.note.iter("fingering")
        self.assertEqual(primary.text, "1")
        self.assertEqual(optional.text, "2")
        self.assertEqual(optional.get("alternate"), "yes")

    def test_explicit_chord_after_forward(self) -> None:
        self.measure.remove(self.measure[1])
        self.low.note.insert(0, ET.Element("chord"))
        forward = ET.Element("forward")
        ET.SubElement(forward, "duration").text = "3"
        self.measure.insert(0, forward)
        self.apply()
        self.assertEqual(self.low.note.findtext(".//fingering"), "1")

    def test_sequential_notes_keep_original_fingerings(self) -> None:
        self.measure.remove(self.measure[1])
        self.apply()
        self.assertEqual(len(list(self.high.note.iter("fingering"))), 2)

    def test_substitutions_and_horizontal_pairs_are_not_stacks(self) -> None:
        self.apply(dx=9, dy=2)
        self.assertEqual(len(list(self.high.note.iter("fingering"))), 2)
        next(self.high.note.iter("fingering")).set("substitution", "yes")
        self.apply()
        self.assertEqual(len(list(self.high.note.iter("fingering"))), 2)
