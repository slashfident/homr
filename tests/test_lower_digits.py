import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace

from homr.performance import Anchor, attach


class TestLowerDigits(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.row = []
        for step, x, y in [("D", 120, 64), ("C", 121, 142)]:
            note = ET.SubElement(measure, "note")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "3"
            ET.SubElement(note, "staff").text = "2"
            self.row.append(Anchor(measure, note, x, y))
        # The decoder places two nearby events on nearly the same column.
        # The detected head centers give the correct order and separation.
        self.heads = [
            replace(self.row[0], x=100, y=100),
            replace(self.row[1], x=130, y=108),
        ]

    def test_isolated_digit_under_first_head(self) -> None:
        attach(self.row, "3", 84, 186, 30, 16, heads=self.heads)
        first, second = self.row
        self.assertEqual(first.note.findtext(".//fingering[@placement='below']"), "3")
        self.assertIsNone(second.note.find(".//fingering"))

    def test_isolated_digit_above_second_head(self) -> None:
        attach(self.row, "1", 110, 22, 30, 16, heads=self.heads)
        first, second = self.row
        self.assertIsNone(first.note.find(".//fingering"))
        self.assertEqual(second.note.findtext(".//fingering[@placement='above']"), "1")

    def test_between_heads_preserves_original_choice(self) -> None:
        attach(self.row, "3", 96, 186, 30, 16, heads=self.heads)
        first, second = self.row
        self.assertIsNone(first.note.find(".//fingering"))
        self.assertEqual(second.note.findtext(".//fingering[@placement='below']"), "3")

    def test_unconfirmed_neighbor_cannot_steal_digit_from_refined_head(self) -> None:
        # The decoder locates the first event at the digit itself. Moving it
        # down to its head makes a later, unconfirmed anchor appear nearer.
        first = replace(self.row[0], x=100, y=80)
        later = replace(self.row[1], x=101, y=103)
        heads = [replace(first, x=103, y=115), later]
        attach([first, later], "4", 90, 82, 30, 20, heads=heads)
        self.assertEqual(first.note.findtext(".//fingering[@placement='above']"), "4")
        self.assertIsNone(later.note.find(".//fingering"))

    def test_outlying_digit_does_not_stack_on_adjacent_fingered_note(self) -> None:
        row = [replace(self.row[0], x=100, y=130), replace(self.row[1], x=130, y=90)]
        attach(row, "3", 90, 260, 20, 20, heads=row)
        attach(row, "1", 117, 260, 20, 20, heads=row)
        self.assertEqual([f.text for f in row[0].note.iter("fingering")], ["3"])
        self.assertIsNone(row[1].note.find(".//fingering"))
