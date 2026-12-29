import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace

import cv2
import numpy as np

from homr.digit_check import digit_anchors, digit_target, is_footnote
from homr.performance import Anchor


class TestDigitCheck(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.row = []
        self.image = np.full((120, 250), 255, dtype=np.uint8)
        for i, step in enumerate("CDEFG"):
            note = ET.SubElement(measure, "note")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "5"
            ET.SubElement(note, "type").text = "16th"
            ET.SubElement(note, "staff").text = "1"
            x, y = 40 + i * 36, 80 - i * 8
            cv2.ellipse(self.image, (x, y), (11, 9), 0, 0, 360, 0, -1)
            self.row.append(Anchor(measure, note, x - 18, y + 100))

    def test_refine_head_placement_without_changing_originals(self) -> None:
        heads = digit_anchors(self.row, self.image, 100, 16)
        self.assertEqual(self.row[3].x, 130)
        self.assertEqual(heads[3].x, 148)
        self.assertEqual(heads[3].y, 156)
        self.assertIs(heads[3].note, self.row[3].note)
        self.assertIs(digit_target(self.row, None, 153, 100, 16), self.row[4])
        self.assertIs(digit_target(self.row, heads, 153, 100, 16), heads[3])

    def test_insufficient_evidence_leaves_positions_unchanged(self) -> None:
        self.image[:, 135:] = 255
        self.assertEqual(digit_anchors(self.row, self.image, 100, 16), self.row)

    def test_unreliable_spacing_leaves_positions_unchanged(self) -> None:
        self.assertIs(digit_anchors(self.row, self.image, 100, 5), self.row)

    def test_no_insertion_at_remote_position(self) -> None:
        self.assertIsNone(digit_target(self.row, self.row, 400, 100, 16))

    def test_distant_refinement_preserves_existing_digit(self) -> None:
        shifted = [replace(n, y=n.y + 150) for n in self.row]
        self.assertIs(digit_target(self.row, shifted, 130, 100, 16), self.row[3])

    def test_unclear_change_of_staff_keeps_existing_position(self) -> None:
        upper = replace(self.row[0], x=60, y=100)
        lower = replace(self.row[1], x=60, y=210)
        next(lower.note.iter("staff")).text = "2"
        heads = [upper, replace(lower, y=230)]
        self.assertIs(digit_target([upper, lower], heads, 60, 160, 16), lower)

    def test_marker_with_joined_parenthesis(self) -> None:
        glyph = np.full((60, 60), 255, dtype=np.uint8)
        cv2.rectangle(glyph, (14, 8), (22, 49), 0, -1)
        cv2.rectangle(glyph, (7, 45), (34, 49), 0, -1)
        cv2.ellipse(glyph, (29, 28), (15, 20), 0, -90, 90, 0, 3)
        self.assertTrue(is_footnote("1", glyph, 16))
        self.assertFalse(is_footnote("14", glyph, 16))
        self.assertFalse(is_footnote("1", cv2.resize(glyph, (31, 31)), 16))

    def test_large_plain_digit_is_not_a_footnote(self) -> None:
        glyph = np.full((60, 60), 255, dtype=np.uint8)
        cv2.rectangle(glyph, (14, 8), (22, 49), 0, -1)
        cv2.rectangle(glyph, (7, 45), (44, 49), 0, -1)
        self.assertFalse(is_footnote("1", glyph, 16))
