import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from homr.performance import Anchor
from homr.small_digits import recover_small_digits


class TestSmallDigits(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.row = []
        self.heads = []
        self.image = np.full((300, 400), 255, dtype=np.uint8)
        self.boxes = []
        for i, digit in enumerate("1234"):
            x = 40 + 40 * i
            note = ET.SubElement(self.measure, "note")
            ET.SubElement(note, "pitch")
            ET.SubElement(note, "beam").text = ("begin", "continue", "end", "begin")[i]
            head = Anchor(self.measure, note, x, 220)
            self.heads.append(head)
            self.row.append(replace(head, x=x - 4, y=178))
            cv2.putText(self.image, digit, (x - 10, 271), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 3)
            self.boxes.append((float(x), 260.0, digit))
        tech = ET.SubElement(ET.SubElement(self.row[3].note, "notations"), "technical")
        ET.SubElement(tech, "fingering", placement="above").text = "3"

    def apply(self) -> None:
        recover_small_digits(self.row, self.heads, self.image, 60, 16.0, self.boxes)

    def digits(self, side: str) -> list[str | None]:
        return [a.note.findtext(f".//fingering[@placement='{side}']") for a in self.row]

    def test_confirm_numbers_outside_original_window(self) -> None:
        self.apply()
        self.apply()
        self.assertEqual(self.digits("below"), list("1234"))
        self.assertEqual(self.digits("above"), [None, None, None, "3"])
        self.assertEqual(len(self.measure.findall(".//fingering")), 5)

    def test_never_reuse_an_assignable_box(self) -> None:
        self.row[0] = replace(self.row[0], y=250)
        self.apply()
        self.assertIsNone(self.digits("below")[0])

    def test_do_not_extend_window_between_staves(self) -> None:
        note = ET.SubElement(self.measure, "note")
        ET.SubElement(note, "staff").text = "2"
        lower = Anchor(self.measure, note, 200, 400)
        self.row.append(lower)
        self.heads.append(lower)
        self.apply()
        self.assertFalse(any(self.digits("below")))

    def test_skip_missing_ink(self) -> None:
        self.image.fill(255)
        self.apply()
        self.assertFalse(any(self.digits("below")))

    def test_skip_unverified_heads(self) -> None:
        self.heads = self.row
        self.apply()
        self.assertFalse(any(self.digits("below")))

    def test_skip_isolated_distant_number(self) -> None:
        self.boxes[0] = (40.0, 230.0, "1")
        self.apply()
        self.assertIsNone(self.digits("below")[0])

    def obscured(self, values: str) -> None:
        self.row = [replace(a, y=214) for a in self.row]
        self.image[125:128, :] = 0
        hits = [(0.68, float(a.x), 126.0, d) for a, d in zip(self.heads, values, strict=False)]
        with patch("homr.small_digits._above", side_effect=hits):
            self.apply()

    def test_require_complete_run_for_digits_touching_staff(self) -> None:
        self.obscured("121")
        self.assertEqual(self.digits("above"), ["1", "2", "1", "3"])

    def test_do_not_turn_repeated_stems_into_digits(self) -> None:
        self.obscured("111")
        self.assertEqual(self.digits("above"), [None, None, None, "3"])

    def test_do_not_join_two_beams(self) -> None:
        next(self.row[1].note.iter("beam")).text = "end"
        self.obscured("121")
        self.assertEqual(self.digits("above"), [None, None, None, "3"])

    def test_restore_one_clear_glyph(self) -> None:
        self.row = [replace(a, y=214) for a in self.row]
        cv2.putText(self.image, "4", (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 3)
        self.apply()
        self.assertEqual(self.digits("above"), ["4", None, None, "3"])

    def try_one(self) -> None:
        self.row = [replace(a, y=214) for a in self.row]
        with patch("homr.small_digits._above", side_effect=[(0.84, 40, 125, "1"), None, None]):
            self.apply()

    def test_staff_crossing_a_stem_does_not_make_a_one(self) -> None:
        self.image[95:154, 38:43] = 0
        self.image[109:114, 38:80] = 0
        self.image[118:121, :] = 0
        self.try_one()
        self.assertIsNone(self.digits("above")[0])

    def test_capital_d_upright_is_not_a_one(self) -> None:
        self.image[107:143, 37:44] = 0
        cv2.ellipse(self.image, (43, 125), (18, 16), 0, -90, 90, 0, 4)
        self.try_one()
        self.assertIsNone(self.digits("above")[0])

    def test_flag_on_one_with_crossing_staff_line(self) -> None:
        self.image[113:138, 38:43] = 0
        self.image[136:139, 34:46] = 0
        cv2.fillConvexPoly(self.image, np.array([(40, 113), (32, 122), (40, 122)]), 0)
        self.image[125:128, :] = 0
        self.try_one()
        self.assertEqual(self.digits("above")[0], "1")
