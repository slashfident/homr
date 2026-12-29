import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.chord_digits import place_chord_digits
from homr.performance import Anchor


class TestChordDigits(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        for step, octave in [("D", "5"), ("B", "4")]:
            note = ET.SubElement(measure, "note")
            if len(measure) > 1:
                ET.SubElement(note, "chord")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = octave
            ET.SubElement(note, "duration").text = "4"
        self.high = Anchor(measure, measure[0], 50, 130)
        self.low = Anchor(measure, measure[1], 52, 150)
        self.row = [self.low, self.high]
        self.image = np.full((220, 200), 255, np.uint8)
        # Two clear single digits elsewhere in this system supply the templates.
        for x, y, digit in [(110, 30, "3"), (150, 30, "2"), (50, 30, "3"), (50, 70, "2")]:
            cv2.putText(self.image, digit, (x - 11, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)

    def add_digits(self, anchor: Anchor, digits: str, side: str = "above") -> None:
        tech = ET.SubElement(ET.SubElement(anchor.note, "notations"), "technical")
        for digit in digits:
            ET.SubElement(tech, "fingering", placement=side).text = digit

    def apply(self, reading: str = "32", width: int = 36, score: float = 1.0) -> None:
        boxes = np.array([
            [[x - w, y - h], [x + w, y - h], [x + w, y + h], [x - w, y + h]]
            for x, y, w, h in [
                (110, 30, 18, 19),
                (150, 30, 18, 19),
                (50, 50, width // 2, 40) if len(reading) == 2 else (50, 70, 18, 19),
            ]
        ])
        result = Mock(
            spec=RapidOCROutput, boxes=boxes, txts=("3", "2", reading), scores=(1.0, 1.0, score)
        )
        place_chord_digits(self.row, self.image, 30, 20, result)

    def test_tall_box_placed_by_pitch_even_with_reversed_input(self) -> None:
        self.add_digits(self.high, "23")
        self.apply()
        self.apply()
        self.assertEqual([f.text for f in self.high.note.iter("fingering")], ["3"])
        self.assertEqual([f.text for f in self.low.note.iter("fingering")], ["2"])

    def test_one_character_obscured_by_curve(self) -> None:
        self.add_digits(self.high, "2")
        cv2.line(self.image, (54, 18), (90, 14), 0, 2)
        self.apply("3?", score=0.51)
        self.assertEqual(self.high.note.findtext(".//fingering"), "3")
        self.assertEqual(self.low.note.findtext(".//fingering"), "2")

    def test_bottom_box_reassigns_existing_digits_only(self) -> None:
        self.add_digits(self.low, "23", "below")
        self.high = Anchor(self.high.measure, self.high.note, 50, 32)
        self.low = Anchor(self.low.measure, self.low.note, 52, 42)
        self.row = [self.high, self.low]
        self.apply("2")
        self.assertEqual(self.high.note.findtext(".//fingering"), "3")
        self.assertEqual(self.low.note.findtext(".//fingering"), "2")

    def test_do_not_guess_missing_glyph(self) -> None:
        self.add_digits(self.high, "2")
        self.image[:50, :85] = 255
        self.apply("3?", score=0.51)
        self.assertEqual(self.high.note.findtext(".//fingering"), "2")
        self.assertIsNone(self.low.note.find(".//fingering"))

    def test_single_box_does_not_authorize_an_extra_digit(self) -> None:
        self.add_digits(self.high, "2")
        self.apply("2")
        self.assertEqual(self.high.note.findtext(".//fingering"), "2")
        self.assertIsNone(self.low.note.find(".//fingering"))

    def test_ignore_unisons_and_other_staves(self) -> None:
        self.add_digits(self.high, "32")
        step, octave = self.low.note.findall("pitch/*")
        step.text, octave.text = "D", "5"
        self.apply()
        self.assertIsNone(self.low.note.find(".//fingering"))
        step.text, octave.text = "B", "4"
        ET.SubElement(self.low.note, "staff").text = "2"
        self.apply()
        self.assertIsNone(self.low.note.find(".//fingering"))

    def test_preserve_disagreement_horizontal_layout_and_substitution(self) -> None:
        self.add_digits(self.high, "32")
        self.apply("42")
        self.apply(width=100)
        next(self.high.note.iter("fingering")).set("substitution", "yes")
        self.apply()
        self.assertIsNone(self.low.note.find(".//fingering"))

    def test_preserve_already_assigned_chord(self) -> None:
        self.add_digits(self.high, "2")
        self.add_digits(self.low, "3")
        self.apply()
        self.assertEqual(self.high.note.findtext(".//fingering"), "2")
        self.assertEqual(self.low.note.findtext(".//fingering"), "3")
