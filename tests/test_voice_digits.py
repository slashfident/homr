import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.performance import Anchor
from homr.voice_digits import place_voice_digits


class TestVoiceDigits(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.high = self.note("F5", 1, 60, 100, "5", 5)
        self.rewind()
        # A displaced third anchor sits over the first note in the sequence.
        self.inner = [
            self.note("A4", 2, 60, 128, "1"),
            self.note("C5", 2, 134, 115, "43"),
            self.note("B4", 2, 62, 124, "51", below=True),
            self.note("A4", 2, 210, 128, "2"),
            self.note("G4", 2, 260, 134, ""),
        ]
        self.rewind()
        self.bass = [
            self.note("C3", 3, x, 280, v)
            for x, v in zip([60, 110, 160, 210, 260], ["", "2", "1", "2", "1"], strict=True)
        ]
        self.row = [self.high, *self.inner, *self.bass]
        self.image = np.full((300, 330), 255, np.uint8)
        self.symbols = [
            (60, 160, "5"),
            (60, 200, "1"),
            (110, 200, "2"),
            (160, 200, "1"),
            (210, 200, "2"),
            (260, 200, "1"),
            (110, 86, "4"),
            (160, 86, "3"),
            (210, 86, "2"),
        ]
        for x, y, value in self.symbols:
            cv2.putText(self.image, value, (x - 11, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
        cv2.ellipse(self.image, (49, 180), (20, 28), 0, 100, 260, 0, 3)
        cv2.ellipse(self.image, (271, 180), (20, 28), 0, -80, 80, 0, 3)

    def note(
        self,
        pitch: str,
        voice: int,
        x: int,
        y: int,
        values: str,
        duration: int = 1,
        below: bool = False,
    ) -> Anchor:
        note = ET.SubElement(self.measure, "note")
        p = ET.SubElement(note, "pitch")
        ET.SubElement(p, "step").text = pitch[0]
        ET.SubElement(p, "octave").text = pitch[1]
        ET.SubElement(note, "duration").text = str(duration)
        ET.SubElement(note, "voice").text = str(voice)
        ET.SubElement(note, "staff").text = "2" if voice == 3 else "1"
        if values:
            tech = ET.SubElement(ET.SubElement(note, "notations"), "technical")
            for value in values:
                ET.SubElement(tech, "fingering", placement="below" if below else "above").text = (
                    value
                )
        return Anchor(self.measure, note, x, y + 30)

    def rewind(self) -> None:
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "5"

    def apply(self) -> None:
        # The final digit is omitted from OCR but visible inside the parentheses.
        symbols = [s for s in self.symbols if s[0] != 260]
        boxes = np.array([
            [[x - 18, y - 19], [x + 18, y - 19], [x + 18, y + 19], [x - 18, y + 19]]
            for x, y, _ in symbols
        ])
        result = Mock(
            spec=RapidOCROutput,
            boxes=boxes,
            txts=[s[2] for s in symbols],
            scores=[1.0] * len(symbols),
        )
        place_voice_digits(self.row, self.image, 30, 20, result)

    def test_stack_then_inner_voice_in_time_order(self) -> None:
        self.apply()
        self.apply()
        treble = [self.high, *self.inner]
        self.assertEqual(
            [a.note.findtext(".//fingering[@placement='above']") for a in treble],
            ["5", "1", "4", "3", "2", None],
        )
        self.assertEqual(
            [a.note.findtext(".//fingering[@alternate='yes'][@placement='below']") for a in treble],
            list("512121"),
        )
        self.assertTrue(all(a.note.find("notations") is None for a in self.bass))

    def test_without_closing_parenthesis_leave_unchanged(self) -> None:
        self.image[:, 275:] = 255
        before = ET.tostring(self.measure)
        self.apply()
        self.assertEqual(ET.tostring(self.measure), before)

    def test_skip_competing_moving_voices(self) -> None:
        next(self.high.note.iter("duration")).text = "1"
        next(self.measure.iter("backup")).findall("duration")[0].text = "1"
        before = ET.tostring(self.measure)
        self.apply()
        self.assertEqual(ET.tostring(self.measure), before)

    def test_do_not_move_substitution(self) -> None:
        next(self.bass[-1].note.iter("fingering")).set("substitution", "yes")
        self.apply()
        self.assertIsNone(self.measure.find(".//fingering[@alternate='yes']"))
        self.assertEqual(self.bass[-1].note.findtext(".//fingering"), "1")

    def test_preserve_other_notations_on_source(self) -> None:
        ET.SubElement(next(self.bass[-1].note.iter("notations")), "slur", type="stop")
        self.apply()
        self.assertIsNotNone(self.bass[-1].note.find("notations/slur"))
        self.assertIsNone(self.bass[-1].note.find("notations/technical"))
