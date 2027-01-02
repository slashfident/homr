import unittest
import xml.etree.ElementTree as ET

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.performance import Anchor
from homr.small_digits import _add
from homr.upper_fingerings import _between, _column, _paired, recover_upper_fingerings


def _digits(a: Anchor) -> list[tuple[str | None, str | None]]:
    return [(f.text, f.get("placement")) for f in a.note.iter("fingering")]


class TestUpperFingerings(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")

    def note(
        self, x: int, y: int, step: str, stem: str, voice: int, staff: int = 1, beam: str = ""
    ) -> Anchor:
        n = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(n, "pitch")
        ET.SubElement(pitch, "step").text = step
        ET.SubElement(pitch, "octave").text = "4"
        ET.SubElement(n, "duration").text = "1"
        ET.SubElement(n, "voice").text = str(voice)
        ET.SubElement(n, "staff").text = str(staff)
        ET.SubElement(n, "stem").text = stem
        if beam:
            ET.SubElement(n, "beam").text = beam
        return Anchor(self.measure, n, x, y)

    def test_follow_stems_when_voices_cross(self) -> None:
        up = self.note(100, 110, "D", "up", 1)
        down = self.note(101, 100, "F", "down", 2)
        _add(down, "above", "5")
        _add(down, "below", "3")
        slur = ET.SubElement(down.note.findall("notations")[0], "slur", type="start")
        column = [(100.0, 60.0, "5"), (101.0, 150.0, "3")]
        for _ in range(2):
            _column(up, down, column, 10)
            self.assertEqual(_digits(up), [("5", "above")])
            self.assertEqual(_digits(down), [("3", "below")])
            self.assertIs(down.note.find("notations/slur"), slur)

    def test_recover_upper_digit_only_when_lower_mark_agrees(self) -> None:
        up = self.note(115, 90, "G", "up", 1)
        down = self.note(85, 110, "E", "down", 2)
        _add(down, "above", "3")
        _column(up, down, [(100, 30, "5"), (100, 50, "2")], 10)
        self.assertEqual(_digits(up), [])
        _column(up, down, [(100, 30, "5"), (100, 50, "3")], 10)
        self.assertEqual(_digits(up), [("5", "above")])
        self.assertEqual(_digits(down), [("3", "above")])

    def test_keep_explicit_substitution(self) -> None:
        up = self.note(100, 110, "D", "up", 1)
        down = self.note(101, 100, "F", "down", 2)
        _add(up, "below", "3")
        next(up.note.iter("fingering")).set("substitution", "yes")
        before = ET.tostring(self.measure)
        _column(up, down, [(100, 60, "5"), (101, 150, "3")], 10)
        self.assertEqual(ET.tostring(self.measure), before)

    def test_between_staves_requires_two_confirming_digits(self) -> None:
        upper = self.note(100, 70, "G", "up", 1)
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "1"
        lower = self.note(100, 160, "C", "up", 5, 2)
        b = self.note(130, 170, "D", "up", 5, 2)
        c = self.note(160, 165, "E", "up", 5, 2)
        _add(upper, "below", "3")
        _add(b, "above", "2")
        _add(c, "above", "1")
        aligned = {n: n for n in [upper, lower, b, c]}
        digits = [(100.0, 110.0, "3"), (130.0, 113.0, "2")]
        _between(aligned, digits, 10)
        self.assertEqual(_digits(lower), [])
        _between(aligned, [*digits, (160, 116, "1")], 10)
        self.assertEqual(_digits(upper), [])
        self.assertEqual(_digits(lower), [("3", "above")])

    def test_different_digits_on_repeated_beamed_pitch(self) -> None:
        a = self.note(100, 100, "C", "down", 2, beam="end")
        b = self.note(130, 100, "C", "down", 2, beam="begin")
        _add(b, "above", "4")
        _paired(
            {a: a, b: b},
            {(a, "above"): (0.98, 100, 60, "4"), (b, "above"): (0.99, 130, 60, "3")},
            10,
        )
        self.assertEqual(_digits(a), [("4", "above")])
        self.assertEqual(_digits(b), [("3", "above")])

    def test_move_unison_mark_to_moving_voice(self) -> None:
        a = self.note(100, 100, "C", "up", 1, beam="begin")
        b = self.note(145, 95, "D", "up", 1, beam="continue")
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "2"
        sustained = self.note(100, 100, "C", "down", 2)
        _add(sustained, "above", "2")
        _paired(
            {n: n for n in [a, b, sustained]},
            {(a, "above"): (0.9, 100, 55, "2"), (b, "above"): (0.8, 145, 52, "1")},
            10,
        )
        self.assertEqual(_digits(sustained), [])
        self.assertEqual(_digits(a), [("2", "above")])
        self.assertEqual(_digits(b), [("1", "above")])

    def test_no_inference_from_a_section_label(self) -> None:
        a = self.note(100, 100, "C", "up", 1, beam="begin")
        result = RapidOCROutput(
            boxes=np.array([[[70, 30], [115, 30], [115, 60], [70, 60]]]),
            txts=("IIA²",),
            scores=(1.0,),
        )
        recover_upper_fingerings([([a], np.full((120, 180), 255, np.uint8), 0, 12, result)])
        self.assertEqual(_digits(a), [])
