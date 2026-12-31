import unittest
import xml.etree.ElementTree as ET

import numpy as np

from homr.accidental_evidence import restore_carried_naturals
from homr.performance import Anchor


class TestAccidentalEvidence(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.previous = self.add("natural", "0")
        self.target = self.add("flat", "-1")
        # E3 on the third space of a bass staff, with an intervening lower head.
        self.ink = np.zeros((120, 200), dtype=np.uint8)
        for line in range(20, 101, 20):
            self.ink[line : line + 2] = 1
        self.heads = [(30.0, 50.0), (90.0, 60.0), (140.0, 50.0)]

    def add(self, sign: str, alter: str) -> ET.Element:
        note = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = "E"
        ET.SubElement(pitch, "alter").text = alter
        ET.SubElement(pitch, "octave").text = "3"
        ET.SubElement(note, "voice").text = "2"
        ET.SubElement(note, "accidental").text = sign
        ET.SubElement(note, "staff").text = "2"
        return note

    def run_check(self) -> None:
        notes = [
            Anchor(self.measure, self.previous, 40, 350),
            Anchor(self.measure, self.target, 159, 310),
        ]
        restore_carried_naturals(notes, self.ink, self.heads, 20.0, (10, 300), 20.0, 26)

    def assert_unchanged(self) -> None:
        before = ET.tostring(self.measure)
        self.run_check()
        self.assertEqual(ET.tostring(self.measure), before)

    def test_unmarked_repeat_preserves_natural_without_printing_another_sign(self) -> None:
        self.run_check()
        self.assertIsNone(self.target.find("accidental"))
        self.assertEqual(self.target.findtext("pitch/alter"), "0")
        self.assertEqual(self.previous.findtext("accidental"), "natural")
        self.assert_unchanged()

    def test_even_a_partial_stroke_blocks_the_edit(self) -> None:
        self.ink[28:49, 108:110] = 1
        self.assert_unchanged()

    def test_no_assumption_about_open_space_or_displaced_signs(self) -> None:
        self.heads.pop(1)
        self.assert_unchanged()

    def test_chord_or_wrong_pitch_at_expected_x(self) -> None:
        self.heads.append((140.0, 60.0))
        self.assert_unchanged()
        self.heads.pop(-2)
        self.assert_unchanged()

    def test_tied_or_later_repeat_may_require_propagation(self) -> None:
        tie = ET.SubElement(self.target, "tie", type="start")
        self.assert_unchanged()
        self.target.remove(tie)
        self.add("flat", "-1")
        self.assert_unchanged()

    def test_require_same_voice_staff_octave_and_previous_explicit_natural(self) -> None:
        for path, replacement in (
            ("voice", "3"),
            ("staff", "1"),
            ("pitch/octave", "4"),
            ("accidental", "flat"),
        ):
            with self.subTest(path=path):
                element = self.previous.find(path)
                if element is None:
                    self.fail(path)
                original = element.text
                element.text = replacement
                self.assert_unchanged()
                element.text = original
