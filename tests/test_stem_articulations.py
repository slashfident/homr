import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.performance import Anchor
from homr.stem_articulations import _check_system


class TestStemArticulations(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((220, 320), 255, np.uint8)
        self.row: list[Anchor] = []
        self.measure = ET.Element("measure")

    def note(self, x: int, kind: str, stem: str = "up", beam: str = "") -> ET.Element:
        note = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = "B"
        ET.SubElement(pitch, "octave").text = "4"
        ET.SubElement(note, "duration").text = "2"
        ET.SubElement(note, "voice").text = "1" if stem == "up" else "2"
        ET.SubElement(note, "type").text = kind
        ET.SubElement(note, "stem").text = stem
        ET.SubElement(note, "staff").text = "1"
        if beam:
            ET.SubElement(note, "beam").text = beam
        if kind in ("half", "quarter"):
            ET.SubElement(note, "dot")
        if kind == "half":
            ET.SubElement(note, "tie", type="start")
        ET.SubElement(note, "notations")
        self.row.append(Anchor(self.measure, note, x, 200))
        return note

    def mark(self, note: ET.Element, *names: str) -> None:
        group = ET.SubElement(next(note.iter("notations")), "articulations")
        for name in names:
            ET.SubElement(group, name)

    def check(self) -> None:
        _check_system(self.row, self.image, 80, 16)
        once = ET.tostring(self.measure)
        _check_system(self.row, self.image, 80, 16)
        self.assertEqual(once, ET.tostring(self.measure))

    def accent(self, x: int) -> None:
        for y in (52, 66):
            cv2.line(self.image, (x - 18, y), (x + 18, 59), 0, 2)

    def test_single_accent_over_repeated_pitch(self) -> None:
        short = self.note(84, "eighth", beam="end")
        held = self.note(140, "half")
        self.mark(short, "accent")
        self.mark(held, "accent")
        self.accent(147)
        self.check()
        self.assertIsNone(short.find(".//articulations"))
        self.assertIsNotNone(held.find(".//accent"))

    def test_do_not_collapse_two_printed_accents(self) -> None:
        self.mark(self.note(84, "eighth", beam="end"), "accent")
        self.mark(self.note(140, "half"), "accent")
        self.accent(84)
        self.accent(147)
        self.check()
        self.assertEqual(len(self.measure.findall(".//accent")), 2)

    def test_displaced_accent_next_to_held_note(self) -> None:
        held = self.note(110, "half")
        ET.SubElement(next(held.iter("notations")), "slur", type="stop")
        self.accent(151)
        self.check()
        self.assertIsNotNone(held.find(".//accent"))
        self.assertIsNotNone(held.find(".//slur"))

    def test_displaced_accent_after_mid_measure_system_break(self) -> None:
        prev = self.note(265, "eighth")
        self.row[-1] = Anchor(self.measure, prev, 265, 90)
        held = self.note(110, "half")
        ET.SubElement(next(held.iter("notations")), "slur", type="stop")
        self.accent(151)
        self.check()
        self.assertIsNotNone(held.find(".//accent"))

    def test_same_line_neighbour_cannot_borrow_accent(self) -> None:
        self.note(60, "eighth")
        held = self.note(110, "half")
        ET.SubElement(next(held.iter("notations")), "slur", type="stop")
        self.accent(151)
        self.check()
        self.assertIsNone(held.find(".//accent"))

    def test_tenuto_needs_a_dash_beside_accent(self) -> None:
        note = self.note(150, "half")
        self.mark(note, "accent", "tenuto")
        self.accent(157)
        self.image[80:84, 138:160] = 0
        self.check()
        self.assertIsNotNone(note.find(".//tenuto"))
        self.image[80:84, 138:160] = 255
        self.check()
        self.assertIsNone(note.find(".//tenuto"))
        self.assertIsNotNone(note.find(".//accent"))

    def test_dotted_notes_require_both_dashes(self) -> None:
        self.mark(self.note(90, "quarter"), "tenuto")
        b = self.note(190, "quarter")
        self.image[140:144, 80:102] = 0
        self.check()
        self.assertIsNone(b.find(".//tenuto"))
        self.image[132:136, 190:212] = 0
        self.check()
        self.assertIsNotNone(b.find(".//tenuto"))

    def test_two_beamed_dots_on_the_lower_voice(self) -> None:
        self.note(120, "eighth", "down", "begin")
        self.note(190, "eighth", "down", "end")
        for x in (110, 178):
            cv2.circle(self.image, (x, 180), 4, 0, -1)
        self.check()
        self.assertFalse(self.measure.findall(".//staccato"))
        self.image[155:167, 107:181] = 0
        self.check()
        self.assertEqual(len(self.measure.findall(".//staccato")), 2)

    def test_shared_upper_dot_over_beam(self) -> None:
        short = self.note(120, "16th", "up", "begin")
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "2"
        held = self.note(120, "quarter", "down")
        self.mark(held, "staccato", "staccatissimo")
        cv2.circle(self.image, (114, 55), 4, 0, -1)
        self.check()
        self.assertIsNone(short.find(".//staccato"))
        self.image[67:77, 116:210] = 0
        self.check()
        self.assertIsNotNone(short.find(".//staccato"))
        self.assertIsNone(held.find(".//articulations"))

    def test_digit_foot_at_slur_end_keeps_separate_dot(self) -> None:
        note = self.note(150, "16th", beam="end")
        ET.SubElement(note, "beam").text = "end"
        notes = next(note.iter("notations"))
        ET.SubElement(notes, "slur", type="stop")
        ET.SubElement(ET.SubElement(notes, "technical"), "fingering", placement="below").text = "1"
        self.mark(note, "staccato")
        self.image[129:147, 150:154] = 0
        self.image[144:148, 143:159] = 0
        cv2.circle(self.image, (150, 100), 4, 0, -1)
        self.check()
        self.assertIsNotNone(note.find(".//staccato"))
        self.image[90:110, 140:160] = 255
        self.check()
        self.assertIsNone(note.find(".//staccato"))
        self.assertEqual(note.findtext(".//fingering"), "1")
