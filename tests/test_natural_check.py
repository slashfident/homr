import unittest
import xml.etree.ElementTree as ET

from homr.natural_check import _correct


class TestNaturalCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")

    def add(self, sign: str | None = None, staff: str = "1", octave: str = "5") -> ET.Element:
        note = ET.SubElement(self.measure, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = "E"
        ET.SubElement(pitch, "alter").text = "-1"
        ET.SubElement(pitch, "octave").text = octave
        ET.SubElement(note, "voice").text = "1"
        ET.SubElement(note, "type").text = "16th"
        if sign:
            ET.SubElement(note, "accidental").text = sign
        ET.SubElement(note, "stem").text = "up"
        ET.SubElement(note, "staff").text = staff
        return note

    def test_correct_flat_and_its_carry_only(self) -> None:
        first = self.add("flat")
        second = self.add()
        other_hand = self.add(staff="2")
        other_octave = self.add(octave="4")
        reset = self.add("flat")
        last = self.add()
        _correct(self.measure, first)
        self.assertEqual(first.findtext("accidental"), "natural")
        self.assertEqual(first.findtext("pitch/alter"), "0")
        self.assertEqual(second.findtext("pitch/alter"), "0")
        self.assertIsNone(second.find("accidental"))
        for n in [other_hand, other_octave, reset, last]:
            self.assertEqual(n.findtext("pitch/alter"), "-1")

    def test_courtesy_natural_is_inserted_before_stem_only_once(self) -> None:
        first = self.add()
        alter = first.find("pitch/alter")
        if alter is not None:
            alter.text = "0"
        _correct(self.measure, first)
        _correct(self.measure, first)
        self.assertEqual(
            [n.tag for n in first], ["pitch", "voice", "type", "accidental", "stem", "staff"]
        )
        self.assertEqual(first.findtext("accidental"), "natural")

    def test_no_partial_edits_to_ties(self) -> None:
        first = self.add("flat")
        ET.SubElement(self.add(), "tie", type="start")
        before = ET.tostring(self.measure)
        _correct(self.measure, first)
        self.assertEqual(ET.tostring(self.measure), before)

    def test_skip_conflicting_voices(self) -> None:
        first = self.add("flat")
        voice = self.add().find("voice")
        if voice is not None:
            voice.text = "2"
        before = ET.tostring(self.measure)
        _correct(self.measure, first)
        self.assertEqual(ET.tostring(self.measure), before)

    def test_do_not_cancel_a_carried_flat_without_a_printed_sign(self) -> None:
        self.add("flat")
        second = self.add()
        before = ET.tostring(self.measure)
        _correct(self.measure, second)
        self.assertEqual(ET.tostring(self.measure), before)
