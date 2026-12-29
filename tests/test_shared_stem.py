import unittest
import xml.etree.ElementTree as ET

import numpy as np

from homr.performance import Anchor
from homr.shared_stem import repair_shared_stems


class TestSharedStem(unittest.TestCase):
    def setUp(self) -> None:
        fixture = """
        <measure>
          <forward><duration>2</duration></forward>
          <note><rest/><duration>2</duration><voice>1</voice><type>16th</type><staff>1</staff></note>
          <forward><duration>4</duration></forward>
          <backup><duration>8</duration></backup>
        </measure>
        """
        self.measure = ET.fromstring(fixture)  # noqa: S314
        self.rest = self.measure[1]
        self.row = [Anchor(self.measure, self.rest, 80, 81)]
        for i, step in enumerate("EFGA"):
            note = ET.SubElement(self.measure, "note")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "5"
            ET.SubElement(note, "duration").text = "2"
            ET.SubElement(note, "voice").text = "2"
            ET.SubElement(note, "type").text = "16th"
            ET.SubElement(note, "stem").text = "down"
            ET.SubElement(note, "staff").text = "1"
            for number in ("1", "2"):
                ET.SubElement(note, "beam", number=number).text = "end" if i % 2 else "begin"
            self.row.append(Anchor(self.measure, note, 50 + i * 30, 87 - i * 8))
        first = self.row[1].note
        ET.SubElement(ET.SubElement(first, "notations"), "slur", type="start")
        self.image = np.full((160, 160), 255, dtype=np.uint8)
        self.image[73:88, 71:90] = 0  # head
        self.image[30:78, 87:90] = 0  # up
        self.image[82:136, 71:74] = 0  # down
        self.image[86:90, 96:100] = 0  # augmentation dot

    def test_share_pitch_keep_voice_lengths_and_restore_beams(self) -> None:
        for _ in range(2):
            repair_shared_stems(self.row, self.image, 16)
        notes = self.measure.findall("note")
        self.assertEqual(notes, [a.note for a in self.row])
        self.assertEqual([n.findtext("pitch/step") for n in notes], list("FGAEF"))
        self.assertEqual([n.findtext("duration") for n in notes], ["2", "2", "2", "2", "6"])
        self.assertEqual([n.findtext("voice") for n in notes], list("11122"))
        self.assertEqual([n.findtext("stem") for n in notes], ["up"] * 3 + ["down"] * 2)
        self.assertEqual(
            [n.findtext("beam") for n in notes], ["begin", "continue", "end", "begin", "end"]
        )
        self.assertEqual(notes[3].findall("beam")[1].text, "forward hook")
        self.assertIsNotNone(notes[3].find("notations/slur"))
        self.assertEqual(len(notes[4].findall("beam")), 1)
        self.assertEqual(notes[4].findtext("type"), "eighth")
        self.assertIsNotNone(notes[4].find("dot"))
        self.assertEqual([f.findtext("duration") for f in self.measure.findall("forward")], ["2"])

    def _unchanged(self) -> None:
        before = ET.tostring(self.measure)
        repair_shared_stems(self.row, self.image, 16)
        self.assertEqual(before, ET.tostring(self.measure))

    def test_slur_follows_moving_voice(self) -> None:
        shared = self.row[2].note
        slur = ET.SubElement(ET.SubElement(shared, "notations"), "slur", type="start", number="1")
        repair_shared_stems(self.row, self.image, 16)
        self.assertIs(self.rest.find("notations/slur"), slur)
        self.assertIsNone(shared.find("notations"))

    def test_ambiguous_slur_stop(self) -> None:
        ET.SubElement(ET.SubElement(self.row[2].note, "notations"), "slur", type="stop")
        self._unchanged()

    def test_requires_dot(self) -> None:
        self.image[86:90, 96:100] = 255
        self._unchanged()

    def test_requires_both_stems(self) -> None:
        self.image[30:70, 87:90] = 255
        self._unchanged()

    def test_requires_a_filled_head(self) -> None:
        self.image[73:88, 74:87] = 255
        self._unchanged()

    def test_requires_exact_gap_in_other_voice(self) -> None:
        self.measure[2][0].text = "2"
        self._unchanged()

    def test_requires_simultaneous_notes(self) -> None:
        self.measure[0][0].text = "4"
        self.measure[3][0].text = "10"
        self._unchanged()

    def test_does_not_break_an_existing_beam(self) -> None:
        self.row[-1].note.findall("beam")[0].text = "continue"
        self._unchanged()

    def test_does_not_split_chords(self) -> None:
        ET.SubElement(self.row[-1].note, "chord")
        self._unchanged()
