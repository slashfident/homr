import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.bass_phrases import close_bass_phrases
from homr.performance import Anchor


class TestBassPhrases(unittest.TestCase):
    def setUp(self) -> None:
        self.page = np.full((850, 1024), 255, np.uint8)
        self.xml = ET.Element("score-partwise")
        self.measure = ET.SubElement(ET.SubElement(self.xml, "part"), "measure")
        self.row: list[Anchor] = []
        self.note(600, 124, 5, 6)
        self.destination = self.note(190, 556, 5, 1, "begin")
        self.next_phrase = self.note(230, 564, 5, 1, "continue", "start")
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "8"
        self.source = self.note(602, 146, 6, 3, "", "start")
        self.note(800, 150, 6, 3)
        for i in range(310):
            y = round(161 + 32 * (1 - (i / 155 - 1) ** 2))
            cv2.circle(self.page, (610 + i, y), 2, 0, -1)
        for i in range(47):
            y = round(614 + 10 * (1 - (i / 23 - 1) ** 2))
            cv2.circle(self.page, (141 + i, y), 2, 0, -1)

    def note(
        self, x: int, y: int, voice: int, duration: int, beam: str = "", slur: str = ""
    ) -> ET.Element:
        note = ET.SubElement(self.measure, "note")
        ET.SubElement(note, "pitch")
        ET.SubElement(note, "duration").text = str(duration)
        ET.SubElement(note, "staff").text = "2"
        ET.SubElement(note, "voice").text = str(voice)
        ET.SubElement(note, "stem").text = "down" if voice == 6 else "up"
        if beam:
            ET.SubElement(note, "beam").text = beam
        if slur:
            ET.SubElement(ET.SubElement(note, "notations"), "slur", type=slur, number="2")
        self.row.append(Anchor(self.measure, note, x, y))
        return note

    def test_pair_across_backup_without_reusing_an_active_number(self) -> None:
        ET.SubElement(
            ET.SubElement(self.row[0].note, "notations"), "slur", type="start", number="3"
        )
        close_bass_phrases(self.row, self.page, 16, self.xml)
        self.assertIsNotNone(self.source.find(".//slur[@type='start'][@number='4']"))
        self.assertIsNotNone(self.destination.find(".//slur[@type='stop'][@number='4']"))
        self.assertIsNotNone(self.next_phrase.find(".//slur[@type='start'][@number='2']"))
        before = ET.tostring(self.xml)
        close_bass_phrases(self.row, self.page, 16, self.xml)
        self.assertEqual(ET.tostring(self.xml), before)

    def test_require_the_printed_continuation(self) -> None:
        self.page[550:] = 255
        before = ET.tostring(self.xml)
        close_bass_phrases(self.row, self.page, 16, self.xml)
        self.assertEqual(ET.tostring(self.xml), before)

    def test_require_both_voices_to_join_in_time(self) -> None:
        self.row[-1].note.findall("duration")[0].text = "2"
        before = ET.tostring(self.xml)
        close_bass_phrases(self.row, self.page, 16, self.xml)
        self.assertEqual(ET.tostring(self.xml), before)

    def test_do_not_consume_tied_notes(self) -> None:
        ET.SubElement(self.destination, "tie", type="stop")
        close_bass_phrases(self.row, self.page, 16, self.xml)
        self.assertIsNone(self.destination.find(".//slur"))
