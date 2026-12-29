import unittest
import xml.etree.ElementTree as ET

import numpy as np

from homr.fermata_check import check_fermatas
from homr.performance import Anchor


class TestFermataCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.row: list[Anchor] = []
        for staff, y in [(1, 125), (1, 160), (2, 290)]:
            if self.row:
                backup = ET.SubElement(self.measure, "backup")
                ET.SubElement(backup, "duration").text = "4"
            note = ET.SubElement(self.measure, "note")
            ET.SubElement(note, "pitch")
            ET.SubElement(note, "duration").text = "4"
            ET.SubElement(note, "staff").text = str(staff)
            self.row.append(Anchor(self.measure, note, 100, y))
        ET.SubElement(ET.SubElement(self.row[-1].note, "notations"), "fermata")
        self.image = np.full((300, 200), 255, dtype=np.uint8)
        # A small mask exercises geometry checks separately from the scan test.
        for dx in range(-20, 21):
            y = 34 + round(20 * (1 - (1 - (dx / 20) ** 2) ** 0.5))
            self.image[y : y + 6, 100 + dx] = 0
        self.image[52:60, 96:104] = 0

    def test_selects_top_voice_and_preserves_existing_notations(self) -> None:
        top = self.row[0].note
        ET.SubElement(ET.SubElement(top, "notations"), "slur", type="stop")
        for _ in range(2):
            check_fermatas(self.row, self.image, 10, 16)
        self.assertEqual(len(top.findall("notations/fermata")), 1)
        self.assertIsNotNone(top.find("notations/slur"))
        self.assertIsNone(self.row[1].note.find("notations/fermata"))

    def test_arc_without_dot_is_not_a_fermata(self) -> None:
        self.image[52:60, 96:104] = 255
        check_fermatas(self.row, self.image, 10, 16)
        self.assertEqual(len(list(self.measure.iter("fermata"))), 1)

    def test_different_onset_is_not_a_pair(self) -> None:
        self.measure.remove(self.measure.findall("backup")[-1])
        check_fermatas(self.row, self.image, 10, 16)
        self.assertEqual(len(list(self.measure.iter("fermata"))), 1)
