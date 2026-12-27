import unittest
import xml.etree.ElementTree as ET

from homr.performance import add_pedals, add_wedge, attach, systems


class TestPerformance(unittest.TestCase):
    def setUp(self) -> None:
        self.part = ET.Element("part")
        self.measure = ET.SubElement(self.part, "measure")
        for x, y, staff in [(40, 100, 1), (80, 100, 1), (40, 200, 2), (80, 200, 2)]:
            note = ET.SubElement(self.measure, "note")
            ET.SubElement(note, "pitch")
            ET.SubElement(note, "staff").text = str(staff)
            note.append(ET.Comment(f" imgpos: {x}, {y} "))
        self.row = systems(self.part)[0]

    def test_digits_follow_staff_and_preserve_slurs(self) -> None:
        note = self.row[2].note
        ET.SubElement(ET.SubElement(note, "notations"), "slur", type="start")
        attach(self.row, "2-4", 30, 180, 20, 10)
        attach(self.row, "2", 35, 180, 10, 10)
        self.assertEqual(len(note.findall("notations")), 1)
        self.assertIsNotNone(note.find("notations/slur"))
        fingers = note.findall("notations/technical/fingering")
        self.assertEqual([f.text for f in fingers], ["2", "4"])
        self.assertEqual(fingers[1].get("substitution"), "yes")
        self.assertIsNone(self.row[0].note.find("notations"))

    def test_no_fingering_on_rest_or_remote_note(self) -> None:
        self.row[0].note.clear()
        ET.SubElement(self.row[0].note, "rest")
        attach(self.row, "2", 35, 80, 10, 10)
        attach(self.row, "3", 400, 90, 10, 10)
        self.assertIsNone(self.part.find(".//fingering"))

    def test_chord_and_duplicate_dynamics(self) -> None:
        self.row[1].note.insert(0, ET.Element("chord"))
        for _ in range(2):
            attach(self.row, "mf", 75, 120, 10, 10)
        self.assertEqual(len(self.part.findall(".//dynamics/mf")), 1)
        self.assertEqual(self.measure[0].tag, "direction")
        self.assertEqual(self.measure[1].tag, "note")
        self.assertIsNotNone(self.measure[2].find("chord"))

    def test_paired_directions(self) -> None:
        add_wedge(self.row, 40, 80, 125, "diminuendo")
        add_pedals(self.row, [(40, 230, "Ped."), (80, 230, "*")], 10)
        for tag, start in [("pedal", "start"), ("wedge", "diminuendo")]:
            self.assertEqual([e.get("type") for e in self.part.iter(tag)], [start, "stop"])

    def test_unicode_words_and_system_boundary(self) -> None:
        attach(self.row, "più cresc.", 40, 70, 50, 10)
        self.assertEqual(self.part.findtext(".//words"), "più cresc.")
        measure = ET.SubElement(self.part, "measure")
        ET.SubElement(measure, "print", {"new-system": "yes"})
        ET.SubElement(measure, "note").append(ET.Comment(" imgpos: 40, 350 "))
        self.assertEqual([len(s) for s in systems(self.part)], [4, 1])
