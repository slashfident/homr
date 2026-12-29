import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.direction_placement import place_directions
from homr.performance import Anchor, direction


class TestDirectionPlacement(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((260, 240), 255, dtype=np.uint8)
        self.measure = ET.Element("measure")
        self.row = []
        for staff, center in (("1", 60), ("2", 200)):
            self.image[center - 20 : center + 21 : 10] = 0
            if staff == "2":
                ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "4"
            note = ET.SubElement(self.measure, "note")
            ET.SubElement(note, "staff").text = staff
            ET.SubElement(note, "duration").text = "4"
            self.row.append(Anchor(self.measure, note, 80, center + 100))

    def place(self, text: str, y: int, width: int = 20) -> None:
        box = [[80, y - 10], [80 + width, y - 10], [80 + width, y + 10], [80, y + 10]]
        result = RapidOCROutput(boxes=np.array([box]), txts=(text,), scores=(0.98,))
        place_directions(self.row, self.image, 100, 10.0, result)

    def test_existing_dynamic_above_treble(self) -> None:
        ET.SubElement(ET.SubElement(direction(self.row[0], "below"), "dynamics"), "mf")
        self.place("mf", 12)
        self.assertEqual(self.measure[0].get("placement"), "above")
        self.assertEqual(self.measure[0].findtext("staff"), "1")
        self.assertEqual(len(self.measure.findall("direction")), 1)

    def test_dynamic_at_bass_hairpin_after_backup(self) -> None:
        ET.SubElement(ET.SubElement(direction(self.row[0], "below"), "dynamics"), "mf")
        ET.SubElement(direction(self.row[1], "above"), "wedge", type="crescendo")
        before = list(self.measure)
        self.place("mf", 124)
        self.assertEqual(list(self.measure), before)
        self.assertEqual(self.measure[0].get("placement"), "above")
        self.assertEqual(self.measure[0].findtext("staff"), "2")

    def test_lower_dynamic_keeps_its_complete_hairpin(self) -> None:
        ET.SubElement(direction(self.row[0], "below"), "wedge", type="crescendo")
        stop = ET.Element("direction", placement="below")
        ET.SubElement(ET.SubElement(stop, "direction-type"), "wedge", type="stop")
        ET.SubElement(stop, "staff").text = "1"
        self.measure.insert(2, stop)
        ET.SubElement(ET.SubElement(direction(self.row[1], "above"), "dynamics"), "mf")
        self.place("mf", 124)
        for item in self.measure.findall("direction"):
            self.assertEqual(item.get("placement"), "above")
            self.assertEqual(item.findtext("staff"), "2")

    def test_long_direction_attaches_to_nearest_staff_line_group(self) -> None:
        ET.SubElement(direction(self.row[1], "above"), "words").text = "cresc."
        self.place("cresc.", 110, 110)
        self.assertEqual(self.measure[2].get("placement"), "below")
        self.assertEqual(self.measure[2].findtext("staff"), "1")

    def test_no_change_without_clear_evidence(self) -> None:
        ET.SubElement(direction(self.row[1], "above"), "words").text = "dim."
        original = ET.tostring(self.measure)
        self.place("dim.", 130)
        self.place("ten.", 110)
        self.image.fill(255)
        self.place("dim.", 110)
        self.assertEqual(ET.tostring(self.measure), original)

    def test_one_box_does_not_move_simultaneous_dynamics(self) -> None:
        for anchor in self.row:
            ET.SubElement(ET.SubElement(direction(anchor, "below"), "dynamics"), "mf")
        original = ET.tostring(self.measure)
        self.place("mf", 12)
        self.assertEqual(ET.tostring(self.measure), original)

    def test_uncertain_box_requires_matching_dynamic_on_same_system(self) -> None:
        ET.SubElement(ET.SubElement(direction(self.row[0], "below"), "dynamics"), "mf")
        boxes = []
        for x in (65, 160):
            boxes.append([[x, 0], [x + 35, 0], [x + 35, 30], [x, 30]])
        result = Mock(
            spec=RapidOCROutput, boxes=np.array(boxes), txts=("if", "mf"), scores=(0.65, 0.99)
        )
        self.image[5:25, 68:96:4] = 0
        place_directions(self.row, self.image, 100, 10.0, result)
        self.assertEqual(self.measure[0].get("placement"), "below")
        self.image[4:24, 164:192:4] = 0
        place_directions(self.row, self.image, 100, 10.0, result)
        self.assertEqual(self.measure[0].get("placement"), "above")
        self.assertEqual(len(self.measure.findall("direction")), 1)
