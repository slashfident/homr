import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import numpy as np
from rapidocr.ch_ppocr_rec.typings import TextRecOutput
from rapidocr.utils.output import RapidOCROutput

from homr.direction_placement import _times
from homr.expression_placement import place_expressions
from homr.performance import Anchor


class TestExpressionPlacement(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((300, 400), 255, dtype=np.uint8)
        self.measure = ET.Element("measure")
        self.row: list[Anchor] = []
        self.reader = Mock(return_value=Mock(spec=TextRecOutput, txts=("mf",), scores=(0.99,)))

    def direction(self, name: str) -> ET.Element:
        d = ET.SubElement(self.measure, "direction", placement="below")
        kind = ET.SubElement(d, "direction-type")
        if name in ("f", "mf"):
            ET.SubElement(ET.SubElement(kind, "dynamics"), name)
        else:
            ET.SubElement(kind, "words").text = name
        ET.SubElement(d, "staff").text = "1"
        return d

    def note(self, x: int, staff: str = "1") -> None:
        note = ET.SubElement(self.measure, "note")
        ET.SubElement(note, "duration").text = "2"
        ET.SubElement(note, "staff").text = staff
        self.row.append(Anchor(self.measure, note, x, 100 + (40 if staff == "1" else 180)))

    def check(self, *boxes: tuple[str, int, int, int]) -> None:
        result = Mock(
            spec=RapidOCROutput,
            boxes=np.array([[[x, y], [x + w, y + 39]] for _, x, y, w in boxes]),
            txts=tuple(b[0] for b in boxes),
            scores=(0.99,) * len(boxes),
        )
        place_expressions(self.row, self.image, 100, 16, result, self.reader)

    def test_phrase_across_backup(self) -> None:
        self.note(100)
        self.note(160)
        dynamic = self.direction("f")
        self.note(240)
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "6"
        word = self.direction("meno")
        self.note(100)
        self.check(("meno", 96, 80, 140), ("f", 220, 84, 40))
        self.assertNotIn(dynamic, self.measure)
        self.assertEqual(_times(self.measure)[word], 0)
        self.assertEqual(word[0].findtext("words"), "meno")
        self.assertIsNotNone(word[1].find("dynamics/f"))
        self.assertEqual(word[2].text, "1")

    def test_require_proximity_and_unique_symbol(self) -> None:
        self.direction("sempre")
        self.note(80)
        self.direction("f")
        self.note(260)
        word = ("sempre", 80, 80, 150)
        symbol = ("f", 240, 80, 40)
        before = ET.tostring(self.measure)
        self.check(word, ("f", 240, 145, 40))
        self.check(word, ("f", 270, 80, 40))
        self.check(word, symbol, symbol)
        self.assertEqual(ET.tostring(self.measure), before)
        self.check(word, symbol)
        self.assertEqual(len(self.measure.findall("direction")), 1)

    def test_protect_voice_specific_dynamics(self) -> None:
        self.direction("meno")
        self.note(100)
        dynamic = self.direction("f")
        dynamic.insert(1, ET.Element("voice"))
        self.note(240)
        self.check(("meno", 96, 80, 140), ("f", 220, 84, 40))
        self.assertIn(dynamic, self.measure)

    def lower_mark(self) -> ET.Element:
        mark = self.direction("mf")
        self.note(180)
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "2"
        self.note(180, "2")
        self.image[148:213:16] = 0
        self.image[237:273, 120:126] = 0
        self.image[253:261, 120:176] = 0
        return mark

    def test_confirm_unread_mark_below_bass(self) -> None:
        mark = self.lower_mark()
        self.reader.return_value.scores = (0.65,)
        self.check()
        self.assertEqual(mark.findtext("staff"), "1")
        self.reader.return_value.scores = (0.99,)
        self.check()
        self.assertEqual(mark.findtext("staff"), "2")
        self.assertEqual(_times(self.measure)[mark], 0)
        self.assertEqual(mark.get("placement"), "below")

    def test_preserve_mark_already_read_between_staves(self) -> None:
        mark = self.lower_mark()
        self.check(("mf", 145, 80, 58))
        self.assertEqual(mark.findtext("staff"), "1")
        self.reader.assert_not_called()

    def test_absent_staff_lines(self) -> None:
        mark = self.lower_mark()
        self.image[:220] = 255
        self.check()
        self.assertEqual(mark.findtext("staff"), "1")
        self.reader.assert_not_called()
