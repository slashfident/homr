import unittest
import xml.etree.ElementTree as ET

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.performance import Anchor
from homr.trill_text import check_trills


class TestTrillCheck(unittest.TestCase):
    def setUp(self) -> None:
        measure = ET.Element("measure")
        self.note = ET.SubElement(measure, "note")
        self.notations = ET.SubElement(self.note, "notations")
        self.ornaments = ET.SubElement(self.notations, "ornaments")
        ET.SubElement(self.ornaments, "trill-mark")
        self.row = [Anchor(measure, self.note, 60, 200)]
        self.image = np.full((150, 150), 255, dtype=np.uint8)
        self.image[60:74, 55:64] = 0

    def check(self, text: str, score: float = 1.0, width: int = 16) -> bool:
        right = 52 + width
        result = RapidOCROutput(
            boxes=np.array([[[52, 58], [right, 58], [right, 76], [52, 76]]]),
            txts=(text,),
            scores=(score,),
        )
        check_trills(self.row, self.image, 100, 10.0, result)
        return self.note.find(".//trill-mark") is not None

    def test_isolated_digit_keeps_other_notations(self) -> None:
        ET.SubElement(self.notations, "tied", type="start")
        self.assertFalse(self.check("4"))
        self.assertIsNone(self.note.find(".//ornaments"))
        self.assertIsNotNone(self.note.find(".//tied"))

    def test_tenuto(self) -> None:
        self.assertTrue(self.check("ten.", width=54))
        self.image[60:74, 67:75] = 0
        self.assertFalse(self.check("ten.", width=54))
        self.assertIsNone(self.note.find("notations"))

    def test_keep_unknown_marks(self) -> None:
        self.assertTrue(self.check("4", score=0.8))
        self.assertTrue(self.check("tr"))
        self.assertTrue(self.check("12"))
        self.image[30:44, 58:73] = 0
        self.assertTrue(self.check("4"))

    def test_keep_ornament_with_accidental(self) -> None:
        ET.SubElement(self.ornaments, "accidental-mark").text = "flat"
        self.assertTrue(self.check("1"))

    def test_keep_unconfirmed_digit(self) -> None:
        self.image.fill(255)
        self.assertTrue(self.check("2"))
