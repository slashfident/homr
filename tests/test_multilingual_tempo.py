import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.multilingual_tempo import place_multilingual_tempo
from homr.performance import Anchor


class TestMultilingualTempo(unittest.TestCase):
    def setUp(self) -> None:
        self.xml = ET.Element("score-partwise")
        self.title = ET.SubElement(ET.SubElement(self.xml, "work"), "work-title")
        self.title.text = "Sehr rиhig*(Очень спокойно)"
        self.measure = ET.SubElement(ET.SubElement(self.xml, "part"), "measure")
        ET.SubElement(self.measure, "attributes")
        note = ET.SubElement(self.measure, "note")
        ET.SubElement(note, "staff").text = "1"
        self.row = [Anchor(self.measure, note, 120, 160)]
        self.boxes = np.array(
            [[[70, 10], [235, 10], [235, 42], [70, 42]], [[76, 48], [413, 48], [413, 85], [76, 85]]]
        )

    def apply(
        self, subtitle: str = "Sehr ruhig*)(Oчeнь cпoкoйнo)", confidence: float = 0.93
    ) -> None:
        result = Mock(
            spec=RapidOCROutput,
            boxes=self.boxes,
            txts=("Andante sostenuto *)", subtitle),
            scores=(0.99, confidence),
        )
        place_multilingual_tempo(self.xml, self.row, result, 20, 12)

    def test_use_each_reader_for_its_own_script(self) -> None:
        self.apply()
        self.apply()
        self.assertEqual(self.title.text, "Andante sostenuto")
        self.assertEqual(
            [e.tag for e in self.measure], ["attributes", "direction", "direction", "note"]
        )
        directions = self.measure.findall("direction")
        self.assertEqual(
            [d.findtext("direction-type/words") for d in directions],
            ["Andante sostenuto", "Sehr ruhig (Очень спокойно)"],
        )
        for d in directions:
            self.assertEqual(d.findtext("staff"), "1")
            self.assertEqual(d.get("placement"), "above")

    def test_keep_existing_title_and_unmarked_translation(self) -> None:
        self.title.text = "ТРИ ПЬЕСЫ"
        self.apply()
        self.assertEqual(self.title.text, "ТРИ ПЬЕСЫ")
        self.assertIsNone(self.measure.find("direction"))

    def test_do_not_export_mixed_translation(self) -> None:
        self.title.text = "Sehr ruhig*(Очень calm)"
        self.apply()
        self.assertIsNone(self.measure.find("direction"))

    def test_reject_conflicting_or_uncertain_subtitle(self) -> None:
        before = ET.tostring(self.xml)
        self.apply("Ganz langsam*)(Очень медленно)")
        self.apply(confidence=0.65)
        self.assertEqual(ET.tostring(self.xml), before)

    def test_reject_unrelated_column(self) -> None:
        self.boxes[1, :, 0] += 45
        self.apply()
        self.assertIsNone(self.measure.find("direction"))
