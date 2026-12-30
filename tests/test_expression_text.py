import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import numpy as np
from rapidocr.ch_ppocr_rec.typings import TextRecOutput

from homr.expression_text import refine_expression, rejoin_wrapped_rows
from homr.performance import Anchor


def _reader(text: str, score: float) -> Mock:
    return Mock(return_value=TextRecOutput(txts=(text,), scores=[score]))


def _pair(measure: ET.Element, x: int, y: int) -> list[Anchor]:
    result = []
    for i in range(2):
        note = ET.SubElement(measure, "note")
        ET.SubElement(note, "staff").text = str(i + 1)
        result.append(Anchor(measure, note, x, y + 100 * i))
    return result


class TestExpressions(unittest.TestCase):
    def test_require_verified_word_after_dynamic(self) -> None:
        crop = np.full((50, 230), 255, dtype=np.uint8)
        crop[5:45, 8:38] = 0
        reader = _reader("frisoluto", 0.99)
        self.assertEqual(
            refine_expression("frluto", 0.65, crop, 16, reader, None), ("f risoluto", 0.99, 15)
        )
        self.assertEqual(refine_expression("fresco", 0.99, crop, 16, reader, None)[0], "fresco")
        weak = _reader("frisoluto", 0.8)
        self.assertEqual(refine_expression("frluto", 0.65, crop, 16, weak, None)[0], "frluto")

    def test_only_restore_confirmed_parenthesized_words(self) -> None:
        crop = np.full((40, 200), 255, dtype=np.uint8)
        reader = _reader("()", 0.99)
        cyrillic = _reader("(Переход)", 0.97)
        self.assertEqual(refine_expression("()", 0.96, crop, 16, reader, cyrillic)[0], "(Переход)")
        self.assertEqual(refine_expression("()", 0.96, crop, 16, reader, None)[0], "()")
        self.assertEqual(
            refine_expression("()", 0.96, crop, 16, reader, _reader("(1)", 0.99))[0], "()"
        )

    def test_enlarge_tiny_mf_and_keep_uncertain_readings(self) -> None:
        crop = np.full((30, 50), 255, dtype=np.uint8)
        crop[5:25, 5:39] = 0
        reader = _reader("mf", 0.98)
        self.assertEqual(refine_expression("mf", 0.81, crop, 16, reader, None)[1], 0.98)
        self.assertEqual(reader.call_args.args[0].shape, (40, 68))
        self.assertEqual(
            refine_expression("mf", 0.81, crop, 16, _reader("mt", 0.99), None)[1], 0.81
        )

    def test_upright_letter_is_not_a_dynamic(self) -> None:
        crop = np.full((30, 30), 255, dtype=np.uint8)
        crop[5:25, 5:10] = 0
        crop[5:16, 5:24] = 0
        reader = _reader("P", 0.98)
        self.assertEqual(refine_expression("P", 0.94, crop, 16, reader, None)[0], "P")
        crop[5:10, 5:10] = 255
        self.assertEqual(refine_expression("P", 0.94, crop, 16, reader, None)[0], "p")

    def test_measure_wrapped_across_systems(self) -> None:
        measure = ET.Element("measure")
        previous = _pair(ET.Element("measure"), 200, 100)
        tail, head = _pair(measure, 350, 110), _pair(measure, 50, 400)
        following = _pair(ET.Element("measure"), 180, 400)
        rows = [previous.copy(), tail + head + following]
        original = list(measure)
        rejoin_wrapped_rows(rows)
        self.assertEqual(rows, [previous + tail, head + following])
        self.assertEqual(list(measure), original)

    def test_avoid_splitting_an_overlapping_measure(self) -> None:
        measure = ET.Element("measure")
        previous = _pair(ET.Element("measure"), 200, 100)
        current = _pair(measure, 150, 110) + _pair(measure, 50, 400)
        current.extend(_pair(ET.Element("measure"), 180, 400))
        rows = [previous.copy(), current.copy()]
        rejoin_wrapped_rows(rows)
        self.assertEqual(rows, [previous, current])
