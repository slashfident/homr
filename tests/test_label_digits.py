import unittest
import xml.etree.ElementTree as ET

import numpy as np

from homr.label_digits import hide_label_index
from homr.performance import Anchor, recover_digits


class TestLabelDigits(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((200, 470), 255, dtype=np.uint8)
        self.box = np.array([[28, 32], [115, 82]])

    def one(self, x: int, y: int) -> None:
        self.image[y : y + 20, x + 5 : x + 11] = 0
        self.image[y + 2 : y + 5, x : x + 11] = 0
        self.image[y + 16 : y + 20, x : x + 14] = 0

    def test_only_exclude_index_from_template_search(self) -> None:
        # A cropped label box can stop before its superscript. A real, matching
        # digit on a nearby note still needs recovery from the same templates.
        self.one(113, 40)
        self.one(163, 40)
        boxes = []
        for x in range(220, 420, 50):
            self.one(x - 7, 40)
            boxes.append((float(x), 50.0, "1"))
        row = []
        measure = ET.Element("measure")
        for x in (120, 170):
            note = ET.SubElement(measure, "note")
            ET.SubElement(note, "pitch")
            row.append(Anchor(measure, note, x, 130))
        original = self.image.copy()
        search = hide_label_index(self.image, self.box, "IIA¹", 16)
        recover_digits(row, search, 0, 16, boxes)
        np.testing.assert_array_equal(self.image, original)
        self.assertIsNone(row[0].note.find(".//fingering"))
        self.assertEqual(row[1].note.findtext(".//fingering"), "1")

    def test_underlined_two_preserves_underline_and_real_digit(self) -> None:
        self.image[40:45, 114:132] = 0
        self.image[40:50, 114:119] = 0
        self.image[40:53, 127:132] = 0
        self.image[50:55, 115:132] = 0
        self.image[51:62, 113:118] = 0
        self.image[57:62, 113:132] = 0
        self.image[68:71, 115:130] = 0
        self.one(139, 43)
        self.box[1, 0] = 141
        expected = self.image.copy()
        expected[40:62, 113:132] = 255
        np.testing.assert_array_equal(hide_label_index(self.image, self.box, "IA²", 16), expected)

    def test_require_matching_raised_glyph(self) -> None:
        self.one(113, 40)
        self.assertIs(hide_label_index(self.image, self.box, "IA²", 16), self.image)
        self.assertIs(hide_label_index(self.image, self.box, "IA", 16), self.image)
        self.image.fill(255)
        self.one(113, 59)
        self.assertIs(hide_label_index(self.image, self.box, "IA¹", 16), self.image)

    def test_ambiguous_pair_unchanged(self) -> None:
        self.one(96, 40)
        self.one(113, 40)
        self.assertIs(hide_label_index(self.image, self.box, "IA¹", 16), self.image)
