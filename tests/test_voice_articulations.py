import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.performance import Anchor
from homr.voice_articulations import _Mark, _near, _Stem, check_voice_articulations


class TestVoiceArticulations(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.image = np.full((248, 260), 255, np.uint8)
        self.row: list[Anchor] = []

    def _note(self, x: int, y: int, voice: int, pitch: str, kind: str = "eighth") -> ET.Element:
        n = ET.SubElement(self.measure, "note")
        if pitch:
            p = ET.SubElement(n, "pitch")
            ET.SubElement(p, "step").text = pitch
            ET.SubElement(p, "octave").text = "4"
            ET.SubElement(n, "stem").text = "up" if voice == 1 else "down"
            cv2.ellipse(self.image, (x, y), (10, 9), -15, 0, 360, 0, -1)
            direction = -1 if voice == 1 else 1
            sx = x - 9 * direction
            cv2.line(self.image, (sx, y), (sx, y + 52 * direction), 0, 2)
        else:
            ET.SubElement(n, "rest")
        ET.SubElement(n, "duration").text = "6"
        ET.SubElement(n, "voice").text = str(voice)
        ET.SubElement(n, "type").text = kind
        ET.SubElement(n, "staff").text = "1"
        ET.SubElement(n, "notations")
        self.row.append(Anchor(self.measure, n, x, y + 30))
        return n

    def _backup(self) -> None:
        ET.SubElement(ET.SubElement(self.measure, "backup"), "duration").text = "6"

    def _accent(self, x: int, y: int) -> None:
        cv2.line(self.image, (x - 18, y - 7), (x + 18, y), 0, 3)
        cv2.line(self.image, (x - 18, y + 7), (x + 18, y), 0, 3)

    def _mark(self, n: ET.Element, kind: str) -> None:
        notes = next(n.iter("notations"))
        ET.SubElement(ET.SubElement(notes, "articulations"), kind)

    def _apply(self) -> None:
        check_voice_articulations(self.row, self.image, 30, 16)

    def _shared(self) -> ET.Element:
        up = self._note(90, 110, 1, "D", "16th")
        ET.SubElement(up, "beam").text = "begin"
        self._backup()
        return self._note(90, 110, 2, "D")

    def test_shared_head_staccato(self) -> None:
        low = self._shared()
        cv2.circle(self.image, (90, 175), 4, 0, -1)
        self._apply()
        self._apply()
        self.assertEqual(len(low.findall(".//staccato[@placement='below']")), 1)
        self.assertIsNone(self.row[0].note.find(".//staccato"))

    def test_separate_dot_from_fragment_inside_fingering(self) -> None:
        stem = _Stem(100, 100, 180, True)
        dot = _Mark("staccato", 98, 208)
        digit = _Mark("digit-top", 103, 189)
        self.assertEqual(_near(stem, [digit, dot], 20), set())
        self.assertEqual(_near(stem, [digit, _Mark("staccato", 98, 185)], 20), {"staccato"})

    def test_shared_head_accent(self) -> None:
        low = self._shared()
        self._accent(90, 178)
        self._apply()
        self.assertIsNotNone(low.find(".//accent[@placement='below']"))

    def test_dot_to_right_of_head_is_not_a_staccato(self) -> None:
        low = self._shared()
        cv2.circle(self.image, (110, 112), 4, 0, -1)
        self._apply()
        self.assertIsNone(low.find(".//articulations"))

    def test_moves_only_accent_to_down_stem(self) -> None:
        up = self._note(90, 105, 1, "D")
        self._mark(up, "accent")
        ET.SubElement(next(up.iter("notations")), "tied", type="stop")
        self._backup()
        low = self._note(90, 137, 2, "G")
        self._accent(90, 205)
        self._apply()
        self.assertIsNone(up.find(".//accent"))
        self.assertIsNotNone(up.find(".//tied"))
        self.assertIsNotNone(low.find(".//accent[@placement='below']"))

    def test_respects_both_stems_when_voices_cross(self) -> None:
        up = self._note(104, 132, 1, "D")
        self._backup()
        low = self._note(90, 116, 2, "F")
        self._mark(low, "tenuto")
        self.image[59:64, 94:116] = 0
        self._apply()
        self.assertIsNone(low.find(".//tenuto"))
        self.assertIsNotNone(up.find(".//tenuto[@placement='above']"))

    def test_turn_changes_only_with_printed_accent(self) -> None:
        up = self._note(90, 105, 1, "D")
        ET.SubElement(ET.SubElement(next(up.iter("notations")), "ornaments"), "inverted-turn")
        self._backup()
        self._note(90, 137, 2, "G")
        self._apply()
        self.assertIsNotNone(up.find(".//inverted-turn"))
        self._accent(90, 38)
        self._apply()
        self.assertIsNone(up.find(".//ornaments"))
        self.assertIsNotNone(up.find(".//accent[@placement='above']"))

    def test_dotted_half_rest_does_not_add_tenuto(self) -> None:
        up = self._note(90, 105, 1, "D")
        self._mark(up, "staccato")
        ET.SubElement(next(up.iter("articulations")), "tenuto")
        self._backup()
        rest = self._note(94, 145, 2, "", "half")
        ET.SubElement(rest, "dot")
        cv2.circle(self.image, (90, 41), 4, 0, -1)
        self.image[135:146, 80:101] = 0
        self.image[145:149, 71:110] = 0
        self._apply()
        self.assertIsNotNone(up.find(".//tenuto"))
        cv2.circle(self.image, (115, 142), 3, 0, -1)
        self._apply()
        self.assertIsNone(up.find(".//tenuto"))
        self.assertIsNotNone(up.find(".//staccato"))

    def _repeats(self) -> None:
        for x, beam in [(90, "end"), (190, "begin")]:
            self._note(x, 48, 1, "")
            self._backup()
            low = self._note(x, 115, 2, "G")
            ET.SubElement(low, "beam").text = beam
            self._mark(low, "staccato")
            tech = ET.SubElement(next(low.iter("notations")), "technical")
            ET.SubElement(tech, "fingering", placement="below").text = "1"
            self.image[173:195, x - 3 : x + 3] = 0
            self.image[190:195, x - 7 : x + 7] = 0

    def test_two_rests_above_fingered_repeat(self) -> None:
        self._repeats()
        self._apply()
        self.assertEqual(len(self.measure.findall(".//staccato")), 0)
        self.assertEqual(len(self.measure.findall(".//fingering")), 2)

    def test_visible_dot_protects_repeats(self) -> None:
        self._repeats()
        cv2.circle(self.image, (90, 90), 4, 0, -1)
        self._apply()
        self.assertEqual(len(self.measure.findall(".//staccato")), 2)
