import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.chord_digits import _templates
from homr.inner_fingerings import (
    _cross,
    _place,
    _runs,
    _shared,
    _stack,
    recover_inner_fingerings,
)
from homr.performance import Anchor
from homr.small_digits import _add


class TestInnerFingerings(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.page = np.full((420, 340), 255, np.uint8)
        self.row = []
        for i, step in enumerate("CDEF"):
            note = ET.SubElement(self.measure, "note")
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            ET.SubElement(pitch, "octave").text = "4"
            ET.SubElement(note, "duration").text = "1"
            ET.SubElement(note, "voice").text = "1"
            ET.SubElement(note, "beam").text = "continue"
            x, y = 60 + 60 * i, 330 - 8 * i
            cv2.circle(self.page, (x, y), 10, 0, -1)
            self.row.append(Anchor(self.measure, note, x, y - 35))

    def result(self, top: int, labels: list[tuple[int, int, str]]) -> Mock:
        boxes = []
        for x, y, d in labels:
            cv2.putText(self.page, d, (x - 8, top + y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2)
            boxes.append([[x - 15, y - 16], [x + 15, y + 16]])
        return Mock(
            spec=RapidOCROutput,
            boxes=np.array(boxes),
            txts=tuple(d for _, _, d in labels),
            scores=(0.99,) * len(labels),
        )

    def test_pool_samples_without_repeating_marks(self) -> None:
        first = self.result(0, [(60, 60, "2"), (120, 60, "3"), (180, 60, "4")])
        second = self.result(160, [(120, 50, "4")])
        for _ in range(2):
            recover_inner_fingerings([self.row], self.page, [(0, 16.0, first), (160, 16.0, second)])
        self.assertEqual(
            self.measure.findall(".//fingering"), self.row[1].note.findall(".//fingering")
        )
        self.assertEqual(self.row[1].note.findtext(".//fingering"), "4")

    def test_reject_inconsistent_scale_and_triplet(self) -> None:
        first = self.result(0, [(60, 60, "2"), (120, 60, "3"), (180, 60, "4")])
        second = self.result(160, [(120, 50, "3")])
        recover_inner_fingerings([self.row], self.page, [(0, 16.0, first), (160, 24.0, second)])
        self.assertIsNone(self.measure.find(".//fingering"))
        ET.SubElement(self.row[1].note, "time-modification")
        recover_inner_fingerings([self.row], self.page, [(0, 16.0, first), (160, 16.0, second)])
        self.assertIsNone(self.measure.find(".//fingering"))

    def test_keep_section_label_out_of_search(self) -> None:
        result = self.result(0, [(60, 60, "2"), (120, 60, "3"), (180, 60, "4"), (60, 220, "2")])
        result.txts = ("2", "3", "4", "IIA?")
        recover_inner_fingerings([self.row], self.page, [(0, 16.0, result)])
        self.assertIsNone(self.measure.find(".//fingering"))

    def test_staff_obscured_run_without_ocr_boxes(self) -> None:
        samples = [(40 + 60 * i, 60, d) for i, d in enumerate("12345")]
        self.result(0, samples)
        ink = (self.page < 160).astype(np.uint8)
        templates = _templates(ink, [(float(x), float(y), d) for x, y, d in samples], 16.0)
        group = [replace(a, y=100) for a in self.row]
        for a, d in zip(group[1:3], "34", strict=True):
            _add(a, "below", d)
        for a, d in zip(group[::3], "21", strict=True):
            cv2.putText(ink, d, (a.x - 8, 137), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 1, 2)
        confirmed = {a.note for a in group}
        for y in (110, 126):
            ink[y : y + 2, :] = 1
        _runs(group, confirmed, [], ink, templates, 16.0)
        self.assertEqual(len(self.measure.findall(".//fingering")), 2)
        ink[142:144, :] = 1
        _runs(group, set(), [], ink, templates, 16.0)
        self.assertEqual(len(self.measure.findall(".//fingering")), 2)
        _runs(group, confirmed, [], ink, templates, 16.0)
        self.assertEqual(
            [a.note.findtext(".//fingering[@placement='below']") for a in group], list("2341")
        )

    def test_redistribute_only_aligned_stack(self) -> None:
        high, low = self.row[:2]
        low = replace(low, x=high.x, y=high.y + 40)
        ET.SubElement(low.note, "chord")
        _add(high, "above", "5")
        tech = high.note.find("notations/technical")
        if tech is None:
            self.fail("missing fingering")
        ET.SubElement(tech, "fingering", placement="above").text = "2"
        _stack([high, low], [(60, 210, "5"), (100, 242, "2")], 16.0)
        self.assertIsNone(low.note.find(".//fingering"))
        _stack([high, low], [(60, 210, "5"), (60, 242, "2")], 16.0)
        self.assertEqual(low.note.findtext(".//fingering"), "2")
        self.assertEqual(len(high.note.findall(".//fingering")), 1)

    def test_restore_pair_on_empty_chord(self) -> None:
        high, low = self.row[:2]
        low = replace(low, x=high.x, y=high.y + 40)
        ET.SubElement(low.note, "chord")
        _stack([high, low], [(60, 180, "4"), (60, 212, "1")], 16.0)
        self.assertEqual([f.text for f in self.measure.findall(".//fingering")], ["4", "1"])

    def test_cross_staff_beam_requires_printed_head(self) -> None:
        upper, lower = self.row[:2]
        lower = replace(lower, x=110, y=510)
        ET.SubElement(lower.note, "staff").text = "2"
        lower.note.findall("beam")[0].text = "end"
        _add(upper, "below", "2")
        _cross([upper, lower], [upper], [], [(100, 380, "2")], 16.0)
        self.assertIsNone(lower.note.find(".//fingering"))
        _cross([upper, lower], [upper], [(104, 515)], [(100, 380, "2")], 16.0)
        self.assertEqual(lower.note.findtext(".//fingering[@placement='above']"), "2")
        self.assertIsNone(upper.note.find("notations"))

    def test_shared_head_requires_opposing_stems(self) -> None:
        upper, lower = self.row[:2]
        lower = replace(lower, x=upper.x)
        lower.note.remove(lower.note.findall("beam")[0])
        ET.SubElement(lower.note, "chord")
        ET.SubElement(lower.note, "stem").text = "down"
        lower.note.findall("pitch/step")[0].text = "C"
        lower.note.findall("voice")[0].text = "2"
        upper.note.findall("beam")[0].text = "begin"
        _add(lower, "above", "1")
        _shared([upper, lower], [(60, 220, "1")], 16.0)
        self.assertIsNone(upper.note.find(".//fingering"))
        ET.SubElement(upper.note, "stem").text = "up"
        _shared([upper, lower], [(60, 220, "1")], 16.0)
        self.assertIsNone(lower.note.find(".//fingering"))
        self.assertEqual(upper.note.findtext(".//fingering"), "1")

    def test_ignore_isolated_digit_from_next_staff(self) -> None:
        _place(self.row, self.row, [(60, 420, "2")], 16.0)
        self.assertIsNone(self.measure.find(".//fingering"))

    def test_move_digit_only_with_two_confirmed_heads(self) -> None:
        first, second = self.row[:2]
        row = [first, replace(second, x=64)]
        _add(second, "above", "3")
        _place(row, [first], [(60, 220, "3")], 16.0)
        self.assertIsNone(first.note.find(".//fingering"))
        _place(row, [first, second], [(60, 220, "3")], 16.0)
        self.assertIsNone(second.note.find(".//fingering"))
        self.assertEqual(first.note.findtext(".//fingering"), "3")
