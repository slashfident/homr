import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.hairpin_evidence import faint_hairpins, straight_arms, wedge_anchors
from homr.performance import Anchor


def _note(measure: ET.Element, x: int, y: int, staff: str, beam: str = "") -> Anchor:
    note = ET.SubElement(measure, "note")
    ET.SubElement(note, "duration").text = "3"
    ET.SubElement(note, "staff").text = staff
    if beam:
        ET.SubElement(note, "beam").text = beam
    return Anchor(measure, note, x, y)


class TestHairpinEvidence(unittest.TestCase):
    def test_confirm_heavy_outlines(self) -> None:
        mask = np.zeros((28, 180), np.uint8)
        cv2.line(mask, (0, 14), (179, 2), 1, 4)
        cv2.line(mask, (0, 14), (179, 25), 1, 4)
        self.assertTrue(straight_arms(mask, 16))
        mask[:, 80:100] = 1
        self.assertFalse(straight_arms(mask, 16))

    def test_faint_arms_and_no_duplicate(self) -> None:
        image = np.full((120, 280), 255, np.uint8)
        cv2.line(image, (30, 60), (240, 48), 195, 3)
        cv2.line(image, (30, 60), (240, 72), 195, 3)
        found = faint_hairpins(image, 16, [])
        self.assertEqual([w[3] for w in found], ["crescendo"])
        self.assertEqual(faint_hairpins(image, 16, found), [])

    def test_skip_beams_and_parallel_lines(self) -> None:
        image = np.full((120, 280), 255, np.uint8)
        for y in [10, 30, 50]:
            cv2.line(image, (30, y), (250, y + 22), 0, 3)
        cv2.line(image, (30, 92), (250, 111), 0, 9)
        self.assertEqual(faint_hairpins(image, 16, []), [])

    def test_follow_both_printed_staves(self) -> None:
        m = ET.Element("measure")
        treble = [_note(m, x, 120, "1") for x in (100, 220, 310)]
        bass = [_note(m, x, 350, "2") for x in (100, 220, 310)]
        row = treble + bass
        swell = [(100, 190, 160, "crescendo"), (210, 310, 161, "diminuendo")]
        lower = (100, 310, 240, "crescendo")
        self.assertEqual(wedge_anchors([row], row, [*swell, lower], lower, 0, 16), bass)
        self.assertEqual(wedge_anchors([row], row, [lower], lower, 0, 16), row)

    def test_reversed_last_head_keeps_beam_end(self) -> None:
        m = ET.Element("measure")
        row = [_note(m, 160, 170, "1", "end")]
        for x, beam in zip(
            (200, 230, 260, 290, 289),
            ("begin", "continue", "continue", "continue", "end"),
            strict=True,
        ):
            row.append(_note(m, x, 170, "1", beam))
        row.append(_note(m, 340, 170, "1"))
        pair = [(40, 165, 110, "crescendo"), (200, 320, 100, "diminuendo")]
        self.assertEqual(wedge_anchors([row], row, pair, pair[1], 0, 16), [row[1], row[5]])
        self.assertEqual(wedge_anchors([row], row, pair[1:], pair[1], 0, 16), row)

    def test_wrapped_measure_uses_nearby_system(self) -> None:
        m = ET.Element("measure")
        previous = [_note(m, 100, 90, "1"), _note(m, 120, 240, "2")]
        wrapped = ET.Element("measure")
        current = [_note(wrapped, 500, 90, "1"), _note(wrapped, 510, 230, "2")]
        current.extend([_note(wrapped, 100, 600, "1"), _note(wrapped, 120, 750, "2")])
        wedge = (100, 200, 195, "crescendo")
        self.assertEqual(
            wedge_anchors([previous, current], current, [wedge], wedge, 0, 16), [previous[1]]
        )
