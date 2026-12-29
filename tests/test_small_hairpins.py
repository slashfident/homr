import unittest

import cv2
import numpy as np

from homr.small_hairpins import additional_hairpins


class TestSmallHairpins(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((90, 460), 255, dtype=np.uint8)
        self.unit = 16.0

    def test_short_tilted_wedge_with_unequal_arms(self) -> None:
        cv2.line(self.image, (50, 45), (120, 25), 0, 3)
        cv2.line(self.image, (50, 45), (126, 40), 0, 3)
        found = additional_hairpins(self.image, self.unit, [])
        self.assertEqual([w[3] for w in found], ["crescendo"])
        self.assertEqual(additional_hairpins(self.image, self.unit, found), [])
        reflected = additional_hairpins(self.image[:, ::-1], self.unit, [])
        self.assertEqual([w[3] for w in reflected], ["diminuendo"])

    def test_accent_and_slur_are_not_hairpins(self) -> None:
        cv2.line(self.image, (90, 35), (45, 28), 0, 2)
        cv2.line(self.image, (90, 35), (45, 42), 0, 2)
        cv2.ellipse(self.image, (240, 40), (54, 18), 0, 180, 360, 0, 2)
        self.assertEqual(additional_hairpins(self.image, self.unit, []), [])

    def test_wedge_crossing_a_continuous_line(self) -> None:
        cv2.line(self.image, (0, 45), (459, 45), 0, 1)
        cv2.line(self.image, (100, 45), (310, 36), 0, 3)
        cv2.line(self.image, (100, 45), (310, 54), 0, 3)
        found = additional_hairpins(self.image, self.unit, [])
        self.assertEqual([w[3] for w in found], ["crescendo"])

    def test_parallel_lines_are_not_a_wedge(self) -> None:
        for y in range(10, 80, 16):
            cv2.line(self.image, (0, y), (459, y), 0, 2)
        self.assertEqual(additional_hairpins(self.image, self.unit, []), [])

    def test_bad_scale(self) -> None:
        for unit in (0, float("inf"), float("nan")):
            self.assertEqual(additional_hairpins(self.image, unit, []), [])
