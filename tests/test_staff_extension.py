import unittest

import numpy as np

from homr.model import MultiStaff, Staff, StaffPoint
from homr.staff_extension import extend_truncated_staffs
from homr.type_definitions import NDArray


def _staff(top: int, left: int, right: int) -> MultiStaff:
    grid = [StaffPoint(x, [top + 20 * i for i in range(5)], 0) for x in range(left, right + 1, 10)]
    return MultiStaff([Staff(grid)], [])


def _draw(image: NDArray, top: int, left: int, right: int) -> None:
    for i in range(5):
        y = top + 20 * i
        image[y - 1 : y + 1, left:right] = 0


class TestStaffExtension(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((800, 1000), 255, dtype=np.uint8)
        self.staffs = [_staff(100, 100, 900), _staff(300, 500, 900), _staff(500, 100, 900)]
        _draw(self.image, 100, 100, 900)
        _draw(self.image, 500, 100, 900)

    def test_extends_staff_to_the_end_of_its_lines(self) -> None:
        _draw(self.image, 300, 100, 900)
        # A symbol which hides the lines
        self.image[290:390, 300:330] = 0
        result = extend_truncated_staffs(self.staffs, self.image)
        self.assertLessEqual(result[1].staffs[0].min_x, 110)
        self.assertEqual(result[1].staffs[0].max_x, 900)
        self.assertIs(result[0].staffs[0], self.staffs[0].staffs[0])

    def test_keeps_indented_staff(self) -> None:
        _draw(self.image, 300, 500, 900)
        result = extend_truncated_staffs(self.staffs, self.image)
        self.assertIs(result[1].staffs[0], self.staffs[1].staffs[0])
