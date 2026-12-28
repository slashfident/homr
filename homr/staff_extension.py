"""Extends staffs which were only partly detected to the ends of their staff lines."""

import numpy as np

from homr.model import MultiStaff, Staff, StaffPoint
from homr.simple_logging import eprint
from homr.type_definitions import NDArray

# In unit sizes. A staff which ends this far within the others is checked.
_MIN_MISSING = 3.0
# The lines are followed in steps of this many pixels
_STEP = 10
# Symbols can hide the lines for this many unit sizes
_MAX_GAP = 4.0
# This part of the lines must be visible in a step
_MIN_VISIBLE = 0.8


def _visible_lines(image: NDArray, lines: NDArray, x: int, unit: float) -> tuple[float, int]:
    """
    How many of the lines continue at x and by how many pixels they moved up or down.
    A line is darker than the spaces right above and below it.
    """
    left, right = max(0, x - _STEP // 2), min(image.shape[1], x + _STEP // 2)
    reach = max(1, round(unit / 4))
    space = max(2, round(unit / 2))
    margin = reach + space + 1
    if lines.min() < margin or lines.max() >= image.shape[0] - margin or right <= left:
        return 0.0, 0
    # The median ignores symbols which cross the lines within the step
    profile = np.median(image[:, left:right], axis=1)
    best = (0.0, 0)
    for shift in sorted(range(-reach, reach + 1), key=abs):
        rows = np.round(lines + shift).astype(int)
        ink = np.minimum(np.minimum(profile[rows - 1], profile[rows]), profile[rows + 1])
        around = (profile[rows - space] + profile[rows + space]) / 2
        visible = float(np.mean(ink + 40 < around))
        if visible > best[0]:
            best = (visible, shift)
    return best


def _follow_lines(image: NDArray, start: StaffPoint, end_x: float, unit: float) -> list[StaffPoint]:
    """The points from start on to the end of the lines, at most to end_x."""
    direction = 1 if end_x > start.x else -1
    lines = np.array(start.y, dtype=float)
    points: list[StaffPoint] = []
    # Points where the lines are hidden only count if the lines continue behind them
    hidden: list[StaffPoint] = []
    x = start.x + direction * _STEP
    while (end_x - x) * direction >= 0 and len(hidden) * _STEP <= _MAX_GAP * unit:
        visible, shift = _visible_lines(image, lines, int(x), unit)
        if visible >= _MIN_VISIBLE:
            lines = lines + np.clip(shift, -1, 1)
            points.extend([*hidden, StaffPoint(x, list(lines), start.angle)])
            hidden = []
        else:
            hidden.append(StaffPoint(x, list(lines), start.angle))
        x += direction * _STEP
    return points


def _extend(staff: Staff, image: NDArray, left: float, right: float) -> Staff:
    unit = float(staff.average_unit_size)
    before: list[StaffPoint] = []
    after: list[StaffPoint] = []
    if staff.min_x - left > _MIN_MISSING * unit:
        before = _follow_lines(image, staff.grid[0], left, unit)[::-1]
    if right - staff.max_x > _MIN_MISSING * unit:
        after = _follow_lines(image, staff.grid[-1], right, unit)
    if (len(before) + len(after)) * _STEP < _MIN_MISSING * unit:
        return staff
    result = Staff([*before, *staff.grid, *after])
    result.is_grandstaff = staff.is_grandstaff
    for symbol in staff.symbols:
        result.add_symbol(symbol)
    eprint(f"Extended a staff from {staff.min_x}-{staff.max_x} to {result.min_x}-{result.max_x}")
    return result


def extend_truncated_staffs(staffs: list[MultiStaff], image: NDArray) -> list[MultiStaff]:
    """
    The staffs of a page mostly have the same left and right end. A staff which ends
    earlier is extended as far as its lines continue in the image.
    """
    every = [staff for row in staffs for staff in row.staffs]
    if len(every) < 3:  # noqa: PLR2004
        return staffs
    left = float(np.median([staff.min_x for staff in every]))
    right = float(np.median([staff.max_x for staff in every]))
    return [
        MultiStaff(
            [_extend(staff, image, left, right) for staff in row.staffs],
            row.connections,
            row.certain,
        )
        for row in staffs
    ]
