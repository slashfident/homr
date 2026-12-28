"""
Checks repeat signs of the transformer against the image. It reads a thin double barline
at the start of a system, after the clef and key, as the start of a repeat.
"""

import cv2
import numpy as np

from homr import constants
from homr.model import Staff
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

# In staff units
_SEARCH_WIDTH = 2.0  # left and right of the position of the symbol
_THIN_LINE = 0.45  # a thick line is about half a unit wide or more
_DOT_REACH = 1.2  # right of the lines
_MIN_LINE_INK = 0.9  # part of the staff height which is ink in a column of a barline


def correct_repeat_starts(gray: NDArray, symbols: list[EncodedSymbol], staff: Staff) -> None:
    """
    Turns the start of a repeat into a double barline if the image shows two thin lines
    without dots. The staff must be in the coordinates of the staff image.
    """
    starts = [s for s in symbols if s.rhythm == "repeatStart" and s.coordinates is not None]
    if not starts:
        return
    if gray.ndim == 3:  # noqa: PLR2004
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    for symbol in starts:
        x = float(np.asarray(symbol.coordinates).reshape(-1)[0])
        if is_thin_double_barline(ink, staff, x):
            symbol.rhythm = "doublebarline"


def is_thin_double_barline(ink: NDArray, staff: Staff, x: float) -> bool:
    """
    Whether all five-line staves show two thin lines and no repeat dots around x.
    False if the image isn't clear. The ink is 1, the background 0.
    """
    point = staff.get_at(x) if np.isfinite(x) else None
    count = constants.number_of_lines_on_a_staff
    if point is None or len(point.y) % count != 0:
        return False
    staves = [point.y[i : i + count] for i in range(0, len(point.y), count)]
    return all(_has_two_thin_lines_without_dots(ink, lines, x) for lines in staves)


def _has_two_thin_lines_without_dots(ink: NDArray, lines: list[float], x: float) -> bool:
    unit = (lines[-1] - lines[0]) / (len(lines) - 1)
    left = max(0, round(x - _SEARCH_WIDTH * unit))
    right = round(x + _SEARCH_WIDTH * unit)
    area = ink[round(lines[0]) : round(lines[-1]) + 1, left:right]
    barlines = _runs(area.mean(axis=0) >= _MIN_LINE_INK)
    if len(barlines) != 2:  # noqa: PLR2004
        return False
    # The staff lines would hide the width and the dots
    spaces = [
        ink[round((above + below) / 2), left:]
        for above, below in zip(lines, lines[1:], strict=False)
    ]
    for start, end in barlines:
        widths = [b - a for row in spaces for a, b in _runs(row) if a < end and b > start]
        if not widths or np.median(widths) > _THIN_LINE * unit:
            return False
    # The two dots are in the spaces next to the middle line, one column can be the
    # edge of the line
    begin = barlines[-1][1] + 1
    return not all(row[begin : begin + round(_DOT_REACH * unit)].any() for row in spaces[1:3])


def _runs(row: NDArray) -> list[tuple[int, int]]:
    """Start and end of the runs of ink."""
    edges = np.flatnonzero(np.diff(row.astype(np.int8), prepend=0, append=0))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]
