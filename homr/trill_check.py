"""
Checks trills of the transformer against the image. It easily reads a fingering above or
below a note as one.
"""

from itertools import product

import cv2
import numpy as np

from homr import constants
from homr.model import Staff
from homr.transformer.vocabulary import EncodedSymbol, empty
from homr.type_definitions import NDArray

# In staff units
_REACH_X = 1.5  # left and right of the position of the symbol
_REACH_Y = 6.0  # above and below it
_LINE = 0.3  # the staff lines are thinner
_MIN_SIGN_WIDTH = 1.1  # "tr" and the wave of a mordent are wider than a digit
_MAX_SIGN = 4.0
_DIGIT_WIDTH = (0.3, 1.5)
_DIGIT_HEIGHT = (0.9, 2.2)
_MIN_SIGN_HEIGHT = 0.4  # lower than that it is a tenuto
_LETTER_GAP = 0.2
_MARK = "trill"


def drop_false_trills(gray: NDArray, symbols: list[EncodedSymbol], staff: Staff) -> None:
    """
    Drops a trill if the image shows a digit at the note, but nothing which can be a trill
    sign. The staff must be in the coordinates of the staff image.
    """
    trills = [s for s in symbols if _MARK in s.articulation and s.coordinates is not None]
    if not trills:
        return
    if gray.ndim == 3:  # noqa: PLR2004
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    for symbol in trills:
        x, y = (float(v) for v in np.asarray(symbol.coordinates).reshape(-1)[:2])
        marks = symbol.articulation.split("_")
        if is_only_digit(ink, staff, (x, y), "accent" in marks):
            symbol.articulation = "_".join(m for m in marks if m != _MARK) or empty


def is_only_digit(ink: NDArray, staff: Staff, center: tuple[float, float], accent: bool) -> bool:
    """
    Whether there is a digit near the center but no trill sign. An accent is as wide as a
    sign, so it doesn't count if the note has one. False if the image isn't clear.
    """
    x, y = center
    if not (np.isfinite(x) and np.isfinite(y)):
        return False
    # The staff can have gaps, but its lines are straight in the staff image
    point = min(staff.grid, key=lambda p: abs(p.x - x))
    if len(point.y) % constants.number_of_lines_on_a_staff != 0:
        return False
    unit = (point.y[4] - point.y[0]) / 4
    without_lines = _remove_staff_lines(ink, point.y, unit)
    _, _, stats, _ = cv2.connectedComponentsWithStats(without_lines, connectivity=8)
    digits: list[tuple[int, int, int, int]] = []
    signs = 0
    marks: list[tuple[int, int, int, int]] = []
    for left, top, width, height, _ in stats[1:]:
        dx = max(left - x, x - (left + width), 0) / unit
        dy = max(top - y, y - (top + height), 0) / unit
        if dx > _REACH_X or dy > _REACH_Y:
            continue
        marks.append((left, top, width, height))
        w, h = width / unit, height / unit
        is_digit = _DIGIT_WIDTH[0] <= w <= min(h, _DIGIT_WIDTH[1])
        if is_digit and _DIGIT_HEIGHT[0] <= h <= _DIGIT_HEIGHT[1]:
            digits.append((left, top, width, height))
        elif _MIN_SIGN_WIDTH < w < _MAX_SIGN and _MIN_SIGN_HEIGHT <= h < min(w, _DIGIT_HEIGHT[1]):
            signs += 1
    is_word = any(_are_letters(a, b, unit) for a, b in product(digits, marks))
    return len(digits) > 0 and not is_word and signs <= accent


def _are_letters(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int], unit: float
) -> bool:
    """
    The letters of "tr" can be printed apart: on one line, close together, the t taller. The r
    can touch a slur.
    """
    gap = second[0] - first[0] - first[2]
    below = second[1] + second[3] - first[1] - first[3]
    taller = first[3] - second[3]
    is_next = abs(gap) <= _LETTER_GAP * unit and abs(below) <= _LETTER_GAP * unit
    is_low = _MAX_SIGN * unit < second[2] and second[3] <= _DIGIT_HEIGHT[1] * unit
    return is_next and (is_low or taller > _LETTER_GAP * unit)


def _remove_staff_lines(ink: NDArray, lines: list[float], unit: float) -> NDArray:
    """Removes the ink at the staff lines where it is not thicker than a line."""
    result = ink.copy()
    reach = max(1, round(_LINE * unit))
    for line in lines:
        middle = round(line)
        rows = slice(max(0, middle - reach), middle + reach + 1)
        above, below = middle - reach - 1, middle + reach + 1
        if above < 0 or below >= len(ink):
            continue
        is_line = (ink[above] == 0) | (ink[below] == 0)
        result[rows, is_line] = 0
    return result
