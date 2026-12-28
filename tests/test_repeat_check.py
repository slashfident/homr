# ruff: noqa: S101
import numpy as np

from homr.model import Staff, StaffPoint
from homr.repeat_check import correct_repeat_starts
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

UNIT = 8
TOPS = (40, 120)
X = 60


def draw(widths: tuple[int, int], dots: bool = False, gap: int = 4) -> NDArray:
    """A grand staff with two vertical lines, as large as in the images of the transformer."""
    image = np.full((200, 200), 255, np.uint8)
    for top in TOPS:
        for line in range(5):
            image[top + line * UNIT, :] = 0
    x = X
    for width in widths:
        image[TOPS[0] : TOPS[1] + 4 * UNIT + 1, x : x + width] = 0
        x += width + gap
    if dots:
        for top in TOPS:
            for middle in (1.5, 2.5):
                y = int(top + middle * UNIT)
                image[y - 1 : y + 2, x : x + 3] = 0
    return image


def read(image: NDArray, x: float = X + 3) -> str:
    lines = [float(top + line * UNIT) for top in TOPS for line in range(5)]
    staff = Staff([StaffPoint(float(x), lines, 0) for x in range(0, 200, 10)])
    symbol = EncodedSymbol("repeatStart", coordinates=(x, 100.0))
    correct_repeat_starts(image, [symbol], staff)
    return symbol.rhythm


def test_two_thin_lines_are_a_double_barline() -> None:
    assert read(draw((2, 2))) == "doublebarline"


def test_repeat_is_kept() -> None:
    assert read(draw((5, 2), dots=True)) == "repeatStart"
    assert read(draw((2, 2), dots=True)) == "repeatStart"  # the thick line isn't clear
    assert read(draw((5, 2))) == "repeatStart"  # the dots aren't clear


def test_repeat_is_kept_without_two_lines() -> None:
    assert read(draw((2, 0))) == "repeatStart"
    assert read(draw((2, 2)), x=150) == "repeatStart"


def test_dot_like_ink_in_one_space_only_is_no_repeat() -> None:
    image = draw((2, 2))
    image[TOPS[0] + 10 : TOPS[0] + 15, X + 11 : X + 16] = 0  # e.g. a note head
    assert read(image) == "doublebarline"
