# ruff: noqa: S101
import cv2
import numpy as np

from homr.model import Staff, StaffPoint
from homr.transformer.vocabulary import EncodedSymbol
from homr.trill_check import drop_false_trills
from homr.type_definitions import NDArray

UNIT = 8
TOP = 60
X = 100


def draw() -> NDArray:
    """A staff with a quarter in its second space, as large as in the images for the transformer."""
    image = np.full((140, 200), 255, np.uint8)
    for line in range(5):
        image[TOP + line * UNIT, :] = 0
    cv2.ellipse(image, (X, TOP + 20), (5, 4), 0, 0, 360, 0, -1)
    image[TOP - 8 : TOP + 20, X + 5] = 0
    return image


def draw_digit(image: NDArray) -> None:
    cv2.rectangle(image, (X - 4, TOP - 24), (X + 4, TOP - 13), 0, 2)


def draw_mordent(image: NDArray) -> None:
    points = [(X - 9, 44), (X - 5, 39), (X - 1, 44), (X + 3, 39), (X + 9, 44)]
    cv2.polylines(image, [np.array(points, np.int32)], False, 0, 2)


def draw_accent(image: NDArray) -> None:
    points = [(X - 7, 22), (X + 7, 25), (X - 7, 28)]
    cv2.polylines(image, [np.array(points, np.int32)], False, 0, 1)


def read(image: NDArray, articulation: str = "trill") -> str:
    lines = [float(TOP + line * UNIT) for line in range(5)]
    staff = Staff([StaffPoint(float(x), lines, 0) for x in range(0, 200, 10)])
    symbol = EncodedSymbol("note_4", "A4", "_", articulation, "_", "upper", coordinates=(X, 50.0))
    drop_false_trills(image, [symbol], staff)
    return symbol.articulation


def test_digit_is_no_trill() -> None:
    image = draw()
    draw_digit(image)
    assert read(image) == "_"
    assert read(image, "staccato_trill") == "staccato"


def test_digit_and_accent_are_no_trill() -> None:
    image = draw()
    draw_digit(image)
    draw_accent(image)
    assert read(image, "accent_trill") == "accent"


def test_mordent_stays() -> None:
    image = draw()
    draw_mordent(image)
    assert read(image) == "trill"
    draw_digit(image)
    assert read(image) == "trill"


def test_unclear_image_stays() -> None:
    assert read(draw()) == "trill"


def test_separate_letters_stay() -> None:
    image = draw()
    cv2.rectangle(image, (X - 6, TOP - 24), (X - 2, TOP - 13), 0, 2)
    cv2.rectangle(image, (X + 1, TOP - 21), (X + 6, TOP - 13), 0, 2)
    assert read(image) == "trill"


def test_digit_in_two_pieces_is_no_trill() -> None:
    image = draw()
    cv2.rectangle(image, (X - 4, TOP - 25), (X, TOP - 20), 0, 2)
    cv2.rectangle(image, (X, TOP - 16), (X + 3, TOP - 13), 0, 2)
    assert read(image) == "_"


def test_tenuto_is_no_trill() -> None:
    image = draw()
    draw_digit(image)
    cv2.rectangle(image, (X - 6, TOP - 34), (X + 6, TOP - 31), 0, -1)
    assert read(image) == "_"


def test_slur_is_no_trill() -> None:
    image = draw()
    draw_digit(image)
    cv2.ellipse(image, (X + 8, TOP - 28), (13, 7), 0, 180, 360, 0, 1)
    assert read(image) == "_"
