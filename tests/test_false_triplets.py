import unittest

from homr.false_triplets import remove_false_triplets
from homr.rereading import Measure
from homr.transformer.vocabulary import EncodedSymbol


def _symbols(text: str) -> list[EncodedSymbol]:
    """E.g. "8+4.l 8" for an eighth together with a dotted quarter in the lower staff."""
    result: list[EncodedSymbol] = []
    for chord in text.split():
        for i, note in enumerate(chord.split("+")):
            if i > 0:
                result.append(EncodedSymbol("chord"))
            position = "lower" if note.endswith("l") else "upper"
            kern = note.removesuffix("l")
            result.append(EncodedSymbol(f"note_{kern}", "C4", "_", "_", "_", position))
    return result


class TestFalseTriplets(unittest.TestCase):
    def test_removes_triplet_which_leaves_a_gap(self) -> None:
        for wrong in ("12+4.l 12 8 4.+4.l", "12+4.l 12 12 4.+4.l"):
            result = remove_false_triplets(Measure(_symbols(wrong)), None).symbols
            self.assertEqual(result, _symbols("8+4.l 8 8 4.+4.l"))

    def test_keeps_real_triplet(self) -> None:
        for right in ("12+4l 12 12 4+4l", "12+8l 12+8l 12 4+4l", "12 12 12 4"):
            symbols = _symbols(right)
            result = remove_false_triplets(Measure(symbols), None).symbols
            self.assertEqual(result, symbols)
