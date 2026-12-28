import copy
import unittest
from fractions import Fraction
from unittest.mock import Mock

import numpy as np

from homr.model import Staff, StaffPoint
from homr.rereading import (
    VARIANTS,
    combine,
    is_suspicious,
    leading_signs,
    reread,
    split_into_measures,
    typical_measure_length,
)
from homr.transformer.vocabulary import EncodedSymbol


def _note(kern: str, pitch: str = "G4", lift: str = "_", articulation: str = "_") -> EncodedSymbol:
    return EncodedSymbol(f"note_{kern}", pitch, lift, articulation, "_", "upper")


def _staff(*measures: list[EncodedSymbol], key: int = 0) -> list[EncodedSymbol]:
    result = [
        EncodedSymbol("clef_G2", ".", ".", ".", ".", "upper"),
        EncodedSymbol(f"keySignature_{key}"),
    ]
    for measure in measures:
        result.extend([*copy.deepcopy(measure), EncodedSymbol("barline")])
    return result


GOOD = [_note("4", "G4"), _note("4", "A4"), _note("2", "B4")]
LONG = [_note("4", "G4"), _note("4", "A4"), _note("2.", "B4")]
HALF = [_note("2", "C5")]
FULL = Fraction(1)


class TestRereading(unittest.TestCase):
    def setUp(self) -> None:
        self.staff = Staff([StaffPoint(x, [10, 20, 30, 40, 50], 0) for x in range(0, 200, 10)])
        self.image = np.full((60, 200), 255, dtype=np.uint8)

    def test_measures_keep_all_symbols(self) -> None:
        staff = [*_staff(GOOD), EncodedSymbol("repeatStart"), *GOOD]
        measures = split_into_measures(staff)
        self.assertEqual([m.end for m in measures], [FULL, FULL])
        self.assertEqual([s for m in measures for s in m.symbols], staff)

    def test_typical_length(self) -> None:
        self.assertEqual(typical_measure_length([_staff(GOOD, GOOD), _staff(GOOD, LONG)]), FULL)
        self.assertIsNone(typical_measure_length([_staff(GOOD, LONG)]))

    def test_wrong_length_is_suspicious(self) -> None:
        self.assertFalse(is_suspicious(_staff(GOOD, GOOD), FULL, "keySignature_0"))
        self.assertTrue(is_suspicious(_staff(GOOD, LONG), FULL, "keySignature_0"))

    def test_other_key_is_suspicious(self) -> None:
        self.assertTrue(is_suspicious(_staff(GOOD), FULL, "keySignature_-3"))

    def test_divided_measures_are_not_suspicious(self) -> None:
        for measures in ((HALF, GOOD, HALF), (GOOD, HALF, HALF, GOOD)):
            self.assertFalse(is_suspicious(_staff(*measures), FULL, "keySignature_0"))
        self.assertTrue(is_suspicious(_staff(GOOD, HALF, GOOD), FULL, "keySignature_0"))

    def test_takes_each_measure_from_the_reading_which_makes_sense(self) -> None:
        readings = [_staff(GOOD, LONG), _staff(LONG, GOOD), _staff(LONG, GOOD)]
        result, makes_sense = combine(readings, self.staff, FULL)
        self.assertEqual(result, _staff(GOOD, GOOD))
        self.assertTrue(makes_sense)

    def test_keeps_first_reading_without_a_better_one(self) -> None:
        readings = [_staff(LONG), _staff([*LONG, _note("8")]), _staff([_note("1."), *HALF])]
        result, makes_sense = combine(readings, self.staff, FULL)
        self.assertEqual(result, _staff(LONG))
        self.assertFalse(makes_sense)

    def test_ignores_readings_with_other_measures_and_signs(self) -> None:
        first = _staff(LONG, GOOD, key=5)
        good = _staff(GOOD, GOOD, key=-3)
        result, _ = combine([first, good, _staff(GOOD, key=-3), good], self.staff, FULL)
        self.assertEqual(leading_signs(result), ("clef_G2", "keySignature_-3"))
        self.assertEqual(result, good)

    def test_usual_key_of_the_part_stays(self) -> None:
        first = _staff(LONG, GOOD, key=5)
        good = _staff(GOOD, GOOD, key=4)
        readings = [first, good, good, _staff(GOOD, GOOD, key=5)]
        result, _ = combine(readings, self.staff, FULL, "keySignature_5")
        self.assertEqual(result, _staff(GOOD, GOOD, key=5))

    def test_majority_decides_on_marks(self) -> None:
        first = [_note("1", "A4", "b", "accent_trill")]
        other = [_note("1", "A4", "_", "accent")]
        result, _ = combine([_staff(first), _staff(other), _staff(other)], self.staff, FULL)
        self.assertEqual(result, _staff(other))

    def test_drops_chord_note_of_a_single_reading(self) -> None:
        extra = [_note("1", "C4"), EncodedSymbol("chord"), _note("1", "A4")]
        for first in (extra, extra[::-1]):
            single = _staff([_note("1", "A4")])
            result, _ = combine([_staff(first), single, single], self.staff, FULL)
            self.assertEqual(result, single)

    def test_majority_decides_on_signs(self) -> None:
        other = _staff(GOOD, GOOD)
        other[5].rhythm = "doublebarline"
        first = copy.deepcopy(other)
        first[5].rhythm = "barline"
        first.insert(6, EncodedSymbol("timeSignature/8"))
        first.insert(7, EncodedSymbol("octaveShift_8va", ".", ".", ".", ".", "upper"))
        result, _ = combine([first, other, other], self.staff, FULL)
        self.assertEqual(result, other)

    def test_first_reading_decides_on_octave_shift_of_half_the_readings(self) -> None:
        plain = _staff(GOOD)
        shift = EncodedSymbol("octaveShift_8vb", ".", ".", ".", ".", "lower")
        shifted = [*plain[:3], shift, *plain[3:]]
        for first, other in ((plain, shifted), (shifted, plain)):
            result, _ = combine([first, first, other, other], self.staff, FULL)
            self.assertEqual(result, first)
            result, _ = combine([first, other, other, other], self.staff, FULL)
            self.assertEqual(result == other, other is plain)

    def test_double_barline_of_one_other_reading_is_not_enough(self) -> None:
        first = _staff(GOOD)
        other = copy.deepcopy(first)
        other[-1].rhythm = "doublebarline"
        result, _ = combine([first, other, first], self.staff, FULL)
        self.assertEqual(result, first)

    def test_octave_shift_is_suspicious(self) -> None:
        shift = EncodedSymbol("octaveShift_8va", ".", ".", ".", ".", "upper")
        self.assertTrue(is_suspicious(_staff([shift, *GOOD]), FULL, "keySignature_0"))

    def test_slur_into_replaced_measure_is_kept(self) -> None:
        source = copy.deepcopy(LONG)
        source[0].slur = "beamStart_slurStop"
        first = _staff(GOOD, source)
        result, _ = combine([first, _staff(GOOD, GOOD), _staff(GOOD, GOOD)], self.staff, FULL)
        self.assertEqual(split_into_measures(result)[1].symbols[0].slur, "slurStop")

    def test_reads_until_the_staff_makes_sense(self) -> None:
        good = _staff(GOOD)
        for symbol in good:
            symbol.coordinates = (95.0, 30.0)
        model = Mock()
        model.predict.side_effect = lambda _: copy.deepcopy(good)
        result = reread(_staff(LONG), self.image, self.staff, model, FULL)
        self.assertEqual(result, good)
        self.assertLess(model.predict.call_count, len(VARIANTS))
        # The coordinates are those of the image which wasn't moved
        scale, dx, _ = VARIANTS[0]
        x = np.asarray(result[2].coordinates)[0]
        self.assertAlmostEqual(x, (95.0 - dx) / scale)

    def test_number_of_readings_is_limited(self) -> None:
        model = Mock()
        model.predict.side_effect = lambda _: _staff(LONG)
        result = reread(_staff(LONG), self.image, self.staff, model, FULL)
        self.assertEqual(result, _staff(LONG))
        self.assertEqual(model.predict.call_count, len(VARIANTS))
