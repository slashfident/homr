import unittest
from unittest.mock import Mock

import numpy as np

from homr.beam_retry import retry_overfull
from homr.model import BarLine, Note, Staff, StaffPoint
from homr.transformer.vocabulary import EncodedSymbol


def _note(denominator: int, pitch: str, position: str = "upper") -> EncodedSymbol:
    return EncodedSymbol(f"note_{denominator}", pitch, "_", "_", "_", position)


class TestBeamRetry(unittest.TestCase):
    def setUp(self) -> None:
        self.staff = Staff([StaffPoint(70, [10, 15, 20, 25, 30, 70, 75, 80, 85, 90], 0)])
        self.staff.is_grandstaff = True
        for y in (20, 80):
            for x in (25, 50, 95):
                self.staff.add_symbol(BarLine(Mock(center=(x, y))))
            self.staff.add_symbol(Note(Mock(center=(60, y)), 1, None, None))
        self.staff.add_symbol(Note(Mock(center=(80, 20)), 2, None, None))
        self.image = np.full((100, 120), 255, dtype=np.uint8)
        self.start = [
            EncodedSymbol("clef_G2"),
            EncodedSymbol("clef_F4"),
            _note(4, "E4"),
            EncodedSymbol("barline"),
            _note(4, "E4"),
            EncodedSymbol("barline"),
        ]
        self.source = [
            *self.start,
            _note(4, "E4"),
            EncodedSymbol("chord"),
            _note(4, "G2", "lower"),
            _note(12, "F4"),
            EncodedSymbol("barline"),
        ]
        self.model = Mock()
        self.model.predict.side_effect = [self.candidate(), self.candidate()]

    def candidate(self) -> list[EncodedSymbol]:
        tokens = [
            *self.start,
            _note(8, "E4"),
            EncodedSymbol("chord"),
            _note(4, "G2", "lower"),
            _note(8, "F4"),
            EncodedSymbol("barline"),
        ]
        tokens[-2].coordinates = (90, 25)
        return tokens

    def test_corrects_duration_and_undoes_translation(self) -> None:
        result = retry_overfull(self.source, self.image, self.staff, self.model)
        self.assertEqual(result[-2].rhythm, "note_8")
        self.assertEqual(result[-2].coordinates, (80, 20))
        self.assertEqual(result[: len(self.start)], self.start)
        self.assertEqual(self.source[-2].rhythm, "note_12")

    def test_retry_cannot_introduce_a_stop_from_an_unchanged_bar(self) -> None:
        first = self.candidate()
        first[-3].slur = "slurStart_slurStop"
        first[-5].slur = "beamStart_slurStart"
        first[-2].slur = "beamStop_slurStop"
        self.model.predict.side_effect = [first, self.candidate()]
        result = retry_overfull(self.source, self.image, self.staff, self.model)
        self.assertEqual(result[-3].slur, "slurStart")
        self.assertEqual(result[-5].slur, "beamStart_slurStart")
        self.assertEqual(result[-2].slur, "beamStop_slurStop")

    def test_restore_incoming_stop_on_same_voice_and_pitch(self) -> None:
        self.source[-3].slur = "slurStop"
        result = retry_overfull(self.source, self.image, self.staff, self.model)
        self.assertEqual(result[-3].slur, "slurStop")
        self.assertEqual(result[-5].slur, "_")

    def test_rejects_bad_spacing_and_clipping(self) -> None:
        for value in (float("nan"), float("inf"), 0.0, 100.0):
            staff = Mock()
            staff.split.return_value = self.staff.split()
            staff.split.return_value[0].average_unit_size = value
            result = retry_overfull(self.source, self.image, staff, self.model)
            self.assertIs(result, self.source)
        self.image[-1, -1] = 0
        self.assertIs(retry_overfull(self.source, self.image, self.staff, self.model), self.source)
        self.model.predict.assert_not_called()

    def test_requires_independent_confirmation(self) -> None:
        for attribute, value in (("lift", "#"), ("pitch", "A4"), ("position", "upper2")):
            trial = self.candidate()
            setattr(trial[-2], attribute, value)
            self.model.predict.side_effect = [self.candidate(), trial]
            result = retry_overfull(self.source, self.image, self.staff, self.model)
            self.assertIs(result, self.source)

    def test_preserves_accidentals(self) -> None:
        self.source[-2].lift = "#"
        self.assertIs(retry_overfull(self.source, self.image, self.staff, self.model), self.source)
        self.model.predict.assert_not_called()

    def test_only_omit_rest_if_a_small_isolated_mark_supports_the_other_reading(self) -> None:
        def rest(x: int, y: int) -> list[EncodedSymbol]:
            return [
                EncodedSymbol("chord"),
                EncodedSymbol("rest_4", "_", "_", "_", "_", "upper2", (x, y)),
            ]

        self.source[-2:-2] = rest(70, 50)
        for height, keep in ((7, False), (14, True)):
            self.image[47 : 47 + height, 68:72] = 0
            with_rest = self.candidate()
            with_rest[-2:-2] = rest(80, 55)
            self.model.predict.side_effect = [with_rest, self.candidate()]
            result = retry_overfull(self.source, self.image, self.staff, self.model)
            self.assertEqual(result[-2].rhythm, "note_8")
            self.assertEqual(any(t.rhythm == "rest_4" for t in result), keep)
