import unittest
from unittest.mock import Mock

from homr.model import BarLine, Note, Staff, StaffPoint
from homr.staff_parsing_tromr import _recover_pitches
from homr.transformer.vocabulary import EncodedSymbol, nonote


class TestPitchRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self.staff = Staff([StaffPoint(0, [10, 20, 30, 40, 50], 0)])
        self.symbols = []
        for i, pitch in enumerate(("G3", "A3", "B3", "C4", "D4", "E4")):
            center = (20.0 * i, 15.0 - 5 * i)
            self.staff.add_symbol(Note(Mock(center=center), 8 + i, None, None))
            self.symbols.append(
                EncodedSymbol("note_16", pitch, position="lower", coordinates=center)
            )
        self.staff.add_symbol(BarLine(Mock(center=(120.0, 30.0))))
        self.symbols.append(EncodedSymbol("barline"))

    def test_missing_pitch(self) -> None:
        self.symbols[3].pitch = nonote
        _recover_pitches(self.staff, self.symbols, "lower")
        self.assertEqual(self.symbols[3].pitch, "C4")
        self.assertEqual(self.symbols[3].rhythm, "note_16")

    def test_repeated_pitch_with_shared_attention(self) -> None:
        self.symbols[2].coordinates = (50.0, 5.0)
        self.symbols[3].coordinates = (50.0, 5.0)
        self.symbols[3].pitch = "B3"
        _recover_pitches(self.staff, self.symbols, "lower")
        self.assertEqual(self.symbols[3].pitch, "C4")
        self.assertEqual(self.symbols[3].coordinates, (60.0, 0.0))

    def test_distinct_attention_preserves_repetition(self) -> None:
        self.symbols[3].pitch = "B3"
        _recover_pitches(self.staff, self.symbols, "lower")
        self.assertEqual(self.symbols[3].pitch, "B3")

    def test_explicit_rest_is_preserved(self) -> None:
        self.symbols[3].pitch = nonote
        self.symbols[3].rhythm = "rest_16"
        _recover_pitches(self.staff, self.symbols, "lower")
        self.assertEqual(self.symbols[3].pitch, nonote)

    def test_ambiguous_alignment_is_ignored(self) -> None:
        self.symbols[3].pitch = nonote
        self.staff.symbols.pop(0)
        _recover_pitches(self.staff, self.symbols, "lower")
        self.assertEqual(self.symbols[3].pitch, nonote)

    def test_polyphony_is_ignored(self) -> None:
        self.symbols[3].pitch = nonote
        self.symbols[1].position = "lower2"
        _recover_pitches(self.staff, self.symbols, "lower")
        self.assertEqual(self.symbols[3].pitch, nonote)
