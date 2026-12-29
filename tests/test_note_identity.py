import unittest

from homr.rereading import Measure, _vote_on_notes
from homr.transformer.vocabulary import EncodedSymbol


def _reading(first: str, lift: str = "_") -> Measure:
    return Measure([
        EncodedSymbol("note_" + first, "B4", "_", "_", "slurStart", "upper"),
        EncodedSymbol("note_16", "B4", lift, "_", "beamStart_slurStop", "upper"),
        EncodedSymbol("note_16", "C5", "_", "_", "beamContinue", "upper"),
        EncodedSymbol("note_16", "B4", "b", "_", "beamStop", "upper"),
    ])


class TestNoteIdentity(unittest.TestCase):
    def test_later_flat_cannot_move_to_earlier_repeated_pitch(self) -> None:
        chosen = _reading("4")
        # A shorter opening puts the last B exactly on the chosen first B.
        others = [_reading("8"), _reading("8")]
        result = _vote_on_notes(chosen, [chosen, *others])
        self.assertEqual([n.lift for n in result if n.pitch == "B4"], ["_", "_", "b"])
        self.assertEqual([n.rhythm for n in result], [n.rhythm for n in chosen.symbols])

    def test_aligned_readings_can_still_correct_a_missing_accidental(self) -> None:
        chosen = _reading("4")
        result = _vote_on_notes(chosen, [chosen, _reading("4", "#"), _reading("4", "#")])
        self.assertEqual([n.lift for n in result if n.pitch == "B4"], ["_", "#", "b"])

    def test_untied_notes_keep_the_normal_majority_vote(self) -> None:
        chosen = _reading("4")
        chosen.symbols[0].slur = "_"
        result = _vote_on_notes(chosen, [chosen, _reading("8"), _reading("8")])
        self.assertEqual(result[1].lift, "b")
