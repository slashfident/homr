import unittest
from fractions import Fraction

from homr import rereading
from homr.ornament_groups import restore_ornament_groups
from homr.transformer.vocabulary import EncodedSymbol


def _note(value: str, pitch: str, position: str, beam: str = "_") -> EncodedSymbol:
    return EncodedSymbol("note_" + value, pitch, "_", "_", beam, position)


def _beam(i: int, count: int) -> str:
    if i == 0:
        return "beamStart"
    return "beamStop" if i == count - 1 else "beamContinue"


def _fixture(triples: int = 3) -> list[EncodedSymbol]:
    # Six accompaniment pulses under a dotted half. The middle attack of
    # the final beam was decoded in the voice that still holds the long note.
    symbols = []
    for i in range(triples * 3):
        symbols.append(_note("16", "G5" if i % 2 else "A5", "upper", _beam(i, triples * 3)))
        if i == 0:
            symbols.extend([EncodedSymbol("chord"), _note("2.", "D5", "upper2")])
        if i % 3 == 0:
            symbols.extend(
                [EncodedSymbol("chord"), _note("8", "F3", "lower", _beam(i // 3, triples))]
            )
    for i in range(6 - triples):
        beam = _beam(i, 6 - triples)
        misplaced = i == 1
        top = _note("16" if misplaced else "8", "E5", "upper2" if misplaced else "upper", beam)
        top.image_coordinates = (float(i * 60), 300.0 if misplaced else 120.0)
        symbols.extend(
            [top, EncodedSymbol("chord"), _note("16" if i < 2 else "8", "C3", "lower", beam)]
        )
    symbols.extend([
        _note("2.", "F5", "upper"),
        EncodedSymbol("chord"),
        _note("2.", "B4", "upper2"),
        EncodedSymbol("chord"),
        _note("2.", "A3", "lower"),
        EncodedSymbol("barline"),
    ])
    return symbols


class TestOrnamentGroups(unittest.TestCase):
    def test_sustained_voice_and_paired_attacks_agree(self) -> None:
        for triples in (2, 3):
            with self.subTest(triples=triples):
                original = _fixture(triples)
                before = [(s.rhythm, s.position, s.image_coordinates) for s in original]
                repaired = restore_ornament_groups(original)
                self.assertEqual([s.pitch for s in repaired], [s.pitch for s in original])
                self.assertEqual(
                    before, [(s.rhythm, s.position, s.image_coordinates) for s in original]
                )
                measure = rereading.Measure(repaired)
                self.assertEqual(measure.end, Fraction(3, 2))
                self.assertEqual(measure.breaks, 0)
                self.assertEqual(measure.groups[-1].start, Fraction(3, 4))
                self.assertEqual(sum(s.rhythm == "note_24" for s in repaired), 3 * triples)
                self.assertEqual(
                    [s.rhythm for s in repaired if s.position == "lower"],
                    ["note_8"] * 6 + ["note_2."],
                )
                moved = next(
                    s for s in repaired if s.image_coordinates and s.image_coordinates[0] == 60
                )
                self.assertEqual(
                    (moved.position, moved.rhythm, moved.image_coordinates),
                    ("upper", "note_8", (60, 120)),
                )
                self.assertEqual(restore_ornament_groups(repaired), repaired)

    def test_ignore_unconfirmed_beam(self) -> None:
        original = _fixture()
        original[0].slur = "_"
        self.assertEqual(restore_ornament_groups(original), original)

    def test_no_displaced_voice(self) -> None:
        original = _fixture()
        for n in original:
            if n.position == "upper2" and n.rhythm == "note_16":
                n.position = "upper"
        self.assertEqual(restore_ornament_groups(original), original)

    def test_hold_does_not_fit_full_pulses(self) -> None:
        original = _fixture()
        next(n for n in original if n.position == "upper2").rhythm = "note_2"
        self.assertEqual(restore_ornament_groups(original), original)
