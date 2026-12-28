import unittest
from fractions import Fraction

from homr.beam_repair import (
    add_missing_dots,
    drop_false_octave_shifts,
    repair_with_beams,
)
from homr.length_repair import repair_length, restore_sextuplets_with_rest
from homr.measure_repair import repair_measures
from homr.rereading import Measure
from homr.transformer.vocabulary import EncodedSymbol, remove_duplicated_symbols

_POSITIONS = {"u": "upper", "v": "upper2", "l": "lower", "m": "lower2"}
_BEAMS = {"(": "beamStart", "-": "beamContinue", ")": "beamStop"}


def _symbols(text: str) -> list[EncodedSymbol]:
    """
    E.g. "16C5u( 4A4v+8C4l)": the value, the pitch, the position (u, v for the voices of the
    upper and l, m for those of the lower staff) and the beam of notes, + joins a chord.
    """
    result: list[EncodedSymbol] = []
    for chord in text.split():
        if chord == "|":
            result.append(EncodedSymbol("barline"))
            continue
        for i, note in enumerate(chord.split("+")):
            if i > 0:
                result.append(EncodedSymbol("chord"))
            slur = _BEAMS.get(note[-1], "_")
            body = note.rstrip("(-)")
            kern, pitch, position = body[:-3], body[-3:-1], _POSITIONS[body[-1]]
            if kern.startswith("r"):
                result.append(EncodedSymbol(f"rest_{kern[1:]}", "_", "_", "_", "_", position))
            else:
                result.append(EncodedSymbol(f"note_{kern}", pitch, "_", "_", slur, position))
    return result


class TestMeasureRepair(unittest.TestCase):
    def _assert_beams(self, wrong: str, right: str) -> None:
        for text in (wrong, right):
            result = repair_with_beams(Measure(_symbols(text)), Fraction(1, 2))
            self.assertEqual(result.symbols, _symbols(right))

    def test_quarter_starts_beam_of_its_voice(self) -> None:
        self._assert_beams(
            "4G5u+4C4l 16F5u- 16B5u- 16A5u) 4F5u+4C4l",
            "16G5u(+4C4l 16F5u- 16B5u- 16A5u) 4F5u+4C4l",
        )

    def test_quarter_starts_beam_which_crosses_the_staves(self) -> None:
        self._assert_beams(
            "4G4v+16E5u(+4G3m 16F5u- 16E5u-+8B3l) 16D5u) 4E5u+4G3m",
            "8G4v(+16E5u(+4G3m 16F5u- 16E5u-+8B3l) 16D5u) 4E5u+4G3m",
        )

    def test_quarter_with_another_note_before_the_beam_stays(self) -> None:
        text = "4D5v+16A5u( r16C4v+16C5u- 8D5v-+16D5u- 16E5u) 4A4v+4F5u"
        result = repair_with_beams(Measure(_symbols(text)), Fraction(1, 2))
        self.assertEqual(result.symbols, _symbols(text))

    def test_last_note_of_beam_is_not_too_short(self) -> None:
        self._assert_beams(
            "4C5u+4C3l 4C5u+16F3l( 16E3l- 16D3l- 32C3l)",
            "4C5u+4C3l 4C5u+16F3l( 16E3l- 16D3l- 16C3l)",
        )

    def test_notehead_shared_by_two_voices(self) -> None:
        self._assert_beams(
            "16B4u(+r16C4v 16C5u) 8D5u+16B4v- 16A4v) 4D5u+4G4v",
            "16B4u(+r16C4v 16C5u)+16C5v( 8D5u+16B4v- 16A4v) 4D5u+4G4v",
        )

    def test_beamed_and_long_note_on_one_notehead(self) -> None:
        result = remove_duplicated_symbols(_symbols("4C5u+16C5u( 16B4u- 8C5u)"))
        self.assertEqual(result, _symbols("4C5v+16C5u( 16B4u- 8C5u)"))

    def test_tie_does_not_lead_into_octave_line(self) -> None:
        def tied(start_pitch: str) -> list[EncodedSymbol]:
            return [
                EncodedSymbol("note_4", start_pitch, "_", "_", "slurStart", "upper"),
                EncodedSymbol("octaveShift_down8", position="upper"),
                EncodedSymbol("note_4", "B5", "_", "_", "slurStop", "upper"),
            ]

        same = tied("B5")
        self.assertEqual(drop_false_octave_shifts(same), [same[0], same[2]])
        other = tied("A5")
        self.assertEqual(drop_false_octave_shifts(other), other)

    def _assert_length(self, target: Fraction, wrong: str, right: str) -> None:
        for text in (wrong, right):
            result = repair_length(Measure(_symbols(text)), target)
            self.assertEqual(result.symbols, _symbols(right))

    def test_swapped_dotted_pair(self) -> None:
        self._assert_length(
            Fraction(1, 2),
            "8F5u(+r16C3l+4C5v 16.E5u)+16C3l( 16E3l- 16G3l) 4E5u+4C5v+4C4l",
            "16F5u(+r16C3l+4C5v 8.E5u)+16C3l( 16E3l- 16G3l) 4E5u+4C5v+4C4l",
        )

    def test_missing_dots_of_a_chord(self) -> None:
        self._assert_length(Fraction(9, 16), "8F4u+8E3l 4.F5u+4.E3l", "8.F4u+8.E3l 4.F5u+4.E3l")

    def test_sextuplet_without_number(self) -> None:
        self._assert_length(
            Fraction(1, 2),
            "4C5u+4C3l 64B4u(+4D3l 64A4u- 32B4u- 32C5u- 32B4u- 32A4u- 16B4u- 16C5u)",
            "4C5u+4C3l 48B4u(+4D3l 48A4u- 48B4u- 48C5u- 48B4u- 48A4u- 16B4u- 16C5u)",
        )

    def test_neighbours_with_half_of_their_value(self) -> None:
        self._assert_length(
            Fraction(1, 2),
            "32D4l(+4A4u 32B3l- 8C4l) 4D4l+4G4u",
            "16D4l(+4A4u 16B3l- 8C4l) 4D4l+4G4u",
        )

    def test_wrong_values_of_runs_in_two_voices(self) -> None:
        right = (
            "8D4v+16C5u( 16D5u- 8E4v+16E5u- 16F5u) "
            "24B2l(+4G4v+4C5u 24C3l- 24B2l- 24C3l- 24B2l- 24C3l)"
        )
        for wrong in (
            right.replace("16", "32"),
            right.replace("16", "32").replace("24", "16"),
        ):
            result = repair_length(Measure(_symbols(wrong)), Fraction(1, 2))
            self.assertEqual(result.symbols, _symbols(right))

    def test_long_run_of_triplets(self) -> None:
        run = [f"{{}}{p}4u" for p in "FDAFAFDFDADA"]
        right = " ".join(run).format(*[12] * 12)
        wrong = " ".join(run).format(*[8] * 12)
        result = repair_length(Measure(_symbols(wrong)), Fraction(1))
        self.assertEqual(result.symbols, _symbols(right))

    def test_rest_of_triplet(self) -> None:
        text = "r{}C5u+4C4l 12D5u( 12E5u) 4C5u+4C4l"
        result = repair_length(Measure(_symbols(text.format(8))), Fraction(1, 2))
        self.assertEqual(result.symbols, _symbols(text.format(12)))

    def test_rest_of_sextuplet(self) -> None:
        text = "r{0}C5u+8C4l {1}A5u( {1}G5u- {1}F5u-+8C4l {1}E5u- {1}D5u) 4C5u+4C4l"
        result = restore_sextuplets_with_rest(
            Measure(_symbols(text.format(16, 48))), Fraction(1, 2)
        )
        self.assertEqual(result.symbols, _symbols(text.format(24, 24)))

    def test_wrong_value_of_a_triplet(self) -> None:
        text = "r8.C5u+8C3l 8G3l {0}B4u( {0}C5u- {0}D5u) 4C5u+4C3l"
        for wrong in (32, 64):
            result = repair_length(Measure(_symbols(text.format(wrong))), Fraction(1, 2))
            self.assertEqual(result.symbols, _symbols(text.format(48)))

    def test_missing_dots(self) -> None:
        wrong = "4D5u+4.B4v 2C5u+8A4v 4G4v"
        right = "4.D5u+4.B4v 2C5u+8A4v 4.G4v"
        for text in (wrong, right):
            result = add_missing_dots(Measure(_symbols(text)), Fraction(7, 8))
            self.assertEqual(result.symbols, _symbols(right))

    def test_quarter_of_a_measure_without_gaps_stays(self) -> None:
        text = "4E4u+4C3l 4C3l+r12C4u 12E4u- 12A3u)"
        self._assert_beams(text, text)

    def test_repair_makes_no_overlaps(self) -> None:
        text = "4G2l+12C4v( 12B3u 12C4v) 4G3l+4C5u+12E4v( 12F4v- 12E4v) |"
        plain = "4C5u 4C5u |"
        result = repair_measures(_symbols(" ".join([text, *[plain] * 4])))
        self.assertEqual(result, _symbols(" ".join([text, *[plain] * 4])))

    def test_missing_dot_of_a_pair_in_a_beam(self) -> None:
        text = "{}B4u(+4.G3l 16B4u- 8E5u)"
        result = add_missing_dots(Measure(_symbols(text.format("8"))), Fraction(3, 8))
        self.assertEqual(result.symbols, _symbols(text.format("8.")))

    def test_no_dot_where_the_voice_goes_on(self) -> None:
        for text in ("4C4l+8G4v 4E4l+8F4v 8D4v 4C4u 8A4m", "4G4l+4D5u 8E4m+8D5u"):
            measure = Measure(_symbols(text))
            self.assertEqual(add_missing_dots(measure, measure.end).symbols, _symbols(text))

    def test_shared_notehead_when_the_other_voice_has_notes(self) -> None:
        text = "4E5u+4C4v+12C4v( 12F4v- 12D4v)"
        result = remove_duplicated_symbols(_symbols(text))
        self.assertEqual(result, _symbols(text.replace("+4C4v", "")))

    def test_shared_notehead_of_an_octave(self) -> None:
        text = "4C5u+4C4{}+12C4v( 12F4v- 12D4v)"
        result = remove_duplicated_symbols(_symbols(text.format("v")))
        self.assertEqual(result, _symbols(text.format("u")))

    def test_beam_starts_after_a_rest(self) -> None:
        text = "4B4u+r8C3l 8G3l- 8D3l) 8B4u"
        result = repair_with_beams(Measure(_symbols(text)), Fraction(1, 2))
        self.assertEqual(result.symbols, _symbols(text))

    def test_edition_without_rests_after_marked_notes(self) -> None:
        marked = "4F3m+8F3l( 8G2l- 8F3l) 4.E3m+8E3l( 8A2l- 8E3l) |"
        plain = "4.C5u 4.C5u |"
        dotted = marked.replace("4F", "4.F")
        for times, right in ((3, marked), (1, dotted)):
            text = " ".join([marked] * times + [plain] * 4)
            result = repair_measures(_symbols(text))
            self.assertEqual(result, _symbols(text.replace(marked, right)))

    def test_ambiguous_measure_stays(self) -> None:
        text = "4C5u 4D5u 8E5u"
        result = repair_length(Measure(_symbols(text)), Fraction(1, 2))
        self.assertEqual(result.symbols, _symbols(text))

    def test_music_without_usual_length_stays(self) -> None:
        text = "8F4u+8E3l 4.F5u+4.E3l | 4F5u | 2F5u | 4.F5u |"
        self.assertEqual(repair_measures(_symbols(text)), _symbols(text))


if __name__ == "__main__":
    unittest.main()
