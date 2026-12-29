import unittest
from fractions import Fraction

from homr.double_flag import restore_double_flag
from homr.music_xml.tokens import group_into_chords, length
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol

_BEAT = Fraction(1, 4)


def _figure(first: str = "note_8") -> list[EncodedSymbol]:
    # Two independent flags precede a three-note beam opposite four sixteenths.
    return [
        EncodedSymbol(first, "B2", "_", "accent", "slurStop", "lower2", (27, 21)),
        EncodedSymbol("chord"),
        EncodedSymbol("note_8", "D3", "#", "_", "_", "lower"),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "C5", "_", "_", "beamStart", "upper"),
        EncodedSymbol("note_16", "D5", "_", "_", "beamContinue", "upper"),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "F3", "_", "_", "beamStart_slurStart", "lower2"),
        EncodedSymbol("rest_8", "_", "_", "_", "_", "lower"),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "E5", "_", "_", "beamContinue", "upper"),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "E3", "_", "_", "beamContinue", "lower2"),
        EncodedSymbol("note_16", "F5", "_", "_", "beamStop", "upper"),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "D3", "#", "_", "beamStop", "lower2"),
        EncodedSymbol("barline"),
    ]


def _restore(
    chosen: list[EncodedSymbol], count: int = 3, target: Fraction = _BEAT
) -> list[EncodedSymbol]:
    readings = [_figure("note_16") for _ in range(count)] + [_figure() for _ in range(7 - count)]
    return restore_double_flag(chosen, [group_into_chords(r) for r in readings], target)


class TestDoubleFlag(unittest.TestCase):
    def test_only_overlapping_voice_changes(self) -> None:
        chosen = _figure()
        result = _restore(chosen)
        self.assertEqual(length(result[0]), Fraction(1, 16))
        self.assertEqual(length(chosen[0]), Fraction(1, 8))
        self.assertEqual(result[0].coordinates, (27, 21))
        self.assertEqual(result[0].articulation, "accent")
        self.assertEqual(result[0].slur, "slurStop")
        self.assertEqual(result[1:], chosen[1:])
        self.assertEqual(
            [g.start for g in group_into_chords(result)], [Fraction(i, 16) for i in range(5)]
        )

    def test_musicxml_keeps_three_note_beam_in_original_voice(self) -> None:
        xml = generate_xml(XmlGeneratorArguments(), [_restore(_figure())], "", [("1", "4")])
        notes = [
            n
            for n in xml.iter("note")
            if n.findtext("staff") == "2" and n.find("pitch") is not None
        ]
        self.assertEqual([n.findtext("voice") for n in notes], ["5", "6", "6", "6", "6"])
        self.assertEqual([n.findtext("type") for n in notes], ["eighth"] + ["16th"] * 4)
        self.assertEqual(
            [n.findtext("beam") for n in notes], [None, None, "begin", "continue", "end"]
        )

    def test_requires_matching_readings_of_the_entire_run(self) -> None:
        chosen = _figure()
        self.assertIs(_restore(chosen, count=2), chosen)
        chosen[12].pitch = "A3"
        self.assertIs(_restore(chosen), chosen)

    def test_requires_both_beams_and_distinct_flagged_voices(self) -> None:
        for index in (4, 7, 13, 15):
            chosen = _figure()
            chosen[index].slur = "_"
            self.assertIs(_restore(chosen), chosen)
        chosen = _figure()
        chosen[2].position = "lower2"
        self.assertIs(_restore(chosen), chosen)
        chosen = _figure()
        chosen[0].slur = "beamStart"
        self.assertIs(_restore(chosen), chosen)

    def test_requires_meter_to_confirm_the_overlap(self) -> None:
        chosen = _figure()
        self.assertIs(_restore(chosen, target=Fraction(5, 16)), chosen)
        self.assertIs(_restore(chosen, target=Fraction(1)), chosen)
