import unittest
from fractions import Fraction

from homr.bass_beam import repair_beam_over_rest
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.rereading import Measure, fit_measure
from homr.transformer.vocabulary import EncodedSymbol

_BEAT = Fraction(1, 4)


def _figure(staff: str = "lower") -> list[EncodedSymbol]:
    opposite = "upper" if staff == "lower" else "lower"
    return [
        EncodedSymbol("rest_4", "_", "_", "_", "_", staff),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "A3", "_", "_", "beamStart", staff + "2"),
        EncodedSymbol("note_16", "G3", "#", "accent", "beamContinue_slurStart", staff, (12, 14)),
        EncodedSymbol("note_16", "F3", "_", "_", "beamContinue", staff + "2"),
        EncodedSymbol("note_16", "C5", "_", "_", "_", opposite),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "E3", "_", "_", "beamStop_slurStop", staff + "2"),
        EncodedSymbol("barline"),
    ]


def _fit(symbols: list[EncodedSymbol]) -> Measure:
    return fit_measure(Measure(symbols), _BEAT)


class TestBassBeam(unittest.TestCase):
    def test_moves_only_the_stray_note(self) -> None:
        before = _fit(_figure())
        after = repair_beam_over_rest(before, _BEAT)
        if after is None:
            self.fail("The continuation still overlaps the quarter rest")
        self.assertEqual(after.end, before.end)
        self.assertLess(after.breaks, before.breaks)
        self.assertEqual([g.start for g in after.groups], [g.start for g in before.groups])
        self.assertEqual(before.symbols[3].position, "lower")
        expected = _figure()
        expected[3].position = "lower2"
        self.assertEqual(after.symbols, expected)
        self.assertEqual(after.symbols[3].coordinates, (12, 14))
        self.assertIsNone(repair_beam_over_rest(after, _BEAT))

    def test_xml_keeps_the_four_stems_together(self) -> None:
        after = repair_beam_over_rest(_fit(_figure()), _BEAT)
        if after is None:
            self.fail("The beam was not repaired")
        # Two sounding voices establish stem directions before the rest.
        lead = [
            EncodedSymbol("note_4", "D4", "_", "_", "_", "lower"),
            EncodedSymbol("chord"),
            EncodedSymbol("note_4", "F3", "_", "_", "_", "lower2"),
        ]
        xml = generate_xml(XmlGeneratorArguments(), [lead + after.symbols], "", [("2", "4")])
        notes = [
            n
            for n in xml.iter("note")
            if n.findtext("staff") == "2" and n.findtext("type") == "16th"
        ]
        self.assertEqual([n.findtext("stem") for n in notes], ["down"] * 4)
        self.assertEqual(
            [n.findtext("beam") for n in notes], ["begin", "continue", "continue", "end"]
        )

    def test_other_staff_and_second_continuation(self) -> None:
        symbols = _figure("upper")
        symbols[3].position = "upper2"
        symbols[4].position = "upper"
        after = repair_beam_over_rest(_fit(symbols), _BEAT)
        if after is None:
            self.fail("Expected a complete upper staff beam")
        self.assertEqual(after.symbols[4].position, "upper2")
        self.assertIs(after.symbols[5], symbols[5])

    def test_ambiguous_beams_and_sounding_voices_are_untouched(self) -> None:
        sounding = _figure()
        sounding[0] = EncodedSymbol("note_4", "D4", position="lower")
        parallel = _figure()
        parallel[4].position = "lower"
        incomplete = _figure()
        incomplete[4].slur = "_"
        cross_staff = _figure()
        cross_staff[3].position = "upper"
        chord = _figure()
        chord[4:4] = [EncodedSymbol("chord"), EncodedSymbol("note_16", "D3", position="lower2")]
        for symbols in (sounding, parallel, incomplete, cross_staff, chord):
            self.assertIsNone(repair_beam_over_rest(_fit(symbols), _BEAT))
        self.assertIsNone(repair_beam_over_rest(_fit(_figure()), None))
