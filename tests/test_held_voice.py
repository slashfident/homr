import unittest
from fractions import Fraction

from homr.held_voice import restore_held_voice
from homr.music_xml.tokens import group_into_chords, length
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol


def _figure(hold: bool = False, staff: str = "upper") -> list[EncodedSymbol]:
    # In the longer readings the beam crosses back to the held voice too soon.
    return [
        EncodedSymbol(
            "note_4" if hold else "note_16",
            "A4",
            "_",
            "accent",
            "slurStart" if hold else "beamStart_slurStart",
            staff,
            (12, 24),
        ),
        EncodedSymbol("chord"),
        EncodedSymbol("note_16", "D4", "_", "_", "beamStart", staff + "2"),
        EncodedSymbol("note_16", "E4", "b", "_", "beamContinue", staff),
        EncodedSymbol("note_16", "F4", "_", "_", "beamContinue", staff),
        EncodedSymbol("note_16", "G4", "_", "_", "beamStop", staff),
        EncodedSymbol("barline"),
    ]


def _vote(chosen: list[EncodedSymbol], *others: list[EncodedSymbol]) -> list[EncodedSymbol]:
    return restore_held_voice(chosen, [group_into_chords(s) for s in (chosen, *others)])


class TestHeldVoice(unittest.TestCase):
    def test_recovers_quarter_and_keeps_onsets_and_attached_marks(self) -> None:
        chosen = _figure()
        late = [EncodedSymbol("rest_16", position="upper"), *_figure(True)]
        result = _vote(chosen, _figure(True), late)
        self.assertEqual(length(result[0]), Fraction(1, 4))
        self.assertEqual(length(chosen[0]), Fraction(1, 16))
        self.assertEqual(result[0].slur, "slurStart")
        self.assertEqual(result[0].articulation, "accent")
        self.assertEqual(result[0].coordinates, (12, 24))
        self.assertEqual(result[3].lift, "b")
        self.assertEqual([s.position for s in result[2:6]], ["upper2"] * 4)
        self.assertEqual(
            [g.start for g in group_into_chords(result)],
            [g.start for g in group_into_chords(chosen)],
        )
        self.assertEqual(chosen, _figure())

    def test_musicxml_separates_stems_and_beams(self) -> None:
        result = _vote(_figure(), _figure(True), _figure(True))
        xml = generate_xml(XmlGeneratorArguments(), [result], "")
        notes = [n for n in xml.iter("note") if n.find("pitch") is not None]
        self.assertEqual([n.findtext("type") for n in notes], ["quarter"] + ["16th"] * 4)
        self.assertEqual([n.findtext("stem") for n in notes], ["up"] + ["down"] * 4)
        self.assertEqual(
            [n.findtext("beam") for n in notes], [None, "begin", "continue", "continue", "end"]
        )

    def test_other_staff_is_untouched(self) -> None:
        chosen = _figure(staff="lower")
        other = EncodedSymbol("note_4", "C5", "_", "_", "_", "upper")
        chosen[1:1] = [EncodedSymbol("chord"), other]
        result = _vote(chosen, _figure(True, "lower"), _figure(True, "lower"))
        self.assertEqual(result[0].rhythm, "note_4")
        self.assertIs(result[2], other)
        self.assertEqual(result[5].position, "lower2")

    def test_needs_majority_for_the_same_figure(self) -> None:
        chosen = _figure()
        self.assertIs(_vote(chosen, _figure(True), _figure(True), _figure()), chosen)
        different = _figure(True)
        different[4].pitch = "B4"
        self.assertIs(_vote(chosen, _figure(True), different), chosen)
        distant = [EncodedSymbol("rest_8", position="upper"), *_figure(True)]
        self.assertIs(_vote(chosen, _figure(True), distant), chosen)

    def test_rejects_chords_incomplete_beams_and_parallel_voices(self) -> None:
        chord = _figure()
        chord[2].position = "upper"
        incomplete = _figure()
        incomplete[5].slur = "beamContinue"
        parallel = _figure()
        parallel[4:4] = [
            EncodedSymbol("chord"),
            EncodedSymbol("note_16", "C4", "_", "_", "beamContinue", "upper2"),
        ]
        for chosen in (chord, incomplete, parallel):
            self.assertIs(_vote(chosen, _figure(True), _figure(True)), chosen)
