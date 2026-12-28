import unittest

from homr.music_xml import model as m
from homr.music_xml.builder import PartBuilder, align_overfull_measure
from homr.music_xml.passes import rebalance_voices
from homr.transformer.vocabulary import EncodedSymbol


class TestOverflow(unittest.TestCase):
    def test_stray_voice_label_does_not_delay_other_staff(self) -> None:
        # A half note is held over two quarters. The second quarter has
        # incorrectly inherited the position of the held note.
        tokens = [
            EncodedSymbol("note_2", "C5", "_", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("note_4", "A4", "_", position="upper2"),
            EncodedSymbol("chord"),
            EncodedSymbol("note_4", "C3", "_", position="lower"),
            EncodedSymbol("note_4", "G4", "_", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("note_4", "D3", "_", position="lower"),
            EncodedSymbol("dynamic_p", position="lower"),
            EncodedSymbol("note_2", "E5", "_", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("note_2", "E3", "_", position="lower"),
            EncodedSymbol("barline"),
        ]
        for inherited in (True, False):
            part = m.Part("P1", True)
            voice = tokens if inherited else [EncodedSymbol("timeSignature4/4"), *tokens]
            PartBuilder(voice, part, None, ("4", "4") if inherited else None).build()
            rebalance_voices(part)
            measure = part.measures[0]
            self.assertEqual(measure.end(), 4 * part.divisions)
            self.assertEqual([n.start for n in measure.notes()], [0, 0, 0, 1, 1, 2, 2])
            notes = {n.pitch.step + n.pitch.octave: n for n in measure.notes() if n.pitch}
            self.assertEqual(
                {p: n.duration for p, n in notes.items()},
                {"C5": 2, "A4": 1, "C3": 1, "G4": 1, "D3": 1, "E5": 2, "E3": 2},
            )
            self.assertNotEqual(notes["C5"].voice, notes["G4"].voice)
            self.assertEqual([i.time for i in measure.items if isinstance(i, m.Dynamics)], [2])

    def test_no_repair_without_a_continuous_staff(self) -> None:
        measure = m.Measure(1)
        for staff, start, duration in [(1, 0, 1), (2, 0, 2), (2, 2, 1), (1, 3, 2), (2, 3, 2)]:
            measure.items.append(m.Note(staff, 1, duration=duration, start=start))
        align_overfull_measure(measure, 4)
        self.assertEqual([n.start for n in measure.notes()], [0, 0, 2, 3, 3])

    def test_no_shortening_or_truncation(self) -> None:
        measure = m.Measure(1)
        for staff, start, duration in [(1, 0, 2), (2, 0, 2), (1, 3, 2), (2, 3, 3)]:
            measure.items.append(m.Note(staff, 1, duration=duration, start=start))
        align_overfull_measure(measure, 4)
        self.assertEqual([n.end for n in measure.notes()], [2, 2, 5, 6])
