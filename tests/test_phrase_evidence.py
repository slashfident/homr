import unittest

from homr.music_xml import model as m
from homr.phrase_evidence import recover_phrase_evidence


class TestPhraseEvidence(unittest.TestCase):
    def setUp(self) -> None:
        self.left = m.Measure(1)
        self.right = m.Measure(2)
        self.part = m.Part("P1", True, [self.left, self.right], 12)
        self.pitch = m.Pitch("D", "4")

    def test_only_one_start_above_shared_tied_head(self) -> None:
        run = [
            m.Note(1, 1, self.pitch, duration=2, start=2 * i, time_modification=(3, 2))
            for i in range(12)
        ]
        for n in (run[0], run[6]):
            n.beam_state = "begin"
            n.slurs = [m.Slur("start", 1)]
        run[-1].slurs = [m.Slur("stop", 1)]
        shared = m.Note(1, 2, self.pitch, start=12, duration=8, ties=["start"])
        self.left.items.extend(run)
        recover_phrase_evidence(self.part)
        self.assertTrue(run[6].slurs)
        self.left.items.append(shared)
        recover_phrase_evidence(self.part)
        self.assertFalse(run[6].slurs)
        self.assertEqual(run[0].slurs, [m.Slur("start", 1)])
        self.assertEqual(shared.ties, ["start"])

    def test_preserve_other_voice_incoming_end_and_outgoing_beam(self) -> None:
        high = m.Note(
            1,
            1,
            self.pitch,
            duration=2,
            beam_state="begin",
            slurs=[m.Slur("stop", 1), m.Slur("start", 1)],
        )
        low = m.Note(1, 2, m.Pitch("G", "3"), duration=4, slurs=[m.Slur("stop", 2)])
        self.left.items.extend([high, low])
        recover_phrase_evidence(self.part)
        self.assertEqual(len(high.slurs), 2)
        low.slurs[0].number = 1
        recover_phrase_evidence(self.part)
        self.assertEqual(high.slurs, [m.Slur("start", 1)])
        self.assertEqual(low.slurs, [m.Slur("stop", 1)])

    def test_continue_existing_tie(self) -> None:
        a = m.Note(1, 1, self.pitch, duration=36, dots=1)
        b = m.Note(1, 1, self.pitch, duration=18, dots=1, ties=["start"], slurs=[m.Slur("stop", 1)])
        self.left.items.append(a)
        self.right.items.append(b)
        recover_phrase_evidence(self.part)
        recover_phrase_evidence(self.part)
        self.assertEqual(a.ties, ["start"])
        self.assertEqual(b.ties, ["stop", "start"])
        self.assertFalse(b.slurs)

    def test_across_voice_tie_requires_identical_pitch(self) -> None:
        a = m.Note(2, 6, self.pitch, duration=18, dots=1, slurs=[m.Slur("start", 2)])
        b = m.Note(2, 5, m.Pitch("D", "4", -1), duration=3, slurs=[m.Slur("stop", 2)])
        self.left.items.append(a)
        self.right.items.append(b)
        recover_phrase_evidence(self.part)
        self.assertFalse(a.ties)
        b.pitch = self.pitch
        recover_phrase_evidence(self.part)
        self.assertEqual(a.ties, ["start"])
        self.assertEqual(b.ties, ["stop"])

    def test_parallel_ties_leave_cross_staff_slur_intact(self) -> None:
        for staff, voice in [(1, 1), (2, 5)]:
            held = m.Note(staff, voice, self.pitch, duration=36, dots=1)
            if staff == 2:
                held.slurs = [m.Slur("start", 2)]
            self.left.items.append(held)
            self.right.items.extend([
                m.Note(staff, voice, self.pitch, duration=3, beam_state="begin"),
                m.Note(
                    staff,
                    voice,
                    m.Pitch("E", "4"),
                    start=3,
                    duration=3,
                    slurs=[m.Slur("start", staff)],
                ),
            ])
        start = m.Note(2, 6, m.Pitch("E", "3"), start=3, duration=3, slurs=[m.Slur("start", 4)])
        stop = m.Note(1, 2, self.pitch, duration=12, slurs=[m.Slur("stop", 4)])
        self.left.items.append(start)
        self.right.items.append(stop)
        recover_phrase_evidence(self.part)
        self.assertEqual([n.ties for n in self.left.notes()], [["start"], ["start"], []])
        self.assertEqual([n.ties for n in self.right.notes()], [["stop"], [], ["stop"], [], []])
        self.assertEqual(start.slurs, [m.Slur("start", 4)])
        self.assertEqual(stop.slurs, [m.Slur("stop", 4)])
