import unittest
from copy import deepcopy

from homr.music_xml import model as m
from homr.slur_recovery import recover_cross_staff_slurs


def _note(staff: int, voice: int, start: int, step: str, beam: str = "") -> m.Note:
    return m.Note(
        staff,
        voice,
        m.Pitch(step, "4") if step else None,
        start=start,
        duration=1,
        beams=[(1, beam)] if beam else [],
    )


class TestCrossStaffSlurs(unittest.TestCase):
    def setUp(self) -> None:
        self.before = _note(2, 6, 0, "C", "begin")
        self.before.slurs = [m.Slur("start", 2)]
        self.start = _note(2, 6, 1, "C", "end")
        self.cross = _note(2, 2, 4, "F", "begin")
        self.stop = _note(1, 2, 6, "A", "end")
        self.stop.slurs = [m.Slur("stop", 1)]
        self.next = _note(2, 5, 1, "E")
        self.next.slurs = [m.Slur("start", 2)]
        self.first = m.Measure(1)
        # MusicXML writes the upper staff first, even for the stop of
        # a curve that starts earlier in the music on the lower staff.
        self.first.items.extend([
            _note(1, 2, 0, ""),
            self.cross,
            _note(1, 2, 5, "G", "continue"),
            self.stop,
            self.before,
            self.start,
            _note(2, 6, 2, "D", "begin"),
            _note(2, 6, 3, "E", "end"),
        ])
        self.part = m.Part("P1", True, [self.first, m.Measure(2, [self.next])])

    def test_move_displaced_start(self) -> None:
        recover_cross_staff_slurs(self.part)
        self.assertEqual(self.before.slurs, [])
        self.assertEqual(self.start.slurs, [m.Slur("start", 1)])
        self.assertEqual(self.stop.slurs, [m.Slur("stop", 1)])
        self.assert_unchanged()

    def test_stop_on_next_downbeat(self) -> None:
        self.before.pitch = m.Pitch("B", "3")
        self.before.slurs = [m.Slur("stop", 2)]
        self.stop.slurs = []
        end = _note(1, 2, 0, "G")
        end.slurs = [m.Slur("stop", 1)]
        self.part.measures[1].items.append(end)
        recover_cross_staff_slurs(self.part)
        self.assertEqual(self.before.slurs, [m.Slur("stop", 2)])
        self.assertEqual(self.start.slurs, [m.Slur("start", 1)])
        self.assert_unchanged()

    def assert_unchanged(self) -> None:
        original = deepcopy(self.part)
        recover_cross_staff_slurs(self.part)
        self.assertEqual(self.part, original)

    def test_existing_bass_pair(self) -> None:
        self.next.slurs = [m.Slur("stop", 2)]
        self.assert_unchanged()

    def test_possible_incoming_slur(self) -> None:
        incoming = _note(1, 1, 0, "A")
        incoming.slurs = [m.Slur("start", 1)]
        self.part.measures.insert(0, m.Measure(0, [incoming]))
        self.assert_unchanged()

    def test_no_beam_crossing(self) -> None:
        self.cross.staff = 1
        self.assert_unchanged()

    def test_discontinuous_scale(self) -> None:
        self.cross.pitch = m.Pitch("B", "4")
        self.assert_unchanged()

    def test_tied_pitch(self) -> None:
        self.start.ties = ["stop"]
        self.assert_unchanged()

    def test_return_to_bass_after_rest(self) -> None:
        first = _note(2, 5, 3, "G", "begin")
        self.first.items = [
            _note(2, 5, 0, "A", "begin"),
            _note(1, 5, 1, "B", "end"),
            _note(2, 5, 2, ""),
            first,
            _note(2, 5, 4, "F", "continue"),
            _note(2, 5, 5, "E", "end"),
        ]
        self.next.start = 0
        self.next.slurs = [m.Slur("stop", 2)]
        self.assert_unchanged()  # No step to the downbeat.
        self.next.pitch = m.Pitch("D", "4")
        recover_cross_staff_slurs(self.part)
        self.assertEqual(first.slurs, [m.Slur("start", 2)])
        self.assert_unchanged()
