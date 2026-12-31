import unittest
from copy import deepcopy

from homr.cross_staff_slurs import pair_cross_staff_slurs
from homr.music_xml import model as m


def _note(step: str, staff: int, voice: int, time: int = 0, beam: str = "") -> m.Note:
    return m.Note(
        staff,
        voice,
        m.Pitch(step, "4"),
        start=time,
        duration=1,
        beams=[(1, beam)] if beam else [],
    )


class TestCrossStaffSlurs(unittest.TestCase):
    def setUp(self) -> None:
        self.left = [
            _note("C", 2, 5, 0, "begin"),
            _note("D", 2, 5, 1, "continue"),
            _note("E", 1, 5, 2, "end"),
        ]
        self.right = [
            _note("F", 1, 2, 3, "begin"),
            _note("G", 1, 2, 4, "continue"),
            _note("F", 1, 2, 5, "end"),
        ]
        self.first = self.left[0]
        self.first.slurs = [m.Slur("start", 2)]
        self.last = self.right[-1]
        self.last.slurs = [m.Slur("stop", 1)]
        # Stop occurs first in document order, but last in musical time.
        self.bar = m.Measure(1, [*self.right, *self.left])
        self.after = m.Measure(2)
        self.part = m.Part("P1", True, [self.bar, self.after])

    def assert_unchanged(self) -> None:
        original = deepcopy(self.part)
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.part, original)

    def test_change_of_voice_preserves_overlapping_bass_and_reserved_numbers(self) -> None:
        bass = _note("D", 2, 6)
        bass.duration = 4
        bass.slurs = [m.Slur("start", 2)]
        self.bar.items.append(bass)
        other = _note("A", 1, 1)
        other.slurs = [m.Slur("start", 3)]
        self.after.items.append(other)
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.first.slurs, [m.Slur("start", 4)])
        self.assertEqual(self.last.slurs, [m.Slur("stop", 4)])
        self.assertEqual(bass.slurs, [m.Slur("start", 2)])
        self.assert_unchanged()

    def test_second_beam_crosses_in_the_same_voice_after_an_incoming_tie(self) -> None:
        self.left[-1].staff = 2
        self.right[0].staff = 2
        for n in self.right:
            n.voice = 5
        self.first.ties = ["stop"]
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.first.ties, ["stop"])
        self.assertEqual(self.first.slurs, [m.Slur("start", 3)])
        self.assertEqual(self.last.slurs, [m.Slur("stop", 3)])

    def test_crossing_before_clef_change_in_joined_measure(self) -> None:
        self.bar.items.append(_note("G", 2, 5, 6))
        self.assert_unchanged()
        self.bar.items.append(m.Clef(2, "F", "4", 0, time=6))
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.first.slurs, [m.Slur("start", 3)])
        self.assertEqual(self.last.slurs, [m.Slur("stop", 3)])
        self.assert_unchanged()

    def test_crosses_down(self) -> None:
        for n in self.bar.notes():
            n.staff = 3 - n.staff
            for slur in n.slurs:
                slur.number = n.staff
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.first.slurs, [m.Slur("start", 3)])
        self.assertEqual(self.last.slurs, [m.Slur("stop", 3)])

    def test_return_preserves_simultaneous_start_on_the_downbeat(self) -> None:
        self.last.staff = 2
        self.last.slurs = []
        target = _note("E", 2, 6)
        target.slurs = [m.Slur("stop", 2)]
        other = _note("C", 2, 5)
        other.slurs = [m.Slur("start", 2)]
        self.after.items.extend([target, other])
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.first.slurs, [m.Slur("start", 3)])
        self.assertEqual(target.slurs, [m.Slur("stop", 3)])
        self.assertEqual(other.slurs, [m.Slur("start", 2)])
        self.assert_unchanged()

    def test_crosses_at_barline_with_stop_and_restart(self) -> None:
        for n in self.bar.notes():
            n.staff = 2
        self.last.slurs = []
        target = _note("G", 1, 1)
        target.slurs = [m.Slur("stop", 1), m.Slur("start", 1)]
        self.after.items.append(target)
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.first.slurs, [m.Slur("start", 3)])
        self.assertEqual(target.slurs, [m.Slur("stop", 3), m.Slur("start", 1)])

    def test_unique_unbeamed_link_between_groups(self) -> None:
        for n in self.right:
            n.start += 1
        self.right[0].pitch = m.Pitch("E", "4")
        self.bar.items.append(_note("F", 1, 2, 3))
        pair_cross_staff_slurs(self.part)
        self.assertEqual(self.first.slurs, [m.Slur("start", 3)])
        self.assertEqual(self.last.slurs, [m.Slur("stop", 3)])

    def test_displaced_start_with_shared_downbeat_head(self) -> None:
        held = _note("G", 1, 3)
        held.duration = 6
        held.stem = "up"
        held.slurs = [m.Slur("start", 1)]
        self.bar.items.append(held)
        self.first.staff = 1
        self.first.ties = ["stop"]
        self.first.slurs = []
        self.last.slurs = []
        target = _note("G", 1, 2)
        target.stem = "down"
        target.slurs = [m.Slur("stop", 1)]
        self.after.items.append(target)
        self.assert_unchanged()
        upper = _note("G", 1, 1)
        upper.stem = "up"
        self.after.items.append(upper)
        pair_cross_staff_slurs(self.part)
        self.assertEqual(held.slurs, [])
        self.assertEqual(self.first.ties, ["stop"])
        self.assertEqual(self.left[1].slurs, [m.Slur("start", 3)])
        self.assertEqual(target.slurs, [m.Slur("stop", 3)])
        self.assertEqual(upper.slurs, [])
        self.assert_unchanged()

    def test_independent_voices_without_crossing_beam(self) -> None:
        self.left[-1].staff = 2
        self.assert_unchanged()

    def test_missing_or_ambiguous_downbeat(self) -> None:
        self.last.staff = 2
        self.last.slurs = []
        self.assert_unchanged()
        for step in ("E", "G"):
            target = _note(step, 2, 5)
            target.slurs = [m.Slur("stop", 2), m.Slur("start", 2)]
            self.after.items.append(target)
        self.assert_unchanged()

    def test_incomplete_or_conflicting_evidence(self) -> None:
        self.left[1].slurs = [m.Slur("stop", 2)]
        self.assert_unchanged()
        self.left[1].slurs = []
        self.right[0].is_chord = True
        self.assert_unchanged()
        self.right[0].is_chord = False
        self.right[1].beams = []
        self.assert_unchanged()

    def test_existing_pair_or_gap(self) -> None:
        self.last.slurs = [m.Slur("stop", 2)]
        self.assert_unchanged()
        self.last.slurs = [m.Slur("stop", 1)]
        for n in self.right:
            n.start += 1
        self.assert_unchanged()
