import unittest

from homr.music_xml import model as m
from homr.music_xml.passes import close_shared_curves


class TestSharedCurves(unittest.TestCase):
    def setUp(self) -> None:
        self.part = m.Part("P1", True)
        pitch = m.Pitch("D", "5")
        first = m.Note(1, 2, pitch, start=2, duration=2, slurs=[m.Slur("start", 1)])
        tied = m.Note(1, 1, pitch, start=3, duration=1, ties=["start"])
        self.target = m.Note(1, 1, pitch, start=0, duration=1, ties=["stop"])
        self.part.measures = [m.Measure(1), m.Measure(2)]
        self.part.measures[0].items.extend([first, tied])
        self.part.measures[1].items.append(self.target)

    def test_two_arcs_converge(self) -> None:
        close_shared_curves(self.part)
        close_shared_curves(self.part)
        self.assertEqual(self.target.slurs, [m.Slur("stop", 1)])
        self.assertEqual(self.target.ties, ["stop"])

    def test_preserve_longer_phrase(self) -> None:
        self.part.measures[1].items.append(
            m.Note(1, 2, m.Pitch("A", "4"), start=1, duration=1, slurs=[m.Slur("stop", 1)])
        )
        close_shared_curves(self.part)
        self.assertEqual(self.target.slurs, [])

    def test_ignore_unrelated_target(self) -> None:
        self.target.pitch = m.Pitch("D", "5", alter=1)
        close_shared_curves(self.part)
        self.assertEqual(self.target.slurs, [])
