import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock, patch

import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.performance import (
    _fingered_measures,
    add_marks,
    add_pedals,
    add_wedge,
    attach,
    check_forte,
    systems,
)


class TestPerformance(unittest.TestCase):
    def setUp(self) -> None:
        self.part = ET.Element("part")
        self.measure = ET.SubElement(self.part, "measure")
        for x, y, staff in [(40, 100, 1), (80, 100, 1), (40, 200, 2), (80, 200, 2)]:
            note = ET.SubElement(self.measure, "note")
            ET.SubElement(note, "pitch")
            ET.SubElement(note, "staff").text = str(staff)
            note.append(ET.Comment(f" imgpos: {x}, {y} "))
        self.row = systems(self.part)[0]

    def test_stem_corrections_exclude_unfingered_measures(self) -> None:
        second = ET.SubElement(self.part, "measure")
        ET.SubElement(second, "note").append(ET.Comment(" imgpos: 120, 100 "))
        row = systems(self.part)[0]
        self.assertEqual(_fingered_measures(row), [])
        attach(self.row, "2", 35, 180, 10, 10)
        self.assertEqual(_fingered_measures(row), self.row)

    def test_every_system_reenables_detection(self) -> None:
        score = ET.Element("score-partwise")
        score.append(self.part)
        second = ET.SubElement(self.part, "measure")
        ET.SubElement(second, "print", {"new-system": "yes"})
        ET.SubElement(second, "note").append(ET.Comment(" imgpos: 40, 350 "))
        reader = Mock(return_value=RapidOCROutput())
        with patch("homr.performance.spacing", return_value=10):
            add_marks(score, np.full((500, 300), 255, dtype=np.uint8), reader)
        self.assertEqual(reader.call_count, 2)
        for call in reader.call_args_list:
            self.assertTrue(call.kwargs["use_det"])
            self.assertTrue(call.kwargs["use_cls"])

    def test_digits_follow_staff_and_preserve_slurs(self) -> None:
        note = self.row[2].note
        ET.SubElement(ET.SubElement(note, "notations"), "slur", type="start")
        attach(self.row, "2-4", 30, 180, 20, 10)
        attach(self.row, "2", 35, 180, 10, 10)
        self.assertEqual(len(note.findall("notations")), 1)
        self.assertIsNotNone(note.find("notations/slur"))
        fingers = note.findall("notations/technical/fingering")
        self.assertEqual([f.text for f in fingers], ["2", "4"])
        self.assertEqual(fingers[1].get("substitution"), "yes")
        self.assertIsNone(self.row[0].note.find("notations"))

    def test_no_fingering_on_rest_or_remote_note(self) -> None:
        self.row[0].note.clear()
        ET.SubElement(self.row[0].note, "rest")
        attach(self.row, "2", 35, 80, 10, 10)
        attach(self.row, "3", 400, 90, 10, 10)
        self.assertIsNone(self.part.find(".//fingering"))

    def test_verified_mf_corrects_one_overlapping_mp_in_place(self) -> None:
        attach(self.row, "mp", 30, 180, 20, 10)
        original = list(self.measure)
        attach(self.row, "mf", 30, 180, 20, 10, verified=True)
        self.assertEqual(list(self.measure), original)
        self.assertIsNone(self.measure.find(".//mp"))
        self.assertIsNotNone(self.measure.find(".//mf"))
        self.assertEqual(self.measure.findtext("direction/staff"), "2")

    def test_high_confidence_mf_keeps_mp_on_other_staff(self) -> None:
        attach(self.row, "mp", 30, 120, 20, 10)
        attach(self.row, "mf", 30, 180, 20, 10, verified=True)
        self.assertIsNotNone(self.measure.find(".//mp"))
        self.assertIsNotNone(self.measure.find(".//mf"))

    def test_chord_and_duplicate_dynamics(self) -> None:
        self.row[1].note.insert(0, ET.Element("chord"))
        for _ in range(2):
            attach(self.row, "mf", 75, 120, 10, 10)
        self.assertEqual(len(self.part.findall(".//dynamics/mf")), 1)
        self.assertEqual(self.measure[0].tag, "direction")
        self.assertEqual(self.measure[1].tag, "note")
        self.assertIsNotNone(self.measure[2].find("chord"))

    def test_paired_directions(self) -> None:
        add_wedge(self.row, 40, 80, 125, "diminuendo")
        add_pedals(self.row, [(40, 230, "Ped."), (80, 230, "*")], 10)
        for tag, start in [("pedal", "start"), ("wedge", "diminuendo")]:
            self.assertEqual([e.get("type") for e in self.part.iter(tag)], [start, "stop"])

    def test_pedal_shapes_survive_missing_ocr_text(self) -> None:
        # A system can have legible pedal symbols even if the OCR engine
        # found no text at all. Do not lose the graphic detections.
        score = ET.Element("score-partwise")
        score.append(self.part)
        with (
            patch(
                "homr.performance.pedal_shapes", return_value=[(40, 230, "Ped."), (80, 230, "*")]
            ),
            patch("homr.performance.spacing", return_value=10),
        ):
            add_marks(score, np.full((300, 160), 255, dtype=np.uint8), Mock(return_value=None))
        self.assertEqual([p.get("type") for p in score.iter("pedal")], ["start", "stop"])

    def test_pedal_release_stays_with_its_voice(self) -> None:
        for a in self.row[2:]:
            ET.SubElement(a.note, "voice").text = "5"
        # An earlier voice has a note even closer to the release star.
        other = ET.Element("note")
        ET.SubElement(other, "staff").text = "2"
        ET.SubElement(other, "voice").text = "6"
        other.append(ET.Comment(" imgpos: 78, 200 "))
        self.measure.insert(0, other)
        add_pedals(systems(self.part)[0], [(40, 230, "Ped."), (78, 230, "*")], 10)
        self.assertEqual([p.get("type") for p in self.part.iter("pedal")], ["start", "stop"])

    def test_unpaired_or_misaligned_pedals_are_skipped(self) -> None:
        add_pedals(self.row, [(40, 230, "Ped."), (80, 260, "*")], 10)
        add_pedals(self.row, [(40, 230, "Ped.")], 10)
        self.assertIsNone(self.part.find(".//pedal"))

    def test_unicode_words_and_system_boundary(self) -> None:
        attach(self.row, "più cresc.", 40, 70, 50, 10)
        self.assertEqual(self.part.findtext(".//words"), "più cresc.")
        measure = ET.SubElement(self.part, "measure")
        ET.SubElement(measure, "print", {"new-system": "yes"})
        ET.SubElement(measure, "note").append(ET.Comment(" imgpos: 40, 350 "))
        self.assertEqual([len(s) for s in systems(self.part)], [4, 1])

    def test_multilingual_words_and_dynamics(self) -> None:
        attach(self.row, "Schnell [Скоро]", 40, 20, 130, 10)
        attach(self.row, "p'sempre cresc.", 40, 130, 100, 10)
        self.assertEqual(
            [w.text for w in self.measure.iter("words")], ["Schnell [Скоро]", "sempre cresc."]
        )
        self.assertIsNotNone(self.measure.find(".//dynamics/p"))

    def test_dynamics_at_separate_positions_are_retained(self) -> None:
        attach(self.row, "p", 35, 75, 10, 8)
        attach(self.row, "p", 75, 75, 10, 8)
        self.assertEqual(len(self.measure.findall(".//dynamics/p")), 2)

    def test_wedge_does_not_span_a_voice_rewind(self) -> None:
        ET.SubElement(self.row[0].note, "voice").text = "1"
        ET.SubElement(self.row[1].note, "voice").text = "2"
        add_wedge(self.row, 40, 80, 120, "crescendo")
        self.assertIsNone(self.measure.find(".//wedge"))

    def test_dynamic_at_rewound_onset(self) -> None:
        # The next note is physically distant from the direction. At the
        # direction's onset another voice has its note inside the OCR box.
        first = self.row[0].note
        ET.SubElement(first, "duration").text = "24"
        back = ET.Element("backup")
        ET.SubElement(back, "duration").text = "21"
        self.measure.insert(1, back)
        direction_xml = ET.Element("direction")
        kind = ET.SubElement(direction_xml, "direction-type")
        ET.SubElement(ET.SubElement(kind, "dynamics"), "mf")
        ET.SubElement(direction_xml, "staff").text = "1"
        self.measure.insert(2, direction_xml)
        forward = ET.Element("forward")
        ET.SubElement(forward, "duration").text = "21"
        self.measure.insert(3, forward)
        back = ET.Element("backup")
        ET.SubElement(back, "duration").text = "21"
        self.measure.insert(5, back)
        attach(self.row, "sf", 36, 110, 8, 8)
        attach(self.row, "mf", 36, 110, 8, 8)
        self.assertEqual(len(self.measure.findall(".//dynamics/mf")), 1)
        self.assertIsNotNone(self.measure.find(".//dynamics/sf"))
        attach(self.row, "mf", 36, 110, 8, 8, verified=True)
        self.assertIsNone(self.measure.find(".//dynamics/sf"))
        self.assertEqual(len(self.measure.findall(".//dynamics/mf")), 1)

    def test_verified_word_replaces_overlapping_p_only(self) -> None:
        attach(self.row, "p", 36, 210, 8, 8)
        attach(self.row, "p", 76, 210, 8, 8)
        attach(self.row, "più", 30, 210, 20, 8, verified=True)
        self.assertEqual(len(self.measure.findall(".//dynamics/p")), 1)
        self.assertEqual(self.measure.findtext(".//words"), "più")

    def test_isolated_forte_requires_clear_left_margin_and_confirmation(self) -> None:
        attach(self.row, "sf", 36, 140, 8, 10)
        region = np.full((60, 100), 255, dtype=np.uint8)
        region[20:44, 30:50] = 0
        # A second component to the left could be the s of a genuine sf.
        region[25:36, 20:29] = 0
        with patch("homr.performance.confirmed_dynamic") as verify:
            check_forte(self.row, region, 110, 10, Mock())
            verify.assert_not_called()
            region[25:36, 20:29] = 255
            verify.return_value = False
            check_forte(self.row, region, 110, 10, Mock())
            self.assertIsNotNone(self.measure.find(".//dynamics/sf"))
            verify.return_value = True
            check_forte(self.row, region, 110, 10, Mock())
            self.assertIsNone(self.measure.find(".//dynamics/sf"))
            self.assertIsNotNone(self.measure.find(".//dynamics/f"))
