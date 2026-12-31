import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from homr.note_evidence import check_note_evidence, repair_overlapping_beams
from homr.performance import Anchor
from homr.transformer.vocabulary import EncodedSymbol


class TestNoteEvidence(unittest.TestCase):
    def setUp(self) -> None:
        self.measure = ET.Element("measure")
        self.image = np.full((220, 280), 255, np.uint8)
        self.row: list[Anchor] = []
        self.ocr = Mock(spec=RapidOCROutput, boxes=None, txts=None, scores=None)

    def held(self, pitch: str) -> list[EncodedSymbol]:
        symbols = [
            EncodedSymbol("note_4.", pitch, "_", "_", "slurStop", "upper"),
            EncodedSymbol("chord"),
        ]
        for i, step in enumerate("FGEEDC"):
            beam = ("beamStart", "beamContinue", "beamStop")[i % 3]
            position = "upper" if i in (3, 5) else "upper2"
            symbols.append(EncodedSymbol("note_8", step + "4", "_", "_", beam, position))
        return symbols

    def test_release_hold_at_repeated_pitch(self) -> None:
        original = self.held("E4")
        fixed = repair_overlapping_beams(original)
        self.assertEqual(original[0].rhythm, "note_4.")
        self.assertEqual(fixed[0].rhythm, "note_4")
        self.assertEqual([s.position for s in fixed[2:]], ["upper2"] * 6)
        self.assertEqual(repair_overlapping_beams(fixed), fixed)

    def test_preserve_dot_if_no_overlap_or_incomplete_beam(self) -> None:
        different = self.held("A4")
        self.assertEqual(repair_overlapping_beams(different), different)
        incomplete = self.held("E4")
        incomplete[-1].slur = "_"
        self.assertEqual(repair_overlapping_beams(incomplete), incomplete)

    def note(self, pitch: str, x: int, y: int, beam: str) -> ET.Element:
        note = ET.SubElement(self.measure, "note")
        p = ET.SubElement(note, "pitch")
        ET.SubElement(p, "step").text = pitch[0]
        ET.SubElement(p, "octave").text = pitch[1]
        ET.SubElement(note, "duration").text = "3"
        ET.SubElement(note, "voice").text = "1"
        ET.SubElement(note, "type").text = "eighth"
        ET.SubElement(note, "stem").text = "up"
        ET.SubElement(note, "staff").text = "1"
        if beam:
            ET.SubElement(note, "beam", number="1").text = beam
        self.row.append(Anchor(self.measure, note, x, y + 80))
        return note

    def staff(self) -> None:
        for y in range(90, 160, 16):
            cv2.line(self.image, (0, y), (278, y), 0, 2)
        cv2.ellipse(self.image, (140, 90), (11, 9), -20, 0, 360, 0, -1)
        cv2.putText(self.image, "2", (130, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        self.note("C4", 140, 63, "end")
        low = self.note("A3", 140, 90, "")
        low.insert(0, ET.Element("chord"))
        tech = ET.SubElement(ET.SubElement(low, "notations"), "technical")
        ET.SubElement(tech, "fingering", placement="above").text = "2"
        self.ocr = Mock(
            spec=RapidOCROutput,
            boxes=np.array([[[127, 50], [153, 50], [153, 78], [127, 78]]]),
            txts=("2",),
            scores=(1.0,),
        )

    def apply(self) -> None:
        check_note_evidence(self.row, self.image, 80, 16, self.ocr)

    def test_skip_fingering_as_ledger_head(self) -> None:
        self.staff()
        self.apply()
        self.assertEqual(len(self.measure), 1)
        note = self.measure[0]
        self.assertEqual(note.findtext("pitch/step"), "A")
        self.assertIsNone(note.find("chord"))
        self.assertEqual(note.findtext(".//fingering"), "2")
        self.assertEqual(note.findtext("beam"), "end")

    def test_preserve_real_ledger(self) -> None:
        self.staff()
        cv2.line(self.image, (120, 74), (160, 74), 0, 2)
        self.apply()
        self.assertEqual(len(self.measure), 2)

    def dots(self) -> None:
        cv2.line(self.image, (60, 86), (200, 86), 0, 7)
        for x, beam in [(60, "begin"), (130, "continue"), (200, "end")]:
            note = self.note("G4", x, 145, beam)
            if beam != "continue":
                cv2.circle(self.image, (x, 73), 4, 0, -1)
                art = ET.SubElement(ET.SubElement(note, "notations"), "articulations")
                ET.SubElement(art, "staccato")

    def test_only_restore_visible_staccato(self) -> None:
        self.dots()
        self.apply()
        self.assertEqual(len(self.measure.findall(".//staccato")), 2)
        cv2.circle(self.image, (130, 73), 4, 0, -1)
        self.apply()
        self.apply()
        self.assertEqual(len(self.measure.findall(".//staccato")), 3)
