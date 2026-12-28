# ruff: noqa: S101
import xml.etree.ElementTree as ET

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from training.transformer.training_vocabulary import read_token_lines

HEAD = "clef_G2 . . . . upper\nkeySignature_0\ntimeSignature4/4\n"
FULL = "note_1 C4 _ _ _ upper\n"
BAR = "barline\n"


def half(pitch: str = "D4", slur: str = "_") -> str:
    return f"note_2 {pitch} _ _ {slur} upper\n"


def generate(*parts: str) -> list[list[ET.Element]]:
    """The measures of each part, a token without notes is written as its rhythm only."""
    tokens = [
        read_token_lines([t if " " in t else t + " . . . . ." for t in part.splitlines()])
        for part in parts
    ]
    return [
        p.findall("measure")
        for p in generate_xml(XmlGeneratorArguments(), tokens, "").findall("part")
    ]


def lengths(measures: list[ET.Element]) -> list[int]:
    """In quarter notes, for a single voice."""
    divisions = int(measures[0].findtext("attributes/divisions", ""))
    return [
        sum(int(d.text or 0) for d in m.findall("note/duration")) // divisions for m in measures
    ]


def test_measure_across_a_system_break_is_joined() -> None:
    body = FULL + BAR + half() + BAR + "newline\n" + half() + BAR + FULL + BAR
    measures = generate(HEAD + body)[0]
    assert lengths(measures) == [4, 4, 4]
    assert [m.get("number") for m in measures] == ["1", "2", "3"]
    # A system starts with a measure: the first half moves to the new one
    assert [m.find("print") is not None for m in measures] == [False, True, False]
    assert measures[1].find("barline") is None


def test_double_barline_within_a_measure() -> None:
    measures = generate(HEAD + FULL + BAR + half() + "doublebarline\n" + half() + BAR)[0]
    assert lengths(measures) == [4, 4]
    assert [c.tag for c in measures[1]] == ["note", "barline", "note"]
    barline = measures[1].find("barline")
    assert barline is not None
    assert barline.get("location") == "middle"
    assert barline.findtext("bar-style") == "light-light"


def test_note_held_across_the_double_barline() -> None:
    first = (
        "note_4 C5 _ _ _ upper&note_4 F4 _ _ _ upper2\n"
        "note_4 C5 _ _ _ upper&note_2 F4 _ _ _ upper2\n"
    )
    second = "note_4 C5 _ _ _ upper\nnote_4 C5 _ _ _ upper&note_4 E4 _ _ _ upper2\n"
    measures = generate(HEAD + FULL + BAR + first + "doublebarline\n" + second + BAR)[0]
    assert len(measures) == 2
    # Without the double barline the measures stay apart
    measures = generate(HEAD + FULL + BAR + first + BAR + "newline\n" + second + BAR)[0]
    assert len(measures) == 3


def test_ties_and_accidentals_hold_across_the_joint() -> None:
    first = "note_2 F4 # _ slurStart upper\n"
    second = "note_4 F4 # _ slurStop upper\nnote_4 F4 # _ _ upper\n"
    body = FULL + BAR + first + BAR + "newline\n" + second + BAR + FULL + BAR
    notes = generate(HEAD + body)[0][1].findall("note")
    assert [n.findtext("accidental") for n in notes] == ["sharp", None, None]
    assert [[t.get("type") for t in n.findall("tie")] for n in notes] == [["start"], ["stop"], []]


def separate(body: str, head: str = HEAD) -> bool:
    measures = generate(head + body)[0]
    return all(b.get("location") != "middle" for m in measures for b in m.findall("barline")) and (
        2 in lengths(measures)
    )


def test_separate_measures_are_not_joined() -> None:
    split = "doublebarline\n"
    # A plain barline within a system
    assert separate(FULL + BAR + half() + BAR + half() + BAR)
    # A pickup
    assert separate(half() + split + half() + BAR + FULL + BAR)
    # The last measure of a repeated section and the pickup of the next one
    assert separate(FULL + BAR + half() + "repeatEnd\nnewline\n" + half() + BAR)
    assert separate(FULL + BAR + half() + BAR + "newline\nrepeatStart\n" + half() + BAR)
    assert separate(FULL + BAR + half() + BAR + "newline\nvoltaStart\n" + half() + BAR)
    # A new time signature or key
    assert separate(FULL + BAR + half() + split + "timeSignature4/4\n" + half() + BAR)
    assert separate(FULL + BAR + half() + split + "keySignature_2\n" + half() + BAR)
    # Lengths which don't add up
    assert separate(FULL + BAR + half() + split + "note_4 C4 _ _ _ upper\n" + BAR)
    # A time signature which is only estimated from the measures
    estimated = HEAD.replace("4/4", "/4")
    assert separate(FULL + BAR + half() + split + half() + BAR + FULL + BAR, estimated)


def test_all_parts_must_agree() -> None:
    end = "doublebarline\n"
    split = HEAD + FULL + BAR + half() + end + half() + BAR
    rests = HEAD + FULL + BAR + "measureRest . . . . upper\n" + end
    rests += "measureRest . . . . upper\n" + BAR
    full = HEAD + FULL + BAR + FULL + end + half() + BAR
    assert [lengths(p) for p in generate(split, rests)] == [[4, 4], [4, 4]]
    assert [lengths(p) for p in generate(split, full)] == [[4, 2, 2], [4, 4, 2]]


def test_whole_measure_rest_in_one_half_is_as_long_as_the_half() -> None:
    first = "note_2 D4 _ _ _ upper & note_2 D3 _ _ _ lower\n"
    second = "note_2 D4 _ _ _ upper & rest_1 _ _ _ _ lower\n"
    body = FULL + BAR + first + "doublebarline\n" + second + BAR
    measures = generate(HEAD + body)[0]
    assert len(measures) == 2
    rest = next(n for n in measures[1].findall("note") if n.find("rest") is not None)
    assert rest.findtext("duration") == measures[1].findtext("note/duration")
    assert rest.find("type") is None


def test_double_barline_at_the_start_of_a_page() -> None:
    measures = generate(HEAD + "doublebarline\n" + FULL + BAR + FULL + BAR)[0]
    assert lengths(measures) == [4, 4]
    barline = measures[0].find("barline")
    assert barline is not None
    assert barline.get("location") == "left"
    assert barline.findtext("bar-style") == "light-light"
