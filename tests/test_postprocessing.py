from src.postprocessing import extract_fields, fix_heat_letter, postprocess_lines


def test_sheet_on_separate_line_for_ural():
    assert extract_fields(("Z26080", "n.3341 3")) == ("Z26080", "3")


def test_sheet_on_separate_line_requires_a_complete_match():
    assert extract_fields(("Z32215 1281", "17 2209 12020")) == ("Z32215", "")


def test_merged_service_tail_does_not_extend_heat():
    lines = postprocess_lines(("2023-810630510C", "19210-2000"))
    assert lines[0] == "2023-В10630510C"
    assert extract_fields(lines) == ("2023-В106305", "192102000")


def test_merged_service_tail_without_sheet_keeps_sheet_empty():
    assert extract_fields(postprocess_lines(("2023-810630510C",))) == ("2023-В106305", "")


def test_long_numeric_tail_is_not_a_heat():
    assert extract_fields(postprocess_lines(("2023-В106305999999", "19210-2000"))) == ("", "")
    assert extract_fields(postprocess_lines(("2023-V31062999999", "19210-2000"))) == ("", "")
    assert extract_fields(postprocess_lines(("2023-В106305999", "19210-2000"))) == ("", "")


def test_confirmed_heat_forms_stay_valid():
    assert extract_fields(postprocess_lines(("2023-В106305 100", "19210-2000"))) == ("2023-В106305", "192102000")
    assert extract_fields(postprocess_lines(("2023-V30594 1281 04",))) == ("2023-V30594", "04")
    assert extract_fields(postprocess_lines(("Z32215 1281 23",))) == ("Z32215", "23")


def test_long_line_does_not_invent_short_sheet():
    assert extract_fields(postprocess_lines(("V31042 2815", "2491 11120"))) == ("V31042", "")


def test_leading_zero_sheet_is_preserved():
    assert extract_fields(postprocess_lines(("2023-V30594 1281 04",))) == ("2023-V30594", "04")


def test_yearless_heat_does_not_get_a_year():
    assert extract_fields(postprocess_lines(("Z26080", "n.3341 3"))) == ("Z26080", "3")


def test_eight_after_year_becomes_cyrillic_ve():
    assert fix_heat_letter("2023-8208567") == "2023-В208567"


def test_latin_b_after_year_becomes_cyrillic_ve():
    assert fix_heat_letter("2023-B208567") == "2023-В208567"


def test_correct_heat_is_untouched():
    assert fix_heat_letter("2023-В208567") == "2023-В208567"


def test_other_numbers_are_untouched():
    for line in ("V30336", "12.00*3134*12040", "2023", "19050-3000", "2023-8"):
        assert fix_heat_letter(line) == line


def test_applies_to_every_line():
    assert postprocess_lines(["x", "2022 8105741"]) == ("x", "2022 В105741")
