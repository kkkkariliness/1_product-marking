import pytest

from scripts.evaluate import levenshtein, tz1_heat_score, tz1_normalize, tz1_reference_heat


def test_tz1_b_equivalence_and_strings():
    assert tz1_normalize("2023-b106305") == "2023-В106305"
    assert tz1_normalize("2023-В106305") == "2023-В106305"
    assert tz1_normalize("0010") == "0010"


def test_tz1_vz_reference_without_year():
    assert tz1_reference_heat("2023-V31062", "V") == "V31062"
    assert tz1_reference_heat("2023-Z30672", "Z") == "Z30672"
    assert tz1_reference_heat("2023-В106305", "В") == "2023-В106305"


def test_levenshtein_full_field_not_fragment():
    assert levenshtein("V31062", "V31042") == 1
    assert levenshtein("V31062", "") == 6
    assert levenshtein("192102000", "192102000") == 0


@pytest.mark.parametrize(
    ("fmt", "ref", "value", "visible_ok", "full_ok", "visible_edits", "full_edits"),
    [
        # V: year does not affect visible code; full number keeps it.
        ("V", "2023-V31062", "2023-V31062", True, True, 0, 0),
        ("V", "2023-V31062", "V31062", True, False, 0, 5),
        ("V", "2023-V31062", "2022-V31062", True, False, 0, 1),
        ("V", "2023-V31062", "V31042", False, False, 1, 6),
        ("V", "2023-V31062", "", False, False, 6, 11),
        # Z: same rule.
        ("Z", "2023-Z30672", "2023-Z30672", True, True, 0, 0),
        ("Z", "2023-Z30672", "Z30672", True, False, 0, 5),
        ("Z", "2023-Z30672", "2022-Z30672", True, False, 0, 1),
        ("Z", "2023-Z30672", "Z30642", False, False, 1, 6),
        ("Z", "2023-Z30672", "", False, False, 6, 11),
        # В: only the full number; year and hyphen are part of it.
        ("В", "2023-В106305", "2023-В106305", True, True, 0, 0),
        ("В", "2023-В106305", "2023-B106305", True, True, 0, 0),
        ("В", "2023-В106305", "В106305", False, False, 5, 5),
        ("В", "2023-В106305", "2023В106305", False, False, 1, 1),
    ],
)
def test_heat_visible_vs_full(fmt, ref, value, visible_ok, full_ok, visible_edits, full_edits):
    result = tz1_heat_score(ref, value, fmt)
    assert result["visible_ok"] is visible_ok
    assert result["full_ok"] is full_ok
    assert result["visible_edits"] == visible_edits
    assert result["full_edits"] == full_edits


def test_visible_vz_does_not_pay_for_missing_year():
    result = tz1_heat_score("2023-V31062", "V31062", "V")
    assert result["visible_edits"] == 0
    assert result["full_edits"] == 5
