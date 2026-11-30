from datetime import date
from evitime.extract import normalize_time, find_dates, split_sentences
from evitime.portal.report_date import parse_report_date


def test_day_first_slash():
    assert normalize_time("On 05/06/2026 started metformin", None) == (date(2026, 6, 5), "exact")


def test_two_digit_year_and_dash():
    assert normalize_time("seen 12-05-26 in OPD", None)[0] == date(2026, 5, 12)


def test_dotted_and_month_names():
    assert normalize_time("on 12.05.2026", None)[0] == date(2026, 5, 12)
    assert normalize_time("admitted 3 March 2026", None)[0] == date(2026, 3, 3)
    assert normalize_time("admitted Mar 3, 2026", None)[0] == date(2026, 3, 3)


def test_invalid_date_is_uncertain_not_crash():
    assert normalize_time("on 31/02/2026 fever", None) == (None, "uncertain")


def test_relative_without_doc_time_is_uncertain():
    assert normalize_time("3 days ago fever", None) == (None, "uncertain")
    assert normalize_time("3 days ago fever", date(2026, 5, 10)) == (date(2026, 5, 7), "relative")


def test_no_date_uses_doc_time_or_uncertain():
    assert normalize_time("fever", date(2026, 5, 10)) == (date(2026, 5, 10), "doc-time")
    assert normalize_time("fever", None) == (None, "uncertain")


def test_find_dates_returns_all():
    assert [d for _, _, d in find_dates("from 01/02/2026 to 2026-02-05")] == [date(2026, 2, 1), date(2026, 2, 5)]


def test_split_keeps_dates_and_decimals():
    s = [x for _, _, x in split_sentences("Hb 11.2 g/dL on 12.05.2026. Next line.")]
    assert s == ["Hb 11.2 g/dL on 12.05.2026.", "Next line."]


def test_parse_report_date():
    assert parse_report_date("Uhid: X Date: 28/08/2026 10:11:00 IPID") == date(2026, 8, 28)
    assert parse_report_date("Date of Admit: 02/03/2026 Date: 28/08/2026") == date(2026, 3, 2)
    assert parse_report_date("Casesheet Nurse order for 13-05-2026 Posted") == date(2026, 5, 13)
    assert parse_report_date("no dates here") is None
