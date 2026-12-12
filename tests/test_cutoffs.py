import pytest

from moviematch.split.cutoffs import choose_cutoffs, to_iso, to_ts


def test_month_boundary_rule_for_ml32m_end():
    max_ts = to_ts("2023-10-12T23:59:59+00:00")
    c = choose_cutoffs(max_ts, {"window_months": 12})
    assert to_iso(c.t_test).startswith("2022-10-01")
    assert to_iso(c.t_val).startswith("2021-10-01")
    assert to_iso(c.t_rank).startswith("2020-10-01")
    assert c.t_end == max_ts + 1
    assert c.window("val") == (c.t_val, c.t_test)


def test_explicit_cutoffs_override_and_must_increase():
    max_ts = to_ts("2023-10-12")
    c = choose_cutoffs(
        max_ts, {"cutoffs": {"rank": "2021-01-01", "val": "2022-01-01", "test": "2023-01-01"}}
    )
    assert to_iso(c.t_test).startswith("2023-01-01")
    with pytest.raises(ValueError):
        choose_cutoffs(
            max_ts, {"cutoffs": {"rank": "2023-01-01", "val": "2022-01-01", "test": "2021-01-01"}}
        )
