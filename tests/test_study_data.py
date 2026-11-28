"""Integrity of the released JOD tables (results/jod/)."""

import numpy as np

from colorperception.study_data import is_direct_view_reference, model_fit_data, ost_ar_quality_series


def test_direct_view_conditions(direct_view):
    # 31 measured conditions at 200 nits and 39 at 900 nits, for the pooled row and each of the 9 scenes
    assert direct_view["scene"].nunique() == 10
    counts = direct_view.groupby(["scene", "L_max"]).size()
    assert set(counts.xs(200.0, level="L_max")) == {31} and set(counts.xs(900.0, level="L_max")) == {39}
    reference = direct_view[is_direct_view_reference(direct_view)]
    assert set(reference["GMA"]) == {"RGB-SC"} and (reference["JOD"] == 0).all()


def test_model_fit_data_sizes(direct_view):
    for gma in ("RGB-SC", "ICtCp-CHL"):
        assert len(model_fit_data(direct_view, gma, peaks=[200.0])) == 15
        assert len(model_fit_data(direct_view, gma, peaks=[900.0])) == 19


def test_confidence_intervals_bracket_scores(direct_view, ost_ar_quality, ost_ar_enhancement):
    for table in (direct_view, ost_ar_quality, ost_ar_enhancement):
        assert (table["JOD_lower"] <= table["JOD"]).all() and (table["JOD"] <= table["JOD_upper"]).all()
        assert not table.isna().any(axis=None)


def test_mdc_depends_only_on_display_condition(direct_view, ost_ar_quality):
    for table in (direct_view, ost_ar_quality):
        assert (table.groupby(["gamut", "L_max", "L_amb"])["MDC"].nunique() == 1).all()


def test_ost_ar_quality_series(ost_ar_quality):
    # 2 peaks x 2 gamuts x 4 ambient levels; the 0.01-nit level (flat only) is shared by both backgrounds
    for background in ("flat", "leaves"):
        series = ost_ar_quality_series(ost_ar_quality, background)
        assert len(series) == 16 and (series["background"] == background).all()
    reference = ost_ar_quality[(ost_ar_quality["gamut"] == "P3") & (ost_ar_quality["L_amb"] == 0.01)]
    assert set(reference["background"]) == {"flat"} and (reference["JOD"] == 0).all()


def test_ost_ar_enhancement_conditions(ost_ar_enhancement):
    table = ost_ar_enhancement
    assert len(table) == 7 * 4
    np.testing.assert_allclose(table["L_max"], (table["c_add"] - 1) * table["L_amb"])
    assert (table.loc[table["method"] == "NoEnhancement", "JOD"] == 0).all()
