"""The released perceptual model reproduces the paper (Table 6, App. E, Sec. 3.4, Sec. 4.1)."""

import numpy as np
import pytest

from colorperception import stats
from colorperception.model import PerceptualModel, evaluate_perceptual_model, fit_perceptual_model, predict_jod
from colorperception.study_data import as_arrays, model_fit_data, ost_ar_quality_series

# Table 6 (fit on lattice MDCs); the released models use voxel MDCs and differ by < 5e-4
TABLE_6 = {
    "RGB-SC": ([4.7263, 0.2259, -8.4946], [2.5812, 0.3819, -7.8089]),
    "ICtCp-CHL": ([2.8183, 0.3304, -6.8539], [2.4101, 0.3923, -7.7905]),
}
# App. E: (RMSE, R^2, AIC) of the unified models
APP_E = {
    ("RGB-SC", "power"): (0.2374, 0.9729, -85.77),
    ("RGB-SC", "log"): (0.2798, 0.9624, -78.62),
    ("RGB-SC", "rational"): (0.2402, 0.9723, -84.98),
    ("ICtCp-CHL", "power"): (0.2157, 0.9762, -92.29),
    ("ICtCp-CHL", "log"): (0.2703, 0.9627, -80.96),
    ("ICtCp-CHL", "rational"): (0.2311, 0.9727, -87.61),
}


@pytest.mark.parametrize("form", ["power", "log", "rational"])
def test_refit_matches_released_checkpoint(direct_view, released_models, form):
    refit = fit_perceptual_model(direct_view, form)
    for gma, (k_sdr, k_hdr) in released_models[form].parameters.items():
        np.testing.assert_allclose(refit.parameters[gma][0], k_sdr, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(refit.parameters[gma][1], k_hdr, rtol=1e-6, atol=1e-8)


def test_power_parameters_match_table_6(released_models):
    for gma, (k_sdr, k_hdr) in TABLE_6.items():
        np.testing.assert_allclose(released_models["power"].parameters[gma][0], k_sdr, atol=5e-4)
        np.testing.assert_allclose(released_models["power"].parameters[gma][1], k_hdr, atol=5e-4)


@pytest.mark.parametrize(("gma", "form"), list(APP_E))
def test_fit_metrics_match_appendix_e(direct_view, released_models, gma, form):
    rmse, r2, aic = APP_E[gma, form]
    metrics = evaluate_perceptual_model(released_models[form], direct_view, gma)
    assert round(metrics["RMSE"], 4) == rmse and round(metrics["R2"], 4) == r2
    assert metrics["AIC"] == pytest.approx(aic, abs=0.011)


@pytest.mark.parametrize(("gma", "expected"), [("RGB-SC", (0.868, 0.902, 0.869)), ("ICtCp-CHL", (0.884, 0.920, 0.884))])
def test_mdc_jod_correlations_sec_3_4(direct_view, gma, expected):
    V, Q = as_arrays(model_fit_data(direct_view, gma), "MDC", "JOD")
    r = [stats.pearson(V, Q)[0], stats.spearman(V, Q)[0], stats.distance_correlation(V, Q, num_permutations=100)[0]]
    assert [round(x, 3) for x in r] == list(expected)


def test_ost_ar_prediction_correlations_sec_4_1(ost_ar_quality, released_models):
    V, L_max, Q = as_arrays(ost_ar_quality_series(ost_ar_quality, "flat"), "MDC", "L_max", "JOD")
    pred = released_models["power"].predict(V, L_max, "RGB-SC")
    r = [stats.pearson(pred, Q)[0], stats.spearman(pred, Q)[0], stats.distance_correlation(pred, Q, 100)[0]]
    assert [round(x, 3) for x in r] == [0.990, 0.993, 0.992]


def test_interpolation_endpoints_and_range(released_models):
    model = released_models["power"]
    k_sdr, k_hdr = model.parameters["RGB-SC"]
    np.testing.assert_allclose(model.interpolated_parameters(200.0), k_sdr)
    np.testing.assert_allclose(model.interpolated_parameters(900.0), k_hdr)
    with pytest.raises(ValueError, match="outside the model's range"):
        model.predict(10.0, 1000.0)
    with pytest.raises(ValueError, match="outside the model's range"):
        predict_jod(model, 150.0, "P3", 0.0)  # raised before the color-volume computation


def test_checkpoint_round_trip(tmp_path, released_models):
    path = tmp_path / "model.json"
    released_models["power"].save(path)
    loaded = PerceptualModel.load(path)
    for gma, (k_sdr, k_hdr) in released_models["power"].parameters.items():
        assert np.array_equal(loaded.parameters[gma][0], k_sdr) and np.array_equal(loaded.parameters[gma][1], k_hdr)
