"""Color core: knee function, ICtCp conversions, gamut mapping, perceptual color volume."""

import numpy as np
import pytest
from colour.models import RGB_COLOURSPACE_BT2020, RGB_to_RGB

from colorperception.color import ich_to_rgb, knee_function, rgb_to_ich
from colorperception.constants import GAMUTS
from colorperception.gamut_mapping import gamut_map
from colorperception.pcv import DisplayCondition, compute_gamut_pcv


def test_knee_function():
    kappa, C_s_max, C_t_max = 0.8, 125.0, 100.0
    C = np.linspace(0.0, 150.0, 3001)
    S = knee_function(C, kappa, C_s_max, C_t_max)
    below = C <= kappa * C_t_max
    np.testing.assert_array_equal(S[below], C[below])  # identity below the knee
    np.testing.assert_array_equal(S[C >= C_s_max], C_t_max)  # clipped above C^s_max
    assert np.all(np.diff(S) >= 0)  # monotonic
    np.testing.assert_allclose(knee_function([kappa * C_t_max, C_s_max], kappa, C_s_max, C_t_max), [80.0, 100.0])


def test_ich_round_trip():
    rgb = np.random.default_rng(0).uniform(0.01, 900.0, size=(1000, 3))
    np.testing.assert_allclose(ich_to_rgb(rgb_to_ich(rgb)), rgb, rtol=1e-9, atol=1e-9)


# Maximum excursion outside the target gamut, as a fraction of L_max. Both GMAs clip in BT.2020 RGB;
# ICtCp-CHL also interpolates a 100 x 360 max-chroma LUT, which leaves residuals of up to ~0.2%.
GAMUT_TOLERANCE = {"RGB-SC": 1e-4, "ICtCp-CHL": 5e-3}


@pytest.mark.parametrize("method", ["RGB-SC", "ICtCp-CHL"])
@pytest.mark.parametrize("target", ["BT709", "P3"])
def test_gamut_mapping_output_in_target_gamut(method, target):
    L_max = 200.0
    rng = np.random.default_rng(1)
    # Tone-mapped BT.2020 input (max channel <= L_max), including saturated colors
    rgb = L_max * rng.uniform(0.0, 1.0, size=(64, 64, 3)) * rng.uniform(0.0, 1.0, size=(64, 64, 1))
    out = RGB_to_RGB(gamut_map(rgb, method, GAMUTS[target], L_max), RGB_COLOURSPACE_BT2020, GAMUTS[target])
    tolerance = GAMUT_TOLERANCE[method] * L_max
    assert out.min() >= -tolerance and out.max() <= L_max + tolerance


def test_rgb_sc_preserves_colors_below_the_knee():
    # Colors inside the target gamut with max channel below kappa * L_max are unchanged
    L_max, target = 200.0, GAMUTS["P3"]
    rgb_target = np.random.default_rng(2).uniform(1.0, 0.8 * L_max, size=(1000, 3))
    rgb = RGB_to_RGB(rgb_target, target, RGB_COLOURSPACE_BT2020)
    np.testing.assert_allclose(gamut_map(rgb, "RGB-SC", target, L_max), rgb, rtol=1e-12, atol=1e-9)


def test_gamut_pcv_matches_released_table(direct_view):
    # One pass over the voxel grid (~30 s)
    rows = direct_view[(direct_view["scene"] == "all")].drop_duplicates(["gamut", "L_max", "L_amb"])
    rows = rows.set_index(["gamut", "L_max", "L_amb"]).loc[[("EIZO", 200.0, 0.0), ("BT709", 900.0, 64.0)]]
    conditions = [DisplayCondition(GAMUTS[g], 0.001, L_max, L_amb) for g, L_max, L_amb in rows.index]
    np.testing.assert_array_equal(compute_gamut_pcv(conditions), rows["MDC"].to_numpy())
