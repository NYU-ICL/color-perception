"""Color-space conversions and the knee function used for smooth gamut compression.

ICtCp follows the Dolby 2016 / ITU-R BT.2100 definition with the PQ transfer function, so
linear RGB inputs are absolute luminance values in nits. Cylindrical ICtCp coordinates are
written (I, C, h): intensity I, chroma C = sqrt(Ct^2 + Cp^2), and hue h in degrees [0, 360).
The paper denotes the same coordinates (L, C, h); the code keeps ``I`` because ``L`` denotes
luminance in nits (``L_max``, ``L_amb``, ...).
"""

import numpy as np
from colour.models import (
    RGB_COLOURSPACE_BT2020,
    ICtCp_to_RGB,
    Jab_to_JCh,
    JCh_to_Jab,
    RGB_Colourspace,
    RGB_to_ICtCp,
    RGB_to_RGB,
)
from numpy.typing import ArrayLike, NDArray

ICTCP_JND_SCALE = np.array([720.0, 360.0, 720.0])  # (I, Ct, Cp) -> JND units (Dolby PCV, Eq. 19)


def rgb_to_ich(rgb: ArrayLike, colourspace: RGB_Colourspace = RGB_COLOURSPACE_BT2020) -> NDArray:
    """Convert linear RGB (nits) in a given colourspace to cylindrical ICtCp coordinates.

    Args:
        rgb: Linear RGB values of shape (..., 3), in nits.
        colourspace: Colourspace of ``rgb``. Values are converted to BT.2020 before ICtCp.

    Returns:
        (I, C, h) coordinates of shape (..., 3), with hue in degrees.
    """
    rgb = np.asarray(rgb)
    if rgb.shape[-1] != 3:
        raise ValueError(f"Expected an array of shape (..., 3) but got {rgb.shape}.")
    rgb_bt2020 = RGB_to_RGB(rgb, colourspace, RGB_COLOURSPACE_BT2020)
    return Jab_to_JCh(RGB_to_ICtCp(rgb_bt2020, method="Dolby 2016"))


def ich_to_rgb(ich: ArrayLike, colourspace: RGB_Colourspace = RGB_COLOURSPACE_BT2020) -> NDArray:
    """Convert cylindrical ICtCp coordinates to linear RGB (nits) in a given colourspace.

    Args:
        ich: (I, C, h) coordinates of shape (..., 3), with hue in degrees.
        colourspace: Colourspace of the returned RGB values.

    Returns:
        Linear RGB values of shape (..., 3), in nits (not clipped to the gamut).
    """
    ich = np.asarray(ich)
    if ich.shape[-1] != 3:
        raise ValueError(f"Expected an array of shape (..., 3) but got {ich.shape}.")
    rgb_bt2020 = ICtCp_to_RGB(JCh_to_Jab(ich), method="Dolby 2016")
    return RGB_to_RGB(rgb_bt2020, RGB_COLOURSPACE_BT2020, colourspace)


def ictcp_to_jnd(ictcp: ArrayLike) -> NDArray:
    """Scale ICtCp coordinates to JND units: (720 I, 360 Ct, 720 Cp) (Eq. 19)."""
    return np.asarray(ictcp) * ICTCP_JND_SCALE


def knee_function(C_in: ArrayLike, kappa: ArrayLike, C_s_max: ArrayLike, C_t_max: ArrayLike) -> NDArray:
    """Knee function S(C_in; kappa, C^s_max, C^t_max) for smooth compression (Eqs. 26-27).

    Values below the knee C_start = kappa * C^t_max are preserved, values in
    (C_start, C^s_max) are smoothly compressed toward C^t_max, and values at or above C^s_max
    are clipped to C^t_max [MacDonald et al. 2002]. With zeta = (C_in - C_start) /
    (2 (C^s_max - C_start)), the compressed section is C_start + 4 (C^t_max - C_start)(zeta - zeta^2).

    All arguments broadcast against each other.

    Args:
        C_in: Input values (e.g., chroma, or the maximum RGB channel in nits).
        kappa: Knee position as a fraction of C^t_max, in [0, 1].
        C_s_max: Maximum input value (source-gamut maximum).
        C_t_max: Maximum output value (target-gamut maximum).

    Returns:
        Compressed values, with the broadcast shape of the inputs.

    Raises:
        ValueError: If C_start >= C^s_max anywhere.
    """
    C_t_max = np.asarray(C_t_max, dtype=np.float64)
    C_start = np.asarray(kappa, dtype=np.float64) * C_t_max
    C_in, C_start, C_s_max, C_t_max = np.broadcast_arrays(np.asarray(C_in), C_start, np.asarray(C_s_max), C_t_max)
    if np.any(C_start >= C_s_max):
        raise ValueError("The knee position kappa * C_t_max must be smaller than C_s_max.")

    C_out = np.zeros(C_in.shape, dtype=np.result_type(C_in, C_start, np.float64))

    # Linear section: C_in < C_start
    low = C_in < C_start
    C_out[low] = C_in[low]

    # Compressed section: C_start <= C_in <= C_s_max
    mid = (C_in >= C_start) & (C_in <= C_s_max)
    start = C_start[mid]
    zeta = 0.5 * (C_in[mid] - start) / (C_s_max[mid] - start)
    C_out[mid] = start + 4.0 * (C_t_max[mid] - start) * (zeta - zeta**2)

    # Clipped section: C_in > C_s_max
    high = C_in > C_s_max
    C_out[high] = C_t_max[high]

    return C_out
