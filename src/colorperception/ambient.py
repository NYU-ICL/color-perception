"""Ambient-light model (Sec. 3.2.3) and additive contrast (Eq. 8).

Ambient light reaching the observer's eyes, either reflected from a flat panel or transmitted
through OST-AR optics, is modeled as uniform D65 light added to the display output. All luminance
values are eye-reaching luminances in nits.
"""

from numpy.typing import ArrayLike, NDArray


def add_ambient(rgb: ArrayLike, L_amb: float) -> NDArray:
    """Add uniform D65 ambient light of luminance ``L_amb`` (nits) to linear RGB (Eq. 7).

    ``rgb`` must be linear RGB in nits in a colourspace with a D65 white point (e.g., BT.2020),
    where D65 light of luminance L has RGB values (L, L, L).
    """
    return rgb + L_amb


def additive_contrast(L_max: float, L_min: float, L_amb: float) -> float:
    """Additive contrast c_add = (L_max + L_amb) / (L_min + L_amb) of a display under ambient light (Eq. 8)."""
    return (L_max + L_amb) / (L_min + L_amb)


def peak_luminance_for_contrast(c_add: float, L_amb: float, L_min: float = 0.0) -> float:
    """Peak luminance L_max that yields additive contrast ``c_add`` under ambient ``L_amb`` (Eq. 8 solved for L_max)."""
    return (c_add - 1.0) * L_amb + c_add * L_min
