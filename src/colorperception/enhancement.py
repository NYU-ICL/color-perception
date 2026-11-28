"""Color-enhancement algorithms for displays under ambient light (Sec. 3.5, App. F).

Each algorithm takes linear BT.2020 RGB content (nits) shown on a display with peak luminance
``L_max`` and target gamut ``target_gamut`` (Display P3 in OST-AR study 2), and returns the
enhanced content in linear BT.2020 RGB, *without* the ambient light:

- **RGB-CE** (RGB color expansion, Eqs. 10-12): in the target RGB space, I' = s I + (1 - s) Y,
  then clip. The scaling factor s depends on the additive contrast c_add (Eq. 33).
- **Schlick-CC** (Schlick-style color correction, Eqs. 13-15) [Schlick 1995]: with T = max(R, G, B)
  in the target RGB space, I' = ((T + L_comp) / T) I - L_comp, then clip.
- **ICtCp-CE** (ICtCp chroma expansion, Eqs. 16-18): take the intensity of I + L_comp, keep the
  chroma and hue of I, limit the chroma to the effective target gamut under ambient L_comp, convert
  back, and subtract L_comp.

The compensated ambient term L_comp of Schlick-CC and ICtCp-CE is a fraction of L_max that
decreases log-linearly with L_max (Eqs. 34-35; the paper's "log" is log10), capped at L_amb.
At zero ambient, all three algorithms reduce to clipping to the display range.

The per-algorithm functions take the algorithm parameter (s or L_comp) directly; :func:`enhance`
and :func:`enhance_video` choose it from the viewing condition with the rules of App. F.

Black levels follow the convention of :mod:`colorperception.tone_mapping`: the signal carries
L_min - L_black_ref (zero in all studies), and outputs are clipped to [L_min - L_black_ref, L_max].
"""

from pathlib import Path

import numpy as np
from colour.models import RGB_COLOURSPACE_BT2020, RGB_Colourspace, RGB_to_ICtCp, RGB_to_RGB
from numpy.typing import NDArray

from .ambient import add_ambient, additive_contrast
from .color import ich_to_rgb, rgb_to_ich
from .constants import BEAM_SPLITTER_REFLECTANCE, EIZO_BLACK_LEVEL, EPSILON
from .gamut_boundary import MaxChromaLUT
from .io import transcode_hdr_video

ENHANCEMENT_METHODS = ("RGB-CE", "Schlick-CC", "ICtCp-CE")


def _check_method(method: str | None) -> None:
    if method is not None and method not in ENHANCEMENT_METHODS:
        raise ValueError(f"Unknown enhancement method '{method}' (expected None or one of {ENHANCEMENT_METHODS}).")


def _check_condition(L_max: float, L_amb: float) -> None:
    if L_max <= 0.0:
        raise ValueError(f"'L_max' must be positive but got {L_max}.")
    if L_amb < 0.0:
        raise ValueError(f"'L_amb' must be non-negative but got {L_amb}.")


# ------------------------------------------------------------------------------------------------
# Parameter rules (App. F)
# ------------------------------------------------------------------------------------------------
def rgb_ce_scaling_factor(c_add: float) -> float:
    """RGB-CE scaling factor s = 1.45 - 0.025 c_add (Eq. 33), clamped to [1, 2].

    The linear rule was set for the additive contrasts of OST-AR study 2 (c_add = 4, 8, 12, giving
    s = 1.35, 1.25, 1.15). The clamp keeps s in the range stated in App. F: without it, s would
    desaturate for c_add > 18. For c_add = inf (no ambient light), s = 1 (no expansion).
    """
    return float(np.clip(1.45 - 0.025 * c_add, 1.0, 2.0))


def schlick_cc_L_comp(L_max: float, L_amb: float) -> float:
    """Schlick-CC compensated ambient L_comp = min(L_amb, L_max (0.05 - 0.03 log10(L_max / 70))) (Eq. 34).

    The fraction of L_max becomes negative above about 3250 nits; L_comp is then clamped to 0.
    """
    _check_condition(L_max, L_amb)
    L_comp_max = max((0.05 - 0.03 * np.log10(L_max / 70.0)) * L_max, 0.0)
    return float(min(L_amb, L_comp_max))


def ictcp_ce_L_comp(L_max: float, L_amb: float, p: float) -> float:
    """ICtCp-CE compensated ambient L_comp = min(L_amb, p L_max (1 - 0.4 log10(L_max / 70))) (Eq. 35).

    Args:
        L_max: Display peak luminance (nits).
        L_amb: Eye-reaching ambient luminance (nits).
        p: Scene-dependent scaling factor in [0, 1]. OST-AR study 2 used 0.03 (Fruits),
            0.04 (Drawing), 0.10 (Cosmos Laundromat), and 0.12 (Sol Levante 3).
    """
    _check_condition(L_max, L_amb)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"'p' must be in [0, 1] but got {p}.")
    L_comp_max = max((p - 0.4 * p * np.log10(L_max / 70.0)) * L_max, 0.0)
    return float(min(L_amb, L_comp_max))


def enhancement_parameter(
    method: str | None,
    L_max: float,
    L_amb: float,
    p: float | None = None,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> float | None:
    """Parameter of an enhancement method for a viewing condition (App. F).

    Returns s for 'RGB-CE', L_comp (nits) for 'Schlick-CC' and 'ICtCp-CE', and ``None`` for no
    enhancement (``method=None``). ``p`` is required for 'ICtCp-CE' and ignored otherwise.

    For RGB-CE, c_add = (L_max + L_amb) / (L_min' + L_amb) (Eq. 33), where the black level
    L_min' = L_min - L_black_ref is the one carried by the signal (zero in all studies); at zero
    ambient, c_add is then infinite and s = 1.
    """
    _check_method(method)
    _check_condition(L_max, L_amb)
    if method is None:
        return None
    if method == "RGB-CE":
        L_offset = L_min - L_black_ref
        c_add = np.inf if L_offset + L_amb <= 0.0 else additive_contrast(L_max, L_offset, L_amb)
        return rgb_ce_scaling_factor(c_add)
    if method == "Schlick-CC":
        return schlick_cc_L_comp(L_max, L_amb)
    if p is None:
        raise ValueError("ICtCp-CE requires the scene-dependent scaling factor 'p'.")
    return ictcp_ce_L_comp(L_max, L_amb, p)


# ------------------------------------------------------------------------------------------------
# Algorithms (Sec. 3.5)
# ------------------------------------------------------------------------------------------------
def enhance_rgb_ce(
    rgb: NDArray,
    target_gamut: RGB_Colourspace,
    L_max: float,
    s: float,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> NDArray:
    """RGB-CE color expansion (Eqs. 10-12).

    Args:
        rgb: Linear BT.2020 RGB content (nits), shape (..., 3).
        target_gamut: Target display colourspace.
        L_max: Display peak luminance (nits).
        s: Scaling factor (see :func:`rgb_ce_scaling_factor`); ``s=1`` only clips.
        L_min: Display black level (nits).
        L_black_ref: Black level of the reference display (nits).

    Returns:
        Enhanced linear BT.2020 RGB (nits), shape (..., 3), without ambient light.
    """
    L_offset = L_min - L_black_ref
    rgb_target = RGB_to_RGB(rgb, RGB_COLOURSPACE_BT2020, target_gamut)
    rgb_target = np.clip(rgb_target, L_offset, L_max)
    Y = (rgb_target * target_gamut.matrix_RGB_to_XYZ[1]).sum(axis=-1)
    rgb_target = s * rgb_target + (1.0 - s) * Y[..., np.newaxis]
    rgb_target = np.clip(rgb_target, L_offset, L_max)

    rgb_bt2020 = RGB_to_RGB(rgb_target, target_gamut, RGB_COLOURSPACE_BT2020)
    return np.clip(rgb_bt2020, L_offset, L_max)


def enhance_schlick_cc(
    rgb: NDArray,
    target_gamut: RGB_Colourspace,
    L_max: float,
    L_comp: float,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> NDArray:
    """Schlick-CC color correction (Eqs. 13-15).

    Args:
        rgb: Linear BT.2020 RGB content (nits), shape (..., 3).
        target_gamut: Target display colourspace.
        L_max: Display peak luminance (nits).
        L_comp: Compensated ambient luminance (nits; see :func:`schlick_cc_L_comp`).
        L_min: Display black level (nits).
        L_black_ref: Black level of the reference display (nits).

    Returns:
        Enhanced linear BT.2020 RGB (nits), shape (..., 3), without ambient light.
    """
    L_offset = L_min - L_black_ref
    rgb_target = RGB_to_RGB(rgb, RGB_COLOURSPACE_BT2020, target_gamut)
    rgb_target = np.clip(rgb_target, L_offset, L_max)
    T = rgb_target.max(axis=-1)
    scale = (rgb_target + L_comp).max(axis=-1) / np.clip(T, EPSILON, None)  # (T + L_comp) / T
    rgb_target = scale[..., np.newaxis] * rgb_target
    rgb_target = np.clip(rgb_target, L_comp + L_min - L_black_ref, L_comp + L_max) - L_comp

    rgb_bt2020 = RGB_to_RGB(rgb_target, target_gamut, RGB_COLOURSPACE_BT2020)
    return np.clip(rgb_bt2020, L_offset, L_max)


def enhance_ictcp_ce(
    rgb: NDArray,
    target_gamut: RGB_Colourspace,
    L_max: float,
    L_comp: float,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> NDArray:
    """ICtCp-CE chroma expansion (Eqs. 16-18).

    The intensity is taken from the content plus L_comp, the chroma and hue from the content
    itself; the chroma is then limited by the max-chroma LUT of the target gamut under uniform
    ambient L_comp. The paper converts from the target RGB space to ICtCp (Eq. 16); the code converts
    from BT.2020, which is equivalent because ICtCp is an absolute color space. App. F notes that
    the result stays in the display range by construction; the final clip only guards against
    round-off and LUT interpolation errors.

    Args:
        rgb: Linear BT.2020 RGB content (nits), shape (..., 3).
        target_gamut: Target display colourspace.
        L_max: Display peak luminance (nits).
        L_comp: Compensated ambient luminance (nits; see :func:`ictcp_ce_L_comp`).
        L_min: Display black level (nits).
        L_black_ref: Black level of the reference display (nits).

    Returns:
        Enhanced linear BT.2020 RGB (nits), shape (..., 3), without ambient light.
    """
    # Intensity range of the display under ambient L_comp
    I_min = RGB_to_ICtCp((L_min - L_black_ref + L_comp) * np.ones(3), method="Dolby 2016")[0]
    I_max = RGB_to_ICtCp((L_max + L_comp) * np.ones(3), method="Dolby 2016")[0]

    ich = rgb_to_ich(rgb, RGB_COLOURSPACE_BT2020)
    C, h = ich[..., 1], ich[..., 2]
    I = np.clip(rgb_to_ich(rgb + L_comp, RGB_COLOURSPACE_BT2020)[..., 0], I_min, I_max)
    C_out = np.clip(C, 0.0, MaxChromaLUT.cached(target_gamut, L_max, L_comp)(I, h))

    rgb_bt2020 = ich_to_rgb(np.stack([I, C_out, h], axis=-1), RGB_COLOURSPACE_BT2020)
    return np.clip(rgb_bt2020, L_comp + L_min - L_black_ref, L_comp + L_max) - L_comp


def _apply(
    rgb: NDArray,
    method: str | None,
    parameter: float | None,
    target_gamut: RGB_Colourspace,
    L_max: float,
    L_min: float,
    L_black_ref: float,
) -> NDArray:
    if method is None:
        return np.clip(rgb, L_min - L_black_ref, L_max)
    algorithm = {"RGB-CE": enhance_rgb_ce, "Schlick-CC": enhance_schlick_cc, "ICtCp-CE": enhance_ictcp_ce}[method]
    return algorithm(rgb, target_gamut, L_max, parameter, L_min, L_black_ref)


def enhance(
    rgb: NDArray,
    method: str | None,
    target_gamut: RGB_Colourspace,
    L_max: float,
    L_amb: float,
    p: float | None = None,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> NDArray:
    """Enhance content for viewing under ambient ``L_amb``, with the parameter rules of App. F.

    Args:
        rgb: Linear BT.2020 RGB content (nits), shape (..., 3).
        method: 'RGB-CE', 'Schlick-CC', 'ICtCp-CE', or ``None`` (no enhancement: clip to the
            display range).
        target_gamut: Target display colourspace.
        L_max: Display peak luminance (nits).
        L_amb: Eye-reaching ambient luminance (nits).
        p: Scene-dependent scaling factor of ICtCp-CE (Eq. 35); required for 'ICtCp-CE'.
        L_min: Display black level (nits).
        L_black_ref: Black level of the reference display (nits).

    Returns:
        Enhanced linear BT.2020 RGB (nits), shape (..., 3), without ambient light (add it with
        :func:`colorperception.ambient.add_ambient`).
    """
    parameter = enhancement_parameter(method, L_max, L_amb, p, L_min, L_black_ref)
    return _apply(rgb, method, parameter, target_gamut, L_max, L_min, L_black_ref)


def enhance_video(
    path_in: str | Path,
    path_out: str | Path,
    method: str | None,
    target_gamut: RGB_Colourspace,
    L_max: float,
    L_amb: float,
    p: float | None = None,
    content_path_out: str | Path | None = None,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
    start_frame: int = 0,
    end_frame: int | None = None,
    show_progress: bool = True,
) -> float | None:
    """Enhance an HDR video for viewing under ambient ``L_amb`` (see :func:`enhance`).

    Args:
        path_in: Input HDR video (tone- and gamut-mapped to peak ``L_max``).
        path_out: Output video of the enhanced content plus ambient light (Eq. 7), i.e., the
            simulated appearance under ``L_amb``.
        method: 'RGB-CE', 'Schlick-CC', 'ICtCp-CE', or ``None`` (no enhancement).
        target_gamut: Target display colourspace.
        L_max: Display peak luminance (nits).
        L_amb: Eye-reaching ambient luminance (nits).
        p: Scene-dependent scaling factor of ICtCp-CE (Eq. 35); required for 'ICtCp-CE'.
        content_path_out: Optional second output with the enhanced content alone (no ambient),
            divided by the beam-splitter reflectance for display on the OST-AR rig (the ``_Cnt``
            videos of OST-AR study 2).
        L_min: Display black level (nits).
        L_black_ref: Black level of the reference display (nits).
        start_frame: Index of the first frame to process.
        end_frame: Index one past the last frame to process (``None``: to the end).
        show_progress: Show a progress bar.

    Returns:
        The method parameter used: s for RGB-CE, L_comp (nits) for Schlick-CC and ICtCp-CE,
        ``None`` for no enhancement.
    """
    parameter = enhancement_parameter(method, L_max, L_amb, p, L_min, L_black_ref)
    paths_out = [path_out] if content_path_out is None else [path_out, content_path_out]

    def process(frame: NDArray, _: int) -> list[NDArray]:
        content = _apply(frame, method, parameter, target_gamut, L_max, L_min, L_black_ref)
        frames = [add_ambient(content, L_amb)]
        if content_path_out is not None:
            frames.append(content / BEAM_SPLITTER_REFLECTANCE)
        return frames

    transcode_hdr_video(
        path_in, paths_out, process, start_frame=start_frame, end_frame=end_frame, show_progress=show_progress
    )
    return parameter
