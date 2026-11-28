"""Gamut-mapping algorithms (GMAs) of the display-simulation pipeline (Sec. 3.2.2, App. C).

Both GMAs take a tone-mapped linear BT.2020 RGB frame (nits) and return the gamut-mapped frame,
still expressed in linear BT.2020 RGB, as it would appear on a display with the target gamut.

- **RGB-SC** (RGB soft clipping) [ITU-R BT.2407]: convert to the target RGB space, compress
  with the knee function, and convert back. The knee is applied to the tone max(R, G, B) and the
  RGB values are scaled by the same factor, preserving channel ratios; negative (out-of-gamut)
  components are clipped first.
- **ICtCp-CHL** (constant hue and luminance) [Morovic 2008]: compress the ICtCp chroma along
  lines of constant intensity and hue toward the target gamut boundary, using max-chroma LUTs.

Black levels follow the convention of :mod:`colorperception.tone_mapping`: outputs are clipped to
[L_min - L_black_ref, L_max].
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from colour.models import RGB_COLOURSPACE_BT2020, RGB_Colourspace, RGB_to_RGB
from numpy.typing import NDArray

from .ambient import add_ambient
from .color import ich_to_rgb, knee_function, rgb_to_ich
from .constants import EIZO_BLACK_LEVEL, EPSILON
from .gamut_boundary import MaxChromaLUT
from .io import transcode_hdr_video

GMA_METHODS = ("RGB-SC", "ICtCp-CHL")


def _check_knee_parameters(kappa: float, C_s_max_ratio: float) -> None:
    if not 0.0 <= kappa <= 1.0:
        raise ValueError(f"'kappa' must be in [0, 1] but got {kappa}.")
    if C_s_max_ratio < 1.0:
        raise ValueError(f"'C_s_max_ratio' must be at least 1 but got {C_s_max_ratio}.")


def gamut_map_rgb_sc(
    rgb: NDArray,
    target_gamut: RGB_Colourspace,
    L_max: float,
    kappa: float = 0.8,
    C_s_max_ratio: float = 1.25,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> NDArray:
    """RGB-SC gamut mapping (Eqs. 1-3).

    Note: unlike a per-channel reading of Eq. 2, the knee function is applied to the maximum
    channel T = max(R, G, B) in the target RGB space, and all three channels are scaled by
    T_out / T_in, which preserves channel ratios (and thus hue and saturation in that space).
    Negative target-RGB components (out-of-gamut colors) are first clipped to a small positive
    value. This is the implementation used to produce the study stimuli.

    Args:
        rgb: Tone-mapped linear BT.2020 RGB (nits), shape (..., 3).
        target_gamut: Target display colourspace.
        L_max: Target peak luminance (nits); the knee's maximum output C^t_max.
        kappa: Knee position as a fraction of L_max. ``kappa=1`` gives hard clipping.
        C_s_max_ratio: Knee's maximum input C^s_max as a multiple of L_max.
        L_min: Target black level (nits).
        L_black_ref: Black level of the reference display (nits).

    Returns:
        Gamut-mapped linear BT.2020 RGB (nits), shape (..., 3).
    """
    _check_knee_parameters(kappa, C_s_max_ratio)
    L_offset = L_min - L_black_ref

    rgb_target = RGB_to_RGB(rgb, RGB_COLOURSPACE_BT2020, target_gamut)
    rgb_target = np.clip(rgb_target, EPSILON, None)
    if kappa * L_max >= L_max:
        rgb_target = np.clip(rgb_target, L_offset, L_max)
    else:
        T_in = rgb_target.max(axis=-1)
        T_out = knee_function(T_in, kappa, C_s_max_ratio * L_max, L_max)
        rgb_target = (T_out / T_in)[..., np.newaxis] * rgb_target
        rgb_target = np.clip(rgb_target, L_offset, L_max)

    rgb_bt2020 = RGB_to_RGB(rgb_target, target_gamut, RGB_COLOURSPACE_BT2020)
    return np.clip(rgb_bt2020, L_offset, L_max)


def gamut_map_ictcp_chl(
    rgb: NDArray,
    target_gamut: RGB_Colourspace,
    L_max: float,
    kappa: float = 0.8,
    C_s_max_ratio: float = 1.25,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> NDArray:
    """ICtCp-CHL gamut mapping (Eqs. 4-6).

    At each (I, h), the chroma is compressed with the knee function toward C^t_max(I, h), the
    target-gamut boundary. The knee's maximum input C^s_max(I, h) is
    min(C_s_max_ratio * C^t_max, max(C^t_max, C^BT2020_max)): the source (BT.2020) boundary as
    in the paper, but capped at ``C_s_max_ratio`` times the target boundary. The cap (a small
    improvement over the paper's description) keeps the compression region narrow where the
    BT.2020 boundary lies far outside the target gamut. Where C^s_max does not exceed the knee
    position, chroma is hard-clipped.

    Args:
        rgb: Tone-mapped linear BT.2020 RGB (nits), shape (..., 3).
        target_gamut: Target display colourspace.
        L_max: Target peak luminance (nits).
        kappa: Knee position as a fraction of C^t_max(I, h). ``kappa=1`` gives hard clipping.
        C_s_max_ratio: Cap of C^s_max as a multiple of C^t_max(I, h).
        L_min: Target black level (nits).
        L_black_ref: Black level of the reference display (nits).

    Returns:
        Gamut-mapped linear BT.2020 RGB (nits), shape (..., 3).
    """
    _check_knee_parameters(kappa, C_s_max_ratio)
    ich = rgb_to_ich(rgb, RGB_COLOURSPACE_BT2020)
    I, C, h = ich[..., 0], ich[..., 1], ich[..., 2]

    C_t_max = MaxChromaLUT.cached(target_gamut, L_max)(I, h)
    if kappa >= 1.0:
        C_out = np.clip(C, 0.0, C_t_max)
    else:
        C_bt2020_max = MaxChromaLUT.cached(RGB_COLOURSPACE_BT2020, L_max)(I, h)
        C_s_max = np.minimum(C_s_max_ratio * C_t_max, np.maximum(C_t_max, C_bt2020_max))
        compress = C_s_max > kappa * C_t_max
        C_out = np.clip(C, 0.0, C_t_max)
        C_out[compress] = knee_function(C[compress], kappa, C_s_max[compress], C_t_max[compress])

    rgb_bt2020 = ich_to_rgb(np.stack([I, C_out, h], axis=-1), RGB_COLOURSPACE_BT2020)
    return np.clip(rgb_bt2020, L_min - L_black_ref, L_max)


def gamut_map(rgb: NDArray, method: str, target_gamut: RGB_Colourspace, L_max: float, **kwargs) -> NDArray:
    """Apply the gamut-mapping algorithm ``method`` ('RGB-SC' or 'ICtCp-CHL'); see the respective functions."""
    if method == "RGB-SC":
        return gamut_map_rgb_sc(rgb, target_gamut, L_max, **kwargs)
    if method == "ICtCp-CHL":
        return gamut_map_ictcp_chl(rgb, target_gamut, L_max, **kwargs)
    raise ValueError(f"Unknown gamut-mapping algorithm '{method}' (expected one of {GMA_METHODS}).")


def gamut_map_video(
    path_in: str | Path,
    paths_out: Sequence[str | Path],
    target_gamut: RGB_Colourspace,
    method: str,
    L_max: float,
    ambient_levels: Sequence[float] = (0.0,),
    start_frame: int = 0,
    end_frame: int | None = None,
    show_progress: bool = True,
    **gma_kwargs,
) -> None:
    """Gamut map a tone-mapped HDR video and write one output per ambient luminance level.

    Each output is the gamut-mapped video plus uniform D65 ambient light (Eq. 7).

    Args:
        path_in: Tone-mapped HDR video (peak ``L_max``).
        paths_out: Output paths, one per entry of ``ambient_levels``.
        target_gamut: Target display colourspace.
        method: 'RGB-SC' or 'ICtCp-CHL'.
        L_max: Peak luminance of the tone-mapped video and target display (nits).
        ambient_levels: Eye-reaching ambient luminance levels (nits).
        start_frame: Index of the first frame to process.
        end_frame: Index one past the last frame to process (``None``: to the end).
        show_progress: Show a progress bar.
        **gma_kwargs: Passed to the gamut-mapping function (e.g., ``kappa``, ``L_min``).
    """
    if len(paths_out) != len(ambient_levels):
        raise ValueError("'paths_out' and 'ambient_levels' must have the same length.")

    def process(frame: NDArray, _: int) -> list[NDArray]:
        mapped = gamut_map(frame, method, target_gamut, L_max, **gma_kwargs)
        return [add_ambient(mapped, L_amb) for L_amb in ambient_levels]

    transcode_hdr_video(
        path_in, paths_out, process, start_frame=start_frame, end_frame=end_frame, show_progress=show_progress
    )
