"""Tone mapping operator (TMO) of the display-simulation pipeline (Sec. 3.2.1, App. B).

Given a linear BT.2020 RGB frame in nits, the TMO
    1. extracts the tone T_in = max(R, G, B)                              (Eq. 21),
    2. applies the Bezier tone curve T(.; rho, L_start, L_end, L_clip)    (Eq. 22) [Chen et al. 2023],
    3. restores color with Schlick color correction (T_out / T_in) * RGB (Eq. 23) [Schlick 1995],
    4. simulates the target black level L_min                             (Eq. 24) [Mantiuk et al. 2024].

Two ways of choosing the curve parameters are provided:
    - ``"fixed"``: L_start from the peak luminance (25, 50, or 120 nits) and rho = 0.3. This is the
      variant used to create the stimuli of the direct-view study and OST-AR study 1.
    - ``"adaptive"``: L_start optimized per keyframe to minimize contrast distortions [Tariq et al.
      2023], interpolated in log-luminance between keyframes sampled at 2 FPS, with rho from the
      Eq. 25 heuristic. This is the variant described in the paper and used for OST-AR study 2.

Black levels: ``L_min`` is the black level of the simulated display and ``L_black_ref`` that of
the reference display the result is shown on (the EIZO, 0.001 nit), which contributes its black
physically. The video signal therefore only carries the offset ``L_min - L_black_ref``, which is
zero in all studies.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import convolve2d
from tqdm import tqdm

from .constants import EIZO_BLACK_LEVEL, EIZO_PEAK_LUMINANCE, EPSILON
from .io import HDRVideoReader, transcode_hdr_video

TMO_METHODS = ("fixed", "adaptive")


def bezier_tone_curve(
    T_in: NDArray, L_start: float, L_end: float, L_clip: float, rho: float | None = None
) -> NDArray[np.float64]:
    """Bezier tone curve T(T_in; rho, L_start, L_end, L_clip) in the log-log domain (Fig. 14).

    Values below ``L_start`` are preserved, values in [L_start, L_end] follow a cubic Bezier curve
    that compresses them toward ``L_clip``, and values above ``L_end`` are clipped to ``L_clip``.

    Args:
        T_in: Input tone values (nits), positive.
        L_start: Start of the compression region (nits), in the signal domain.
        L_end: End of the compression region (nits), typically the peak luminance of the input.
        L_clip: Output peak luminance (nits).
        rho: Curve slope parameter in [0, 1). Larger values give a smoother, more log-linear
            compression. ``None`` uses the heuristic of Eq. 25: the fraction of input values at or
            above L_start.

    Returns:
        Tone-mapped values (nits), same shape as ``T_in``.
    """
    with np.errstate(divide="ignore"):
        T_in_log = np.log10(T_in)
    T_out = np.zeros(T_in.shape, dtype=np.float64)

    L_start_log = np.log10(L_start)
    L_end_log = np.log10(L_end)
    L_clip_log = np.log10(L_clip)
    if rho is None or not (0.0 <= rho < 1.0):
        rho = np.sum(T_in_log >= L_start_log) / len(T_in.flatten())

    # 1. Linear section: [0, L_start)
    mask = T_in_log < L_start_log
    T_out[mask] = T_in[mask]

    # 2. Cubic Bezier section: [L_start, L_end]
    P0x, P0y = L_start_log, L_start_log
    x1 = L_clip_log - rho * (L_clip_log - L_start_log)
    P1x, P1y = x1, x1
    x2 = L_clip_log + rho * (L_end_log - L_clip_log)
    P2x, P2y = x2, L_clip_log
    P3x, P3y = L_end_log, L_clip_log

    # Power-basis coefficients, evaluated on a dense parameter grid and inverted by interpolation
    a_x, a_y = -P0x + 3 * (P1x - P2x) + P3x, -P0y + 3 * (P1y - P2y) + P3y
    b_x, b_y = 3 * (P0x - 2 * P1x + P2x), 3 * (P0y - 2 * P1y + P2y)
    c_x, c_y = 3 * (P1x - P0x), 3 * (P1y - P0y)
    d_x, d_y = P0x, P0y
    t = np.linspace(0, 1, 10001, endpoint=True, dtype=np.float64)
    bx = ((a_x * t + b_x) * t + c_x) * t + d_x
    by = ((a_y * t + b_y) * t + c_y) * t + d_y
    if not np.all(np.diff(bx) > 0):
        order = np.argsort(bx)
        bx, by = bx[order], by[order]
    mask = (T_in_log >= L_start_log) & (T_in_log <= L_end_log)
    T_out[mask] = np.power(10.0, np.interp(T_in_log[mask], bx, by))

    # 3. Clipping section: (L_end, inf)
    mask = T_in_log > L_end_log
    T_out[mask] = L_clip

    return T_out


def _signal_L_start(L_start: float, L_max: float, L_offset: float) -> float:
    """Map a start luminance through the inverse black-level transform of Eq. 24 into the signal domain."""
    return (L_start - L_offset) / (L_max - L_offset) * L_max


def tone_map_frame(
    rgb: NDArray,
    L_max: float,
    L_start: float,
    rho: float | None = None,
    L_min: float = EIZO_BLACK_LEVEL,
    L_end: float = EIZO_PEAK_LUMINANCE,
    L_black_ref: float = EIZO_BLACK_LEVEL,
) -> NDArray[np.float64]:
    """Tone map a linear BT.2020 RGB frame to a display with peak ``L_max`` and black ``L_min``.

    Args:
        rgb: Linear BT.2020 RGB frame (nits) of shape (H, W, 3).
        L_max: Peak luminance of the simulated display (nits); the clipping level L_clip.
        L_start: Start of the compression region (nits).
        rho: Curve slope parameter; ``None`` uses the Eq. 25 heuristic.
        L_min: Black level of the simulated display (nits).
        L_end: End of the compression region (nits), the peak luminance of the input content.
        L_black_ref: Black level of the reference display the result is shown on (nits).

    Returns:
        Tone-mapped linear BT.2020 RGB frame (nits), with values in [L_min - L_black_ref, L_max].
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected an RGB frame of shape (H, W, 3) but got {rgb.shape}.")
    rgb = np.clip(rgb, EPSILON, None)
    L_offset = L_min - L_black_ref

    # Tone extraction, tone curve, and Schlick color correction (Eqs. 21-23)
    T_in = np.max(rgb, -1)
    T_out = bezier_tone_curve(T_in, _signal_L_start(L_start, L_max, L_offset), L_end, L_max, rho)
    if (T_out > L_max + EPSILON).any():
        raise ValueError(f"Tone-mapped values exceed L_max={L_max:.1f}.")
    rgb_out = (T_out / T_in)[..., np.newaxis] * rgb

    # Black-level simulation (Eq. 24)
    rgb_out = ((L_max - L_offset) / L_max) * rgb_out + L_offset
    return np.clip(rgb_out, L_offset, L_max)


def fixed_tmo_parameters(L_max: float, L_min: float = EIZO_BLACK_LEVEL) -> tuple[float, float]:
    """Fixed tone-curve parameters (L_start, rho) for a given peak luminance.

    L_start is 25 nits below 100 nits peak, 50 nits for peaks in [100, 200], and 120 nits above;
    rho is 0.3.
    """
    if L_max < 100:
        L_start = 25.0
    elif L_max <= 200:
        L_start = 50.0
    else:
        L_start = 120.0
    if L_start <= L_min or L_start >= L_max:
        raise ValueError(f"L_start={L_start:.1f} must be in (L_min={L_min:.3f}, L_max={L_max:.0f}).")
    return L_start, 0.3


# ------------------------------------------------------------------------------------------------
# Content-adaptive choice of L_start [Tariq et al. 2023]
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptiveTMOParams:
    """Parameters of the content-adaptive L_start optimization.

    The optimization compares band-limited contrast (in JND units, via the Barten CSF) of the input
    and of the tone-mapped frame for candidate values of L_start ("tone stations"), using a
    FovVideoVDP-style masking model, and picks the best candidate per pixel. The per-pixel choices
    are combined across pyramid levels and averaged over the frame.
    """

    ppd: float = 30.0  # pixels per degree used to derive band frequencies
    band_frequency: float = 10.0  # spatial frequency (cpd) of the CSF applied to the input frame
    p: float = 2.4  # masking-model exponents and gain
    q: float = 3.237
    k: float = 0.2854
    num_tone_stations: int = 10  # candidate L_start values, log-spaced in [L_min, L_max]
    level_weights: tuple[tuple[int, float], ...] = ((0, 0.5), (1, 0.25), (2, 0.25))  # (pyramid level, weight)


DEFAULT_ADAPTIVE_TMO_PARAMS = AdaptiveTMOParams()


def _box_blur(frame: NDArray, level: int) -> NDArray:
    """Per-channel box filter of size 2^level ('same' size, zero padding); approximates a pyramid level."""
    size = 1 << level
    kernel = np.full((size, size), 1.0 / (size * size))
    blurred = np.zeros_like(frame)
    for channel in range(frame.shape[-1]):
        blurred[..., channel] = convolve2d(frame[..., channel], kernel, mode="same")
    return blurred


def _barten_csf(spatial_frequency: float | NDArray, luminance: NDArray) -> NDArray:
    """Barten contrast sensitivity function."""
    eps = EPSILON * EPSILON
    num_a = 540 * (1.0 + 0.7 / (luminance + eps)) ** -0.2
    den_a = 1.0 + 12.0 / (1.0 + spatial_frequency / 3.0)
    a = num_a / den_a
    b = 0.3 * (1.0 + 100.0 / (luminance + eps)) ** 0.15
    c = 0.06
    return a * spatial_frequency * np.e ** (-b * spatial_frequency) * np.sqrt(1.0 + c * np.e ** (b * spatial_frequency))


def _input_band(frame: NDArray, level: int, params: AdaptiveTMOParams) -> dict[str, NDArray | float]:
    """Luminance, contrast, and JND maps of one band of the input frame."""
    higher = _box_blur(frame, level)
    lower = _box_blur(frame, level + 1)
    contrast_frame = (frame - higher) / (lower + 0.01)
    luminance = np.max(lower, -1)
    contrast = np.max(contrast_frame, -1)
    band_frequency = 0.5 * params.ppd if level == 0 else (0.0614 / 2 ** (level - 1)) * params.ppd
    # Note: the input-side CSF uses the fixed `params.band_frequency`, whereas the tone-mapped side
    # (`_best_L_start_per_pixel`) uses the level-dependent `band_frequency`. This mismatch is kept as is
    # to reproduce the stimuli of OST-AR study 2.
    csf = _barten_csf(params.band_frequency, luminance)
    return {
        "luminance": luminance,
        "contrast": contrast,
        "jnd": contrast * csf,
        "band_frequency": band_frequency,
        "base_luminance": np.max(frame, -1),
        "higher_luminance": np.max(higher, -1),
    }


def _best_L_start_per_pixel(
    band: dict, params: AdaptiveTMOParams, L_min: float, L_max: float, L_end: float, L_black_ref: float
) -> NDArray:
    """Per-pixel L_start among the tone stations that minimizes the contrast distortion of one band."""
    L_offset = L_min - L_black_ref
    tone_stations = 10 ** np.linspace(np.log10(L_min), np.log10(L_max), params.num_tone_stations)
    min_distortion = 100 + np.zeros_like(band["luminance"])
    best_L_start = 0.1 + np.zeros_like(band["luminance"])

    for L_start in tone_stations:
        L_start_signal = _signal_L_start(L_start, L_max, L_offset)
        luminance = bezier_tone_curve(band["luminance"], L_start_signal, L_end, L_max) + EPSILON * EPSILON
        base = bezier_tone_curve(band["base_luminance"], L_start_signal, L_end, L_max)
        higher = bezier_tone_curve(band["higher_luminance"], L_start_signal, L_end, L_max)
        contrast = (base - higher) / luminance

        jnd = contrast * _barten_csf(band["band_frequency"], luminance)
        distortion = np.abs(np.abs(band["jnd"] - jnd) ** params.p / (1 + (params.k * np.abs(jnd)) ** params.q))
        better = distortion < min_distortion
        min_distortion[better] = distortion[better]
        best_L_start[better] = L_start

    return best_L_start


def optimize_L_start(
    rgb: NDArray,
    L_max: float,
    L_min: float = EIZO_BLACK_LEVEL,
    L_end: float = EIZO_PEAK_LUMINANCE,
    L_black_ref: float = EIZO_BLACK_LEVEL,
    params: AdaptiveTMOParams = DEFAULT_ADAPTIVE_TMO_PARAMS,
) -> float:
    """Content-adaptive L_start of one frame (nits): the frame mean of the level-weighted per-pixel optima."""
    rgb = np.clip(rgb, EPSILON, None)
    per_pixel = 0
    for level, weight in params.level_weights:
        band = _input_band(rgb, level, params)
        per_pixel += _best_L_start_per_pixel(band, params, L_min, L_max, L_end, L_black_ref) * weight
    return float(np.mean(per_pixel))


# ------------------------------------------------------------------------------------------------
# Videos
# ------------------------------------------------------------------------------------------------


def tone_map_video(
    path_in: str | Path,
    path_out: str | Path,
    L_max: float,
    method: str = "adaptive",
    L_min: float = EIZO_BLACK_LEVEL,
    L_end: float = EIZO_PEAK_LUMINANCE,
    L_black_ref: float = EIZO_BLACK_LEVEL,
    keyframe_rate: float = 2.0,
    params: AdaptiveTMOParams = DEFAULT_ADAPTIVE_TMO_PARAMS,
    flip_horizontal: bool = False,
    show_progress: bool = True,
) -> dict[int, float]:
    """Tone map an HDR video to a display with peak ``L_max`` and black ``L_min``.

    Args:
        path_in: Input HDR video (linear BT.2020 RGB up to ``L_end`` nits).
        path_out: Output HDR video.
        L_max: Peak luminance of the simulated display (nits).
        method: ``"fixed"`` or ``"adaptive"`` (see the module docstring).
        L_min: Black level of the simulated display (nits).
        L_end: Peak luminance of the input content (nits).
        L_black_ref: Black level of the reference display (nits).
        keyframe_rate: Adaptive method only: keyframes per second at which L_start is optimized
            (the last frame is always a keyframe); L_start is interpolated in log-luminance between them.
        params: Adaptive method only: optimization parameters.
        flip_horizontal: Mirror the input frames left-right before tone mapping (and before
            optimizing L_start), e.g., for the mirrored display of the OST-AR rig.
        show_progress: Show progress bars.

    Returns:
        L_start (nits) per keyframe index for the adaptive method, ``{}`` for the fixed method.
    """
    if method == "fixed":
        L_start, rho = fixed_tmo_parameters(L_max, L_min)
        transcode_hdr_video(
            path_in,
            path_out,
            lambda frame, _: tone_map_frame(frame, L_max, L_start, rho, L_min, L_end, L_black_ref),
            flip_horizontal=flip_horizontal,
            show_progress=show_progress,
        )
        return {}
    if method != "adaptive":
        raise ValueError(f"Unknown TMO method '{method}' (expected one of {TMO_METHODS}).")
    if keyframe_rate <= 0.0:
        raise ValueError("'keyframe_rate' must be positive.")

    # Pass 1: optimize L_start at keyframes
    L_start_at = {}
    with HDRVideoReader(path_in, flip_horizontal=flip_horizontal) as reader:
        num_frames = reader.num_frames
        interval = max(1, int(round(reader.frame_rate / keyframe_rate)))
        for frame_index, frame in enumerate(
            tqdm(reader, total=num_frames, desc="Optimizing L_start at keyframes", disable=not show_progress)
        ):
            if frame_index % interval == 0 or frame_index == num_frames - 1:
                L_start = optimize_L_start(frame, L_max, L_min, L_end, L_black_ref, params)
                if not L_start > 0.0:
                    raise ValueError(f"Frame {frame_index}: invalid L_start {L_start}.")
                L_start_at[frame_index] = L_start

    # Pass 2: tone map with L_start interpolated in log-luminance between keyframes
    def interpolated_L_start(frame_index: int) -> float:
        current = interval * (frame_index // interval)
        following = min(current + interval, num_frames - 1)
        if current == following:
            return L_start_at[current]
        alpha = float(frame_index - current) / (following - current)
        current_log, following_log = np.log10(L_start_at[current]), np.log10(L_start_at[following])
        return 10.0 ** (current_log + (following_log - current_log) * alpha)

    transcode_hdr_video(
        path_in,
        path_out,
        lambda frame, i: tone_map_frame(frame, L_max, interpolated_L_start(i), None, L_min, L_end, L_black_ref),
        flip_horizontal=flip_horizontal,
        show_progress=show_progress,
    )
    return L_start_at
