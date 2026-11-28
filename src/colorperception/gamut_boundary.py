"""Gamut-boundary lookup tables: maximum attainable chroma at each (intensity, hue) in ICtCp.

A :class:`MaxChromaLUT` stores C_max(I, h), the largest chroma along each line of constant
ICtCp intensity I and hue h that a display can reproduce, optionally on top of a uniform D65
ambient (or compensated ambient) component. These 2D LUTs drive the ICtCp-CHL gamut mapping
(Sec. 3.2.2) and the ICtCp-CE color enhancement (Sec. 3.5).

The boundary is defined in the display's signal domain: a color is reproducible if its linear
RGB values in the display gamut, minus the ambient component, lie in [0, L_max]. (The physical
black level of the reference display is added on top of the signal and is not part of it.)
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from colour.models import RGB_Colourspace, RGB_to_ICtCp
from numpy.typing import ArrayLike, NDArray

from .color import ich_to_rgb

_LUT_CACHE: dict[tuple, "MaxChromaLUT"] = {}  # see MaxChromaLUT.cached


def _signal_in_range(I: NDArray, C: NDArray, h: NDArray, gamut: RGB_Colourspace, L_max: float, L_amb: float) -> NDArray:
    """Whether (I, C, h) maps to display signal values within [0, L_max] after removing the ambient."""
    rgb = ich_to_rgb(np.stack([I, C, h], axis=-1), gamut)
    rgb -= L_amb
    rgb /= L_max
    return np.all(rgb >= 0.0, axis=-1) & np.all(rgb <= 1.0, axis=-1)


def search_max_chroma(
    I: ArrayLike,
    h: ArrayLike,
    gamut: RGB_Colourspace,
    L_max: float,
    L_amb: float = 0.0,
    C_init: float = 0.01,
    C_cap: float = 1.0,
    growth_factor: float = 1.6,
    max_bisections: int = 100,
    tolerance: float = 1e-8,
) -> NDArray:
    """Find the maximum reproducible chroma along lines of constant intensity and hue.

    For every (I, h) pair, the chroma is first bracketed by growing it geometrically from
    ``C_init`` until it leaves the gamut (or exceeds ``C_cap``), then refined by bisection
    until the bracket is at most ``tolerance`` wide. All pairs are processed in parallel; the
    per-pair arithmetic is identical to a scalar search.

    Args:
        I: ICtCp intensities.
        h: Hue angles in degrees, same shape as ``I``.
        gamut: Display colourspace.
        L_max: Display peak luminance (nits).
        L_amb: Uniform D65 ambient luminance (nits) added to the display output.
        C_init: Initial chroma of the bracketing search.
        C_cap: Largest chroma considered.
        growth_factor: Geometric growth factor of the bracketing search.
        max_bisections: Maximum number of bisection steps.
        tolerance: Stop bisecting once the bracket is at most this wide.

    Returns:
        Maximum in-gamut chroma (lower end of the final bracket), same shape as ``I``.
    """
    I, h = np.broadcast_arrays(np.asarray(I, dtype=np.float64), np.asarray(h, dtype=np.float64))
    shape = I.shape
    I, h = I.ravel(), h.ravel()

    # Bracket the boundary: grow C_high geometrically while it stays in gamut
    C_low = np.zeros_like(I)
    C_high = np.full_like(I, C_init)
    growing = np.ones(I.shape, dtype=bool)
    while True:
        test = growing & (C_high <= C_cap)
        if not test.any():
            break
        in_range = np.zeros_like(growing)
        in_range[test] = _signal_in_range(I[test], C_high[test], h[test], gamut, L_max, L_amb)
        growing = test & in_range
        C_low[growing] = C_high[growing]
        C_high[growing] *= growth_factor
    num_capped = int(np.count_nonzero(C_high > C_cap))
    if num_capped > 0:
        warnings.warn(f"Chroma stayed in gamut up to C_cap={C_cap} for {num_capped} (I, h) samples.", stacklevel=2)

    # Bisect each bracket until it is at most `tolerance` wide
    converged = np.zeros(I.shape, dtype=bool)
    for _ in range(max_bisections):
        active = ~converged
        if not active.any():
            break
        low, high = C_low[active], C_high[active]
        C_mid = 0.5 * (low + high)
        in_range = _signal_in_range(I[active], C_mid, h[active], gamut, L_max, L_amb)
        low[in_range] = C_mid[in_range]
        high[~in_range] = C_mid[~in_range]
        C_low[active], C_high[active] = low, high
        converged[active] = (high - low) <= tolerance

    return C_low.reshape(shape)


@dataclass(frozen=True)
class MaxChromaLUT:
    """Maximum reproducible chroma C_max(I, h) sampled on a regular (intensity, hue) grid.

    Attributes:
        I: Uniformly spaced intensity samples, shape (num_intensity,).
        h: Uniformly spaced hue samples in degrees covering [0, 360), shape (num_hue,).
        C: Maximum chroma, shape (num_intensity, num_hue).
    """

    I: NDArray
    h: NDArray
    C: NDArray

    def __post_init__(self):
        if self.I.ndim != 1 or self.h.ndim != 1 or self.C.shape != (len(self.I), len(self.h)):
            raise ValueError("'C' must have shape (len(I), len(h)) with 1D 'I' and 'h'.")
        if len(self.I) < 3 or len(self.h) < 3:
            raise ValueError("'I' and 'h' must have at least 3 samples.")

    @classmethod
    def compute(
        cls,
        gamut: RGB_Colourspace,
        L_max: float,
        L_amb: float = 0.0,
        num_intensity: int = 100,
        num_hue: int = 360,
        tolerance: float = 1e-8,
    ) -> "MaxChromaLUT":
        """Compute the LUT of a display gamut, optionally under a uniform D65 ambient component.

        Intensities span the achromatic range from the ambient-only black, I(L_amb), to the
        ambient-added white, I(L_max + L_amb).

        Args:
            gamut: Display colourspace.
            L_max: Display peak luminance (nits).
            L_amb: Uniform D65 ambient (or compensated ambient) luminance in nits.
            num_intensity: Number of intensity samples.
            num_hue: Number of hue samples (uniform over [0, 360)).
            tolerance: Bisection tolerance of :func:`search_max_chroma`.
        """
        I_min = RGB_to_ICtCp(L_amb * np.ones(3), method="Dolby 2016")[0]
        I_max = RGB_to_ICtCp((L_max + L_amb) * np.ones(3), method="Dolby 2016")[0]
        if I_min >= I_max:
            raise ValueError(f"Invalid intensity range: I_min={I_min:.4f} >= I_max={I_max:.4f}.")

        I_samples = np.linspace(I_min, I_max, num_intensity, endpoint=True, dtype=np.float64)
        h_samples = np.linspace(0.0, 360.0, num_hue, endpoint=False, dtype=np.float64)
        I_grid, h_grid = np.meshgrid(I_samples, h_samples, indexing="ij")
        C_max = search_max_chroma(I_grid, h_grid, gamut, L_max, L_amb, tolerance=tolerance)
        return cls(I=I_samples, h=h_samples, C=C_max)

    def __call__(self, I: ArrayLike, h: ArrayLike) -> NDArray:
        """Bilinearly interpolate C_max at the given intensities and hues (degrees).

        Intensities outside the sampled range are clamped; hue wraps around 360 degrees.
        """
        I, h = np.asarray(I), np.asarray(h)
        if I.shape != h.shape:
            raise ValueError("'I' and 'h' must have the same shape.")
        num_intensity, num_hue = len(self.I), len(self.h)
        dI = (self.I[-1] - self.I[0]) / (num_intensity - 1)
        dh = 360.0 / num_hue
        inv_dI, inv_dh = 1.0 / dI, 1.0 / dh

        # Intensity indices and weights (clamped at both ends)
        I0 = np.clip(np.floor((I - self.I[0]) * inv_dI).astype(np.int32), 0, num_intensity - 2)
        I1 = I0 + 1
        tI = np.clip((I - self.I[0] - I0 * dI) * inv_dI, 0.0, 1.0)

        # Hue indices and weights (periodic)
        h = np.mod(h, 360.0)
        h0 = np.floor(h * inv_dh).astype(np.int32)
        h1 = (h0 + 1) % num_hue
        th = (h - h0 * dh) * inv_dh

        C0 = (1.0 - th) * self.C[I0, h0] + th * self.C[I0, h1]
        C1 = (1.0 - th) * self.C[I1, h0] + th * self.C[I1, h1]
        return (1.0 - tI) * C0 + tI * C1

    @classmethod
    def cached(cls, gamut: RGB_Colourspace, L_max: float, L_amb: float = 0.0) -> "MaxChromaLUT":
        """Like :meth:`compute` with default sampling, but memoized for the lifetime of the process.

        Avoids recomputing the same LUT for every frame of a video. The cache key is the gamut's
        name, primaries, and white point, plus ``L_max`` and ``L_amb``.
        """
        key = (gamut.name, gamut.primaries.tobytes(), gamut.whitepoint.tobytes(), float(L_max), float(L_amb))
        if key not in _LUT_CACHE:
            _LUT_CACHE[key] = cls.compute(gamut, L_max, L_amb)
        return _LUT_CACHE[key]

    def save(self, path: str | Path) -> None:
        """Save to a ``.npz`` file with arrays ``I``, ``h``, and ``C``."""
        np.savez(path, I=self.I, h=self.h, C=self.C)

    @classmethod
    def load(cls, path: str | Path) -> "MaxChromaLUT":
        """Load from a ``.npz`` file written by :meth:`save` (or by the original dev code)."""
        with np.load(path) as data:
            return cls(I=data["I"], h=data["h"], C=data["C"])
