"""Scaled user-study results: JOD tables, their perceptual color volumes, and model-fitting data.

The released results (``results/jod/`` in the repository) are CSV tables with one row per
measured condition. Scores are in just-objectionable-difference (JOD) units relative to the
block-wise reference condition of each study, with 95% confidence intervals (``JOD_lower``,
``JOD_upper``). ``scene == "all"`` rows are scaled from the comparisons pooled over scenes.

- ``direct_view.csv`` (Sec. 3.3): ``scene, L_max, gamut, GMA, L_amb, MDC, JOD, JOD_lower, JOD_upper``.
  Reference: EIZO, ``L_amb = 0``, RGB-SC, at each peak luminance.
- ``ost_ar_quality.csv`` (Sec. 4.1): ``scene, L_max, gamut, L_amb, background, MDC, JOD, ...``.
  Reference: Display P3, ``L_amb = 0.01``, flat. At 0.01 nits both backgrounds look the same,
  so that level was shown only with the flat background (App. G).
- ``ost_ar_enhancement.csv`` (Sec. 4.2): ``c_add, L_amb, L_max, method, JOD, ...``, pooled over
  scenes. Reference: no enhancement (``NoEnhancement``) under each condition. The
  ``..._by_ambient.csv`` and ``..._by_contrast.csv`` tables are scaled with conditions grouped by
  ``L_amb`` and by ``c_add`` (Fig. 12).

``MDC`` is the perceptual color volume (millions of distinguishable colors, :mod:`.pcv`) of the
simulated display: the condition's gamut, ``L_max``, and ``L_amb``, with a 0.001-nit black level.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import EIZO_BLACK_LEVEL, GAMUTS
from .pcv import DisplayCondition, compute_gamut_pcv

# Block-wise reference conditions (JOD = 0)
DIRECT_VIEW_REFERENCE = {"gamut": "EIZO", "L_amb": 0.0, "GMA": "RGB-SC"}
OST_AR_QUALITY_REFERENCE = {"gamut": "P3", "L_amb": 0.01, "background": "flat"}

# Ambient level of the OST-AR color-quality study that was shown only with the flat background
OST_AR_QUALITY_SHARED_L_AMB = 0.01


def read_jod_table(path: str | Path) -> pd.DataFrame:
    """Read a released JOD table (CSV), parsing floats exactly as written."""
    return pd.read_csv(path, float_precision="round_trip")


def write_table(table: pd.DataFrame, path: str | Path) -> None:
    """Write a table as CSV with floats in their shortest exact (round-trip) form.

    Explicit formatting is needed because colour-science enables NumPy's legacy (1.13) printing,
    which would otherwise truncate floats to 12 significant digits.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format=lambda x: repr(float(x)))


def add_mdc(table: pd.DataFrame, L_min: float = EIZO_BLACK_LEVEL, batch_size: int = 20) -> pd.DataFrame:
    """Return a copy of a table with its ``MDC`` column (re)computed from ``gamut``, ``L_max``, and ``L_amb``.

    The color volume of each distinct display condition is computed once, all in one pass over
    the voxel grid.
    """
    keys = ["gamut", "L_max", "L_amb"]
    conditions = table[keys].drop_duplicates().reset_index(drop=True)
    mdc = compute_gamut_pcv(
        [DisplayCondition(GAMUTS[g], L_min, float(L_max), float(L_amb)) for g, L_max, L_amb in conditions.values],
        batch_size=batch_size,
    )
    conditions["MDC"] = mdc
    columns = list(table.columns) if "MDC" in table.columns else [*table.columns, "MDC"]
    merged = table.drop(columns="MDC", errors="ignore").merge(conditions, on=keys, how="left", validate="many_to_one")
    return merged[columns]


def is_direct_view_reference(table: pd.DataFrame) -> pd.Series:
    """Rows of a direct-view table at the reference display condition (EIZO gamut, no ambient light), any GMA."""
    return (table["gamut"] == DIRECT_VIEW_REFERENCE["gamut"]) & (table["L_amb"] == DIRECT_VIEW_REFERENCE["L_amb"])


def model_fit_data(table: pd.DataFrame, gma: str, peaks: Sequence[float] | None = None) -> pd.DataFrame:
    """Scene-pooled direct-view conditions used to fit the perceptual model (Sec. 3.4).

    The reference display condition is excluded: for RGB-SC its JOD is 0 by definition, and for
    ICtCp-CHL it was not shown, to avoid a second reference (Sec. 3.3). This leaves 15 conditions
    at 200 nits and 19 at 900 nits per GMA.

    Args:
        table: Direct-view JOD table with an ``MDC`` column.
        gma: Gamut-mapping algorithm.
        peaks: Keep only these peak luminances (default: all).
    """
    rows = (table["scene"] == "all") & (table["GMA"] == gma) & ~is_direct_view_reference(table)
    if peaks is not None:
        rows &= table["L_max"].isin(peaks)
    return table[rows].reset_index(drop=True)


def ost_ar_quality_series(table: pd.DataFrame, background: str) -> pd.DataFrame:
    """Scene-pooled OST-AR color-quality conditions with one background, as plotted in Fig. 11.

    The 0.01-nit level, measured once with the flat background, is included for both backgrounds.
    """
    pooled = table[table["scene"] == "all"]
    rows = (pooled["background"] == background) | (pooled["L_amb"] == OST_AR_QUALITY_SHARED_L_AMB)
    series = pooled[rows].copy()
    series["background"] = background
    return series.sort_values(["L_max", "gamut", "L_amb"], key=_gamut_order).reset_index(drop=True)


def _gamut_order(column: pd.Series) -> pd.Series:
    order = {g: i for i, g in enumerate(GAMUTS)}
    return column.map(order) if column.name == "gamut" else column


def as_arrays(table: pd.DataFrame, *columns: str) -> tuple[np.ndarray, ...]:
    """Columns of a table as float64 arrays."""
    return tuple(table[c].to_numpy(dtype=np.float64) for c in columns)
