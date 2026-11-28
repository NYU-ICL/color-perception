"""Perceptual model of color quality (Sec. 3.4, App. E).

The model predicts perceived color quality ``Q`` (JOD, relative to the reference display: the
EIZO gamut at the same peak luminance, without ambient light) from the perceptual color volume
``V`` (MDC, :mod:`.pcv`) of a display under a viewing condition. The released power model is

    Q(V, L) = k1(L) V^k2(L) + k3(L)                                              (Eq. 28)

Its parameters are fit separately at the SDR (200 nits) and HDR (900 nits) peak luminance and
interpolated in log luminance in between (Eqs. 31-32):

    k_i(L) = (1 - alpha) k_i^SDR + alpha k_i^HDR,   alpha = log(L / L_SDR) / log(L_HDR / L_SDR)

with one model per gamut-mapping algorithm. The logarithmic and rational forms (Eqs. 29-30)
were compared with the power form by AIC.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from colour.models import RGB_Colourspace
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import curve_fit

from .constants import EIZO_BLACK_LEVEL, GAMUTS
from .gamut_mapping import GMA_METHODS
from .pcv import DisplayCondition, compute_gamut_pcv
from .study_data import as_arrays, model_fit_data

L_MAX_SDR = 200.0
L_MAX_HDR = 900.0
LOG_EPSILON = 1e-6  # epsilon of the logarithmic form (Eq. 29)


def _power(V, k1, k2, k3):
    return k1 * V**k2 + k3


def _log(V, k1, k2):
    return k1 * np.log(V + LOG_EPSILON) + k2


def _rational(V, k1, k2, k3):
    return k1 * V / (V + k2) + k3


@dataclass(frozen=True)
class ModelForm:
    """A functional form Q = f(V, k1, ...) with the initial guess and bounds used for fitting."""

    function: Callable[..., NDArray]
    equation: str
    p0: tuple[float, ...]
    bounds: tuple[tuple[float, ...], tuple[float, ...]]

    @property
    def num_parameters(self) -> int:
        return len(self.p0)


MODEL_FORMS: dict[str, ModelForm] = {
    "power": ModelForm(_power, "k1 * V**k2 + k3", (3.0, 0.3, -7.0), ((1e-6, 1e-6, -np.inf), (np.inf, 1.0, 0.0))),
    "log": ModelForm(_log, "k1 * log(V + 1e-6) + k2", (1.5, -5.0), ((1e-6, -np.inf), (np.inf, 0.0))),
    "rational": ModelForm(
        _rational, "k1 * V / (V + k2) + k3", (7.0, 10.0, -5.0), ((1e-6, 1e-6, -np.inf), (np.inf, np.inf, 0.0))
    ),
}


def fit_parameters(form: str, V: ArrayLike, Q: ArrayLike) -> NDArray:
    """Fit a model form to (MDC, JOD) data at one peak luminance by nonlinear least squares."""
    model_form = MODEL_FORMS[form]
    params, _ = curve_fit(model_form.function, V, Q, p0=model_form.p0, bounds=model_form.bounds, maxfev=10000)
    return params


def fit_metrics(Q: ArrayLike, Q_pred: ArrayLike, num_parameters: int) -> dict[str, float]:
    """RMSE, coefficient of determination R^2, and AIC = n log(SS_res / n) + 2 k."""
    Q, Q_pred = np.asarray(Q, dtype=np.float64), np.asarray(Q_pred, dtype=np.float64)
    ss_res = np.sum((Q - Q_pred) ** 2)
    ss_tot = np.sum((Q - np.mean(Q)) ** 2)
    n = Q.size
    return {
        "n": n,
        "RMSE": float(np.sqrt(np.mean((Q - Q_pred) ** 2))),
        "R2": float(1 - ss_res / ss_tot),
        "AIC": float(n * np.log(ss_res / n) + 2 * num_parameters),
    }


@dataclass(frozen=True)
class PerceptualModel:
    """JOD-MDC model with SDR and HDR parameters per gamut-mapping algorithm.

    Attributes:
        form: Key of ``MODEL_FORMS``.
        parameters: ``{gma: (k_SDR, k_HDR)}``.
        L_max_sdr, L_max_hdr: Peak luminance (nits) of the two fitted endpoints.
    """

    form: str
    parameters: dict[str, tuple[NDArray, NDArray]]
    L_max_sdr: float = L_MAX_SDR
    L_max_hdr: float = L_MAX_HDR

    @property
    def num_parameters(self) -> int:
        """Number of fitted parameters of one GMA's model (both endpoints)."""
        return 2 * MODEL_FORMS[self.form].num_parameters

    def interpolated_parameters(self, L_max: ArrayLike, gma: str = "RGB-SC") -> list[NDArray]:
        """Parameters k_i(L_max) (Eqs. 31-32).

        Raises:
            ValueError: If ``L_max`` is outside the fitted range [L_max_sdr, L_max_hdr].
        """
        L_max = np.asarray(L_max, dtype=np.float64)
        outside = np.unique(L_max[(L_max < self.L_max_sdr) | (L_max > self.L_max_hdr)])
        if outside.size:
            raise ValueError(
                f"Peak luminance {', '.join(f'{v:g}' for v in outside)} nits is outside the model's range "
                f"[{self.L_max_sdr:g}, {self.L_max_hdr:g}] nits."
            )
        if gma not in self.parameters:
            raise ValueError(f"No parameters for GMA '{gma}' (available: {list(self.parameters)}).")
        alpha = np.log(L_max / self.L_max_sdr) / np.log(self.L_max_hdr / self.L_max_sdr)
        k_sdr, k_hdr = self.parameters[gma]
        return [alpha * h + (1 - alpha) * s for s, h in zip(k_sdr, k_hdr, strict=True)]

    def predict(self, V: ArrayLike, L_max: ArrayLike, gma: str = "RGB-SC") -> NDArray:
        """Predicted JOD for color volume ``V`` (MDC) at peak luminance ``L_max`` (nits); broadcasts."""
        V = np.asarray(V, dtype=np.float64)
        return MODEL_FORMS[self.form].function(V, *self.interpolated_parameters(L_max, gma))

    def to_dict(self) -> dict:
        return {
            "form": self.form,
            "equation": f"Q = {MODEL_FORMS[self.form].equation}",
            "L_max_SDR": self.L_max_sdr,
            "L_max_HDR": self.L_max_hdr,
            "parameters": {
                gma: {"SDR": [float(k) for k in k_sdr], "HDR": [float(k) for k in k_hdr]}
                for gma, (k_sdr, k_hdr) in self.parameters.items()
            },
        }

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        """Write the model (and optional metadata, e.g. fit metrics) as JSON."""
        Path(path).write_text(json.dumps({**self.to_dict(), **(metadata or {})}, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> PerceptualModel:
        data = json.loads(Path(path).read_text())
        parameters = {
            gma: (np.array(k["SDR"], dtype=np.float64), np.array(k["HDR"], dtype=np.float64))
            for gma, k in data["parameters"].items()
        }
        return cls(data["form"], parameters, data["L_max_SDR"], data["L_max_HDR"])


def fit_perceptual_model(
    table: pd.DataFrame, form: str = "power", gmas: Sequence[str] = GMA_METHODS
) -> PerceptualModel:
    """Fit the model to the direct-view JOD table (with an ``MDC`` column), per GMA and peak luminance."""
    parameters = {}
    for gma in gmas:
        k = []
        for L_max in (L_MAX_SDR, L_MAX_HDR):
            V, Q = as_arrays(model_fit_data(table, gma, peaks=[L_max]), "MDC", "JOD")
            k.append(fit_parameters(form, V, Q))
        parameters[gma] = tuple(k)
    return PerceptualModel(form, parameters)


def evaluate_perceptual_model(model: PerceptualModel, table: pd.DataFrame, gma: str) -> dict[str, float]:
    """Fit metrics of a GMA's unified model over the fitting conditions of both peak luminances (App. E)."""
    V, L_max, Q = as_arrays(model_fit_data(table, gma), "MDC", "L_max", "JOD")
    return fit_metrics(Q, model.predict(V, L_max, gma), model.num_parameters)


def predict_jod(
    model: PerceptualModel,
    L_max: ArrayLike,
    gamut: str | RGB_Colourspace,
    L_amb: ArrayLike,
    gma: str = "RGB-SC",
    L_min: float = EIZO_BLACK_LEVEL,
) -> tuple[NDArray, NDArray]:
    """Predict the perceived color quality of a display under ambient light, without a user study.

    The color volume (MDC) of the display under each viewing condition is computed and mapped to
    JOD by the model. Scores are relative to the reference display of the direct-view study: the
    EIZO gamut at the same peak luminance without ambient light (0 JOD; the model's prediction
    for the reference itself carries the model's fitting error, e.g. -0.30 JOD at 200 nits and
    +0.22 JOD at 900 nits for RGB-SC). Negative scores mean worse color quality: 1 JOD means
    that 75% of observers would prefer the reference.

    Args:
        model: Perceptual model (e.g. ``PerceptualModel.load("results/models/power.json")``).
        L_max: Display peak luminance (nits), within the model's range (200-900 nits).
        gamut: A key of ``constants.GAMUTS`` ("BT2020", "EIZO", "P3", "BT709") or a colourspace.
        L_amb: Eye-reaching ambient luminance (nits): ambient light reflected by the display,
            plus, for optical see-through displays, light transmitted from the background.
        gma: Gamut-mapping algorithm used to map BT.2020 content to the display gamut.
        L_min: Display black level (nits); the model was fit with 0.001 nits.

    ``L_max`` and ``L_amb`` broadcast against each other; all color volumes are computed in one
    pass over the voxel grid.

    Returns:
        (JOD, MDC), arrays of the broadcast shape of ``L_max`` and ``L_amb``.
    """
    colourspace = GAMUTS[gamut] if isinstance(gamut, str) else gamut
    L_max, L_amb = np.broadcast_arrays(np.asarray(L_max, dtype=np.float64), np.asarray(L_amb, dtype=np.float64))
    model.interpolated_parameters(L_max, gma)  # check the luminance range before the costly volume computation
    pairs = zip(L_max.ravel(), L_amb.ravel(), strict=True)
    conditions = [DisplayCondition(colourspace, L_min, float(peak), float(ambient)) for peak, ambient in pairs]
    V = np.asarray(compute_gamut_pcv(conditions)).reshape(L_max.shape)
    return model.predict(V, L_max, gma), V
