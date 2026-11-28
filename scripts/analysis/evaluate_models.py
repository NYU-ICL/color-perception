"""Evaluate the perceptual model and the MDC-JOD relationship (Sec. 3.4, Sec. 4.1, App. E).

Prints:
1. Model selection (App. E): RMSE, R^2, and AIC of each model form and GMA, over the fitting
   conditions of both peak luminances.
2. Correlation between MDC and JOD in the direct-view study, per GMA (Sec. 3.4).
3. Correlation between the power model's predictions and the OST-AR color-quality JODs, per
   background (Sec. 4.1). The model (fit to direct-view data) is applied at 200 and 800 nits.
4. If ColorVideoVDP scores exist (``scripts/analysis/run_cvvdp.py``): RMSE between the
   scene-averaged ColorVideoVDP predictions (``CVVDP - 10``) and the measured JODs (Sec. 3.4),
   for the paper's subset (RGB-SC; BT.709 and Display P3) and for all conditions.

Example:
    python scripts/analysis/evaluate_models.py
"""

import argparse
from pathlib import Path

import numpy as np

from colorperception.gamut_mapping import GMA_METHODS
from colorperception.model import MODEL_FORMS, PerceptualModel, evaluate_perceptual_model
from colorperception.stats import CORRELATIONS
from colorperception.study_data import (
    as_arrays,
    is_direct_view_reference,
    model_fit_data,
    ost_ar_quality_series,
    read_jod_table,
)

REPO = Path(__file__).resolve().parents[2]


def print_correlations(label: str, x: np.ndarray, y: np.ndarray) -> None:
    results = {name: correlation(x, y) for name, correlation in CORRELATIONS.items()}
    values = ", ".join(f"{name} r = {r:.3f} (p = {p:.1e})" for name, (r, p) in results.items())
    print(f"  {label}: {values}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=REPO / "results", help="released results directory")
    args = parser.parse_args()
    results = args.results_dir
    direct_view = read_jod_table(results / "jod/direct_view.csv")
    ost_ar_quality = read_jod_table(results / "jod/ost_ar_quality.csv")
    models = {form: PerceptualModel.load(results / f"models/{form}.json") for form in MODEL_FORMS}

    print("1. Model selection (App. E), unified models over 200 and 900 nits")
    for gma in GMA_METHODS:
        for form, model in models.items():
            m = evaluate_perceptual_model(model, direct_view, gma)
            print(f"  {gma:9s} {form:8s}: RMSE {m['RMSE']:.4f}, R2 {m['R2']:.4f}, AIC {m['AIC']:.2f} (n = {m['n']})")

    print("\n2. MDC vs. JOD, direct-view study (Sec. 3.4)")
    for gma in GMA_METHODS:
        print_correlations(f"{gma} (both peaks)", *as_arrays(model_fit_data(direct_view, gma), "MDC", "JOD"))
        for L_max in sorted(direct_view["L_max"].unique()):
            data = model_fit_data(direct_view, gma, peaks=[L_max])
            print_correlations(f"{gma} ({L_max:g} nits)", *as_arrays(data, "MDC", "JOD"))

    print("\n3. Power model vs. measured JOD, OST-AR color-quality study (Sec. 4.1)")
    power = models["power"]
    for background in ("flat", "leaves"):
        V, L_max, Q = as_arrays(ost_ar_quality_series(ost_ar_quality, background), "MDC", "L_max", "JOD")
        print_correlations(f"{background} background", power.predict(V, L_max, "RGB-SC"), Q)

    cvvdp_path = results / "cvvdp/direct_view.csv"
    if cvvdp_path.is_file():
        print("\n4. ColorVideoVDP vs. measured JOD, direct-view study (Sec. 3.4)")
        keys = ["L_max", "gamut", "GMA", "L_amb"]
        cvvdp = read_jod_table(cvvdp_path)
        predicted = cvvdp.groupby(keys, as_index=False).agg(CVVDP=("CVVDP", "mean"), scenes=("scene", "nunique"))
        measured = direct_view[(direct_view["scene"] == "all") & ~is_direct_view_reference(direct_view)]
        pairs = measured.merge(predicted, on=keys, how="inner", validate="one_to_one")
        num_scenes = direct_view.loc[direct_view["scene"] != "all", "scene"].nunique()
        pairs = pairs[pairs["scenes"] == num_scenes]  # only conditions scored for every scene
        subsets = {
            "paper subset (RGB-SC; BT709, P3)": (pairs["GMA"] == "RGB-SC") & pairs["gamut"].isin(["BT709", "P3"]),
            **{f"all conditions, {gma}": pairs["GMA"] == gma for gma in GMA_METHODS},
            "all conditions": np.ones(len(pairs), dtype=bool),
        }
        for label, rows in subsets.items():
            error = pairs.loc[rows, "JOD"] - (pairs.loc[rows, "CVVDP"] - 10.0)
            if len(error):
                print(f"  {label}: RMSE {np.sqrt(np.mean(error**2)):.2f} JOD (n = {len(error)} conditions)")
        print(f"  ({len(pairs)} of {len(measured)} measured conditions have scores for all {num_scenes} scenes)")


if __name__ == "__main__":
    main()
