"""Fit the perceptual models to the direct-view study results (Sec. 3.4, App. E, Table 6).

For each model form (power, logarithmic, rational) and gamut-mapping algorithm, the model is fit
at 200 and 900 nits to the scene-pooled JODs and MDCs of ``results/jod/direct_view.csv``
(reference condition excluded) and written to ``results/models/<form>.json`` with its fit
metrics. The power model is the released one (``results/models/power.json``).

Example:
    python scripts/analysis/fit_models.py
"""

import argparse
from pathlib import Path

from colorperception.gamut_mapping import GMA_METHODS
from colorperception.model import (
    L_MAX_HDR,
    L_MAX_SDR,
    MODEL_FORMS,
    evaluate_perceptual_model,
    fit_metrics,
    fit_perceptual_model,
)
from colorperception.study_data import as_arrays, model_fit_data, read_jod_table

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jod-table", type=Path, default=REPO / "results/jod/direct_view.csv")
    parser.add_argument("--output-dir", type=Path, default=REPO / "results/models")
    parser.add_argument("--forms", nargs="+", default=list(MODEL_FORMS), choices=list(MODEL_FORMS))
    args = parser.parse_args()

    table = read_jod_table(args.jod_table)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for form in args.forms:
        model = fit_perceptual_model(table, form)
        metrics = {}
        for gma in GMA_METHODS:
            metrics[gma] = {}
            for label, L_max in (("SDR", L_MAX_SDR), ("HDR", L_MAX_HDR)):
                V, Q = as_arrays(model_fit_data(table, gma, peaks=[L_max]), "MDC", "JOD")
                metrics[gma][label] = fit_metrics(Q, model.predict(V, L_max, gma), MODEL_FORMS[form].num_parameters)
            metrics[gma]["unified"] = evaluate_perceptual_model(model, table, gma)
            k_sdr, k_hdr = model.parameters[gma]
            m = metrics[gma]["unified"]
            print(
                f"{form:8s} {gma:9s} k_SDR = {k_sdr.round(4)}, k_HDR = {k_hdr.round(4)} | "
                f"RMSE {m['RMSE']:.4f}, R2 {m['R2']:.4f}, AIC {m['AIC']:.2f} (n = {m['n']})"
            )
        path = args.output_dir / f"{form}.json"
        model.save(
            path, metadata={"fit_data": "direct-view study, scene-pooled, reference excluded", "metrics": metrics}
        )
        print(f"Wrote '{path}'.")


if __name__ == "__main__":
    main()
