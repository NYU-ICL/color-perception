"""Predict the perceived color quality of a display under ambient light with the paper's model.

Given a display's peak luminance, color gamut, and the eye-reaching ambient luminance, prints its
perceptual color volume (MDC) and predicted color quality in JOD, relative to the reference
display of the direct-view study (EIZO gamut at the same peak luminance, no ambient light).
Negative scores mean worse color quality; 1 JOD means that 75% of observers would prefer the
reference. The model is valid for peak luminance between 200 and 900 nits.

Examples:
    python scripts/predict_jod.py --L-max 500 --gamut P3 --L-amb 0 5 20 50
    python scripts/predict_jod.py --L-max 300 --primaries 0.68 0.32 0.265 0.69 0.15 0.06 --L-amb 10
"""

import argparse
from pathlib import Path

import numpy as np
from colour.models import RGB_Colourspace

from colorperception.constants import EIZO_BLACK_LEVEL, GAMUTS
from colorperception.gamut_mapping import GMA_METHODS
from colorperception.model import PerceptualModel, predict_jod

REPO = Path(__file__).resolve().parents[1]
D65 = np.array([0.3127, 0.3290])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L-max", type=float, nargs="+", required=True, help="display peak luminance (nits)")
    parser.add_argument("--L-amb", type=float, nargs="+", default=[0.0], help="eye-reaching ambient luminance (nits)")
    gamut = parser.add_mutually_exclusive_group(required=True)
    gamut.add_argument("--gamut", choices=list(GAMUTS), help="display color gamut")
    gamut.add_argument(
        "--primaries",
        type=float,
        nargs=6,
        metavar=("xR", "yR", "xG", "yG", "xB", "yB"),
        help="CIE 1931 xy chromaticities of the display primaries (D65 white point)",
    )
    parser.add_argument("--gma", choices=GMA_METHODS, default="RGB-SC", help="gamut-mapping algorithm")
    parser.add_argument("--L-min", type=float, default=EIZO_BLACK_LEVEL, help="display black level (nits)")
    parser.add_argument("--model", type=Path, default=REPO / "results/models/power.json", help="model checkpoint")
    args = parser.parse_args()

    if args.gamut is not None:
        colourspace, name = GAMUTS[args.gamut], args.gamut
    else:
        primaries = np.reshape(args.primaries, (3, 2))
        colourspace = RGB_Colourspace(
            "custom", primaries, D65, "D65", use_derived_matrix_RGB_to_XYZ=True, use_derived_matrix_XYZ_to_RGB=True
        )
        name = "custom"

    model = PerceptualModel.load(args.model)
    L_max, L_amb = np.meshgrid(args.L_max, args.L_amb, indexing="ij")
    try:
        jod, mdc = predict_jod(model, L_max, colourspace, L_amb, gma=args.gma, L_min=args.L_min)
    except ValueError as error:
        parser.error(str(error))
    print(f"{'L_max (nits)':>12s} {'L_amb (nits)':>12s} {'gamut':>8s} {'MDC':>8s} {'JOD':>7s}")
    for peak, ambient, v, q in zip(L_max.ravel(), L_amb.ravel(), mdc.ravel(), jod.ravel(), strict=True):
        print(f"{peak:12g} {ambient:12g} {name:>8s} {v:8.2f} {q:7.2f}")


if __name__ == "__main__":
    main()
