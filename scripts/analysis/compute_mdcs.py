"""Compute the perceptual color volume (MDC) of every condition in the released JOD tables (Sec. 3.4).

The ``MDC`` column of a table is (re)computed from its ``gamut``, ``L_max``, and ``L_amb`` columns,
with a 0.001-nit display black level, and the table is rewritten in place (``--check`` only compares).
This applies to the direct-view and OST-AR color-quality tables; the enhancement tables have no MDCs.

Example:
    python scripts/analysis/compute_mdcs.py results/jod/direct_view.csv results/jod/ost_ar_quality.csv
"""

import argparse
from pathlib import Path

import numpy as np

from colorperception.constants import EIZO_BLACK_LEVEL
from colorperception.study_data import add_mdc, read_jod_table, write_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", type=Path, nargs="+", help="JOD tables (CSV) with gamut, L_max, and L_amb columns")
    parser.add_argument("--L-min", type=float, default=EIZO_BLACK_LEVEL, help="display black level (nits)")
    parser.add_argument("--check", action="store_true", help="compare with the existing MDC column instead of writing")
    args = parser.parse_args()

    for path in args.tables:
        table = read_jod_table(path)
        updated = add_mdc(table, L_min=args.L_min)
        if args.check:
            if "MDC" not in table.columns:
                raise SystemExit(f"'{path}' has no MDC column.")
            diff = np.abs(updated["MDC"] - table["MDC"]).max()
            print(f"{path}: max |MDC difference| = {diff:.3g}")
            continue
        if "MDC" not in table.columns:  # place MDC before the JOD columns
            columns = [c for c in table.columns if not c.startswith("JOD")] + ["MDC"]
            updated = updated[columns + [c for c in table.columns if c.startswith("JOD")]]
        write_table(updated, path)
        conditions = updated[["gamut", "L_max", "L_amb"]].drop_duplicates()
        print(f"{path}: MDC of {len(conditions)} display conditions written.")


if __name__ == "__main__":
    main()
