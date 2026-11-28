"""Color-volume coverage claims of the paper (Sec. 3.1, Sec. 3.3, App. A.3).

1. Simulation feasibility (Sec. 3.3): fraction of each simulated ambient-blended BT.2020 color
   volume of the direct-view study that the EIZO reference display (1000 nits, no ambient light)
   can reproduce.
2. Dataset coverage (App. A.3): fraction of the BT.2020 color volume (1000-nit peak, 0.001-nit
   black, no ambient light) occupied by the pixels of the 13 source videos.

Step 2 reads every frame of every source video, which takes a while; ``--occupancy`` caches the
voxel occupancy (``.npy``) for later runs.

Example:
    python scripts/analysis/compute_coverage.py --occupancy data/dataset_occupancy.npy
"""

import argparse
from pathlib import Path

import numpy as np

from colorperception.constants import EIZO_BLACK_LEVEL, EIZO_PEAK_LUMINANCE, GAMUTS
from colorperception.pcv import (
    DisplayCondition,
    compute_gamut_coverage,
    compute_video_coverage,
    compute_video_occupancy,
)
from colorperception.studies import SCENES, load_study

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO / "configs/direct_view.toml", help="direct-view study")
    parser.add_argument("--data-dir", type=Path, default=REPO / "data", help="data directory holding sources/")
    parser.add_argument("--occupancy", type=Path, help="cache file for the dataset's voxel occupancy (.npy)")
    parser.add_argument("--skip-dataset", action="store_true", help="skip the dataset coverage (step 2)")
    args = parser.parse_args()

    print("1. EIZO coverage of the simulated BT.2020 conditions (direct-view study)")
    study = load_study(args.config)
    eizo = DisplayCondition(GAMUTS["EIZO"], EIZO_BLACK_LEVEL, EIZO_PEAK_LUMINANCE)
    for conditions in study.gma_conditions:
        if "BT2020" not in conditions.gamuts:
            continue
        for L_max in conditions.L_max:
            for L_amb in conditions.L_amb:
                target = DisplayCondition(GAMUTS["BT2020"], study.L_min, L_max, L_amb)
                coverage, _, target_mdc, _ = compute_gamut_coverage(eizo, target)
                label = f"BT.2020 at {L_max:g} nits, L_amb = {L_amb:g} nits ({target_mdc:.2f} MDC)"
                print(f"  {label}: {100 * coverage:.2f}%")

    if args.skip_dataset:
        return
    print("\n2. Dataset coverage of the BT.2020 color volume")
    if args.occupancy is not None and args.occupancy.is_file():
        occupancy = np.load(args.occupancy)
    else:
        occupancy = compute_video_occupancy([args.data_dir / "sources" / f"{scene}.mp4" for scene in SCENES])
        if args.occupancy is not None:
            args.occupancy.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.occupancy, occupancy)
    target = DisplayCondition(GAMUTS["BT2020"], EIZO_BLACK_LEVEL, EIZO_PEAK_LUMINANCE)
    coverage, target_mdc, covered_mdc = compute_video_coverage(occupancy, target)
    print(f"  {covered_mdc:.2f} of {target_mdc:.2f} MDC: {100 * coverage:.2f}%")
    print(f"  (all voxels occupied by the dataset: {np.count_nonzero(occupancy) / 1e6:.2f} MDC)")


if __name__ == "__main__":
    main()
