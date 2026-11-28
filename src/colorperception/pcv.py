"""Perceptual color volume (PCV) in JND-scaled ICtCp space (Sec. 3.4, App. A.3).

Following Dolby's PCV formulation, ICtCp is scaled to JND units (720 I, 360 Ct, 720 Cp) and
partitioned into unit voxels: I in [0, 1] (720 bins), Ct in [-0.5, 0.5] (360 bins), and Cp in
[-0.5, 0.5] (720 bins). Color volumes are reported in millions of distinguishable colors (MDC),
i.e., millions of voxels.

- A display (gamut, black level, peak luminance, ambient luminance) covers a voxel if the voxel
  center is reproducible: its linear RGB in the display gamut, minus the ambient component,
  lies in [L_min, L_max] for every channel.
- A video covers a voxel if at least one of its pixels falls inside the voxel.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from colour.models import RGB_COLOURSPACE_BT2020, ICtCp_to_RGB, RGB_Colourspace, RGB_to_ICtCp, RGB_to_RGB
from numpy.typing import NDArray
from tqdm import tqdm

from .io import HDRVideoReader

VOXEL_GRID_SHAPE = (720, 360, 720)  # number of unit-JND voxels along (I, Ct, Cp)
ICTCP_RANGES = ((0.0, 1.0), (-0.5, 0.5), (-0.5, 0.5))  # (min, max) of (I, Ct, Cp)


@dataclass(frozen=True)
class DisplayCondition:
    """A display under a viewing condition: gamut, black level, peak, and ambient luminance (nits).

    ``L_amb`` is the eye-reaching ambient luminance, modeled as uniform D65 light added to the
    display output.
    """

    gamut: RGB_Colourspace
    L_min: float
    L_max: float
    L_amb: float = 0.0


def voxel_centers() -> tuple[NDArray, NDArray, NDArray]:
    """ICtCp coordinates of the voxel centers along each axis (float32)."""
    return tuple(
        lo + (np.arange(n, dtype=np.float32) + 0.5) * (hi - lo) / n
        for (lo, hi), n in zip(ICTCP_RANGES, VOXEL_GRID_SHAPE, strict=True)
    )


def _reproducible_voxels(conditions: Sequence[DisplayCondition], batch_size: int, desc: str):
    """Yield (I-slice start, I-slice end, per-condition boolean masks) over the voxel grid.

    The expensive ICtCp -> BT.2020 conversion is shared by all conditions, and the conversion
    to each display gamut is shared by all conditions with that gamut.
    """
    I, Ct, Cp = voxel_centers()
    num_I = len(I)
    for start in tqdm(range(0, num_I, batch_size), total=-(-num_I // batch_size), desc=desc):
        end = min(start + batch_size, num_I)
        ictcp = np.stack(np.meshgrid(I[start:end], Ct, Cp, indexing="ij"), axis=-1).reshape(-1, 3)
        rgb_bt2020 = ICtCp_to_RGB(ictcp, method="Dolby 2016")
        masks = [None] * len(conditions)
        for gamut in {id(c.gamut): c.gamut for c in conditions}.values():
            rgb_gamut = RGB_to_RGB(rgb_bt2020, RGB_COLOURSPACE_BT2020, gamut)
            for index, condition in enumerate(conditions):
                if condition.gamut is gamut:
                    rgb_signal = rgb_gamut - condition.L_amb
                    masks[index] = np.all((rgb_signal >= condition.L_min) & (rgb_signal <= condition.L_max), axis=-1)
        yield start, end, masks


def compute_gamut_pcv(
    conditions: DisplayCondition | Sequence[DisplayCondition], batch_size: int = 20
) -> float | NDArray:
    """Compute the perceptual color volume of one or more display conditions.

    Args:
        conditions: A display condition, or a sequence of them (evaluated in one pass).
        batch_size: Number of intensity slices of the voxel grid processed at once.

    Returns:
        Color volume in MDC: a float for a single condition, otherwise an array with one value
        per condition.
    """
    single = isinstance(conditions, DisplayCondition)
    conditions = [conditions] if single else list(conditions)
    counts = np.zeros(len(conditions), dtype=np.int64)
    for _, _, masks in _reproducible_voxels(conditions, batch_size, desc="Computing gamut PCV"):
        counts += [np.count_nonzero(mask) for mask in masks]
    mdc = counts / 1e6
    return float(mdc[0]) if single else mdc


def compute_gamut_coverage(
    source: DisplayCondition, target: DisplayCondition, batch_size: int = 20
) -> tuple[float, float, float, float]:
    """Compute the fraction of a target display's color volume that a source display covers.

    Example: the EIZO display (source) covers > 93% of an ambient-blended BT.2020 gamut (target),
    which is what makes the latter simulable on the former (Sec. 3.3).

    Returns:
        (coverage, source_mdc, target_mdc, overlap_mdc), where coverage = overlap / target.
    """
    counts = np.zeros(3, dtype=np.int64)
    for _, _, (source_mask, target_mask) in _reproducible_voxels(
        [source, target], batch_size, desc="Computing gamut coverage"
    ):
        counts += [
            np.count_nonzero(source_mask),
            np.count_nonzero(target_mask),
            np.count_nonzero(source_mask & target_mask),
        ]
    if counts[1] == 0:
        raise ValueError("The target color volume is empty.")
    source_mdc, target_mdc, overlap_mdc = counts / 1e6
    return float(counts[2] / counts[1]), source_mdc, target_mdc, overlap_mdc


def compute_video_occupancy(
    video_paths: Sequence[str | Path],
    spatial_stride: int = 1,
    sample_rate: float | None = None,
) -> NDArray[np.bool_]:
    """Mark the ICtCp voxels occupied by the pixels of one or more HDR videos.

    Args:
        video_paths: HDR videos (BT.2020, PQ).
        spatial_stride: Use every n-th pixel horizontally and vertically.
        sample_rate: Use frames at this rate (frames per second); ``None`` uses every frame.

    Returns:
        Boolean occupancy array of shape (720, 360, 720) over (I, Ct, Cp) voxels.
    """
    spatial_stride = max(1, spatial_stride)
    shape = VOXEL_GRID_SHAPE
    (I_min, I_max), (Ct_min, Ct_max), (Cp_min, Cp_max) = ICTCP_RANGES
    occupied = np.zeros(int(np.prod(shape)), dtype=bool)

    for video_path in video_paths:
        with HDRVideoReader(video_path) as reader:
            frame_interval = 1 if sample_rate is None else max(1, int(round(reader.frame_rate / sample_rate)))
            for frame_index, frame in enumerate(
                tqdm(reader, total=len(reader), desc=f"Computing occupancy of '{reader.path.name}'")
            ):
                if frame_index % frame_interval != 0:
                    continue
                rgb = np.clip(frame[::spatial_stride, ::spatial_stride].reshape(-1, 3), 0.0, None)
                I, Ct, Cp = RGB_to_ICtCp(rgb, method="Dolby 2016").T

                # Keep samples inside the voxel grid and bin them
                valid = (I >= I_min) & (I <= I_max) & (Ct >= Ct_min) & (Ct <= Ct_max) & (Cp >= Cp_min) & (Cp <= Cp_max)
                I_index = np.floor((I[valid] - I_min) / (I_max - I_min) * shape[0]).astype(np.int32)
                Ct_index = np.floor((Ct[valid] - Ct_min) / (Ct_max - Ct_min) * shape[1]).astype(np.int32)
                Cp_index = np.floor((Cp[valid] - Cp_min) / (Cp_max - Cp_min) * shape[2]).astype(np.int32)
                np.minimum(I_index, shape[0] - 1, out=I_index)  # values exactly at the upper bound
                np.minimum(Ct_index, shape[1] - 1, out=Ct_index)
                np.minimum(Cp_index, shape[2] - 1, out=Cp_index)
                occupied[(I_index.astype(np.int64) * shape[1] + Ct_index) * shape[2] + Cp_index] = True

    return occupied.reshape(shape)


def compute_video_coverage(
    occupancy: NDArray[np.bool_], target: DisplayCondition, batch_size: int = 20
) -> tuple[float, float, float]:
    """Compute the fraction of a display's color volume covered by video pixels.

    Args:
        occupancy: Output of :func:`compute_video_occupancy`.
        target: Reference display condition (e.g., BT.2020 at 1000 nits with a 0.001-nit black).
        batch_size: Number of intensity slices of the voxel grid processed at once.

    Returns:
        (coverage, target_mdc, covered_mdc), where coverage = covered / target (Eq. 20).
    """
    if occupancy.shape != VOXEL_GRID_SHAPE or occupancy.dtype != bool:
        raise ValueError(f"Expected a boolean occupancy array of shape {VOXEL_GRID_SHAPE}.")
    target_count, covered_count = 0, 0
    for start, end, (mask,) in _reproducible_voxels([target], batch_size, desc="Computing video coverage"):
        mask = mask.reshape(end - start, *VOXEL_GRID_SHAPE[1:])
        target_count += np.count_nonzero(mask)
        covered_count += np.count_nonzero(mask & occupancy[start:end])
    if target_count == 0:
        raise ValueError("The target color volume is empty.")
    return covered_count / target_count, target_count / 1e6, covered_count / 1e6
