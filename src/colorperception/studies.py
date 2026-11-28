"""Study configurations and stimulus generation for the three user studies.

A study configuration (a TOML file in ``configs/``) lists the scenes and conditions of one
study: the direct-view study (Sec. 3.3), the OST-AR color-quality study (Sec. 4.1), or the
OST-AR color-enhancement study (Sec. 4.2). :func:`load_study` parses it into a :class:`Study`,
and :func:`plan_stimuli` lists the jobs that generate every intermediate and final video of the
study from the released 1000-nit source videos.

Data layout under the data directory (``<study>`` is the study name, e.g. ``direct-view``)::

    sources/<Scene>.mp4                 1000-nit BT.2020 PQ source videos (paper Sec. 3.1)
    <study>/mirrored/<Scene>.mp4        sources mirrored for the OST-AR rig (if encoded)
    <study>/tone-mapped/                Bunny_Lmax900.mp4
    <study>/gamut-mapped/               Showgirl_Lmax200_BT709_RGB-SC.mp4 (OST-AR studies)
    <study>/enhanced/                   Fruits_Lmax280_P3_Lamb40_ICtCp-CE.mp4, simulated percept
                                        (enhanced content plus ambient light)
    <study>/stimuli/                    the videos shown to participants

File names follow the paper's notation: scene, ``Lmax`` and ``Lamb`` in nits, gamut, and
method. ``Lamb`` appears only where ambient light is added to the video. In the OST-AR studies,
the ambient light is physical (the rig's background display), so the stimuli are the content
without ambient, scaled by ``1 / BEAM_SPLITTER_REFLECTANCE`` to compensate for the beam
splitter, and mirrored left-right because the rig shows the display through a mirror.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from .ambient import peak_luminance_for_contrast
from .constants import BEAM_SPLITTER_REFLECTANCE, EIZO_BLACK_LEVEL, GAMUTS
from .enhancement import ENHANCEMENT_METHODS, enhance_video
from .gamut_mapping import GMA_METHODS, gamut_map_video
from .io import transcode_hdr_video
from .tone_mapping import TMO_METHODS, tone_map_video

# The 13 scenes of the dataset (paper Sec. 3.1), named as in the paper without spaces
SCENES = (
    "Showgirl",
    "Forest",
    "Fruits",
    "Drawing",
    "Knitting",
    "SolLevante1",
    "SolLevante2",
    "SolLevante3",
    "Bunny",
    "Surface",
    "Werewolf",
    "Particles",
    "CosmosLaundromat",
)

# Name of the no-enhancement baseline in configs and file names (``method=None`` in the library)
NO_ENHANCEMENT = "NoEnhancement"

# How the OST-AR rig's left-right mirroring is applied: "encoded" writes mirrored sources to
# <study>/mirrored/ and tone maps those; "in-memory" mirrors the frames while tone mapping.
MIRROR_MODES = ("encoded", "in-memory")

# Pipeline stages, in execution order
STAGES = ("mirror", "tone_map", "gamut_map", "rig_scale", "enhance")


@dataclass(frozen=True)
class GamutMappingConditions:
    """Gamut-mapping conditions: every combination of ``L_max``, ``gamuts``, and ``L_amb``.

    ``L_amb`` is ``None`` when no ambient light is added to the video (OST-AR studies).
    """

    L_max: tuple[float, ...]
    gamuts: tuple[str, ...]
    L_amb: tuple[float, ...] | None


@dataclass(frozen=True)
class EnhancementCondition:
    """An additive contrast ``c_add`` under ambient ``L_amb``; the display peak is ``L_max = (c_add - 1) L_amb``."""

    c_add: float
    L_amb: float

    @property
    def L_max(self) -> float:
        return peak_luminance_for_contrast(self.c_add, self.L_amb)


@dataclass(frozen=True)
class Study:
    """Scenes and conditions of one user study (see the TOML files in ``configs/``)."""

    name: str
    scenes: tuple[str, ...]
    L_min: float
    tmo_method: str
    tmo_L_max: tuple[float, ...]
    gma_methods: tuple[str, ...]
    gma_conditions: tuple[GamutMappingConditions, ...]
    keyframe_rate: float = 2.0
    mirror: str | None = None
    rig_scaling: bool = False
    enhancement_gamut: str | None = None
    enhancement_methods: tuple[str, ...] = ()
    enhancement_conditions: tuple[EnhancementCondition, ...] = ()
    p: dict[str, float] = field(default_factory=dict)


def _floats(values: Sequence) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _check_subset(values: Sequence[str], allowed: Sequence[str], what: str) -> None:
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ValueError(f"Unknown {what} {unknown} (expected some of {list(allowed)}).")


def load_study(path: str | Path) -> Study:
    """Read and validate a study configuration file.

    Args:
        path: TOML file (see ``configs/``).

    Returns:
        The study.

    Raises:
        ValueError: If the configuration is inconsistent (unknown scene, gamut, or method, a
            gamut-mapping peak luminance that is not tone mapped, ...).
    """
    with open(path, "rb") as f:
        config = tomllib.load(f)

    tmo, gma, enh = config["tone_mapping"], config["gamut_mapping"], config.get("enhancement")
    study = Study(
        name=config["name"],
        scenes=tuple(config["scenes"]),
        L_min=float(config["L_min"]),
        tmo_method=tmo["method"],
        tmo_L_max=_floats(tmo["L_max"]),
        keyframe_rate=float(tmo.get("keyframe_rate", 2.0)),
        gma_methods=tuple(gma["methods"]),
        gma_conditions=tuple(
            GamutMappingConditions(
                _floats(c["L_max"]), tuple(c["gamuts"]), _floats(c["L_amb"]) if "L_amb" in c else None
            )
            for c in gma["conditions"]
        ),
        mirror=config.get("mirror"),
        rig_scaling=bool(config.get("rig_scaling", False)),
        enhancement_gamut=enh["target_gamut"] if enh else None,
        enhancement_methods=tuple(enh["methods"]) if enh else (),
        enhancement_conditions=tuple(EnhancementCondition(float(c), float(a)) for c, a in enh["conditions"])
        if enh
        else (),
        p={k: float(v) for k, v in enh.get("p", {}).items()} if enh else {},
    )

    _check_subset(study.scenes, SCENES, "scenes")
    _check_subset([study.tmo_method], TMO_METHODS, "TMO method")
    _check_subset(study.gma_methods, GMA_METHODS, "GMA methods")
    if study.mirror is not None:
        _check_subset([study.mirror], MIRROR_MODES, "mirror mode")
    for conditions in study.gma_conditions:
        _check_subset(conditions.gamuts, list(GAMUTS), "gamuts")
        _check_subset([f"{L:g}" for L in conditions.L_max], [f"{L:g}" for L in study.tmo_L_max], "GMA peak luminances")
    if study.rig_scaling and study.enhancement_methods:
        raise ValueError("'rig_scaling' applies to gamut-mapped stimuli; enhanced stimuli are always rig-scaled.")
    if study.enhancement_methods:
        _check_subset([study.enhancement_gamut], list(GAMUTS), "enhancement gamut")
        _check_subset(study.enhancement_methods, (NO_ENHANCEMENT, *ENHANCEMENT_METHODS), "enhancement methods")
        if len(study.gma_methods) != 1 or len({g for c in study.gma_conditions for g in c.gamuts}) != 1:
            raise ValueError("Enhancement needs exactly one GMA method and one gamut as its input.")
        if any(c.L_amb is not None for c in study.gma_conditions):
            raise ValueError("Enhancement input must be gamut mapped without ambient light.")
        gma_L_max = {L for c in study.gma_conditions for L in c.L_max}
        if {c.L_max for c in study.enhancement_conditions} != gma_L_max:
            raise ValueError("The enhancement conditions' L_max = (c_add - 1) L_amb must equal the gamut-mapped L_max.")
        if "ICtCp-CE" in study.enhancement_methods:
            missing_p = [scene for scene in study.scenes if scene not in study.p]
            if missing_p:
                raise ValueError(f"ICtCp-CE needs a value of p for scenes {missing_p}.")
    return study


# File names
def _number(value: float) -> str:
    return f"{value:g}"


def tone_mapped_name(scene: str, L_max: float) -> str:
    return f"{scene}_Lmax{_number(L_max)}.mp4"


def gamut_mapped_name(scene: str, L_max: float, gamut: str, gma: str, L_amb: float | None = None) -> str:
    ambient = "" if L_amb is None else f"_Lamb{_number(L_amb)}"
    return f"{scene}_Lmax{_number(L_max)}_{gamut}{ambient}_{gma}.mp4"


def enhanced_name(scene: str, L_max: float, gamut: str, L_amb: float, method: str) -> str:
    return f"{scene}_Lmax{_number(L_max)}_{gamut}_Lamb{_number(L_amb)}_{method}.mp4"


# Pipeline
def scale_video_for_rig(
    path_in: str | Path,
    path_out: str | Path,
    L_max: float,
    L_min: float = EIZO_BLACK_LEVEL,
    L_black_ref: float = EIZO_BLACK_LEVEL,
    show_progress: bool = True,
) -> None:
    """Scale an HDR video by ``1 / BEAM_SPLITTER_REFLECTANCE`` for display on the OST-AR rig.

    The display is seen through the beam splitter, which reflects ``BEAM_SPLITTER_REFLECTANCE``
    of its light, so the scaled video reaches the eye with the intended luminance. The result is
    clipped to ``[s L_min - L_black_ref, s L_max]``, as for the study stimuli (with the default
    black levels, the lower bound is 0.00025 nits), so that the stimuli are reproduced exactly.
    """
    s = 1.0 / BEAM_SPLITTER_REFLECTANCE
    transcode_hdr_video(
        path_in,
        path_out,
        lambda frame, _: np.clip(s * frame, s * L_min - L_black_ref, s * L_max),
        show_progress=show_progress,
    )


@dataclass(frozen=True)
class Job:
    """One video-processing step: ``run(outputs, show_progress)`` reads ``inputs`` and writes ``outputs``.

    ``run`` takes the output paths as an argument so that a caller can write to temporary paths first.
    """

    stage: str
    scene: str
    inputs: tuple[Path, ...]
    outputs: tuple[Path, ...]
    run: Callable[[Sequence[Path], bool], object]


# Stage functions, bound to their arguments with functools.partial in plan_stimuli
def _mirror(outputs: Sequence[Path], show_progress: bool, path_in: Path) -> None:
    transcode_hdr_video(path_in, outputs[0], lambda frame, _: frame, flip_horizontal=True, show_progress=show_progress)


def _tone_map(outputs: Sequence[Path], show_progress: bool, path_in: Path, **kwargs) -> None:
    tone_map_video(path_in, outputs[0], show_progress=show_progress, **kwargs)


def _gamut_map(outputs: Sequence[Path], show_progress: bool, path_in: Path, **kwargs) -> None:
    gamut_map_video(path_in, outputs, show_progress=show_progress, **kwargs)


def _rig_scale(outputs: Sequence[Path], show_progress: bool, path_in: Path, **kwargs) -> None:
    scale_video_for_rig(path_in, outputs[0], show_progress=show_progress, **kwargs)


def _enhance(outputs: Sequence[Path], show_progress: bool, path_in: Path, **kwargs) -> None:
    enhance_video(path_in, outputs[0], content_path_out=outputs[1], show_progress=show_progress, **kwargs)


def plan_stimuli(study: Study, data_dir: str | Path) -> list[Job]:
    """List the jobs that generate all videos of a study, in execution order.

    Args:
        study: The study.
        data_dir: Data directory holding ``sources/`` (see the module docstring for the layout).

    Returns:
        Jobs ordered by stage (see ``STAGES``), so that every job's inputs are sources or
        outputs of earlier jobs.
    """
    data_dir = Path(data_dir)
    study_dir = data_dir / study.name
    sources, mirrored = data_dir / "sources", study_dir / "mirrored"
    tone_mapped, gamut_mapped = study_dir / "tone-mapped", study_dir / "gamut-mapped"
    enhanced, stimuli = study_dir / "enhanced", study_dir / "stimuli"
    # Gamut-mapped videos are the stimuli unless they are further processed for the rig
    gamut_mapped_dir = gamut_mapped if (study.rig_scaling or study.enhancement_methods) else stimuli
    L_min = study.L_min
    jobs = []

    for scene in study.scenes:
        tmo_input = sources / f"{scene}.mp4"
        if study.mirror == "encoded":
            out = mirrored / f"{scene}.mp4"
            jobs.append(Job("mirror", scene, (tmo_input,), (out,), partial(_mirror, path_in=tmo_input)))
            tmo_input = out

        for L_max in study.tmo_L_max:
            out = tone_mapped / tone_mapped_name(scene, L_max)
            run = partial(
                _tone_map,
                path_in=tmo_input,
                L_max=L_max,
                method=study.tmo_method,
                L_min=L_min,
                keyframe_rate=study.keyframe_rate,
                flip_horizontal=study.mirror == "in-memory",
            )
            jobs.append(Job("tone_map", scene, (tmo_input,), (out,), run))

        for conditions in study.gma_conditions:
            ambient = conditions.L_amb if conditions.L_amb is not None else (None,)
            for L_max, gamut, gma in product(conditions.L_max, conditions.gamuts, study.gma_methods):
                tm = tone_mapped / tone_mapped_name(scene, L_max)
                outs = tuple(gamut_mapped_dir / gamut_mapped_name(scene, L_max, gamut, gma, a) for a in ambient)
                run = partial(
                    _gamut_map,
                    path_in=tm,
                    target_gamut=GAMUTS[gamut],
                    method=gma,
                    L_max=L_max,
                    ambient_levels=[0.0 if a is None else a for a in ambient],
                    L_min=L_min,
                )
                jobs.append(Job("gamut_map", scene, (tm,), outs, run))
                if study.rig_scaling:
                    for gm in outs:
                        run = partial(_rig_scale, path_in=gm, L_max=L_max, L_min=L_min)
                        jobs.append(Job("rig_scale", scene, (gm,), (stimuli / gm.name,), run))

        if study.enhancement_methods:
            (gma,), gamut = study.gma_methods, study.gma_conditions[0].gamuts[0]
            target = study.enhancement_gamut
            for condition, method in product(study.enhancement_conditions, study.enhancement_methods):
                L_max, L_amb = condition.L_max, condition.L_amb
                gm = gamut_mapped / gamut_mapped_name(scene, L_max, gamut, gma)
                name = enhanced_name(scene, L_max, target, L_amb, method)
                run = partial(
                    _enhance,
                    path_in=gm,
                    method=None if method == NO_ENHANCEMENT else method,
                    target_gamut=GAMUTS[target],
                    L_max=L_max,
                    L_amb=L_amb,
                    p=study.p.get(scene),
                    L_min=L_min,
                )
                jobs.append(Job("enhance", scene, (gm,), (enhanced / name, stimuli / name), run))

    # Stable sort: within a stage, jobs keep the scene and condition order of the config
    return sorted(jobs, key=lambda job: STAGES.index(job.stage))


def run_job(job: Job, overwrite: bool = False, show_progress: bool = True) -> bool:
    """Run a job unless all its outputs exist; outputs appear only once complete.

    Outputs are written to temporary ``*.partial.mp4`` files and renamed on success, so an
    interrupted run never leaves an incomplete video under a final name.

    Returns:
        Whether the job was run (``False``: skipped because all outputs exist).
    """
    if not overwrite and all(path.is_file() for path in job.outputs):
        return False
    missing = [path for path in job.inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input(s) for {job.stage} ({job.scene}): {[str(p) for p in missing]}")
    partial = [path.with_name(f"{path.stem}.partial{path.suffix}") for path in job.outputs]
    for path in partial:
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        job.run(partial, show_progress)
    except BaseException:
        for path in partial:
            path.unlink(missing_ok=True)
        raise
    for tmp, path in zip(partial, job.outputs, strict=True):
        tmp.replace(path)
    return True
