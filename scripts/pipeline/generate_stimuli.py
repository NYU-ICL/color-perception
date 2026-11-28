"""Generate the intermediate and final videos of a user study from the released source videos.

Examples:
    python scripts/pipeline/generate_stimuli.py configs/direct_view.toml --dry-run
    python scripts/pipeline/generate_stimuli.py configs/ost_ar_enhancement.toml --scenes Fruits --stages tone_map

Existing outputs are skipped unless --overwrite is given, so an interrupted run can be resumed.
See ``colorperception.studies`` for the data layout and file names.
"""

import argparse
from collections import Counter
from pathlib import Path

from colorperception.studies import STAGES, load_study, plan_stimuli, run_job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="study configuration (TOML)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="data directory holding sources/")
    parser.add_argument("--stages", nargs="+", choices=STAGES, help="run only these stages (default: all)")
    parser.add_argument("--scenes", nargs="+", help="run only these scenes (default: all scenes of the study)")
    parser.add_argument("--overwrite", action="store_true", help="regenerate outputs that already exist")
    parser.add_argument("--dry-run", action="store_true", help="list the planned outputs without running anything")
    args = parser.parse_args()

    study = load_study(args.config)
    unknown = set(args.scenes or ()) - set(study.scenes)
    if unknown:
        parser.error(f"scenes {sorted(unknown)} are not in study '{study.name}' ({', '.join(study.scenes)})")
    jobs = [
        job
        for job in plan_stimuli(study, args.data_dir)
        if (args.stages is None or job.stage in args.stages) and (args.scenes is None or job.scene in args.scenes)
    ]

    if args.dry_run:
        for job in jobs:
            for path in job.outputs:
                status = "exists " if path.is_file() else "missing"
                print(f"[{job.stage:9s}] {status} {path}")
        counts = Counter(job.stage for job in jobs for _ in job.outputs)
        print(f"{study.name}: " + ", ".join(f"{stage} {counts[stage]}" for stage in STAGES if counts[stage]))
        return

    for index, job in enumerate(jobs, start=1):
        names = ", ".join(path.name for path in job.outputs)
        ran = run_job(job, overwrite=args.overwrite)
        print(f"[{index}/{len(jobs)}] {job.stage}: {'done' if ran else 'skipped (exists)'}: {names}", flush=True)


if __name__ == "__main__":
    main()
