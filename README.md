<div align="center">

<h1>Perceptual Color Experience on Conventional and AR Displays across Color Gamut and Ambient Luminance</h1>

[**Yunxiang Zhang**](https://yunxiangzhang.github.io/)<sup>1&dagger;</sup>,
[**Yuta Asano**](https://scholar.google.com/citations?user=N0WYkZkAAAAJ&hl=en)<sup>2</sup>,
[**Thomas Wan**](https://orcid.org/0009-0006-4320-7548)<sup>2</sup>,
[**Qi Sun**](https://qisun.me/)<sup>1</sup>,
[**Alexandre Chapiro**](https://achapiro.github.io/)<sup>2</sup>

&dagger; Work done during an internship at Meta Reality Labs

<sup>1</sup>
<a href="https://www.immersivecomputinglab.org/research/"><img width="21%" src="assets/images/NYU-logo.png" style="vertical-align: top;" alt="NYU logo"></a>
&emsp;
<sup>2</sup>
<a href="https://tech.facebook.com/reality-labs/"><img width="33%" src="assets/images/Meta-logo.png" style="vertical-align: top;" alt="Meta logo"></a>

<a href="https://doi.org/10.1145/3829340.3842215"><img src="https://img.shields.io/badge/DOI-10.1145%2F3829340.3842215-ff5a5f" alt="Paper DOI"></a>
<a href="https://yunxiangzhang.github.io/projects/color-perception/index.html"><img src="https://img.shields.io/badge/project-page-9fa0ff" alt="Project Page"></a>
<a href="data/README.md"><img src="https://img.shields.io/badge/data-videos-4cc9f0" alt="Data"></a>
<a href="https://github.com/NYU-ICL/color-perception"><img src="https://visitor-badge.laobi.icu/badge?page_id=NYU-ICL.color-perception&left_color=gray&right_color=lightgreen" alt="Visitors"></a>

</div>

<div style="width: 90%; margin: 0 auto;">
  <p>
  A display's color gamut defines the range of colors it can reproduce and is a key factor of perceptual color experience. Modern displays increasingly support high dynamic range (HDR) and wide color gamut (WCG), enabling brighter and more vivid color reproduction. In practical viewing environments, however, ambient illumination often shrinks the effective gamut and degrades perceived color quality relative to a display's native capability. We study how color gamut, dynamic range, and ambient luminance jointly shape perceived color quality across conventional flat-panel and optical see-through augmented reality (OST-AR) displays. To this end, we gather a WCG HDR video dataset and develop a display-simulation pipeline that emulates diverse display capabilities and ambient conditions. Using this framework, we conduct a direct-view user study to collect preference data and derive a perceptual model that predicts perceived color quality from these factors. A second study evaluates model generalization to OST-AR viewing conditions and examines the effect of background pattern. To mitigate ambient-induced color degradation, we introduce three color-enhancement algorithms and validate them in a third study. Our findings provide practical guidance for display-system design aimed at improving real-world color experience.
  </p>
  <img src="assets/images/teaser.jpg" width="100%" alt="Teaser figure" />
  <sub>
  Figure 1: Ambient light is ubiquitous in real-world viewing environments and can substantially alter display color appearance. Increasing ambient luminance shrinks the effective color gamut and degrades perceived color quality relative to a display's native capability. We systematically evaluate this effect across display characteristics and ambient conditions, and introduce color-enhancement algorithms that exploit unused display-gamut headroom for compensation. This figure shows a video presented on a display with Display P3 gamut and 280-nit peak luminance under three ambient luminance levels, L<sub>amb</sub> = 1, 10, and 40 nits, together with a color-enhanced result at L<sub>amb</sub> = 40 nits (rightmost). Insets visualize the effective color gamut in ICtCp color space [Dolby Laboratories 2016] after accounting for ambient light, with just-objectionable-difference (JOD) scores indicating perceived color quality. Because HDR/WCG imagery cannot be faithfully reproduced in this format, all images are tone- and gamut-mapped for illustration. Image credit: Netflix.
  </sub>
</div>

## Overview

This repository contains:

- **Display simulation** (`colorperception`): HDR tone mapping, gamut mapping (RGB-SC, ICtCp-CHL), and ambient
  light, which turn 1000-nit BT.2020 HDR videos into the stimuli of each study condition (Sec. 3.2, App. B, C).
- **Color enhancement** for OST-AR displays: RGB-CE, Schlick-CC, and ICtCp-CE (Sec. 3.5, App. F).
- **Perceptual color volume** (PCV), in millions of distinguishable colors (MDC) (App. A.3).
- **Perceptual model**: predicts perceived color quality in JOD from the PCV (Sec. 3.4, App. E).
- **Study results**: scaled JOD scores of the three studies, the fitted models, and ColorVideoVDP baseline scores
  ([`results/`](results/README.md)).
- **Study videos**: the 13 source videos and all generated stimuli ([`data/`](data/README.md), downloaded separately).

## Installation

Requirements: Python ≥ 3.11 and [ffmpeg](https://ffmpeg.org/) on `PATH`, built with `libx265` and the `zscale`
filter (libzimg).

```bash
git clone https://github.com/NYU-ICL/color-perception.git
cd color-perception
pip install -e .            # add [dev] for the tests, [cvvdp] for the ColorVideoVDP baseline
```

The study videos (about 7.5 GB) are downloaded separately into `data/`; see [`data/README.md`](data/README.md). They
are needed only to generate stimuli and to run the scripts that read videos. Predicting quality, fitting the
model, and the tests work without them.

## Quickstart

**Predict the color quality of a display under ambient light.** This prints the perceptual color volume and the
predicted quality in JOD, relative to the EIZO reference display (the EIZO gamut at the same peak luminance, no
ambient light). Negative scores mean worse quality. The model covers peak luminance from 200 to 900 nits.

```bash
python scripts/predict_jod.py --L-max 500 --gamut P3 --L-amb 0 5 20 50
python scripts/predict_jod.py --L-max 300 --primaries 0.68 0.32 0.265 0.69 0.15 0.06 --L-amb 10  # custom xy primaries
```

```python
from colorperception.model import PerceptualModel, predict_jod

model = PerceptualModel.load("results/models/power.json")
jod, mdc = predict_jod(model, L_max=500, gamut="P3", L_amb=[0, 5, 20, 50])
```

**Generate the study stimuli** from the source videos in `data/sources/` (see [`data/README.md`](data/README.md)).
Each study is described by a configuration file in `configs/`. Existing outputs are skipped, so interrupted runs
can be resumed.

```bash
python scripts/pipeline/generate_stimuli.py configs/direct_view.toml --dry-run    # list the outputs
python scripts/pipeline/generate_stimuli.py configs/direct_view.toml              # all 666 videos of the study
python scripts/pipeline/generate_stimuli.py configs/ost_ar_enhancement.toml --scenes Fruits --stages tone_map
```

**Use the library on your own frames.** Frames are linear BT.2020 RGB in nits, shape `(H, W, 3)`:

```python
from colorperception import ambient, constants, gamut_mapping, io, tone_mapping

frame = io.read_hdr_video_frame("data/sources/Bunny.mp4", frame_index=0)
L_start, rho = tone_mapping.fixed_tmo_parameters(L_max=200)
frame = tone_mapping.tone_map_frame(frame, 200, L_start, rho)
frame = gamut_mapping.gamut_map(frame, "RGB-SC", constants.GAMUTS["BT709"], L_max=200)
frame = ambient.add_ambient(frame, L_amb=16)
```

**Reproduce the analysis** (Sec. 3.4, Sec. 4.1, App. E, Table 6):

```bash
python scripts/analysis/fit_models.py          # fit the models -> results/models/
python scripts/analysis/evaluate_models.py     # model selection and correlations
python scripts/analysis/compute_mdcs.py results/jod/direct_view.csv results/jod/ost_ar_quality.csv --check
python scripts/analysis/compute_coverage.py    # gamut and dataset coverage claims (reads data/sources/)
```

## Repository layout

```
├── src/colorperception/     # library
│   ├── io/                  #   HDR video and image I/O (ffmpeg)
│   ├── color.py             #   ICtCp conversions, knee function
│   ├── gamut_boundary.py    #   max-chroma lookup tables
│   ├── pcv.py               #   perceptual color volume and coverage
│   ├── tone_mapping.py      #   fixed and content-adaptive tone mapping
│   ├── gamut_mapping.py     #   RGB-SC and ICtCp-CHL
│   ├── ambient.py           #   ambient light, additive contrast
│   ├── enhancement.py       #   RGB-CE, Schlick-CC, ICtCp-CE
│   ├── studies.py           #   study configurations and stimulus pipeline
│   ├── study_data.py        #   JOD tables
│   ├── model.py             #   perceptual model
│   └── stats.py             #   correlation statistics
├── configs/                 # study configurations (TOML), ColorVideoVDP display model
├── scripts/                 # command-line scripts: pipeline/, analysis/, predict_jod.py
├── results/                 # released study results and models (see results/README.md)
├── data/                    # videos, downloaded separately (see data/README.md)
├── tests/                   # regression tests (pytest)
└── assets/                  # images for this README
```

## Reproducibility

- The tests check that the released results reproduce the paper's numbers (Table 6, App. E, Sec. 3.4, Sec. 4.1)
  at the reported precision. Run them with `pytest` (about one minute).
- Perceptual color volumes are counted on unit-JND voxels (App. A.3). The released model is fit on these values.
  Its parameters differ from Table 6 by less than 5 × 10⁻⁴, and all fit metrics and correlations are unchanged at
  the reported precision.
- The pipeline regenerates the study videos exactly: each of the 990 generated videos in `data/` decodes to the
  same frames as the corresponding video used in the studies. Exact reproduction of the encoded videos depends on
  the x265 version. We used ffmpeg 8.1 with x265 4.1 on macOS (Apple silicon), with Python 3.11, NumPy 2.4,
  SciPy 1.17, colour-science 0.4.7, and pandas 3.0.

## Acknowledgements

We thank Maurizio Nitti for creating four HDR/WCG videos in our dataset (Bunny, Surface, Werewolf, and Particles).
We are grateful to Fartun Sheygo and Rachana Thorsten for administering the user studies, to all participants for
their time, and to Ali Yousefi, Katelyn Troastle, John Hill, Chelsea Penter, and Romain Bachy for assistance with
user-study logistics. Fruitful discussions with Krzysztof Wolski, Rafał Mantiuk, Ajit Ninan, Patrick Griffis, Jon
McElvain, Lili Zhang, and Volga Aksoy helped shape this work. We also appreciate Reza Saeedpour and Ki Han for
their support with the CS-2000 spectroradiometer. This research was partially supported by National Science
Foundation grants #2232817 and #2225861.

## Contact

For questions about the code, model, or data, please contact [Yunxiang Zhang](https://yunxiangzhang.github.io/)
at yunxiang.zhang@nyu.edu or yunxiang.zhang.polytechnique@gmail.com.

## Citation

If you find this project helpful to your research, please consider citing our paper:

```bibtex
@inproceedings{zhang2026perceptual,
  title={Perceptual Color Experience on Conventional and AR Displays across Color Gamut and Ambient Luminance},
  author={Zhang, Yunxiang and Asano, Yuta and Wan, Thomas and Sun, Qi and Chapiro, Alexandre},
  booktitle={Proceedings of the SIGGRAPH Asia 2026 Conference Papers},
  pages={1--12},
  year={2026}
}
```

If you use the videos, please also cite the sources of the third-party content (see [`data/README.md`](data/README.md)).

## License

The code, results, and videos are released under [CC BY-NC 4.0](LICENSE). Third-party content in the dataset is
also subject to its original licenses (see [`data/README.md`](data/README.md)).
