# Released results

Scaled user-study results, perceptual-model checkpoints, and ColorVideoVDP baseline scores for
*Perceptual Color Experience on Conventional and AR Displays across Color Gamut and Ambient Luminance*
(SIGGRAPH Asia 2026). Luminance values are in nits (cd/m²). Gamut, method, and scene names follow the paper.

```
results/
├── jod/
│   ├── direct_view.csv                     # direct-view study (Sec. 3.3)
│   ├── ost_ar_quality.csv                  # OST-AR color-quality study (Sec. 4.1)
│   ├── ost_ar_enhancement.csv              # OST-AR color-enhancement study (Sec. 4.2)
│   ├── ost_ar_enhancement_by_ambient.csv   #   conditions grouped by ambient luminance (Fig. 12, left)
│   └── ost_ar_enhancement_by_contrast.csv  #   conditions grouped by additive contrast (Fig. 12, right)
├── models/
│   ├── power.json                          # released perceptual model (Eq. 28, Table 6)
│   └── log.json, rational.json             # alternative forms compared in App. E
└── cvvdp/
    └── direct_view.csv                     # ColorVideoVDP scores of the direct-view stimuli (Fig. 7)
```

## JOD tables (`jod/`)

Perceived color quality in JOD (just-objectionable difference) units, scaled from pairwise
comparisons (2IFC) with outlier observers removed. Each row is one measured condition.
`JOD_lower` and `JOD_upper` bound the 95% confidence interval. Rows with `scene = all` are scaled
from the comparisons pooled over scenes. 1 JOD means that 75% of observers prefer the better
condition, and 2 JOD means that 91% do.

Scores are relative to each study's reference condition (JOD = 0), which was scaled separately
for each peak luminance (direct view and OST-AR quality) or each additive-contrast condition
(OST-AR enhancement):

| Table | Columns | Reference |
|---|---|---|
| `direct_view.csv` | `scene, L_max, gamut, GMA, L_amb, MDC, JOD, JOD_lower, JOD_upper` | `EIZO`, `L_amb = 0`, `RGB-SC` |
| `ost_ar_quality.csv` | `scene, L_max, gamut, L_amb, background, MDC, JOD, JOD_lower, JOD_upper` | `P3`, `L_amb = 0.01`, `flat` |
| `ost_ar_enhancement.csv` | `c_add, L_amb, L_max, method, JOD, JOD_lower, JOD_upper` | `NoEnhancement` |
| `ost_ar_enhancement_by_*.csv` | `L_amb` or `c_add`, `method, JOD, JOD_lower, JOD_upper` | `NoEnhancement` |

- **Direct view:** gamuts `BT2020`, `EIZO`, `P3`, `BT709`; GMAs `RGB-SC`, `ICtCp-CHL`. `ICtCp-CHL` with
  `EIZO` at `L_amb = 0` is the GMA counterpart of the reference and was not shown, to avoid a
  second reference (Sec. 3.3). The other untested combinations are listed in App. D.3.
- **OST-AR quality:** RGB-SC only. At `L_amb = 0.01` both backgrounds look the same, so that level was
  shown only with the `flat` background (App. G). It applies to both backgrounds.
- **OST-AR enhancement:** pooled over the four scenes. The display peak is `L_max = (c_add - 1) L_amb`
  (Table 9).
- **`MDC`:** perceptual color volume, in millions of distinguishable colors (App. A.3), of the simulated
  display (gamut, `L_max`, `L_amb`, with a 0.001-nit black level). It is computed with
  `scripts/analysis/compute_mdcs.py`.

## Model checkpoints (`models/`)

The perceptual model predicts JOD from MDC: Q(V, L) = k1(L) V^k2(L) + k3(L) for the power form.
Parameters are fit per GMA at 200 nits (`SDR`) and 900 nits (`HDR`) and interpolated in
log luminance in between (Eqs. 31–32). Each JSON file holds the parameters (`[k1, k2, k3]`)
and the fit metrics. Fit them with `scripts/analysis/fit_models.py`, evaluate them with
`scripts/analysis/evaluate_models.py`, and predict a new display condition with
`scripts/predict_jod.py`.

## ColorVideoVDP scores (`cvvdp/`)

ColorVideoVDP is the baseline metric that the perceptual model is compared with in Sec. 3.4 (Fig. 7).
`direct_view.csv` (`scene, L_max, gamut, GMA, L_amb, CVVDP`) holds its scores for 630 direct-view stimuli:
all 648 stimuli except the 18 reference stimuli (one per scene and peak luminance). Each stimulus is compared
over its full length with the reference stimulus of the same scene and peak luminance (`EIZO`, `L_amb = 0`,
`RGB-SC`). We used ColorVideoVDP v0.5.7 with the model of the EIZO CG3145 display in `configs/cvvdp/`
(`eizo_cg3145`). A score of 10 means no visible difference from the reference, so `CVVDP - 10` is
comparable with the JOD tables. The scores were computed with `scripts/analysis/run_cvvdp.py`.

The display model describes the screen area that showed the stimuli, not the full panel. The EIZO CG3145 has a
native resolution of 4096 × 2160, but the 1080p stimuli were upsampled by 2 × 2 pixel repetition and shown
in a 3840 × 2160 (UHD) area of the screen. The model therefore uses the effective resolution of 1920 × 1080
and the diagonal of the UHD area, 29.7 inches.

`scripts/analysis/evaluate_models.py` compares ColorVideoVDP with the measured quality. For each condition,
the prediction `CVVDP - 10` is averaged over the 9 scenes and compared with the JOD scaled from all scenes
(`scene = all` in `jod/direct_view.csv`). The prediction errors are:

| Conditions | Number of conditions | RMSE (JOD) |
|---|---|---|
| RGB-SC with `BT709` and `P3`, as in Sec. 3.4 and Fig. 7 | 22 | 2.65 |
| All measured conditions, RGB-SC | 34 | 3.00 |
| All measured conditions, ICtCp-CHL | 34 | 3.04 |
| All measured conditions | 68 | 3.02 |

The paper reports the first RMSE as 2.64. The measured conditions are those in `jod/direct_view.csv`. They
exclude the reference condition and its ICtCp-CHL counterpart, which was not shown in the study and has
no JOD score, although it has a ColorVideoVDP score.
