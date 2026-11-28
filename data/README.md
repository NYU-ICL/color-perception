# Video data

HDR videos of the three user studies in
*Perceptual Color Experience on Conventional and AR Displays across Color Gamut and Ambient Luminance*
(SIGGRAPH Asia 2026): the 13 source videos and every intermediate and final stimulus derived from them.

## Download

Download `data.tar` (about 7.5 GB, 1003 videos) from
[OneDrive](https://1drv.ms/f/c/3a8968df8a027819/IgDhu_WGLCjzQr0v6uRmjdtoAZVmY0hNIdkga9UfYsXhacQ) into the
repository root. Then extract it, which fills this `data/` folder with the layout below, and verify the videos
against the checksums in `data/SHA256SUMS`:

```bash
tar -xf data.tar
cd data && shasum -a 256 -c --quiet SHA256SUMS    # or: sha256sum -c --quiet SHA256SUMS
```

The archive does not contain this README, which is part of the repository.

The 990 generated videos are the ones used in the studies. The released pipeline regenerates all of them from
`sources/` exactly: every regenerated video decodes to the same frames as the released one (see the
reproducibility notes in the [repository README](../README.md#reproducibility)).

```bash
python scripts/pipeline/generate_stimuli.py configs/direct_view.toml          # or ost_ar_quality.toml, ost_ar_enhancement.toml
python scripts/pipeline/generate_stimuli.py configs/direct_view.toml --dry-run  # list the outputs and what is missing
```

## Layout

```
data/
├── SHA256SUMS                         SHA-256 checksums of all videos
├── sources/                       13  {Scene}.mp4: 1000-nit references, the input of the pipeline
├── direct-view/                       direct-view study (Sec. 3.3)
│   ├── tone-mapped/               18  {Scene}_Lmax{200,900}.mp4
│   └── stimuli/                  648  {Scene}_Lmax{L_max}_{gamut}_Lamb{L_amb}_{GMA}.mp4
├── ost-ar-quality/                    OST-AR color-quality study (Sec. 4.1)
│   ├── mirrored/                   4  {Scene}.mp4
│   ├── tone-mapped/                8  {Scene}_Lmax{200,800}.mp4
│   ├── gamut-mapped/              16  {Scene}_Lmax{L_max}_{gamut}_RGB-SC.mp4
│   └── stimuli/                   16  same names as gamut-mapped/
└── ost-ar-enhancement/                OST-AR color-enhancement study (Sec. 4.2)
    ├── tone-mapped/               28  {Scene}_Lmax{L_max}.mp4
    ├── gamut-mapped/              28  {Scene}_Lmax{L_max}_BT709_RGB-SC.mp4
    ├── enhanced/                 112  {Scene}_Lmax{L_max}_P3_Lamb{L_amb}_{method}.mp4
    └── stimuli/                  112  same names as enhanced/
```

File names follow the paper's notation. `L_max` (display peak luminance) and `L_amb` (eye-reaching ambient
luminance) are in nits (cd/m²). Gamuts: `BT2020`, `EIZO` (the native gamut of the EIZO CG3145/CG3146 reference
display), `P3` (Display P3), and `BT709`. Gamut-mapping algorithms (GMAs): `RGB-SC` and `ICtCp-CHL`.
Enhancement methods: `NoEnhancement`, `RGB-CE`, `Schlick-CC`, and `ICtCp-CE`. `Lamb` appears only where ambient
light is part of the video.

## Studies

**Direct view** (9 scenes). Each source is tone-mapped to 200 and 900 nits (fixed tone curve, App. B). It is
then gamut-mapped with both GMAs (App. C), and the eye-reaching ambient light is added as D65 grey (Eq. 7).
The stimuli were shown on an EIZO CG3145 display. The gamut and ambient levels for each peak luminance are those
of App. D.3: at 200 nits, `EIZO`, `P3`, and `BT709` with `L_amb` ∈ {0, 1, 4, 16, 64}, plus `BT2020` at 64; at
900 nits, `L_amb` ∈ {0, 1, 4, 16, 64, 100}, with `BT2020` at 64 and 100. That gives 9 scenes × 2 GMAs × 36
conditions = 648 stimuli. The block-wise reference is `EIZO`, `L_amb = 0`, `RGB-SC`.

**OST-AR color quality** (4 scenes). The stimuli were shown on an optical see-through rig, where a beam splitter
reflects the display toward the viewer. The sources are mirrored left-right for the rig, tone-mapped to 200 and
800 nits (fixed tone curve), and gamut-mapped to `P3` and `BT709` with RGB-SC. For `stimuli/`, they are scaled by 1.25 to compensate
for the beam splitter's 80% reflectance. The ambient light (0.01, 5, 25, or 100 nits, with a flat or leaves
background) was physical light from a background display, so it is not part of the videos.

**OST-AR color enhancement** (4 scenes). The sources are tone-mapped with the content-adaptive tone curve (App. B)
to the peak luminance of each additive-contrast condition, L_max = (c_add − 1) L_amb ∈ {70, 110, 120, 280, 300,
440, 700} nits (Table 9). They are mirrored for the rig and gamut-mapped to `BT709` (the content gamut) with
RGB-SC. Each enhancement method then maps them to the `P3` display gamut (App. F). `stimuli/` holds the enhanced
content shown on the rig (scaled by 1.25, no ambient light). `enhanced/` holds the same content with the ambient
light added: a simulation of what the viewer sees.

## Scenes and sources

| Scene | Studies | Frames, FPS | Source |
|---|---|---|---|
| Showgirl | direct view, OST-AR quality | 300, 60 | HdM-HDR-2014 [1] (HdM Stuttgart) |
| Sol Levante 1 (`SolLevante1`) | direct view, OST-AR quality | 137, 24 | Sol Levante, [Netflix Open Content](https://opencontent.netflix.com/) (Netflix, Production I.G) |
| Sol Levante 2 (`SolLevante2`) | direct view | 82, 24 | Sol Levante, Netflix Open Content |
| Bunny | direct view | 127, 30 | ours (Blender) |
| Forest | direct view, OST-AR quality | 300, 59.94 | AVT-VQDB-UHD-2-HDR [2] (TU Ilmenau) |
| Particles | direct view | 150, 30 | ours (Blender) |
| Knitting | direct view | 300, 59.94 | AVT-VQDB-UHD-2-HDR [2] (TU Ilmenau) |
| Werewolf | direct view | 210, 30 | ours (Blender) |
| Surface | direct view, OST-AR quality | 149, 30 | ours (Blender) |
| Fruits | OST-AR enhancement | 150, 25 | ["People Getting Sliced Watermelon"](https://www.pexels.com/video/people-getting-sliced-watermelon-8529656/) by KoolShooters, Pexels |
| Drawing | OST-AR enhancement | 300, 59.94 | AVT-VQDB-UHD-2-HDR [2] (TU Ilmenau) |
| Sol Levante 3 (`SolLevante3`) | OST-AR enhancement | 80, 24 | Sol Levante, Netflix Open Content |
| Cosmos Laundromat (`CosmosLaundromat`) | OST-AR enhancement | 96, 24 | Cosmos Laundromat (Blender Animation Studio), Netflix Open Content |

The sources are short clips from these videos, color graded by us to 1000-nit BT.2020 PQ references. Bunny,
Particles, Werewolf, and Surface were created for this project by Maurizio Nitti (Reality Labs, Meta).

Some videos in this dataset are derived from third-party content. If you use them, cite the original sources
and comply with their licenses, which apply in addition to ours:

1. HdM-HDR-2014: J. Froehlich, S. Grandinetti, B. Eberhardt, S. Walter, A. Schilling, and H. Brendel.
   "Creating Cinematic Wide Gamut HDR-Video for the Evaluation of Tone Mapping Operators and HDR-Displays."
   *Proc. SPIE 9023, Digital Photography X*, 2014. https://www.hdm-stuttgart.de/vmlab/hdm-hdr-2014/
   Academic and educational use is free; see the dataset page for its terms.
2. AVT-VQDB-UHD-2-HDR: D. Keller, T. Goebel, V. Siebenkees, J. Prenzel, and A. Raake.
   "AVT-VQDB-UHD-2-HDR: An Open 8K HDR Source Dataset for Video Quality Research." *QoMEX*, 2024.
   https://github.com/Telecommunication-Telemedia-Assessment/AVT-VQDB-UHD-2-HDR
   Licensed under CC BY-NC 4.0.
3. Netflix Open Content (Sol Levante, Cosmos Laundromat) is licensed under CC BY 4.0. Cosmos Laundromat is an
   open movie by Blender Animation Studio.
4. Pexels content is used under the [Pexels license](https://www.pexels.com/license/).

## Video format

All videos are HEVC (x265, Main 4:4:4 10, `yuv444p10le`, CRF 10) in MP4 files. They are encoded as BT.2020
primaries with the SMPTE ST 2084 (PQ) transfer function, in absolute luminance, with HDR10 static metadata (Display P3
mastering display, 1000 nits). The pipeline reads them with ffmpeg as linear BT.2020 RGB in nits
(`colorperception.io.HDRVideoReader`). Many players and hardware decoders do not support 4:4:4 HEVC; ffmpeg-based
players (e.g. mpv) do. The videos are stimuli for a calibrated HDR display: on other displays they are not shown at
the intended luminance and gamut.

All videos under `ost-ar-quality/` and `ost-ar-enhancement/` are mirrored left-right for the OST-AR rig, so they
appear correctly through its beam splitter. The `sources/` videos are in normal viewing orientation.

## License

Our videos are released under [CC BY-NC 4.0](../LICENSE), like the code. The third-party content above is also
subject to its original licenses.
