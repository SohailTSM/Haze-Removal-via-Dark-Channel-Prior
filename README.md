# Haze Removal via Dark Channel Prior, with a Temporally Consistent Video Extension

CS7.404 Digital Image Processing project. It implements single-image Dark Channel Prior (DCP)
dehazing from first principles, compares two transmission-refinement methods (soft matting
and guided filtering), and extends DCP to video with four temporal-regularization variants
(V0–V3). See [Proposal.pdf](Proposal.pdf) for the motivation and [PLAN.md](PLAN.md) for the
implementation plan and the design decisions the proposal left open.

## How the method works

Hazy image formation: `I(x) = J(x) t(x) + A (1 − t(x))`. Each step below recovers one term,
and each one lives in its own small module.

| Step | Equation | Module |
|---|---|---|
| Dark channel | `I_dark(x) = min over patch, min over colour` | [dcp/dark_channel.py](dcp/dark_channel.py), using the O(N) min filter in [dcp/min_filter.py](dcp/min_filter.py) |
| Atmospheric light A | brightest pixel among the top 0.1 % of the dark channel | [dcp/atmosphere.py](dcp/atmosphere.py) |
| Raw transmission t̃ | `1 − ω · dark_channel(I / A)` | [dcp/transmission.py](dcp/transmission.py) |
| Refinement (option 1) | soft matting: solve `(L + λU) t = λ t̃` | [dcp/soft_matting.py](dcp/soft_matting.py) |
| Refinement (option 2) | guided filter `t ≈ aG + b`, and its subsampled fast variant | [dcp/guided_filter.py](dcp/guided_filter.py), [dcp/box_filter.py](dcp/box_filter.py) |
| Recovery | `J = (I − A) / max(t, t0) + A` | [dcp/recover.py](dcp/recover.py) |

[dcp/pipeline.py](dcp/pipeline.py) chains these steps and returns every intermediate result
(dark channel, A, raw and refined t, J, depth).

For video, [dcpvid/temporal.py](dcpvid/temporal.py) runs the same steps on each frame and
carries A and t over from the previous frame:

| Variant | Temporal handling |
|---|---|
| V0 | none (per-frame DCP) |
| V1 | exponential moving average (EMA) on A: `A_k = α A_{k−1} + (1 − α) Â_k` |
| V2 | V1 + EMA on t, without motion compensation |
| V3 | V1 + EMA on t after warping it with optical flow; pixels where the flow is unreliable keep the per-frame estimate |

Optical flow, warping and the occlusion mask are in [dcpvid/flow.py](dcpvid/flow.py).

**Known failure mode and mitigation.** Sky and white surfaces are bright in every colour
channel, so DCP mistakes them for dense haze and over-corrects them.
[dcp/sky.py](dcp/sky.py) detects these regions (`min_c I^c / A^c >= threshold`) and can raise
the transmission floor `t0` inside them only. The mitigation is off by default; turn it on with
`sky_mitigation.enabled` in [configs/default.yaml](configs/default.yaml).

## Repository layout

```
dcp/        single-image pipeline (one module per step, see table above)
dcpvid/     video extension: flow.py, temporal.py (V0–V3), diagnose.py (flicker sources)
eval/       datasets, metrics and runners (bench_sots, timing, bench_revide, sky_analysis)
configs/    default.yaml (all parameters), video.yaml, ablation YAMLs
scripts/    dehaze.py (one image), make_demo.py (videos, maps), make_figures.py, run_all.py
tests/      pytest suite (runs on CPU and, if available, GPU)
data/       datasets (git-ignored, see below)
results/    benchmark outputs, figures, summary tables and demo videos
report/     mid_report.tex (Report 1, single image) and final_report.tex, with their figures
presentation/  final presentation (.pptx and .pdf), build_deck.py, slide images, online-deck source
```

## Setup

```
pip install -r requirements.txt
```

Every pipeline stage runs on PyTorch tensors, which serve purely as a GPU array library;
there is no neural network. Install a CUDA build of PyTorch to use an NVIDIA GPU. The
`device` key in [configs/default.yaml](configs/default.yaml) takes `auto` (GPU if available),
`cuda` or `cpu`, and both devices give the same results.

### Data

Both datasets go in `data/`. The folder is git-ignored.

```
data/SOTS/{indoor,outdoor}/{hazy,gt}/...                 RESIDE SOTS (500 + 500 images)
data/REVIDE/{Train,Test}/{hazy,gt}/<sequence>/00000.JPG  REVIDE indoor video
```

- **SOTS:** the official RESIDE Dropbox link is dead. A mirror is `SOTS.zip` from the Hugging
  Face dataset `desonglll/reside-SOTS`.
- **REVIDE:** from the Google Drive link in the `BookerDeWitt/REVIDE_Dataset` GitHub repository.
- **Both datasets** are also in this Google Drive folder: [DIP_data](https://drive.google.com/drive/folders/1R891gzap0dW_pd3wntYZEsm0eVhREk-E?usp=sharing)

## Running

| What | Command |
|---|---|
| Tests | `python -m pytest -q` |
| Dehaze one image and save every intermediate map | `python scripts/dehaze.py path/to/image.png --out results/demo` |
| Reproduce everything | `python scripts/run_all.py` (add `--quick` for a short end-to-end check) |
| Figures and summary tables | `python scripts/make_figures.py` (writes `results/<phase>/summary.md`) |
| Presentation | `python presentation/build_deck.py` (PDF export: see [presentation/README.md](presentation/README.md)) |
| Reports | compile `report/mid_report.tex` and `report/final_report.tex` with pdflatex (run twice) |

To run a single experiment, see the commands in each runner's docstring:
[eval/bench_sots.py](eval/bench_sots.py), [eval/timing.py](eval/timing.py),
[eval/bench_revide.py](eval/bench_revide.py), [eval/video_fps.py](eval/video_fps.py),
[dcpvid/diagnose.py](dcpvid/diagnose.py),
[eval/sky_analysis.py](eval/sky_analysis.py) and [scripts/make_demo.py](scripts/make_demo.py).

| Phase | Results |
|---|---|
| 2: single image on SOTS (benchmark, ablation, refinement methods, runtime) | `results/phase2/summary.md` |
| 3: temporal variants and flicker diagnosis on REVIDE | `results/phase3/summary.md` |
| 4: failure analysis, mitigation, demo videos | `results/phase4/summary.md`, `results/phase4/demo/` |

**Measure runtimes and FPS on AC power.** On battery the laptop CPU is throttled to about half
speed, and the timings become unreliable.

## Metrics

- **Single image:** PSNR, SSIM and CIEDE2000 from scikit-image ([eval/metrics.py](eval/metrics.py)).
- **Video:** per-frame PSNR and SSIM, plus two temporal-consistency metrics defined in
  [eval/temporal_metrics.py](eval/temporal_metrics.py):
  - **Normalized flicker index:** the mean frame-to-frame change after motion compensation,
    divided by the same quantity for the clean video. 1.0 means as stable as the clean video.
  - **ROI variance:** how much the mean intensity of the most static region changes over time,
    reported as a standard deviation in grey levels.
