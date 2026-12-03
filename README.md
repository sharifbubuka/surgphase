<div align="center">

# SurgPhase

**Surgical phase recognition with surgical vision-language and video foundation models**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

</div>

## Overview

SurgPhase benchmarks pretrained surgical foundation models for frame-level phase recognition:

- **Zero-shot** classification from text prompts (vision-language models only).
- **Frame heads** (linear / MLP) and a causal **MS-TCN sequence head** trained on frozen embeddings.
- **Temporal decoding** (online only): trailing moving average, moving median, exponential moving average and HMM forward filtering, followed by decision rules: a dwell time, forward-only, **strict phase order**, and holding the phase during camera interruptions detected from text prompts.
- **Evaluation** with leave-one-surgery-out on the train split and a held-back test split: accuracy, macro F1, Jaccard, edit score, segmental F1@{10, 25, 50}, and timeline stability (false switches per hour, boundary delay, missed boundaries).
- **Decoder ladder**: saved predictions are rescored with each decoding step, without re-encoding or retraining.
- **Demo** of online recognition in the browser: the final system decodes the video live, one frame per second, on a test surgery or an uploaded video.

## Results

14 TEP surgeries: 12 for leave-one-surgery-out evaluation, 2 test surgeries (pat01, pat13) scored once at the end.

| System | Macro F1 | Notes |
|---|---|---|
| Nearest-neighbour lookup on frozen embeddings | 0.43–0.60 | no training (leave-one-out) |
| Zero-shot, best model (SurgCLIP, narrative prompts) | 0.41 | leave-one-out; flickers hundreds of times per surgery |
| Best trained head per encoder | 0.62–0.66 | leave-one-out, before temporal decoding |
| SurgCLIP + temporal CNN + strict order (5 s dwell, hold) | 0.64 | leave-one-out; ~3 false switches per hour, edit score 0.90 |
| Same system on the test surgeries | **0.76** | accuracy 0.80, phase order exactly right in both, transitions ~25 s late |

The full analysis is in `notebooks/`.

## Models

| Model | Type | Frames per clip | Source |
|---|---|---|---|
| SurgVLP | Vision-language | 1 | [CAMMA-public/SurgVLP](https://github.com/CAMMA-public/SurgVLP) |
| HecVL | Vision-language | 1 | [CAMMA-public/SurgVLP](https://github.com/CAMMA-public/SurgVLP) |
| PeskaVLP | Vision-language | 1 | [CAMMA-public/SurgVLP](https://github.com/CAMMA-public/SurgVLP) |
| SurgCLIP | Vision-language | 16 | `surgclip` package |
| SurgMotion-300M | Video encoder | 64 | [CAIR-HKISI/SurgMotion](https://huggingface.co/CAIR-HKISI/SurgMotion) |

SurgCLIP and SurgMotion weights download automatically. SurgVLP-family weights can be placed at `assets/models/weights/<model>.pth`.

## Installation

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) and a CUDA GPU (recommended).

```sh
git clone https://github.com/sharifbubuka/surgphase.git
cd surgphase
uv sync                    # installs the dev, notebook and demo groups
```

## Data

Videos, frames and annotations are not distributed. Use this layout:

```
assets/
├── videos/<surgery>.mp4
├── frames/<surgery>/fps1/frame_000000.png         # created by sample-frames
├── annotations/default/<surgery>.json             # phase intervals and camera interruptions per surgery
├── annotations/default/annotated_frames.csv       # created by annotate-frames
├── phases/default.json                            # the five phases and their order
├── prompts/default.json                           # zero-shot prompts per phase (narrative and descriptive)
├── prompts/interruption.json                      # prompts for detecting camera interruptions
└── uploads/                                       # videos uploaded through the demo (created on first upload)
```

The videos show laparoscopic totally extraperitoneal (TEP) inguinal hernia repair, annotated in five phases that always occur in this order: preperitoneal access, space dissection, sac reduction, mesh placement and desufflation. **Camera interruptions** (the camera outside the body, inside a port, or pressed against tissue) are annotated separately in each surgery's JSON under `interruptions`; the phase carries on through them, so they are used for evaluation and for the hold rule, never as a phase. Everything runs at 1 fps, and every decoder is online (it only uses the current and earlier frames).

## Usage

All entry points are [poe](https://poethepoet.natn.io/) tasks defined in `poe_tasks.toml`. Pass `--help` to any task to list its options.

**1. Sample frames**

```sh
uv run poe sample-frames --video assets/videos/pat01.mp4 assets/videos/pat03.mp4 assets/videos/pat04.mp4 \
  --output assets/frames --fps 1
```

**2. Annotate frames**

```sh
uv run poe annotate-frames --surgery-id pat01 pat03 pat13 --annotation-id default \
  --frames-dir assets/frames/pat01/fps1 assets/frames/pat03/fps1 assets/frames/pat13/fps1 --fps 1 \
  --annotations assets/annotations/default/pat01.json assets/annotations/default/pat03.json assets/annotations/default/pat13.json \
  --test-surgeries pat01 pat13 --output assets/annotations/default/annotated_frames.csv
```

`--test-surgeries` marks surgeries as the `test` split in the CSV's `split` column. Test surgeries are never used for training or configuration selection.

**3. Encode frames** (cached in `results/embeddings/`)

```sh
uv run poe encode-frames --annotations assets/annotations/default/annotated_frames.csv \
  --fps 1 --models SurgVLP SurgCLIP SurgMotion300M --preprocessor letterbox
```

**4. Evaluate on the train split** (leave-one-surgery-out, every online decoding)

```sh
uv run poe evaluate --annotations assets/annotations/default/annotated_frames.csv --fps 1 \
  --models HecVL SurgVLP PeskaVLP SurgCLIP SurgMotion300M --sources frame_head sequence_head \
  --head-types linear simple --class-weights --seeds 1 2 3 --sequence-stages 3 --sequence-layers 8 \
  --preprocessor letterbox --output-dir results/evaluation/heads
uv run poe evaluate --annotations assets/annotations/default/annotated_frames.csv --fps 1 \
  --models HecVL SurgVLP PeskaVLP SurgCLIP --sources zeroshot --preprocessor letterbox \
  --output-dir results/evaluation/zeroshot
```

Head training needs at least three train-split surgeries.

**5. Final test** (each model's best configuration from step 4, trained once on the train split and scored once on the test split)

```sh
uv run poe evaluate --annotations assets/annotations/default/annotated_frames.csv --protocol test \
  --selection results/evaluation/heads/metrics.csv results/evaluation/zeroshot/metrics.csv --fps 1 \
  --models HecVL SurgVLP PeskaVLP SurgCLIP SurgMotion300M --sources zeroshot frame_head sequence_head \
  --head-types linear simple --class-weights --seeds 1 2 3 --sequence-stages 3 --sequence-layers 8 \
  --preprocessor letterbox --output-dir results/evaluation/test
```

This saves the trained heads under `results/models/` and names the best one (ranked on the train split by macro F1, with plain smoothing) in `results/models/demo.json`.

**6. Rescore with the decoder ladder** (no re-encoding or retraining)

```sh
uv run poe rescore --loso-dir results/evaluation/heads --test-dir results/evaluation/test \
  --models HecVL SurgVLP PeskaVLP SurgCLIP SurgMotion300M --fps 1 --output-dir results/evaluation/ladder/heads
```

This rescores the saved per-frame predictions with each decoding step: best smoothing, left-to-right HMM, dwell, hold during detected camera interruptions, forward-only, and strict phase order. Every setting (smoothing window, dwell time, detector threshold) is chosen on the leave-one-out surgeries only, then applied to the test surgeries. Pass `--no-detector` to skip the interruption detector and the hold step.

**7. Demo** (online recognition in the browser)

```sh
pnpm -C frontend install && pnpm -C frontend build
uv run poe demo                    # http://127.0.0.1:8010
```

The task runs the final system: SurgCLIP with the temporal CNN head, strict phase order, a 5 s dwell and the hold during camera interruptions. Extra options are appended, e.g. `uv run poe demo --port 8011`; running `python scripts/demo.py` without options serves the recognizer named in `results/models/demo.json` instead.

The demo plays a test surgery, or a video uploaded in the page (`.mp4` as H.264, `.webm` as VP8, VP9 or AV1), as if it were recorded live. The server decodes the frame for each second from the video file only when playback reaches it, never the pre-sampled frames, so forward seeking is disabled during recognition. The test surgeries need their videos in `assets/videos/`. Uploaded videos have no ground truth and can be deleted again.

See `frontend/README.md` for frontend development.

**Train a single head**

```sh
uv run poe train-head --model SurgVLP --annotations assets/annotations/default/annotated_frames.csv \
  --fps 1 --train-surgeries pat03 pat05 --val-surgeries pat04 \
  --head-type simple --class-weights --output-dir results/finetuning
```

**Load a model with a trained head**

```sh
uv run poe load-model --model SurgVLP --head results/finetuning/SurgVLP_native_default_fps1_simple_head.pt
```

**Analyse results** in `notebooks/`, six chapters read in order: data, embeddings, zero-shot, trained heads, temporal decoding (stability metrics, decoder ladder, camera interruptions, strict phase order) and the final test. Chapter 5 reads `results/evaluation/ladder/`, written by `uv run poe rescore`.

## Project structure

```
├── scripts/            # entry points run by poe tasks
├── notebooks/          # analysis of outputs in results/
├── frontend/           # demo UI (Vite, React, Tailwind, shadcn/ui)
└── src/surgphase/
    ├── config/         # global constants and paths
    ├── data/           # annotations, train/test split, phases and prompts
    ├── models/         # model loader, adapters, preprocessors
    ├── inference/      # encoding, embedding cache, online recognizer
    ├── zeroshot/       # text-prompt classifier
    ├── finetuning/     # frame heads, causal TCN head, training
    ├── temporal/       # online smoothing, HMM filter, dwell / strict-order rules, interruption hold
    ├── eval/           # metrics (incl. timeline stability), leave-one-surgery-out folds, predictions
    ├── demo/           # FastAPI backend for the demo: live video sampling, uploads
    └── viz/            # timelines and confusion matrices
```

## Citation

If you use this code, please cite the models it builds on:

```bibtex
@article{yuan2025surgvlp,
  title   = {Learning Multi-modal Representations by Watching Hundreds of Surgical Video Lectures},
  author  = {Yuan, Kun and Srivastav, Vinkle and Yu, Tong and Lavanchy, Joel L. and Marescaux, Jacques and Mascagni, Pietro and Navab, Nassir and Padoy, Nicolas},
  journal = {Medical Image Analysis},
  year    = {2025}
}

@inproceedings{yuan2024hecvl,
  title     = {HecVL: Hierarchical Video-Language Pretraining for Zero-shot Surgical Phase Recognition},
  author    = {Yuan, Kun and Srivastav, Vinkle and Navab, Nassir and Padoy, Nicolas},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  year      = {2024}
}

@inproceedings{yuan2024peskavlp,
  title     = {Procedure-Aware Surgical Video-language Pretraining with Hierarchical Knowledge Augmentation},
  author    = {Yuan, Kun and Navab, Nassir and Padoy, Nicolas},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}

@inproceedings{farha2019mstcn,
  title     = {MS-TCN: Multi-Stage Temporal Convolutional Network for Action Segmentation},
  author    = {Farha, Yazan Abu and Gall, Juergen},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2019}
}

@inproceedings{alsentzer2019clinicalbert,
  title     = {Publicly Available Clinical BERT Embeddings},
  author    = {Alsentzer, Emily and Murphy, John and Boag, William and Weng, Wei-Hung and Jindi, Di and Naumann, Tristan and McDermott, Matthew},
  booktitle = {Proceedings of the 2nd Clinical Natural Language Processing Workshop},
  year      = {2019}
}
```

For SurgCLIP and SurgMotion, use the citations given in their repositories.

## Acknowledgements

Built on [SurgVLP](https://github.com/CAMMA-public/SurgVLP), SurgCLIP, [SurgMotion](https://huggingface.co/CAIR-HKISI/SurgMotion) and [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT).
