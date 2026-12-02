# SurgPhase: Progress Report

**Surgical phase recognition in TAPP inguinal hernia repair with surgical vision-language and video foundation models**

Status as of 19 November 2026 (branch `refactor/dtos`, 34 commits since 17 Nov 2026)

---

## Contents

1. [Executive summary](#1-executive-summary)
2. [Task and dataset](#2-task-and-dataset)
3. [What has been built](#3-what-has-been-built)
4. [Models](#4-models)
5. [Experimental protocol](#5-experimental-protocol)
6. [Results I: data analysis](#6-results-i-data-analysis-notebook-1)
7. [Results II: frozen embedding analysis](#7-results-ii-frozen-embedding-analysis-notebook-2)
8. [Results III: zero-shot recognition](#8-results-iii-zero-shot-recognition-notebook-3)
9. [Results IV: trained heads on frozen embeddings](#9-results-iv-trained-heads-on-frozen-embeddings)
10. [Variations explored](#10-variations-explored-at-a-glance)
11. [Key findings](#11-key-findings)
12. [Deployment recommendation](#12-deployment-recommendation)
13. [Caveats and limitations](#13-caveats-and-limitations)
14. [Status and next steps](#14-status-and-next-steps)
15. [Suggested slide outline](#15-suggested-slide-outline)
16. [Appendix: reproducing the results, figure index](#16-appendix)

All figures are in `report_figures/`. Figures in `report_figures/<notebook>/cellNN_k.png` are taken directly from the executed notebooks (cell `NN`, `k`-th image output). The three figures at the top level of `report_figures/` were generated for this report from the stored prediction files of the earlier baseline head run (§9.1). Notebooks 2 and 4 were (re)executed on 19 Nov after all embeddings and head runs had finished.

---

## 1. Executive summary

- **Goal:** recognise the surgical phase of every frame in laparoscopic TAPP hernia-repair videos using pretrained surgical foundation models, either **zero-shot** from text prompts or with **small heads trained on frozen embeddings**.
- **Data:** 7 annotated surgeries (pat01–pat07; pat08 was dropped), 4.2 h of video in total (13 to 68 min each). There are 7 phases (P0–P6), sampled at 1 and 15 fps, giving 241,726 annotated frame rows.
- **Models:** 5 encoders. HecVL, SurgVLP and PeskaVLP are single-frame ResNet-50 + BioClinicalBERT models. SurgCLIP is a 16-frame video-language model. SurgMotion-300M is a 64-frame video encoder with no text tower.
- **Pipeline:** a reproducible codebase covering frame sampling, annotation, an encoding cache, zero-shot classification, frame and sequence heads, 6 temporal decoders, 11 metrics, leave-one-surgery-out (LOSO) evaluation, seed ensembles and phase merge schemes. It also includes 4 analysis notebooks.
- **Zero-shot is weak.** On the 7 ground-truth phases the best macro F1 is about 0.18 (PeskaVLP and SurgCLIP), against 0.10 for a majority-class baseline. Accuracy never beats always predicting the majority phase (0.43). Predictions collapse onto 1–2 phases and are badly over-confident (ECE 0.6–0.85).
- **Merging visually indistinguishable phases helps zero-shot.** Merging P5 (mesh deployment) and P6 (flap closure) raises SurgVLP's held-out decoded macro F1 from 0.10 to 0.32. Merging more phases (P3+P4, P2+P3+P4) helps SurgCLIP most (0.35 on 4 classes). However, merges also raise the majority baseline (0.28 on 4 classes).
- **Trained heads clearly beat zero-shot.** On the 7 ground-truth phases, a causal multi-stage TCN head (3-seed ensemble, configuration chosen held-out) reaches **0.53 macro F1 with HecVL** and 0.38–0.47 with the other encoders. Zero-shot gets 0.10–0.18 on the same phases, so the gain is +0.27 to +0.40. Accuracy rises to 0.61 (majority baseline 0.43) and macro IoU to 0.42, which is about 6× the majority baseline (0.07) and 3× the best zero-shot (0.14). Macro F1 and IoU only exceed 0.60 with merged phases (4 classes: F1 0.74, IoU 0.68, accuracy 0.87).
- **Merging P5+P6 helps zero-shot but not trained heads.** Trained heads already separate P5 and P6 (F1 0.53–0.76 for both phases, except SurgMotion), so the merge slightly *lowers* their macro F1 (HecVL 0.53 → 0.47). The dissection merges raise head F1 to 0.57–0.60 (5 classes) and up to **0.74** (4 classes, SurgVLP), but the majority baseline also rises.
- **The temporal model matters more than the encoder.** Linear and MLP frame heads perform about the same. The TCN adds +0.06 to +0.27 macro F1 and raises the edit score from about 0.01 to 0.2–0.75. Post-hoc smoothing gives frame heads about +0.04–0.07 but *hurts* the TCN (−0.02 to −0.09), and the HMM filter hurts every head.
- **Recommended for live use: HecVL + causal TCN (3-seed ensemble) + 31 s causal EMA at 1 fps** (§12). It keeps F1 at 0.50 and accuracy at 0.60, and cuts false phase switches from 35 to 7 per surgery (5 true), with an edit score of 0.76 and a median detection delay of about 15 s.
- **The embeddings carry more surgery identity than phase identity.** Silhouette scores by phase are about 0 or below for every model, while scores by surgery are positive for the video models, with SurgMotion highest (0.21). Mesh phases (P5/P6) and P0/P1 have nearly identical centroids for all encoders.

---

## 2. Task and dataset

### 2.1 Procedure and phase taxonomy

Procedure: *Transabdominal preperitoneal (TAPP) laparoscopic inguinal hernia repair.* The phase group is defined in `assets/phases/default.json`:

| ID | Phase | Notes |
|---|---|---|
| P0 | No surgical activity | camera out, fogged lens, instrument exchange |
| P1 | Preparation | overview of the groin, intact peritoneum |
| P2 | Peritoneal flap incision | cautery hook opens the peritoneum |
| P3 | Peritoneal flap dissection | preperitoneal space, Retzius/Bogros |
| P4 | Hernia dissection | sac reduction, parietalisation of the cord |
| P5 | Mesh deployment | introduction, unrolling and tacking of the mesh |
| P6 | Peritoneal flap closure | flap brought back over the mesh and tacked |

### 2.2 Dataset summary (`notebooks/1__data_analysis.ipynb`, cell 6)

| Surgery | Labelled min | Frames @1 fps | Frames @15 fps |
|---|---|---|---|
| pat01 | 16.0 | 962 | 14,434 |
| pat02 | 13.0 | 781 | 11,718 |
| pat03 | 30.6 | 1,839 | 27,587 |
| pat04 | 28.0 | 1,681 | 25,218 |
| pat05 | 58.4 | 3,502 | 52,534 |
| pat06 | 68.0 | 4,080 | 61,198 |
| pat07 | 37.7 | 2,262 | 33,930 |
| **Total** | **251.7** | **15,107** | **226,619** |

- In total there are 241,726 annotated frame rows and 43 phase segments at 1 fps.
- pat08 was removed from `PATIENTS` (commit `chore(config): drop pat08 from patients`), and the analyses were rerun on seven surgeries.
- Embeddings are computed at **1 and 15 fps**.

---

## 3. What has been built

### 3.1 Code base (`src/surgphase`, about 3.8k lines of library and script code)

| Area | What it does |
|---|---|
| `config/` | Every global constant (FPS, PATIENTS, MODELS, MERGE_SCHEMES, prompt styles, temperature 0.01, smoothing windows 31/61/121 s, HMM pseudocount) |
| `data/` | Annotated-frame CSV schema (`AnnotatedFrame`); one phase group with **merge tuples** (`--merge P5+P6`); prompts file keyed by phase id; `EncodingSpec` (model, preprocessor, clip length/stride), which keys the embedding cache and prediction files |
| `models/` | Common interface plus adapters for SurgVLP/HecVL/PeskaVLP, SurgCLIP and SurgMotion. Preprocessors are `native` (the model's own) and `letterbox` (aspect-preserving pad to a square) |
| `inference/` | Causal clip encoding (each frame is encoded with its *preceding* `clip_length-1` frames), an on-disk embedding cache, and a shared letterboxed-frame cache reused across encoders |
| `zeroshot/` | Text-prompt classifier: the normalised mean of the prompt embeddings per phase, a cosine similarity / temperature, then softmax. Merged phases pool their members' prompts |
| `finetuning/` | Frame heads (`linear`; `simple` = 1 hidden layer of 256 with dropout 0.1; `robust`), a **causal multi-stage TCN** sequence head (MS-TCN style, dilated residual layers), the trainer and split builders |
| `temporal/` | Moving average, moving median, EMA (causal or centred), **HMM forward filter** (online) and **Viterbi** (offline); HMMs are fitted leave-one-out on the training labels |
| `eval/` | 11 metrics (accuracy, macro F1, macro IoU (Jaccard), precision, recall, transition error, temporal stability, edit score, segmental F1@10/25/50), LOSO splits, per-frame prediction files |
| `viz/` | Timelines and confusion matrices with a shared palette |

### 3.2 Entry points (`poe_tasks.toml`)

`sample-frames`, `annotate-frames`, `encode-frames`, `train-head`, `load-model` and `evaluate`. `evaluate` runs every source (zero-shot, frame head, sequence head) × every decoding, and writes `metrics.csv`, `run.json` and per-frame probability files.

### 3.3 Timeline of work (from git history)

| Date | Milestone |
|---|---|
| 17 Nov | Initial pipeline. Refactors: central CSV schema (`AnnotatedFrame`), `EncodingSpec`, typed splits/results, named segments, metrics rows from records |
| 18 Nov | Single phase group with merge tuples plus a separate prompts file. Merged phases pool all members' prompts (fix). Shared letterboxed-frame cache. Open-ended final phase interval (fix). pat08 dropped. Notebook 1 (data) and notebook 2 (embeddings) on 7 surgeries. Notebook 3 (zero-shot) |
| 19 Nov | Fix: skip unlabelled frames when fitting the HMM. `MERGE_SCHEMES` in config. **Seed ensembles** of head predictions. Zero-shot notebook compares merge schemes. Notebook 4 (trained heads) written. Head runs on all four schemes (00:21–02:26). SurgMotion encoding completed at 1 and 15 fps. Notebooks 2 and 4 executed on the complete results |

---

## 4. Models

| Model | Type | Backbone | Frames per clip | Embedding dim | Text tower | Clip span @1 fps / @15 fps |
|---|---|---|---|---|---|---|
| HecVL | Vision-language | ResNet-50 + BioClinicalBERT | 1 | 768 | yes | 1 s / 1/15 s |
| SurgVLP | Vision-language | ResNet-50 + BioClinicalBERT | 1 | 768 | yes | 1 s / 1/15 s |
| PeskaVLP | Vision-language | ResNet-50 + BioClinicalBERT | 1 | 768 | yes | 1 s / 1/15 s |
| SurgCLIP | Video-language | SurgCLIP-B | 16 | 768 | yes | 16 s / about 1.1 s |
| SurgMotion-300M | Video encoder (ViT-L, tubelet 2, RoPE) | ViT-L | 64 | 1024 | **no** (no zero-shot) | 64 s / about 4.3 s |

All runs so far use the `letterbox` preprocessor and clip stride 1. Clips are **causal**: frame *t* is encoded together with frames *t-L+1 … t* (indices are clamped at the start of the video). This keeps every method usable online.

---

## 5. Experimental protocol

- **Leave-one-surgery-out (LOSO):** 7 folds. For each test surgery, the *next* surgery in the list is used for validation (early stopping / model selection) and the remaining 5 are used for training.
- **Metrics:** computed per held-out surgery on labelled frames only, then averaged over surgeries. The headline metric is **macro F1**. Segment-level quality is measured with the **edit score** and **F1@{10,25,50}**.
- **Baselines:** a *majority* baseline (the most frequent phase in the other surgeries, which is always P4) and a *uniform random* baseline.
- **Held-out configuration selection:** when a table says "held-out", the prompt variant, head and decoding were chosen per test surgery using the *other* surgeries. The "best" columns (highest mean over all surgeries) are optimistic and are labelled as such.
- **Temporal decodings:** none; moving average, moving median and EMA at 31/61/121 s windows (causal, plus centred variants for the zero-shot runs); HMM filter; HMM Viterbi (offline; zero-shot only). That gives 18 decodings for zero-shot and 14 for heads.
- **Head training:** AdamW (lr 1e-3; 5e-4 for the TCN), cosine schedule, up to 100 epochs, early stopping on validation macro F1 (patience 15), and balanced class weights. The TCN loss adds the MS-TCN truncated-MSE smoothing term (weight 0.15).
- **Merge schemes (`MERGE_SCHEMES`):**

| Scheme | Classes | Merged |
|---|---|---|
| `none` (ground truth) | 7 | — |
| `P5+P6` | 6 | mesh deployment + flap closure |
| `P3+P4_P5+P6` | 5 | + flap dissection + hernia dissection |
| `P2+P3+P4_P5+P6` | 4 | + flap incision (all dissection) |

---

## 6. Results I: data analysis (notebook 1)

### 6.1 Surgery length varies five-fold

![Video length per surgery](report_figures/1__data_analysis/cell08_0.png)

*Cell 8.* Videos range from **13.0 to 68.0 min** (median 30.7 min). The longest is 5.2× the shortest, with a coefficient of variation of 57%. pat01 and pat02 are short, and pat05 and pat06 are long.

### 6.2 Ground-truth timelines

![Ground-truth phase timelines](report_figures/1__data_analysis/cell12_0.png)

*Cell 12.* Phase sequence per surgery.

### 6.3 Strong class imbalance

![Phase distribution](report_figures/1__data_analysis/cell14_0.png)

*Cell 14.* Share of labelled frames (%):

| | P0 | P1 | P2 | P3 | P4 | P5 | P6 |
|---|---|---|---|---|---|---|---|
| **All** | 2.0 | 2.9 | 11.2 | 21.1 | **42.4** | 15.9 | 4.4 |
| pat01 | 0.0 | 20.2 | 7.2 | 21.4 | 21.1 | 24.5 | 5.6 |
| pat02 | 0.0 | 10.6 | 8.3 | 4.5 | 53.4 | 15.4 | 7.8 |
| pat03 | 0.0 | 1.1 | 15.9 | 34.5 | 33.1 | 8.2 | 7.2 |
| pat04 | 5.4 | 4.2 | 1.2 | 14.1 | 64.2 | 7.7 | 3.1 |
| pat05 | 2.5 | 0.0 | 24.6 | 27.4 | 25.6 | 15.8 | 4.1 |
| pat06 | 2.9 | 1.8 | 3.3 | 20.0 | 47.7 | 22.0 | 2.4 |
| pat07 | 0.0 | 0.0 | 11.4 | 13.4 | 55.4 | 14.1 | 5.7 |

The largest phase (P4) is **21.7×** the smallest (P0). P0 is absent from 4 surgeries and P1 from 2 (pat05, pat07).

### 6.4 Phase durations

![Phase durations](report_figures/1__data_analysis/cell16_0.png)

*Cell 16.* The median durations are P4 15.0 min, P3 5.1 min, P5 3.9 min, P2 2.2 min, P6 1.6 min and P1 1.2 min. P2 is the most variable (CV 1.20) and P6 the most regular (CV 0.42).

### 6.5 Phase order is strictly canonical

*Cell 18.* Every surgery follows P1 → P2 → P3 → P4 → P5 → P6 with **0 backward transitions**. pat05 and pat07 skip P1. Each phase occurs as a single segment, except for P0, which interrupts at the start.

![Phase transitions](report_figures/1__data_analysis/cell20_0.png)

*Cell 20.* Segment-level transition counts. Apart from P0 (→P1 0.67, →P2 0.33), each phase moves to its successor with probability 1.0. This is the empirical prior behind the HMM decoders.

### 6.6 Segment lengths (used to choose smoothing windows)

![Segment lengths](report_figures/1__data_analysis/cell22_0.png)

*Cell 22.* The shortest segments are about 20 s (P1, P2), and the median segment lengths range from 74 s (P1) to 897 s (P4). This motivated smoothing windows of **31/61/121 s**: the largest window is still shorter than most segments.

### 6.7 Visual similarity of phases

![Sample frames per phase](report_figures/1__data_analysis/cell24_0.png)

*Cell 24.* The middle frame of the longest segment per surgery. P5 and P6 (mesh visible in both), and P2/P3/P4 (yellow preperitoneal fat, graspers), are hard to tell apart by eye. This is the motivation for the merge schemes.

### 6.8 LOSO fold distribution shift

![Held-out minus training phase share](report_figures/1__data_analysis/cell26_0.png)

*Cell 26.* The total-variation distance between each held-out surgery's phase distribution and its training set is 0.15–0.30, with pat01 the largest (0.296). Every test phase also appears in training.

---

## 7. Results II: frozen embedding analysis (notebook 2)

This notebook asks how much phase information the frozen embeddings carry before any training. It was rerun after encoding finished, so all 5 models cover all 7 surgeries at both 1 and 15 fps.

### 7.1 Embedding geometry

![Embedding statistics](report_figures/2__embeddings_analysis/cell09_0.png)

*Cell 9.*

| Model @1 fps | Dim | Mean pairwise cosine | PCs for 90% var | Participation ratio |
|---|---|---|---|---|
| HecVL | 768 | 0.794 | 23 | 11.1 |
| SurgVLP | 768 | 0.469 | 34 | 21.1 |
| PeskaVLP | 768 | 0.505 | 36 | 15.9 |
| SurgCLIP | 768 | 0.500 | 123 | 26.1 |
| SurgMotion300M | 1024 | **0.914** | 32 | 9.8 |

HecVL and SurgMotion are highly anisotropic (all frames lie in a narrow cone). SurgCLIP uses the most dimensions, with participation ratio 26 at 1 fps and 44 at 15 fps.

### 7.2 2D projections

![Projections at 1 fps](report_figures/2__embeddings_analysis/cell11_0.png)

*Cell 11, 1 fps (15 fps: `report_figures/2__embeddings_analysis/cell11_1.png`).* Columns show PCA by phase, t-SNE by phase and t-SNE by surgery. The single-frame VLPs form one cloud with a separable **P5/P6 (mesh) island**. SurgCLIP and SurgMotion form **continuous trajectories that group by surgery**, an effect of temporal context.

### 7.3 Do embeddings cluster by phase or by surgery?

![Silhouette by phase vs surgery](report_figures/2__embeddings_analysis/cell13_0.png)

*Cell 13.* Silhouette scores (cosine):

| Model @1 fps | By phase | By surgery |
|---|---|---|
| HecVL | -0.008 | -0.014 |
| SurgVLP | -0.025 | 0.001 |
| PeskaVLP | -0.019 | 0.010 |
| SurgCLIP | -0.002 | 0.069 |
| SurgMotion300M | -0.034 | **0.210** (0.076 @15 fps) |

No model clusters by phase. The video models cluster **more by surgery than by phase**, which means patient and setup appearance dominates the representation.

### 7.4 Training-free kNN probe (LOSO, k = 15)

![kNN probe](report_figures/2__embeddings_analysis/cell15_0.png)

*Cell 15 (per-surgery breakdown: `cell15_1.png`).*

| Model | Acc @1 fps | Macro F1 @1 fps | Macro F1 @15 fps |
|---|---|---|---|
| HecVL | 0.418 | 0.272 | 0.280 |
| SurgVLP | 0.457 | 0.292 | 0.299 |
| PeskaVLP | **0.474** | 0.316 | 0.322 |
| SurgCLIP | 0.399 | 0.324 | 0.325 |
| SurgMotion300M | 0.424 | 0.318 | 0.260 |

kNN alone reaches 0.27–0.33 macro F1, which is already **above every zero-shot result** on 7 phases. The phase information is in the embeddings, but the text prompts do not recover it. With all 7 surgeries, SurgMotion is no longer the best probe: on 5 surgeries it reached 0.352, and it now has the largest spread across surgeries (std 0.13).

### 7.5 Which phases look alike?

![Phase centroid similarity](report_figures/2__embeddings_analysis/cell17_0.png)

*Cell 17.* Most similar centroid pairs:

| Model @1 fps | Closest | 2nd | 3rd |
|---|---|---|---|
| HecVL | P2–P3 (0.85) | P5–P6 (0.80) | P0–P1 (0.79) |
| SurgVLP | **P5–P6 (0.89)** | P0–P1 (0.81) | P2–P3 (0.67) |
| PeskaVLP | **P5–P6 (0.93)** | P0–P1 (0.77) | P2–P3 (0.76) |
| SurgCLIP | **P5–P6 (0.87)** | P0–P1 (0.71) | P2–P3 (0.62) |
| SurgMotion300M | P0–P1 (0.79) | P5–P6 (0.73) | P2–P3 (0.42) |

The same three confusable pairs appear for every encoder. This directly motivated the P5+P6 merge and, beyond it, the dissection merges.

### 7.6 Temporal smoothness

![Temporal smoothness](report_figures/2__embeddings_analysis/cell19_0.png)

*Cell 19.* Cosine similarity between consecutive frames (1 s lag), within a phase versus across a phase boundary:

| Model @1 fps | Within | Across | Gap |
|---|---|---|---|
| HecVL | 0.958 | 0.844 | 0.114 |
| SurgVLP | 0.794 | 0.636 | 0.158 |
| PeskaVLP | 0.878 | 0.638 | **0.239** |
| SurgCLIP | 0.995 | 0.994 | 0.001 |
| SurgMotion300M | 0.998 | 0.998 | 0.001 |

At 1 fps the clip models are almost perfectly smooth, because consecutive clips overlap by 15/16 and 63/64 frames, so phase boundaries are invisible in a 1 s step. PeskaVLP shows the clearest change at boundaries.

### 7.7 Effect of sampling rate (1 vs 15 fps)

![FPS effect](report_figures/2__embeddings_analysis/cell21_0.png)

*Cell 21.* Going from 1 to 15 fps leaves the image models unchanged (kNN F1 ±0.008). For SurgCLIP, 15 fps shrinks the temporal span from 16 s to about 1 s: participation ratio rises from 26 to 44, the surgery silhouette halves, and kNN F1 is flat. For SurgMotion, 15 fps shrinks its span from 64 s to about 4 s and kNN F1 *drops* from 0.318 to 0.260. **Denser sampling gives no benefit**, so the main experiments use 1 fps.

---

## 8. Results III: zero-shot recognition (notebook 3)

**Set-up.** There are 4 VLMs, 2 FPS, 3 prompt variants (narrative, descriptive, narrative+descriptive), 18 decodings, 7 surgeries and 4 merge schemes, giving **3,024 rows per scheme** (`results/evaluation/zeroshot/<scheme>/metrics.csv`).

### 8.1 Prompts

There are three prompts per phase in each style, about 13 words each (P5: about 21–25 words). Examples (`assets/prompts/default.json`):

| Phase | Narrative (surgeon's voice) | Descriptive (visual) |
|---|---|---|
| P2 | "I open the peritoneum with the cautery hook above the hernia orifice." | "An electrocautery hook cuts the peritoneum, producing smoke and a thin burnt line." |
| P4 | "I pull the hernia sac out of the internal ring with traction on both sides." | "A white funnel-shaped hernia sac is pulled out of the internal inguinal ring." |
| P6 | "I bring the peritoneal flap back up over the mesh." | "A grasper lifts the peritoneal flap back over the mesh while a tacker fixes its edge." |

Merged phases pool the prompts of their members (6 or 9 per style).

### 8.2 Overall performance (no decoding)

![Zero-shot overall @1 fps](report_figures/3__zero_shot_analysis/cell08_0.png)

*Cell 8, 1 fps (15 fps: `cell08_1.png`).* Dots are surgeries and the line is the mean, plotted against the majority (dashed) and uniform (dotted) baselines.

Macro F1, best prompt variant chosen held-out, 1 fps:

| Model | none (7) | P5+P6 (6) | P3+P4_P5+P6 (5) | P2+P3+P4_P5+P6 (4) |
|---|---|---|---|---|
| HecVL | 0.110 | 0.129 | 0.127 | 0.159 |
| SurgVLP | 0.125 | **0.231** | 0.220 | 0.227 |
| PeskaVLP | 0.162 | 0.199 | 0.207 | 0.221 |
| SurgCLIP | **0.176** | 0.185 | **0.244** | **0.311** |
| *Majority baseline* | *0.096* | *0.115* | *0.188* | *0.279* |
| *Uniform baseline* | *0.109* | *0.131* | *0.140* | *0.170* |

Accuracy, best variant, 1 fps: on 7 phases it is 0.21–0.31, while the majority baseline reaches **0.43**. On 4 classes the majority baseline reaches 0.725, which no model approaches (best 0.37). Segment metrics are near zero without decoding (edit 0.01–0.05), because the predictions flicker frame to frame.

### 8.3 Prompt style

![Prompt styles](report_figures/3__zero_shot_analysis/cell10_0.png)

*Cell 10.* There is no universal winner:

- On the ground truth, **descriptive** prompts win for HecVL (F1 0.110 vs 0.078 narrative) and SurgVLP (0.125 vs 0.094). SurgCLIP prefers **narrative** (0.176 vs 0.143).
- For PeskaVLP the three variants are equal (about 0.175).
- Combining both styles rarely helps (−0.04 to +0.01), except for SurgVLP on merged schemes (P5+P6: 0.231 combined vs 0.221 descriptive).
- HecVL with combined prompts collapses: accuracy is 0.07 on 7 phases.

### 8.4 Per-phase performance

![Per-phase P/R/F1, ground truth](report_figures/3__zero_shot_analysis/cell12_0.png)

*Cell 12 (one figure per scheme: `cell12_0` none, `cell12_1` P5+P6, `cell12_2` P3+P4_P5+P6, `cell12_3` P2+P3+P4_P5+P6).* Per-phase F1, ground truth, 1 fps:

| Phase | HecVL | SurgVLP | PeskaVLP | SurgCLIP |
|---|---|---|---|---|
| P0 | 0.10 | 0.11 | 0.11 | 0.09 |
| P1 | 0.09 | 0.02 | 0.03 | 0.00 |
| P2 | 0.00 | 0.10 | 0.00 | 0.02 |
| P3 | 0.00 | 0.03 | 0.07 | 0.08 |
| P4 | **0.47** | 0.41 | 0.46 | 0.28 |
| P5 | 0.00 | 0.15 | **0.59** | **0.62** |
| P6 | 0.14 | 0.11 | 0.01 | 0.18 |

Only **P4 (hernia dissection)** and **P5 (mesh)** are recognised. The mesh is the single most text-describable visual cue. Merging P5+P6 raises the mesh class F1 to 0.53 (SurgVLP) and 0.76 (SurgCLIP).

### 8.5 Confusion matrices

![Zero-shot confusion, ground truth](report_figures/3__zero_shot_analysis/cell14_0.png)

*Cell 14 (`cell14_0..3` = the four schemes, rows = 1 and 15 fps).* Row-normalised. Most rows collapse into one or two predicted columns.

### 8.6 Prediction bias (collapse)

![Prediction bias, ground truth](report_figures/3__zero_shot_analysis/cell16_0.png)

*Cell 16 (`cell16_0..3` per scheme).* Each model/prompt pair has a "favourite" phase. HecVL with narrative prompts predicts **P1 for 66%** of frames, and with descriptive prompts P4 for 54%. SurgCLIP on the merged schemes predicts **P0 for 45–70%**. Some phases are never predicted (for example P3 by HecVL with descriptive prompts). The total-variation distance between the predicted and true distributions is 0.48–0.85.

### 8.7 Confidence and calibration

![Calibration, ground truth](report_figures/3__zero_shot_analysis/cell18_0.png)

*Cell 18 (`cell18_0..3` per scheme).* With temperature 0.01 the softmax is nearly one-hot. Mean confidence is about 0.87–0.94 for *both* correct and wrong predictions, and the **ECE is 0.57–0.87**. The confidence carries no information about correctness, which also limits how much probability smoothing and HMMs can achieve.

### 8.8 Temporal decoding

![Decoding, ground truth](report_figures/3__zero_shot_analysis/cell20_0.png)

*Cell 20 (`cell20_0..3` per scheme).* Change in macro F1 relative to no decoding, averaged over the 4 models at 1 fps:

| Decoding | none (7) | P5+P6 (6) |
|---|---|---|
| Moving median 121 s centred | −0.003 | **+0.024** |
| Moving average 121 s centred | −0.007 | +0.020 |
| Moving median 31 s causal | **+0.001** | +0.017 |
| HMM filter | −0.015 | −0.011 |
| HMM Viterbi | −0.016 | −0.011 |

- Decoding mainly improves **segment quality**: edit score goes from about 0.01 to 0.18–0.22 with 121 s windows. Frame-level F1 changes little.
- **SurgVLP on P5+P6 benefits most** (+0.06 to +0.07 F1), reaching held-out decoded F1 **0.318**, the best zero-shot result on a 6-class scheme.
- The HMMs *hurt*. The order prior is strong, but the emissions are over-confident and wrong, so the HMM locks into a wrong state.

### 8.9 Predicted timelines

![Zero-shot timelines, ground truth](report_figures/3__zero_shot_analysis/cell22_0.png)

*Cell 22 (`cell22_0..3` per scheme).* Ground truth versus raw and decoded predictions for every surgery and model. The raw predictions are noise-like. Decoding produces blocks, but often of the wrong phase.

### 8.10 Per-surgery variability

![Per-surgery F1 @1 fps](report_figures/3__zero_shot_analysis/cell24_0.png)

*Cell 24 (1 fps; 15 fps: `cell24_1.png`).* Surgery difficulty is fairly consistent: **pat01 is easiest** in every scheme (mean F1 0.18 on 7 phases, 0.29 on 4 classes), and pat02 and pat06 are hardest. pat05 improves the most with merging (0.13 → 0.29), because its long P2/P3 dissection becomes one class.

### 8.11 Merge scheme comparison

![Merge schemes @1 fps](report_figures/3__zero_shot_analysis/cell30_0.png)

*Cell 30 (1 fps; 15 fps: `cell30_1.png`).* Macro F1, precision, IoU and accuracy across schemes. Solid lines are decoded and dotted lines are not decoded, both held-out, with the majority baseline shown as a dash.

Held-out **decoded** macro F1, 1 fps:

| Model | none | P5+P6 | P3+P4_P5+P6 | P2+P3+P4_P5+P6 |
|---|---|---|---|---|
| HecVL | 0.128 | 0.133 | 0.161 | 0.188 |
| SurgVLP | 0.104 | **0.318** | 0.206 | 0.204 |
| PeskaVLP | **0.181** | 0.207 | 0.213 | 0.196 |
| SurgCLIP | 0.176 | 0.174 | **0.227** | **0.351** |

![Per-phase F1 across schemes](report_figures/3__zero_shot_analysis/cell32_0.png)

*Cell 32.* Per-phase F1 for each scheme.

![Confusion across schemes](report_figures/3__zero_shot_analysis/cell34_0.png)

*Cell 34.* Confusion matrices, with schemes as rows and models as columns.

**Interpretation.** P5+P6 is the merge that is *clinically and visually justified*: every encoder places their centroids at a cosine similarity of 0.87–0.93. It produces the largest single jump (SurgVLP 0.10 → 0.32). The dissection merges help SurgCLIP, but they also move the majority baseline from 0.10 to 0.28, so part of their gain comes simply from having fewer classes.

### 8.12 Sampling rate for zero-shot

For the single-frame VLPs, 15 fps is identical to 1 fps (±0.01). For SurgCLIP, **15 fps is clearly worse** (on 7 phases: 0.133 vs 0.176), because its 16-frame clip then covers only about 1 s of context instead of 16 s.

---

## 9. Results IV: trained heads on frozen embeddings

There were two rounds of head experiments. §9.1 is a first baseline round (one scheme, one seed). §9.2 is the main round: all four schemes, 5 encoders, 3 seeds plus ensemble, analysed in `notebooks/4__results.ipynb`. The main round is the one to present. §9.1 is kept because it is where the larger TCN configuration was tried.

### 9.1 Baseline run: P5+P6 scheme, single seed (`results/evaluation/heads_baseline`)

Configuration: 1 fps, letterbox, LOSO, class-weighted CE, heads `linear`, `simple` (MLP) and `tcn4x10` (4 stages × 10 dilated layers, causal), seed 42. The decodings are none, moving average, EMA and HMM filter, at 31/61/121 s, all causal.

![Zero-shot vs trained heads](report_figures/heads_vs_zeroshot_p5p6.png)

*Generated for this report.* Mean macro F1 over the 7 held-out surgeries, P5+P6, 1 fps, no decoding.

**No decoding (mean over 7 held-out surgeries):**

| Model | Head | Acc | Macro F1 | Precision | Recall | IoU | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|---|---|---|
| HecVL | linear | 0.397 | 0.278 | 0.330 | 0.324 | 0.203 | 0.012 | 0.007 | 0.003 | 0.001 |
| HecVL | MLP | 0.409 | 0.273 | 0.314 | 0.312 | 0.198 | 0.012 | 0.007 | 0.003 | 0.001 |
| HecVL | **TCN** | 0.478 | 0.341 | 0.423 | 0.454 | 0.256 | **0.544** | 0.544 | 0.395 | 0.132 |
| SurgVLP | linear | 0.389 | 0.296 | 0.331 | 0.322 | 0.215 | 0.008 | 0.003 | 0.003 | 0.000 |
| SurgVLP | MLP | 0.419 | 0.297 | 0.341 | 0.309 | 0.221 | 0.011 | 0.006 | 0.003 | 0.000 |
| SurgVLP | **TCN** | 0.525 | **0.429** | 0.528 | 0.473 | **0.341** | 0.531 | 0.503 | 0.390 | **0.195** |
| PeskaVLP | linear | 0.427 | 0.316 | 0.361 | 0.348 | 0.235 | 0.010 | 0.008 | 0.004 | 0.001 |
| PeskaVLP | MLP | 0.421 | 0.306 | 0.359 | 0.337 | 0.228 | 0.011 | 0.008 | 0.004 | 0.001 |
| PeskaVLP | **TCN** | 0.491 | **0.430** | **0.530** | **0.498** | 0.332 | 0.312 | 0.394 | 0.314 | 0.131 |
| SurgCLIP | linear | 0.496 | 0.350 | 0.390 | 0.369 | 0.286 | 0.112 | 0.134 | 0.121 | 0.099 |
| SurgCLIP | MLP | 0.499 | 0.343 | 0.383 | 0.361 | 0.281 | 0.094 | 0.134 | 0.097 | 0.083 |
| SurgCLIP | **TCN** | **0.558** | 0.427 | 0.495 | 0.473 | 0.339 | 0.429 | 0.482 | 0.365 | 0.155 |
| *Zero-shot best (held-out, decoded)* | | | *0.13–0.32* | | | | | | | |
| *Majority baseline* | | *0.429* | *0.115* | | | | *0.198* | | *0.282* | |

**Best decoding per head (optimistic, chosen on the test surgeries):**

| Model | Frame head best | Sequence head (TCN) best |
|---|---|---|
| HecVL | 0.341 (linear + EMA 121 s) | 0.341 (no decoding) |
| SurgVLP | 0.345 (linear + EMA 61 s) | **0.429** (no decoding) |
| PeskaVLP | 0.381 (linear + MA 31 s) | **0.430** (no decoding) |
| SurgCLIP | 0.360 (linear + EMA 31 s) | 0.427 (no decoding) |

**Effect of decoding, averaged over all heads and models:** none 0.340; EMA 61 s 0.358; MA 31 s 0.356; MA 121 s 0.337; **HMM filter 0.278**. Smoothing gives frame heads +0.02 to +0.06 F1 and a much better edit score (0.01 → 0.3–0.46). The TCN is already smooth and gains nothing from it. The HMM filter is the worst decoder for heads too.

**Per-phase F1 (pooled over folds, no decoding).** In this scheme "P5" means the merged P5+P6 class.

| Model | Head | P0 | P1 | P2 | P3 | P4 | P5+P6 |
|---|---|---|---|---|---|---|---|
| HecVL | linear | 0.41 | 0.07 | 0.10 | 0.24 | 0.46 | 0.72 |
| HecVL | TCN | 0.40 | 0.20 | 0.31 | 0.27 | 0.63 | 0.66 |
| SurgVLP | linear | 0.36 | 0.08 | 0.12 | 0.21 | 0.40 | 0.75 |
| SurgVLP | TCN | 0.47 | 0.24 | **0.37** | 0.33 | **0.65** | 0.78 |
| PeskaVLP | linear | 0.42 | 0.07 | 0.14 | 0.21 | 0.51 | 0.78 |
| PeskaVLP | TCN | **0.50** | **0.37** | 0.27 | 0.31 | 0.62 | 0.78 |
| SurgCLIP | linear | 0.60 | 0.02 | 0.10 | 0.25 | 0.54 | **0.86** |
| SurgCLIP | MLP | **0.66** | 0.03 | 0.09 | 0.24 | 0.54 | **0.87** |
| SurgCLIP | TCN | 0.44 | 0.22 | 0.29 | 0.36 | 0.65 | 0.83 |

Compared with zero-shot, the heads learn **P0** (0.4–0.66 vs about 0.1) and the **mesh** class (0.72–0.87). The TCN's gain comes from the order-dependent phases **P1, P2 and P4**. P1, P2 and P3 remain the weakest phases.

![Confusion: SurgVLP + TCN](report_figures/confusion_surgvlp_tcn_p5p6.png)

*Generated for this report.* SurgVLP + causal TCN, P5+P6, pooled over LOSO folds. The remaining errors lie next to the diagonal, between neighbouring phases: P3 is mostly predicted as P4 (0.57), P0 and P1 are confused (0.49 / 0.45), and P2 is split between P2 and P4.

![Timelines: GT vs zero-shot vs TCN](report_figures/timeline_surgvlp_zeroshot_vs_tcn_p5p6.png)

*Generated for this report.* For each surgery: ground truth, SurgVLP zero-shot (narrative+descriptive), and SurgVLP + TCN. The TCN produces clean, correctly ordered segments, with boundary errors mostly at the P3/P4 transition (for example pat05 and pat06, where P3 is absorbed into P4). Zero-shot flickers between phases.

**Per-surgery variation (best head per model, no decoding):** pat03 is easiest (up to 0.71 for SurgVLP), and **pat01 and pat02 are hardest** (0.23–0.36). This is the *opposite* of zero-shot, where pat01 was easiest. The short surgeries have the most atypical phase distribution (pat01: 20% P1) and the largest LOSO distribution shift.

### 9.2 Main run: all four schemes, 5 encoders, 3 seeds + ensemble (`results/evaluation/heads/<scheme>`)

**Configuration** (identical for every scheme except the merge): 1 fps, letterbox, LOSO, class-weighted CE, heads `linear`, `simple` (MLP) and **`tcn3x8`** (3 stages × 8 dilated layers, causal). Each head was trained with **seeds 1, 2 and 3**, and the three seeds' probabilities were averaged into an **ensemble**. Decodings: none, plus moving average, moving median and EMA at 31/61/121 s, plus the HMM filter, all causal (11 in total). That gives 4,620 rows per scheme. The analysis uses the seed ensemble unless a section compares seeds.

#### 9.2.1 Overall performance

![Heads overall](report_figures/4__results/cell06_0.png)

*Notebook 4, cell 6.* Accuracy, macro F1, precision and IoU per model and scheme, with no decoding, against the baselines.

**Held-out macro F1** (head and decoding chosen per test surgery on the other surgeries, seed ensemble):

| Model | none (7) | P5+P6 (6) | P3+P4_P5+P6 (5) | P2+P3+P4_P5+P6 (4) |
|---|---|---|---|---|
| HecVL | **0.527** | **0.474** | **0.597** | 0.607 |
| SurgVLP | 0.380 | 0.440 | 0.570 | **0.742** |
| PeskaVLP | 0.451 | 0.428 | 0.594 | 0.589 |
| SurgCLIP | 0.470 | 0.419 | 0.501 | 0.637 |
| SurgMotion300M | 0.413 | 0.427 | 0.479 | 0.545 |
| *Majority baseline* | *0.096* | *0.115* | *0.188* | *0.279* |
| *Best zero-shot (held-out, decoded)* | *0.181* | *0.318* | *0.227* | *0.351* |

**Held-out accuracy:** on 7 phases 0.41–0.61 (majority 0.43); on P5+P6 0.54–0.62; on 5 classes 0.70–0.75 (majority 0.62); on 4 classes 0.80–0.90 (majority 0.73).

**Held-out macro IoU** (Jaccard, same configuration selection as the macro F1 table above):

| Model | none (7) | P5+P6 (6) | P3+P4_P5+P6 (5) | P2+P3+P4_P5+P6 (4) |
|---|---|---|---|---|
| HecVL | **0.416** | **0.388** | 0.499 | 0.540 |
| SurgVLP | 0.300 | 0.360 | 0.481 | **0.676** |
| PeskaVLP | 0.362 | 0.334 | **0.524** | 0.545 |
| SurgCLIP | 0.375 | 0.334 | 0.423 | 0.592 |
| SurgMotion300M | 0.302 | 0.334 | 0.399 | 0.467 |
| *Majority baseline* | *0.070* | *0.085* | *0.153* | *0.243* |
| *Best zero-shot (held-out, decoded)* | *0.136* | *0.260* | *0.189* | *0.301* |

IoU is the strictest of the frame metrics. For a single class, IoU = F1 / (2 − F1), so an F1 of 0.53 corresponds to an IoU of about 0.36. The macro average comes out somewhat higher (0.42) because the well-recognised phases lift it. Reaching an IoU of 0.60 would need a per-phase F1 of about 0.75 on average. On 7 phases the best model's IoU is therefore modest in absolute terms, but it is **about 6× the majority baseline** (0.42 vs 0.07) and **about 3× the best zero-shot** (0.42 vs 0.14). Only the 4-class scheme exceeds 0.60 (SurgVLP, 0.676).

Notes:
- HecVL is the best encoder on 3 of 4 schemes, even though it was the worst zero-shot model and has the most collapsed embedding space (mean pairwise cosine 0.79).
- SurgVLP's held-out F1 on 7 phases (0.380) is well below its best fixed configuration (TCN, 0.449). The per-surgery choice of head and decoding was unstable for SurgVLP, so the held-out selection cost it 0.07.
- SurgMotion300M (video-only, 64-frame clips) is the weakest encoder after training, despite the longest temporal context.

#### 9.2.2 Head variants

![Head variants](report_figures/4__results/cell08_0.png)

*Cell 8.* Mean macro F1 and edit score per head, seed ensemble, no decoding.

| Model | Scheme | Linear | MLP | **TCN 3×8** | Edit: linear / MLP / TCN |
|---|---|---|---|---|---|
| HecVL | none | 0.259 | 0.283 | **0.527** | 0.01 / 0.02 / 0.20 |
| SurgVLP | none | 0.261 | 0.309 | **0.449** | 0.01 / 0.01 / 0.30 |
| PeskaVLP | none | 0.282 | 0.324 | **0.451** | 0.01 / 0.02 / 0.35 |
| SurgCLIP | none | 0.363 | 0.361 | **0.470** | 0.10 / 0.14 / 0.50 |
| SurgMotion300M | none | 0.290 | 0.308 | **0.423** | 0.06 / 0.05 / 0.22 |
| HecVL | P5+P6 | 0.271 | 0.277 | **0.474** | 0.01 / 0.01 / 0.26 |
| SurgCLIP | P5+P6 | 0.353 | 0.351 | **0.447** | 0.08 / 0.13 / 0.46 |
| SurgMotion300M | P5+P6 | 0.352 | 0.376 | **0.446** | 0.06 / 0.06 / 0.18 |
| SurgVLP | P2+P3+P4_P5+P6 | 0.467 | 0.489 | **0.675** | 0.01 / 0.02 / 0.30 |
| SurgCLIP | P2+P3+P4_P5+P6 | 0.609 | 0.607 | **0.671** | 0.15 / 0.22 / **0.75** |
| SurgMotion300M | P2+P3+P4_P5+P6 | 0.536 | **0.587** | 0.575 | 0.08 / 0.08 / 0.26 |

The TCN wins in 19 of 20 model × scheme cells. The single exception is SurgMotion on 4 classes, where the MLP is slightly better. SurgCLIP's frame heads are the strongest per-frame heads (0.35–0.61) and the smoothest (edit up to 0.22 without a TCN), because its 16-frame clips already carry temporal context. As a result, the TCN adds the least on top of SurgCLIP.

#### 9.2.3 Seed variance and ensembles

![Seed ensembles](report_figures/4__results/cell10_0.png)

*Cell 10.* Single seeds against their probability average.

| Model | Scheme | TCN seed mean ± std | TCN best seed | TCN ensemble | Gain over mean |
|---|---|---|---|---|---|
| HecVL | none | 0.502 ± 0.042 | 0.543 | 0.527 | +0.025 |
| SurgVLP | none | 0.429 ± 0.011 | 0.438 | 0.449 | +0.020 |
| PeskaVLP | none | 0.444 ± 0.028 | 0.473 | 0.451 | +0.008 |
| SurgCLIP | none | 0.454 ± 0.005 | 0.457 | 0.470 | +0.016 |
| SurgMotion300M | none | 0.369 ± 0.043 | 0.408 | 0.423 | **+0.054** |
| HecVL | P5+P6 | 0.470 ± **0.077** | 0.558 | 0.474 | +0.004 |
| SurgCLIP | P3+P4_P5+P6 | 0.530 ± **0.086** | 0.629 | 0.518 | −0.012 |

- Frame heads are stable across seeds (std ≤ 0.03), while the TCN varies by up to ±0.09.
- The ensemble gain averaged over all models, heads and schemes is only **+0.007**, but for the TCN it is mostly positive: up to +0.054 for SurgMotion.
- The ensemble is a safe default. It is never far below the seed mean, but it does not reach the best single seed. Picking the best seed would be selection on the test set.

#### 9.2.4 Per-phase performance

![Per-phase, ground truth](report_figures/4__results/cell12_0.png)

*Cell 12 (`cell12_0..3` = none, P5+P6, P3+P4_P5+P6, P2+P3+P4_P5+P6).* Per-phase F1 for the best head (ensemble), 7 phases:

| Phase | HecVL | SurgVLP | PeskaVLP | SurgCLIP | SurgMotion300M | *Zero-shot best* |
|---|---|---|---|---|---|---|
| P0 | 0.70 | **0.74** | 0.65 | 0.63 | 0.39 | *0.11* |
| P1 | **0.46** | 0.27 | 0.35 | 0.37 | 0.41 | *0.09* |
| P2 | **0.48** | 0.37 | 0.27 | 0.30 | 0.45 | *0.10* |
| P3 | **0.41** | 0.10 | 0.33 | 0.14 | 0.28 | *0.08* |
| P4 | **0.72** | 0.66 | 0.56 | 0.56 | 0.63 | *0.47* |
| P5 | 0.57 | 0.54 | 0.53 | **0.69** | 0.41 | *0.62* |
| P6 | 0.60 | 0.54 | 0.57 | **0.76** | 0.44 | *0.18* |

- **P6 (flap closure) is learnable**: 0.54–0.76 F1 (0.44 for SurgMotion), even though zero-shot cannot find it. This is why the P5+P6 merge does not help the heads (§9.2.7).
- **P3 (flap dissection) is the hardest phase.** SurgVLP and SurgCLIP almost never recognise it (0.10 and 0.14), because they absorb it into P4 (see the timelines in §9.2.6).
- **P0 (no activity)** reaches 0.63–0.74 for the single-frame and 16-frame models but only 0.39 for SurgMotion. Its 64-frame clips blur short camera-out events into the surrounding phase.

![Confusion matrices, ground truth](report_figures/4__results/cell14_0.png)

*Cell 14 (`cell14_0..3` per scheme).* Row-normalised confusion for the best head per model. The errors are almost all between *adjacent* phases (P2↔P3, P3↔P4, P5↔P6), unlike zero-shot, where errors are spread everywhere.

#### 9.2.5 Prediction bias and decoding

![Prediction bias](report_figures/4__results/cell16_0.png)

*Cell 16 (`cell16_0..3` per scheme).* Predicted against true phase share. The heads over-predict P4 (47–58% of frames vs 42% true), but no phase is never predicted. The total-variation distance from the true distribution is 0.13–0.20 on 7 phases (zero-shot: 0.48–0.85), 0.08–0.16 on P5+P6 and 0.03–0.09 on the dissection merges.

![Online decoding](report_figures/4__results/cell18_0.png)

*Cell 18 (`cell18_0..3` per scheme).* Mean change in macro F1 from causal decoding, averaged over models and schemes:

| Decoding | Linear | MLP | TCN |
|---|---|---|---|
| Moving average 31 s | +0.040 | +0.047 | −0.018 |
| Moving average 121 s | +0.037 | +0.031 | −0.089 |
| Moving median 61 s | +0.047 | +0.046 | −0.039 |
| **EMA 61 s** | +0.057 | **+0.056** | −0.033 |
| **EMA 121 s** | **+0.068** | +0.046 | −0.069 |
| HMM filter | −0.097 | −0.032 | **−0.108** |

- Smoothing is worth about **+0.05 F1** for frame heads, with the EMA best.
- Smoothing **hurts the TCN**, which is already smooth. Extra lag only delays its transitions.
- The **HMM filter hurts every head**. The best decoding for the TCN is "none" for every model except SurgMotion (EMA 31 s) and SurgCLIP on some schemes (moving average 31–61 s).
- Decoding fixes SurgMotion's flicker most: its edit score goes from 0.22 to 0.58 on 7 phases with EMA 31 s, at no cost in F1.

#### 9.2.6 Temporal consistency and timelines

*Cell 20.* Transitions per surgery for the best head (no decoding), against **5.1 in the ground truth** (7 phases), and backward transitions (steps to an earlier phase; the ground truth has 0):

| Model | Transitions / surgery | Backward / surgery | Edit | F1@25 |
|---|---|---|---|---|
| HecVL (TCN) | 34.9 | 14.7 | 0.20 | 0.25 |
| SurgVLP (TCN) | 20.7 | 7.9 | 0.30 | 0.29 |
| PeskaVLP (TCN) | 42.7 | 19.0 | 0.35 | 0.33 |
| SurgCLIP (TCN) | **12.1** | **3.4** | **0.49** | **0.45** |
| SurgMotion (TCN + EMA 31 s) | 12.1 (68.0 without EMA) | 3.4 (31.3) | 0.58 | 0.50 |

Even the TCN switches phase 2–8× more often than the ground truth and frequently steps backwards. SurgCLIP produces the cleanest sequences: on 4 classes it makes only 3.3 transitions per surgery (2.1 true) and reaches an edit score of 0.75.

![Timelines, ground truth](report_figures/4__results/cell22_0.png)

*Cell 22 (`cell22_0..3` per scheme).* Ground truth against each model's best head and decoding (seed ensemble), 7 phases. Typical errors:
- **P3 is absorbed into P4** in pat03, pat06 and pat07 by most models.
- **pat05's long P2 incision (14 min) is missed** by every model, which predict P3/P4 instead. That is why pat05 ranks low.
- **P5 is relabelled P6 at the end of pat05**: the models switch to flap closure too early.
- **PeskaVLP on pat06** predicts a long false P2 block in the middle of P4.

#### 9.2.7 Effect of the merge schemes on trained heads

![Merge schemes, heads](report_figures/4__results/cell28_0.png)

*Cell 28.* Held-out macro F1, precision, IoU and accuracy across schemes for the best head, against each scheme's majority baseline.

![Per-phase across schemes, heads](report_figures/4__results/cell30_0.png)

*Cell 30.* Per-phase F1 per model across schemes.

- **P5+P6 does not help trained heads.** Macro F1 drops for HecVL (0.527 → 0.474), PeskaVLP and SurgCLIP, and rises only for SurgVLP (+0.06) and SurgMotion (+0.01). The merged mesh class reaches 0.65–0.87 F1, but the heads already separated P5 and P6, so the merge removes an "easy" class from the macro average.
- **The dissection merges help a lot in absolute terms.** The merged P3+P4 class reaches 0.79–0.87 F1, and P2+P3+P4 reaches 0.91–0.95. This takes macro F1 to 0.48–0.60 (5 classes) and 0.55–0.74 (4 classes). The best model's **margin over the majority baseline stays about the same** (+0.43, +0.36, +0.41 and +0.46 from 7 to 4 classes), so the merges make the task easier rather than the models better.
- On 4 classes the best configurations change: **frame heads with EMA 121 s** (SurgVLP linear: 0.742) beat the TCN, because only 2–3 transitions remain and long smoothing is enough.

#### 9.2.8 Per-surgery variability

![Per-surgery, heads](report_figures/4__results/cell24_0.png)

*Cell 24.* Mean macro F1 over models per held-out surgery, 7 phases: **pat04 0.62, pat03 0.57**, pat06 0.51, pat07 0.45, pat02 0.44, pat05 0.35, **pat01 0.32**. pat01 is the hardest surgery in every scheme. It is short, has an atypical 20% share of P1, and has the largest LOSO distribution shift (§6.8). For zero-shot, pat01 was the *easiest* surgery. Training on the other surgeries penalises atypical cases, while text prompts do not depend on the training distribution.

#### 9.2.9 Heads against zero-shot

![Heads vs zero-shot](report_figures/4__results/cell32_0.png)

*Cell 32.* Held-out macro F1 of the best trained head (filled) against the best zero-shot configuration (hollow) per model and scheme, with the majority baseline dashed. SurgMotion has no text encoder, so it has no zero-shot point.

| Model | none | P5+P6 | P3+P4_P5+P6 | P2+P3+P4_P5+P6 |
|---|---|---|---|---|
| HecVL | 0.128 → **0.527** (+0.40) | 0.133 → 0.474 (+0.34) | 0.161 → 0.597 (+0.44) | 0.188 → 0.607 (+0.42) |
| SurgVLP | 0.104 → 0.380 (+0.28) | 0.318 → 0.440 (+0.12) | 0.206 → 0.570 (+0.37) | 0.204 → **0.742** (+0.54) |
| PeskaVLP | 0.181 → 0.451 (+0.27) | 0.207 → 0.428 (+0.22) | 0.213 → 0.594 (+0.38) | 0.196 → 0.589 (+0.39) |
| SurgCLIP | 0.176 → 0.470 (+0.29) | 0.174 → 0.419 (+0.25) | 0.227 → 0.501 (+0.27) | 0.351 → 0.637 (+0.29) |

Training adds +0.12 to +0.54 held-out macro F1 in every cell. The smallest gain is SurgVLP on P5+P6, the only setting where zero-shot is competitive.

The same comparison in **macro IoU** (zero-shot → trained head, held-out):

| Model | none | P5+P6 | P3+P4_P5+P6 | P2+P3+P4_P5+P6 |
|---|---|---|---|---|
| HecVL | 0.089 → **0.416** (4.7×) | 0.103 → 0.388 (3.8×) | 0.124 → 0.499 (4.0×) | 0.147 → 0.540 (3.7×) |
| SurgVLP | 0.063 → 0.300 (4.8×) | 0.260 → 0.360 (1.4×) | 0.145 → 0.481 (3.3×) | 0.130 → **0.676** (5.2×) |
| PeskaVLP | 0.136 → 0.362 (2.7×) | 0.156 → 0.334 (2.1×) | 0.159 → 0.524 (3.3×) | 0.130 → 0.545 (4.2×) |
| SurgCLIP | 0.121 → 0.375 (3.1×) | 0.146 → 0.334 (2.3×) | 0.189 → 0.423 (2.2×) | 0.301 → 0.592 (2.0×) |
| *Majority baseline* | *0.070* | *0.085* | *0.153* | *0.243* |

Zero-shot IoU stays close to, and on the merged schemes often below, the majority baseline. The only exception is SurgVLP on P5+P6 (0.26). Trained heads multiply IoU by 1.4–5.2×.

#### 9.2.10 Best configurations

*Cell 34.* Configuration chosen held-out per scheme. This is the configuration carried into the error analysis (notebook 5):

| Scheme | Most chosen model / head / decoding | Held-out acc | Held-out macro F1 | Edit | F1@25 | Majority F1 |
|---|---|---|---|---|---|---|
| none (7) | HecVL / TCN 3×8 / none | 0.614 | **0.527** | 0.201 | 0.249 | 0.096 |
| P5+P6 (6) | HecVL / TCN 3×8 / none | 0.574 | 0.429 | 0.209 | 0.183 | 0.115 |
| P3+P4_P5+P6 (5) | HecVL / TCN 3×8 / none | 0.654 | 0.517 | 0.386 | 0.337 | 0.188 |
| P2+P3+P4_P5+P6 (4) | SurgVLP / linear / EMA 121 s | 0.869 | **0.742** | 0.643 | 0.686 | 0.279 |

The best single configuration overall (optimistic) is SurgVLP + linear head + EMA 121 s on 4 classes (macro F1 0.742, accuracy 0.869). On the 7 ground-truth phases it is HecVL + TCN seed 3 (0.543) and the HecVL TCN ensemble (0.527).

---

## 10. Variations explored at a glance

| Dimension | Variants tried | Outcome |
|---|---|---|
| Encoder | HecVL, SurgVLP, PeskaVLP, SurgCLIP, SurgMotion-300M | Zero-shot: SurgCLIP/PeskaVLP best on 7 phases, SurgVLP best on P5+P6, HecVL worst. Trained heads: **HecVL best** on 3 of 4 schemes (0.53 on 7 phases). SurgMotion is weakest after training |
| Sampling rate | 1, 15 fps | No gain from 15 fps. It hurts SurgCLIP and SurgMotion by shortening their clip span |
| Preprocessing | `letterbox` (all runs). `native` is implemented | Not compared yet |
| Clip context | 1 / 16 / 64 frames, causal, stride 1 | 16-frame SurgCLIP gives the best per-frame heads and the smoothest sequences. 64-frame SurgMotion clusters most strongly by surgery and loses short P0 events |
| Prompt style | narrative, descriptive, both | Model-dependent. Combining rarely helps |
| Zero-shot temperature | 0.01 | Over-confident (ECE up to 0.87) |
| Phase scheme | none, P5+P6, P3+P4_P5+P6, P2+P3+P4_P5+P6 | P5+P6 helps zero-shot (SurgVLP 0.10 → 0.32) but not heads. Dissection merges raise absolute scores, but their margin over the baselines stays about the same |
| Head | linear, MLP (256), causal MS-TCN (4×10, 3×8) | TCN ≫ MLP ≥ linear. The TCN wins in 19 of 20 model × scheme cells |
| Class weighting | balanced class weights (heads) | Used throughout. No ablation yet |
| Seeds | single seed 42; seeds 1–3 + probability ensemble | TCN seed std up to 0.09. The ensemble adds +0.01 to +0.05 for the TCN |
| Temporal decoding | MA / median / EMA × 31/61/121 s, causal and centred; HMM filter; Viterbi | Frame heads +0.05 (EMA best), TCN −0.02 to −0.09, HMMs hurt everywhere. Large edit-score gains for flickering models |
| Model selection | optimistic best vs held-out choice per test surgery | Both are reported. Held-out values are the honest numbers |

---

## 11. Key findings

1. **Zero-shot text prompting does not solve fine-grained TAPP phase recognition.** The best result on 7 phases is a macro F1 of about 0.18, barely above the baselines, and accuracy stays below the majority class. Only mesh frames and hernia-dissection frames are recognised from text.
2. **The failure is in alignment, not in the representation.** A training-free kNN on the same embeddings gets 0.27–0.33, and trained heads get up to 0.53. The phase information is present, but the text tower does not map our prompts onto it.
3. **Zero-shot predictions are collapsed and miscalibrated.** Each model has a favourite class. Confidence is 0.9 whether the prediction is right or wrong, which undermines probability smoothing and HMM decoding.
4. **Training a small head on frozen embeddings adds +0.27 to +0.40 held-out macro F1 on 7 phases**, and +0.12 to +0.54 across all schemes. The best 7-phase system is HecVL + causal TCN (seed ensemble): **macro F1 0.53, accuracy 0.61, macro IoU 0.42** (6× the majority baseline), fully online. All three main metrics exceed 0.60 only on the coarse 4-class scheme (SurgVLP: F1 0.74, IoU 0.68, accuracy 0.87).
5. **Temporal modelling inside the head is the biggest lever.** A causal TCN on frozen 1 fps embeddings gives +0.06 to +0.27 F1 over frame heads and raises the edit score from about 0.01 to 0.2–0.75. Post-hoc smoothing helps frame heads (+0.05) but hurts the TCN.
6. **Zero-shot quality does not predict trained quality.** HecVL is the worst zero-shot model and has the most collapsed embedding space, yet it gives the best trained heads. SurgMotion (video-only, longest context) gives the weakest.
7. **Merges should be judged per method and against their baselines.** P5+P6 is visually justified (centroid cosine 0.73–0.93) and essential for zero-shot, but trained heads already separate P5 and P6, so the merge lowers their macro F1. The dissection merges raise absolute scores, but the margin over the majority baseline barely changes.
8. **The remaining errors are boundary and adjacency errors.** P3 is absorbed into P4, long incisions (pat05) are missed, and P5/P6 switch too early. Predicted sequences still have 2–8× too many transitions and frequent backward steps. An order-aware decoder is needed, but the current HMM makes things worse.
9. **Seed variance of the TCN is large** (std up to 0.09), so single-seed comparisons are unreliable. Seed ensembles are a cheap and safe default.
10. **Higher frame rates are not worth their cost** for these encoders (15× the compute for no gain, or a loss for the clip models).
11. **Surgery-level variation is large** (mean F1 over models from 0.32 for pat01 to 0.62 for pat04 on 7 phases). The surgery that is hardest after training (pat01, atypical phase mix) is the easiest for zero-shot.

---

## 12. Deployment recommendation

**Question:** which configuration should go into a live system that receives a sampled video stream and must identify both the current phase and the phase transitions?

The held-out ranking in §9.2 picks the best **per-frame macro F1**. For a live system, how cleanly and quickly transitions are called matters as much. The four strongest TCN configurations (seed ensemble, 7 phases) were therefore re-scored from their stored held-out predictions with causal decodings and transition-focused measures. *Delay* is the median time from a true phase change to the first frame that predicts the new phase. *Missed* is the share of true changes whose new phase is never predicted within that segment.

| Configuration | Macro F1 | Acc | IoU | Edit | F1@25 | Transitions / surgery (true 5.1) | Backward / surgery | Delay | Missed |
|---|---|---|---|---|---|---|---|---|---|
| HecVL TCN, raw | **0.527** | **0.614** | **0.416** | 0.201 | 0.249 | 34.9 | 14.7 | 19 s | 3% |
| **HecVL TCN + EMA 31 s** | 0.502 | 0.600 | 0.391 | **0.755** | **0.565** | **7.3** | **1.0** | 15 s | 6% |
| HecVL TCN + moving median 31 s | 0.498 | 0.596 | 0.387 | 0.736 | 0.562 | 7.4 | 1.1 | 25 s | 8% |
| SurgCLIP TCN, raw | 0.470 | 0.500 | 0.375 | 0.495 | 0.449 | 12.1 | 3.4 | 7.5 s | 8% |
| SurgCLIP TCN + EMA 31 s | 0.438 | 0.477 | 0.342 | 0.573 | 0.524 | 9.6 | 2.1 | 13 s | 14% |
| SurgMotion TCN + EMA 31 s | 0.428 | 0.540 | 0.318 | 0.576 | 0.504 | 12.1 | 3.4 | 7 s | 8% |
| PeskaVLP TCN + EMA 31 s | 0.428 | 0.488 | 0.332 | 0.612 | 0.506 | 8.9 | 2.0 | 15.5 s | 17% |

**Recommended: HecVL encoder → causal TCN head (3 × 8, 3-seed probability ensemble) → causal EMA with a 31 s span, on frames sampled at 1 fps.**

- **Best transitions by far.** Predicted transitions fall from 35 to 7 per surgery (5 true), backward steps from 15 to 1, and the edit score rises from 0.20 to **0.76**, the best of any configuration tested.
- **Small cost in frame accuracy:** F1 drops from 0.53 to 0.50 and accuracy from 0.61 to 0.60. Its frame metrics are second only to raw HecVL.
- **Fully causal.** It only uses the current and past frames, so it runs unchanged on a live stream.
- **Cheapest encoder.** HecVL is a single-frame ResNet-50 at 224 px, run once per second. SurgCLIP and SurgMotion need buffers of 16 or 64 frames per prediction.

**Expected behaviour:** a phase change is reported about **15 s** after it happens (median), and about **6%** of changes are missed, mostly short phases such as P1. P0 (camera out) and P4–P6 are reliable. P3 (flap dissection) is often absorbed into P4. The worst held-out surgery scores 0.34 F1.

**Alternatives:**
- *Frame accuracy only* (for example offline video indexing): HecVL TCN without smoothing.
- *Fastest reaction to transitions*, accepting more false switches: SurgCLIP TCN without smoothing (7.5 s delay, 12 transitions per surgery).

**Before clinical use:**
1. **Treat the smoothing choice as provisional.** EMA 31 s was chosen after seeing transition metrics on the same 7 surgeries; the held-out selection optimises F1 and would choose no smoothing. Confirm the choice on new surgeries.
2. **Train the deployed model on all 7 surgeries** (3 seeds, averaged). There is no validation surgery left for early stopping, so use a fixed number of epochs taken from the LOSO runs.
3. **This is not clinically validated.** It rests on 7 surgeries, one annotator and one centre. Use it as a decision-support prototype, ideally with a confidence threshold that shows "uncertain" instead of switching phase.
4. **Next improvement for transitions:** an order-aware (forward-only) decoder applied to the smoothed output.

---

## 13. Caveats and limitations

- **Small cohort:** 7 surgeries and 43 segments. LOSO standard deviations are large (kNN accuracy std 0.13–0.18; TCN seed std up to 0.09), so differences of 0.02–0.05 F1 are not meaningful.
- **Single annotator, single phase definition.** P0 is rare (2%) and absent from 4 surgeries, so its F1 is noisy.
- The **baseline head run (§9.1)** used the P5+P6 scheme, seed 42 and TCN 4×10. The main run (§9.2) uses seeds 1–3 and TCN 3×8. Present the main run. On P5+P6 the two runs agree within about 0.03 for SurgVLP, PeskaVLP and SurgCLIP, while HecVL rises from 0.34 to 0.47.
- "Best" configurations chosen on the test surgeries are optimistic. Use the **held-out** columns for claims. The held-out choice itself is noisy: it cost SurgVLP 0.07 on 7 phases.
- The validation surgery in each fold is a fixed neighbour, not chosen at random, and early stopping uses a single surgery.
- Zero-shot was evaluated at 1 and 15 fps, but heads only at 1 fps.
- Notebooks 1–4 have uncommitted re-execution changes in the working tree.
- The README still mentions an old `merged6&7` phase group and a `--phase-group` flag, which have been replaced by `--merge` and `MERGE_SCHEMES`.

---

## 14. Status and next steps

**Completed:** all embeddings (5 models × 7 surgeries × 1 and 15 fps), zero-shot runs on all four schemes, head runs on all four schemes with 3 seeds plus ensemble, and notebooks 1–4. Nothing is currently running.

**Next:**

1. **Notebook 5: error analysis**. The file exists but is empty. Planned content, using the held-out configurations of §9.2.10: P3→P4 absorption, the missed pat05 incision, early P5→P6 switching, backward transitions, and why pat01 is hardest.
2. **Order-aware decoding that helps rather than hurts.** Options: an HMM on calibrated (temperature-scaled) head probabilities, a monotonic phase-order constraint, or duration-aware smoothing.
3. **Ablations:** `native` vs `letterbox`, class weights on/off, TCN depth/width (3×8 vs 4×10), number of seeds, and zero-shot temperature.
4. **Combine encoders:** concatenate HecVL and SurgCLIP embeddings, or ensemble their heads, since they are strong on different phases (HecVL on P1–P4, SurgCLIP on P5/P6).
5. **Bridge zero-shot and training:** initialise a linear head from the text-prompt classifier, few-shot adaptation, prompt ensembles or learned prompts.
6. Possible extensions: SurgMotion-1B and more surgeries.

---

## 15. Suggested slide outline

| # | Slide | Material |
|---|---|---|
| 1 | Title, task, motivation | §1, §2.1 |
| 2 | Dataset: 7 surgeries, 4.2 h, 7 phases | §2.2 table, `1__data_analysis/cell08_0.png` |
| 3 | Ground-truth timelines and class imbalance | `1__data_analysis/cell12_0.png`, `cell14_0.png` |
| 4 | Phases look alike | `1__data_analysis/cell24_0.png`, `2__embeddings_analysis/cell17_0.png` |
| 5 | Models and pipeline | §3, §4 tables |
| 6 | Protocol: LOSO, metrics, baselines, held-out selection | §5 |
| 7 | Embeddings: surgery > phase; kNN probe | `2__embeddings_analysis/cell11_0.png`, `cell13_0.png`, §7.4 table |
| 8 | Zero-shot results vs baselines | `3__zero_shot_analysis/cell08_0.png`, §8.2 table |
| 9 | Why zero-shot fails: collapse and over-confidence | `3__zero_shot_analysis/cell16_0.png`, `cell18_0.png`, §8.4 table |
| 10 | Merge schemes for zero-shot | `3__zero_shot_analysis/cell30_0.png`, §8.11 table |
| 11 | **Trained heads vs zero-shot** (headline result) | `4__results/cell32_0.png`, §9.2.9 F1 and IoU tables (show IoU next to F1 with its majority baseline) |
| 12 | Head variants: the TCN is the lever | `4__results/cell08_0.png`, §9.2.2 table |
| 13 | Timelines: what the TCN gets right and wrong | `4__results/cell22_0.png` (or `timeline_surgvlp_zeroshot_vs_tcn_p5p6.png` for zero-shot vs TCN side by side) |
| 14 | Per-phase results and confusions | §9.2.4 table, `4__results/cell14_0.png` |
| 15 | Decoding, seeds and ensembles | §9.2.5 table, `4__results/cell10_0.png` |
| 16 | Merge schemes for heads | `4__results/cell28_0.png`, §9.2.7 |
| 17 | Key findings | §11 |
| 18 | Recommended configuration for live use | §12 table |
| 19 | Limitations and next steps | §13, §14 |

---


## 16. Appendix

### 15.1 Reproducing the results

```sh
uv run poe encode-frames --annotations assets/annotations/default/annotated_frames.csv \
  --fps 1 15 --models HecVL SurgVLP PeskaVLP SurgCLIP SurgMotion300M --preprocessor letterbox

uv run poe evaluate --annotations assets/annotations/default/annotated_frames.csv \
  --fps 1 15 --merge P5+P6 --models HecVL SurgVLP PeskaVLP SurgCLIP --sources zeroshot \
  --preprocessor letterbox --output-dir results/evaluation/zeroshot/P5+P6

uv run poe evaluate --annotations assets/annotations/default/annotated_frames.csv \
  --fps 1 --merge P5+P6 --models HecVL SurgVLP PeskaVLP SurgCLIP \
  --sources frame_head sequence_head --head-types linear simple --class-weights \
  --temporal-methods none moving_average exponential_moving_average hmm_filter \
  --preprocessor letterbox --output-dir results/evaluation/heads_baseline

uv run poe evaluate --annotations assets/annotations/default/annotated_frames.csv \
  --fps 1 --models HecVL SurgVLP PeskaVLP SurgCLIP SurgMotion300M \
  --sources frame_head sequence_head --head-types linear simple --class-weights \
  --seeds 1 2 3 --sequence-stages 3 --sequence-layers 8 \
  --temporal-methods none moving_average moving_median exponential_moving_average hmm_filter \
  --preprocessor letterbox --output-dir results/evaluation/heads/none
```

The merge-scheme head runs use the same command with `--merge` added, for example `--merge P3+P4 P5+P6 --output-dir "results/evaluation/heads/P3+P4_P5+P6"`. The notebooks were executed with:

```sh
uv run --group notebook jupyter nbconvert --to notebook --execute --inplace notebooks/4__results.ipynb
```

The exact arguments of every run are stored in `results/evaluation/**/run.json`.

### 15.2 Result files

| Path | Content |
|---|---|
| `results/evaluation/zeroshot/{none,P5+P6,P3+P4_P5+P6,P2+P3+P4_P5+P6}/metrics.csv` | 3,024 rows each (4 models × 2 fps × 3 prompt variants × 18 decodings × 7 surgeries) |
| `results/evaluation/heads_baseline/metrics.csv` | 672 rows (4 models × 3 heads × 8 decodings × 7 surgeries) |
| `results/evaluation/heads/{none,P5+P6,P3+P4_P5+P6,P2+P3+P4_P5+P6}/metrics.csv` | 4,620 rows each (5 models × 3 heads × 4 seed variants × 11 decodings × 7 surgeries) |
| `results/evaluation/heads/<scheme>/predictions/` | per-frame probabilities per seed and for the ensemble |
| `results/embeddings/` | cached embeddings keyed by `EncodingSpec` |

### 15.3 Figure index

| File | Content |
|---|---|
| `1__data_analysis/cell08_0.png` | video length per surgery |
| `1__data_analysis/cell12_0.png` | ground-truth timelines |
| `1__data_analysis/cell14_0.png` | phase distribution overall and per surgery |
| `1__data_analysis/cell16_0.png` | phase durations (absolute and normalised) |
| `1__data_analysis/cell20_0.png` | phase transition counts |
| `1__data_analysis/cell22_0.png` | segment lengths per phase |
| `1__data_analysis/cell24_0.png` | sample frames per phase |
| `1__data_analysis/cell26_0.png` | LOSO held-out vs training phase share |
| `2__embeddings_analysis/cell09_0.png` | embedding statistics and PCA explained variance |
| `2__embeddings_analysis/cell11_0.png`, `cell11_1.png` | PCA/t-SNE projections @1 fps, @15 fps |
| `2__embeddings_analysis/cell13_0.png` | silhouette by phase vs by surgery |
| `2__embeddings_analysis/cell15_0.png`, `cell15_1.png` | kNN probe summary, per surgery |
| `2__embeddings_analysis/cell17_0.png` | phase centroid cosine similarity |
| `2__embeddings_analysis/cell19_0.png` | temporal smoothness traces |
| `2__embeddings_analysis/cell21_0.png` | 1 vs 15 fps |
| `3__zero_shot_analysis/cell08_0.png`, `cell08_1.png` | overall zero-shot vs baselines @1, @15 fps |
| `3__zero_shot_analysis/cell10_0.png` | prompt style comparison |
| `3__zero_shot_analysis/cell12_{0..3}.png` | per-phase P/R/F1 (none, P5+P6, P3+P4_P5+P6, P2+P3+P4_P5+P6) |
| `3__zero_shot_analysis/cell14_{0..3}.png` | confusion matrices per scheme |
| `3__zero_shot_analysis/cell16_{0..3}.png` | prediction bias per scheme |
| `3__zero_shot_analysis/cell18_{0..3}.png` | confidence and calibration per scheme |
| `3__zero_shot_analysis/cell20_{0..3}.png` | temporal decoding gains per scheme |
| `3__zero_shot_analysis/cell22_{0..3}.png` | predicted timelines per scheme |
| `3__zero_shot_analysis/cell24_0.png`, `cell24_1.png` | per-surgery variability @1, @15 fps |
| `3__zero_shot_analysis/cell30_0.png`, `cell30_1.png` | merge scheme comparison @1, @15 fps |
| `3__zero_shot_analysis/cell32_0.png` | per-phase F1 across schemes |
| `3__zero_shot_analysis/cell34_0.png` | confusion matrices across schemes |
| `heads_vs_zeroshot_p5p6.png` | zero-shot vs linear/MLP/TCN heads (P5+P6) |
| `confusion_surgvlp_tcn_p5p6.png` | SurgVLP + TCN confusion matrix (P5+P6) |
| `timeline_surgvlp_zeroshot_vs_tcn_p5p6.png` | GT vs zero-shot vs TCN timelines (P5+P6) |
| `4__results/cell06_0.png` | trained heads overall vs baselines, all schemes |
| `4__results/cell08_0.png` | head variants (linear, MLP, TCN): macro F1 and edit score |
| `4__results/cell10_0.png` | single seeds vs seed ensemble |
| `4__results/cell12_{0..3}.png` | per-phase P/R/F1 per scheme |
| `4__results/cell14_{0..3}.png` | confusion matrices per scheme |
| `4__results/cell16_{0..3}.png` | prediction bias per scheme |
| `4__results/cell18_{0..3}.png` | online decoding gains per scheme |
| `4__results/cell20_0.png` | temporal consistency (transitions, backward steps, edit, F1@25) |
| `4__results/cell22_{0..3}.png` | predicted timelines per scheme |
| `4__results/cell24_0.png` | per-surgery variability |
| `4__results/cell28_0.png` | merge scheme comparison for heads |
| `4__results/cell30_0.png` | per-phase F1 across schemes for heads |
| `4__results/cell32_0.png` | trained heads vs zero-shot, held-out |
