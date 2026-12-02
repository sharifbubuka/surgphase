# SurgPhase: Surgical Phase Recognition with Foundation Models

**TAPP inguinal hernia repair · progress update · 19 Nov 2026**

Can pretrained surgical foundation models recognise surgical phases
1. **zero-shot**, from text prompts alone, or
2. with **small heads trained on frozen embeddings**?

---

## 1. Data: 7 surgeries, 4.2 h, 7 phases

| P0 | P1 | P2 | P3 | P4 | P5 | P6 |
|---|---|---|---|---|---|---|
| No activity | Preparation | Flap incision | Flap dissection | Hernia dissection | Mesh deployment | Flap closure |

![Ground-truth timelines](report_figures/1__data_analysis/cell12_0.png)

- Surgeries last 13 to 68 min (a 5× range).
- The phase order is strictly canonical, with **0 backward transitions**.
- Classes are **highly imbalanced**: P4 makes up 42% of frames, while P0 is 2% and P1 is 3%.

---

## 2. Phases look alike

![Sample frames per phase](report_figures/1__data_analysis/cell24_0.png)

- **P5 / P6** both show the mesh, and **P2 / P3 / P4** all show yellow fat and graspers.
- This motivated testing **phase merge schemes**: P5+P6 → P3+P4 → P2+P3+P4.

---

## 3. Models and setup

| Model | Type | Frames per clip |
|---|---|---|
| HecVL, SurgVLP, PeskaVLP | image-language (ResNet-50 + BioClinicalBERT) | 1 |
| SurgCLIP | video-language | 16 |
| SurgMotion-300M | video-only (no text) | 64 |

- **Online and causal:** every frame is encoded together with its *past* frames only, so the system could run live during surgery.
- **Leave-one-surgery-out:** each surgery is tested by training on the other 6.
- Main metrics: **macro F1**, accuracy and **IoU**, plus the edit score for segment quality. Every number is compared against a **majority-class baseline**.
- Settings are chosen on the *other* surgeries (**held-out**), so the reported numbers are honest.

---

## 4. Frozen embeddings: phase information is there, but weak

![t-SNE projections](report_figures/2__embeddings_analysis/cell11_0.png)

- Embeddings cluster **by surgery more than by phase**, most strongly for the video models (SurgMotion silhouette 0.21).
- P5–P6 are the most similar pair of phase centroids for 3 of 5 models (cosine 0.87–0.93) and the second most similar for the other two.
- A training-free nearest-neighbour test already reaches **0.27–0.33 macro F1**, which is above every zero-shot result.
- **15 fps brings no gain over 1 fps**, so 1 fps is used from here on.

---

## 5. Zero-shot: near the baseline

![Zero-shot vs baselines](report_figures/3__zero_shot_analysis/cell08_0.png)

| 7 phases, held-out | HecVL | SurgVLP | PeskaVLP | SurgCLIP | Majority |
|---|---|---|---|---|---|
| Macro F1 | 0.13 | 0.10 | **0.18** | **0.18** | 0.10 |
| Macro IoU | 0.09 | 0.06 | 0.14 | 0.12 | 0.07 |

- Accuracy **never beats always predicting the majority phase** (0.43).
- Only **P4 (hernia dissection)** and **P5 (mesh)** are recognised from text.

---

## 6. Why zero-shot fails

![Prediction bias](report_figures/3__zero_shot_analysis/cell16_0.png)

- **Predictions collapse onto one phase.** For example, HecVL predicts P1 for 66% of frames.
- **Badly over-confident:** confidence is about 0.9 whether the prediction is right or wrong, and calibration error is 0.6–0.87.
- Smoothing over time adds little (about +0.02 on average). The **HMM decoder makes results worse**.
- The problem is the **link between the text prompts and the images**, not the image features. The nearest-neighbour test on the same features does better.

---

## 7. Merging phases helps zero-shot

![Zero-shot across merge schemes](report_figures/3__zero_shot_analysis/cell30_0.png)

| Zero-shot macro F1 (held-out) | 7 | P5+P6 | P3+P4_P5+P6 | P2+P3+P4_P5+P6 |
|---|---|---|---|---|
| Best model | 0.18 | **0.32** (SurgVLP) | 0.23 | **0.35** (SurgCLIP) |
| Majority baseline | 0.10 | 0.12 | 0.19 | 0.28 |

- **P5+P6** is the merge the visual similarity justifies. It triples SurgVLP's score.
- The larger merges also raise the baseline, so part of their gain is simply having fewer classes.

---

## 8. Trained heads: a large jump

![Heads vs zero-shot](report_figures/4__results/cell32_0.png)

**Best result on the 7 phases: HecVL + causal TCN, averaged over 3 seeds**

| | Macro F1 | Accuracy | Macro IoU |
|---|---|---|---|
| Trained head | **0.53** | **0.61** | **0.42** |
| Best zero-shot | 0.18 | 0.36 | 0.14 |
| Majority baseline | 0.10 | 0.43 | 0.07 |

- Training adds **+0.12 to +0.54 macro F1** in every model × scheme combination.
- IoU becomes **about 6× the baseline and 3× zero-shot**.
- **HecVL was the worst zero-shot model and is the best trained model.**

---

## 9. The temporal head is the main lever

![Head variants](report_figures/4__results/cell08_0.png)

| 7 phases, macro F1 | Linear | MLP | **TCN** |
|---|---|---|---|
| HecVL | 0.26 | 0.28 | **0.53** |
| SurgCLIP | 0.36 | 0.36 | **0.47** |
| PeskaVLP | 0.28 | 0.32 | **0.45** |

- The TCN wins in **19 of 20** model × scheme combinations. Edit score rises from about 0.01 to 0.2–0.75.
- Smoothing predictions afterwards helps the frame heads (+0.05) but **hurts the TCN**.
- TCN results vary a lot between seeds (std up to 0.09), so the **3-seed average** is the safe default.

---

## 10. What the model gets right and wrong

![Predicted timelines](report_figures/4__results/cell22_0.png)

| F1 per phase (best model) | P0 | P1 | P2 | P3 | P4 | P5 | P6 |
|---|---|---|---|---|---|---|---|
| Trained head | 0.74 | 0.46 | 0.48 | 0.41 | 0.72 | 0.69 | 0.76 |
| Zero-shot | 0.11 | 0.09 | 0.10 | 0.08 | 0.47 | 0.62 | 0.18 |

- Errors are between **neighbouring phases**: P3 gets absorbed into P4, pat05's 14-minute incision is missed, and P5→P6 switches too early.
- The models still switch phase **2–8× more often** than the ground truth.

---

## 11. Merges for trained heads: the absolute score rises, the advantage doesn't

![Heads across merge schemes](report_figures/4__results/cell28_0.png)

| Best model (held-out) | 7 | P5+P6 | P3+P4_P5+P6 | P2+P3+P4_P5+P6 |
|---|---|---|---|---|
| Model | HecVL TCN | HecVL TCN | HecVL TCN | SurgVLP linear + EMA |
| Macro F1 | 0.53 | 0.47 | 0.60 | **0.74** |
| Macro IoU | 0.42 | 0.39 | 0.50 | **0.68** |
| Accuracy | 0.61 | 0.62 | 0.74 | **0.87** |
| Majority F1 | 0.10 | 0.12 | 0.19 | 0.28 |

- **P5+P6 does not help the heads**, because they already separate P5 and P6 (F1 0.53–0.76 for most models).
- **Every metric clears 60% only with 4 classes**, and that grouping is very coarse.
- The best model's lead over the baseline stays about the same (+0.36 to +0.46 F1).

---

## 12. Recommended configuration for live video

**HecVL → causal TCN (3-seed average) → 31 s causal EMA, at 1 fps**

| 7 phases, held-out predictions | F1 | Acc | IoU | Edit | Switches / surgery (true 5.1) | Backward | Detection delay |
|---|---|---|---|---|---|---|---|
| HecVL TCN, raw | **0.53** | **0.61** | **0.42** | 0.20 | 34.9 | 14.7 | 19 s |
| **HecVL TCN + EMA 31 s** | 0.50 | 0.60 | 0.39 | **0.76** | **7.3** | **1.0** | 15 s |
| SurgCLIP TCN, raw | 0.47 | 0.50 | 0.38 | 0.50 | 12.1 | 3.4 | 7.5 s |

- Smoothing **cuts false phase switches about 5×** for a cost of 0.03 F1.
- **Fully causal** (past frames only) and uses the **cheapest encoder**: one ResNet-50 frame per second.
- Expect phase changes to be reported about **15 s late**; about **6%** are missed (mostly the short P1).
- The smoothing window was chosen on these 7 surgeries, so it **must be confirmed on new surgeries**. This is a research prototype, not clinically validated.

---

## 13. Takeaways

1. **Zero-shot text prompting does not solve fine-grained phase recognition** (F1 0.18, around the baseline).
2. **The features are good, the text link is weak.** Simple trained heads reach F1 0.53 / IoU 0.42 on 7 phases.
3. **Temporal modelling (TCN) matters more than which encoder you use.**
4. **Merging phases** is essential for zero-shot but not for trained heads. Always compare against the baseline.
5. **Remaining errors are at phase boundaries.** Light causal smoothing fixes most false switches; an order-aware decoder is the next step.
6. **For live use:** HecVL + TCN + 31 s EMA gives F1 0.50, edit 0.76 and about 15 s detection delay.

---

## 14. Limitations and next steps

**Limitations:** only 7 surgeries and a single annotator. Differences under about 0.05 F1 are within the noise.

**Next:**
- **Error analysis** (notebook 5): P3/P4 boundaries, the hardest surgeries (pat01, pat05).
- **Order-aware decoding** on calibrated probabilities, since the current HMM hurts.
- **Combine encoders**: HecVL is strongest on P1–P4, SurgCLIP on P5/P6.
- Ablations: preprocessing, class weights, TCN size.
- Bridge zero-shot and training: use the text prompts to initialise the heads, or few-shot adaptation.

---

# Thank you, questions?

Full details: `PROGRESS_REPORT.md`
