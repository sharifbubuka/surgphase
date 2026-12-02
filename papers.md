# Papers

Running list of papers behind the models, methods and metrics used in this project, or that came up while choosing them. Append new entries under the matching section; note what each was used for. Entries marked _(unverified)_ came from search results and should be checked against the full paper before citing.

## Models and pretraining

- **SurgVLP**: Yuan, Srivastav, Yu, Mutter, Padoy. *Learning Multi-modal Representations by Watching Hundreds of Surgical Video Lectures.* arXiv:2307.15220 (2023). Used: zero-shot and frozen-embedding backbone. Code: https://github.com/CAMMA-public/SurgVLP
- **HecVL**: Yuan, Srivastav, Mutter, Padoy. *HecVL: Hierarchical Video-Language Pretraining for Zero-shot Surgical Phase Recognition.* MICCAI 2024, arXiv:2405.10075. Used: backbone.
- **PeskaVLP**: Yuan, Srivastav, Mutter, Padoy. *Procedure-Aware Surgical Video-language Pretraining with Hierarchical Knowledge Augmentation.* NeurIPS 2024, arXiv:2410.00263. Used: backbone.
- **SurgCLIP**: citation from the `surgclip` package repository (TODO: fill in). Used: backbone, 16-frame clips.
- **SurgMotion**: citation from https://huggingface.co/CAIR-HKISI/SurgMotion (TODO: fill in). Used: video-encoder backbone, 64-frame clips.
- **CLIP**: Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021, arXiv:2103.00020. Used: the contrastive image-text zero-shot classification scheme and prompt ensembling (averaging the embeddings of several prompts per class) behind both the phase classifier and the interruption detector.
- **Bio_ClinicalBERT**: Alsentzer et al. *Publicly Available Clinical BERT Embeddings.* ClinicalNLP 2019, arXiv:1904.03323. Used: text encoder of the SurgVLP family.

## Phase recognition and temporal models

- **EndoNet / Cholec80**: Twinanda et al. *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos.* IEEE TMI 2017, arXiv:1602.03012. Used: reference benchmark and the standard phase-recognition setup; HMM post-processing baseline.
- **Surgical workflow HMMs**: Padoy et al. *Statistical modeling and recognition of surgical workflow.* Medical Image Analysis 16(3), 2012, doi:10.1016/j.media.2010.10.001. Used: background for the HMM forward filter in `temporal/hmm.py`.
- **HMM tutorial**: Rabiner. *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition.* Proc. IEEE 77(2), 1989. Used: forward filtering (`hmm_filter`) and the left-to-right (Bakis) topology behind `hmm_forward`, which forbids backward transitions.
- **MS-TCN**: Farha, Gall. *MS-TCN: Multi-Stage Temporal Convolutional Network for Action Segmentation.* CVPR 2019, arXiv:1903.01945. Used: sequence head architecture and the truncated-MSE smoothing loss.
- **MS-TCN++**: Li, Farha, Liu, Cheng, Gall. *MS-TCN++: Multi-Stage Temporal Convolutional Network for Action Segmentation.* TPAMI 2020, arXiv:2006.09220. Used: background for the sequence head.
- **TeCNO**: Czempiel et al. *TeCNO: Surgical Phase Recognition with Multi-Stage Temporal Convolutional Networks.* MICCAI 2020, arXiv:2003.10751. Used: causal (online) MS-TCN for surgical phases, as in our causal sequence head.
- **Label smoothing**: Szegedy et al. *Rethinking the Inception Architecture for Computer Vision.* CVPR 2016, arXiv:1512.00567. Used: `label_smoothing` option in the trainer.

## Prediction stability and false switches

- **ARST**: *ARST: Auto-Regressive Surgical Transformer for Phase Recognition from Laparoscopic Videos.* arXiv:2209.01148. Came up: describes "frequently jumped" online predictions caused by low-quality frame features.
- **Neural Finite-State Machines**: *Neural Finite-State Machines for Surgical Phase Recognition.* arXiv:2411.18018. Came up: transition priors for long-term consistency; the closest published counterpart to our left-to-right HMM and hard forward-only ablation.
- **OnlineTAS**: Zhong, Ding, Yao. *OnlineTAS: An Online Baseline for Temporal Action Segmentation.* NeurIPS 2024, arXiv:2411.01122. Used: basis for the dwell rule (`PhaseDecision`), which switches phase only after the new phase has led for k seconds.
- **O-TALC**: Myers et al. *O-TALC: Steps Towards Combating Oversegmentation within Online Action Segmentation.* arXiv:2404.06894. Came up: online temporally aware label cleaning.
- **Evidence-gated transitions** _(unverified)_: Liu et al. *Stabilizing Temporal Inference Dynamics* (full title unverified). arXiv:2605.16387. Came up: Evidence-Gated Transition Predictor and the Temporal Fragmentation Index (TFI) stability metric.
- **TTDF** _(unverified)_: *TTDF: A Two-Stage Framework for Reliable Surgical Phase Transition Detection.* arXiv:2609.14624. Came up: event-level transition evaluation (false and duplicate transitions, localisation error, online delay) and workflow-graph constraints; the nearest precedent for our false switch rate and boundary delay.
- **HTT-Net** _(unverified)_: *HTT-Net: Hierarchical Text-guided Transition Modeling for Surgical Video Phase Recognition.* arXiv:2607.16787. Came up: verifying candidate change points against visual context before and after.

## Camera interruptions (out-of-body frames)

- **OoBNet**: Lavanchy et al. *Preserving privacy in surgical video analysis using a deep learning classifier to identify out-of-body scenes in endoscopic videos.* Scientific Reports 13, 2023, doi:10.1038/s41598-023-36453-1. Used: precedent for treating camera interruptions as a separate per-frame state (ADR 0003); our detector is zero-shot per backbone rather than trained.

## Training and architecture

- **AdamW**: Loshchilov, Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019, arXiv:1711.05101. Used: optimiser for the frame and sequence heads.
- **Cosine annealing**: Loshchilov, Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR 2017, arXiv:1608.03983. Used: cosine learning-rate schedule (without restarts) in the trainer.
- **Early stopping**: Prechelt. *Early Stopping - But When?* In *Neural Networks: Tricks of the Trade*, Springer 1998. Used: patience-based early stopping on the validation surgery.
- **Class weights**: King, Zeng. *Logistic Regression in Rare Events Data.* Political Analysis 9(2), 2001. Used: the "balanced" class-weight heuristic (sklearn `compute_class_weight`) behind `--class-weights`.
- **Dilated convolutions**: Yu, Koltun. *Multi-Scale Context Aggregation by Dilated Convolutions.* ICLR 2016, arXiv:1511.07122. Used: dilated residual layers of the sequence head.
- **Causal dilated convolutions**: van den Oord et al. *WaveNet: A Generative Model for Raw Audio.* arXiv:1609.03499 (2016). Used: past-side padding that makes the sequence head online (ADR 0002).
- **Generic TCNs**: Bai, Kolter, Koltun. *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* arXiv:1803.01271 (2018). Used: background for causal temporal convolutional networks.
- **Deep ensembles**: Lakshminarayanan, Pritzel, Blundell. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017, arXiv:1612.01474. Used: averaging the probabilities of heads trained with different seeds (`--seeds`, the `ensemble` rows).

## Evaluation and metrics

- **Edit score / segmental F1@k**: Lea, Flynn, Vidal, Reiter, Hager. *Temporal Convolutional Networks for Action Segmentation and Detection.* CVPR 2017, arXiv:1611.05267. Used: `EditScore` and `SegmentalF1` in `eval/metrics.py`.
- **Metrics Matter**: Funke, Rivoir, Speidel. *Metrics Matter in Surgical Phase Recognition.* arXiv:2305.13961 (2023). Used: argument against "relaxed boundary" metrics and for reporting how scores are aggregated.
- **Validation practice** _(unverified)_: *Current validation practice undermines surgical AI development.* arXiv:2511.03769. Came up: pitfalls including transition tolerance windows and frame accuracy hiding short phases.
