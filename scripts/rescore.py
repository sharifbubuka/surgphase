import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from surgphase.config import (
    ANNOTATIONS_DIR,
    ANNOTATIONS_FILE,
    EMBEDDINGS_DIR,
    HMM_PSEUDOCOUNT,
    INTERRUPTION_F_BETA,
    INTERRUPTION_PROMPTS_FILE,
    MODEL_WEIGHTS_DIR,
    MODELS,
    PHASE_GROUP_FILE,
    PREPROCESSORS,
    ROOT_DIR,
    SMOOTHING_SECONDS,
    TEMPORAL_METHODS,
    UNLABELLED,
    VISION_LANGUAGE_MODELS,
)
from surgphase.data import (
    EncodingSpec,
    Surgery,
    interruption_mask,
    load_interruptions,
    load_phase_group,
    load_surgeries,
)
from surgphase.eval import F1Macro, load_predictions, save_predictions, score
from surgphase.inference import load_or_encode
from surgphase.models import default_device, find_weights, load_model
from surgphase.temporal import Decoding, PhaseHMM, decodings, leave_one_out_hmms
from surgphase.zeroshot import (
    calibrate_threshold,
    interruption_classifier,
    interruption_scores,
    load_interruption_prompts,
)

BASE_METHODS = tuple(method for method in TEMPORAL_METHODS if method != "hmm_forward")
DWELL_SECONDS = [5.0, 10.0, 20.0, 30.0]
F1_SLACK = 0.01


@dataclass(frozen=True)
class PredictionsFile:
    path: Path
    relative: Path
    spec: EncodingSpec
    fps: float
    source: str
    variant: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rescore saved per-frame predictions with the decoder ladder "
        "(best smoothing, left-to-right HMM, dwell rule, interruption hold, hard forward rule). "
        "Writes <output-dir>/metrics.csv, <output-dir>/detector.csv, <output-dir>/run.json and "
        "the detected interruptions per encoding under <output-dir>/interruptions."
    )
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_FILE)
    parser.add_argument("--interruptions-dir", type=Path, default=ANNOTATIONS_DIR / "default")
    parser.add_argument(
        "--loso-dir",
        type=Path,
        required=True,
        help="Evaluation output dir of a LOSO run; its predictions/ select every decoder",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        help="Evaluation output dir of a test run, scored with the LOSO selections",
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--dwell-seconds", type=float, nargs="+", default=DWELL_SECONDS)
    parser.add_argument("--smoothing-seconds", type=float, nargs="+", default=SMOOTHING_SECONDS)
    parser.add_argument("--hmm-pseudocount", type=float, default=HMM_PSEUDOCOUNT)
    parser.add_argument("--interruption-prompts", type=Path, default=INTERRUPTION_PROMPTS_FILE)
    parser.add_argument("--include-seeds", action="store_true")
    parser.add_argument(
        "--no-detector",
        action="store_true",
        help="Skip the interruption detector, and with it the hold step",
    )
    parser.add_argument("--frames-root", type=Path, default=ROOT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--weights-dir", type=Path, default=MODEL_WEIGHTS_DIR)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def predictions_files(
    root: Path, models: list[str], fps: float, include_seeds: bool
) -> list[PredictionsFile]:
    files = []
    for path in sorted(root.glob("*/*/*/*/*.npz")):
        relative = path.relative_to(root)
        model, preprocessor, encoding, source, name = relative.parts
        if model not in models or preprocessor not in PREPROCESSORS:
            continue
        rate, clip = encoding.removeprefix("fps").split("_clip")
        if float(rate) != fps:
            continue
        variant = name.removesuffix(".npz")
        if source != "zeroshot" and not include_seeds and "_seed" in variant:
            continue
        length, stride = (int(value) for value in clip.split("x"))
        spec = EncodingSpec(model, preprocessor, length, stride)
        files.append(PredictionsFile(path, relative, spec, fps, source, variant))
    return files


def interruption_masks(
    surgeries: dict[str, Surgery], interruptions_dir: Path
) -> dict[str, np.ndarray]:
    return {
        surgery_id: interruption_mask(
            load_interruptions(interruptions_dir / f"{surgery_id}.json"),
            len(surgery.labels),
            surgery.fps,
        )
        for surgery_id, surgery in surgeries.items()
    }


def split_f1(labels: np.ndarray, predictions: np.ndarray, mask: np.ndarray) -> float:
    keep = mask & (labels != UNLABELLED)
    if not keep.any():
        return float("nan")
    return F1Macro().compute(labels[keep], predictions[keep])


def score_decoding(
    step: str,
    decoding: Decoding,
    probabilities: dict[str, np.ndarray],
    surgeries: dict[str, Surgery],
    hmms: dict[str, PhaseHMM],
    labelled_interruptions: dict[str, np.ndarray],
    detected: dict[str, np.ndarray] | None,
) -> list[dict]:
    rows = []
    for surgery_id, surgery in surgeries.items():
        mask = None if detected is None else detected[surgery_id]
        predictions = decoding.apply(probabilities[surgery_id], surgery.fps, hmms[surgery_id], mask)
        interrupted = labelled_interruptions[surgery_id]
        rows.append(
            {
                "surgery_id": surgery_id,
                "split": surgery.split,
                "step": step,
                **asdict(decoding),
                **asdict(score(surgery.labels, predictions, surgery.fps)),
                "f1_macro_interrupted": split_f1(surgery.labels, predictions, interrupted),
                "f1_macro_operating": split_f1(surgery.labels, predictions, ~interrupted),
            }
        )
    return rows


def mean_metrics(rows: list[dict]) -> pd.Series:
    return pd.DataFrame(rows)[["f1_macro", "false_switch_rate"]].mean()


def select_dwell(
    candidates: list[tuple[float, list[dict]]],
) -> float:
    means = {seconds: mean_metrics(rows) for seconds, rows in candidates}
    best_f1 = max(mean.f1_macro for mean in means.values())
    eligible = [s for s, mean in means.items() if mean.f1_macro >= best_f1 - F1_SLACK]
    return min(eligible, key=lambda seconds: (means[seconds].false_switch_rate, seconds))


def ladder(
    loso_probabilities: dict[str, np.ndarray],
    loso: dict[str, Surgery],
    loso_hmms: dict[str, PhaseHMM],
    loso_detected: dict[str, np.ndarray] | None,
    labelled: dict[str, np.ndarray],
    dwell_seconds: list[float],
    smoothing_seconds: list[float],
) -> tuple[list[tuple[str, Decoding]], list[dict]]:
    def run(step: str, decoding: Decoding) -> list[dict]:
        detected = loso_detected if decoding.hold_interruptions else None
        return score_decoding(
            step, decoding, loso_probabilities, loso, loso_hmms, labelled, detected
        )

    base = {
        decoding: run("base", decoding)
        for decoding in decodings(list(BASE_METHODS), smoothing_seconds)
    }
    best = max(base, key=lambda decoding: mean_metrics(base[decoding]).f1_macro)
    forward = Decoding("hmm_forward")
    dwell = select_dwell(
        [
            (seconds, run("dwell", replace(forward, dwell_seconds=seconds)))
            for seconds in dwell_seconds
        ]
    )
    steps = [
        ("0_smoothing", best),
        ("1_left_to_right", forward),
        ("2_dwell", replace(forward, dwell_seconds=dwell)),
    ]
    hard = replace(best, dwell_seconds=dwell, forward_only=True)
    if loso_detected is not None:
        steps.append(("3_hold", replace(forward, dwell_seconds=dwell, hold_interruptions=True)))
        hard = replace(hard, hold_interruptions=True)
    steps.append(("ablation_hard_forward", hard))
    holds = [False, True] if loso_detected is not None else [False]
    strict = {
        candidate: run("strict", candidate)
        for candidate in (
            replace(best, dwell_seconds=seconds, strict_order=True, hold_interruptions=held)
            for seconds in dwell_seconds
            for held in holds
        )
    }
    steps.append(
        (
            "4_strict_order",
            max(strict, key=lambda decoding: mean_metrics(strict[decoding]).f1_macro),
        )
    )
    return steps, [row for step, decoding in steps for row in run(step, decoding)]


def detector_rows(
    model: str, detected: dict[str, np.ndarray], labelled: dict[str, np.ndarray]
) -> list[dict]:
    rows = []
    for surgery_id, mask in detected.items():
        truth = labelled[surgery_id]
        rows.append(
            {
                "model": model,
                "surgery_id": surgery_id,
                "interrupted_frames": int(truth.sum()),
                "detected_frames": int(mask.sum()),
                "precision": precision_score(truth, mask, zero_division=0),
                "recall": recall_score(truth, mask, zero_division=0),
                "f1": f1_score(truth, mask, zero_division=0),
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    phase_group = load_phase_group(PHASE_GROUP_FILE)
    num_phases = len(phase_group.phases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, default=str)

    train = load_surgeries(args.annotations, phase_group, args.frames_root, args.fps, split="train")
    test = load_surgeries(args.annotations, phase_group, args.frames_root, args.fps, split="test")
    labelled = interruption_masks({**train, **test}, args.interruptions_dir)
    loso_hmms = leave_one_out_hmms(
        {s.id: s.labels for s in train.values()}, num_phases, args.hmm_pseudocount
    )
    test_hmm = PhaseHMM.fit([s.labels for s in train.values()], num_phases, args.hmm_pseudocount)
    test_hmms = dict.fromkeys(test, test_hmm)
    interruption_prompts = load_interruption_prompts(args.interruption_prompts)

    @cache
    def encoder(model: str, preprocessor: str):
        weights = find_weights(args.weights_dir, model)
        return load_model(model, args.device, weights, preprocessor)

    @cache
    def detected_interruptions(spec: EncodingSpec) -> dict[str, np.ndarray] | None:
        if args.no_detector or spec.model not in VISION_LANGUAGE_MODELS:
            return None
        model = encoder(spec.model, spec.preprocessor)
        classifier = interruption_classifier(model, interruption_prompts)
        scores = {
            surgery_id: interruption_scores(
                model,
                load_or_encode(
                    args.cache_dir,
                    spec,
                    surgery,
                    lambda: model,
                    spec.batch_size,
                    args.num_workers,
                ),
                classifier,
            )
            for surgery_id, surgery in {**train, **test}.items()
        }

        def threshold(calibration_ids: list[str]) -> float:
            return calibrate_threshold(
                [scores[s] for s in calibration_ids],
                [labelled[s] for s in calibration_ids],
                INTERRUPTION_F_BETA,
            )

        test_threshold = threshold(list(train))
        return {
            surgery_id: scores[surgery_id]
            > (
                threshold([s for s in train if s != surgery_id])
                if surgery_id in train
                else test_threshold
            )
            for surgery_id in scores
        }

    metrics, detector, seen_detectors = [], [], set()
    for file in predictions_files(
        args.loso_dir / "predictions", args.models, args.fps, args.include_seeds
    ):
        probabilities = load_predictions(file.path)
        loso = {
            surgery_id: train[surgery_id] for surgery_id in train if surgery_id in probabilities
        }
        if not loso:
            continue
        detected = detected_interruptions(file.spec)
        if detected is not None and file.spec not in seen_detectors:
            seen_detectors.add(file.spec)
            save_predictions(
                args.output_dir / "interruptions" / file.relative.parent.parent / "detected.npz",
                detected,
            )
            detector.extend(
                {"preprocessor": file.spec.preprocessor, "clip_length": file.spec.clip_length}
                | row
                | {"split": {**train, **test}[row["surgery_id"]].split}
                for row in detector_rows(file.spec.model, detected, labelled)
            )
        steps, rows = ladder(
            probabilities,
            loso,
            loso_hmms,
            detected,
            labelled,
            args.dwell_seconds,
            args.smoothing_seconds,
        )
        test_file = None if args.test_dir is None else args.test_dir / "predictions" / file.relative
        if test_file is not None and test_file.exists():
            test_probabilities = load_predictions(test_file)
            scored = {s: test[s] for s in test if s in test_probabilities}
            for step, decoding in steps:
                rows += score_decoding(
                    step,
                    decoding,
                    test_probabilities,
                    scored,
                    test_hmms,
                    labelled,
                    detected if decoding.hold_interruptions else None,
                )
        identity = {
            "model": file.spec.model,
            "preprocessor": file.spec.preprocessor,
            "fps": file.fps,
            "clip_length": file.spec.clip_length,
            "clip_stride": file.spec.clip_stride,
            "source": file.source,
            "variant": file.variant,
            "predictions_file": str(file.relative),
        }
        metrics.extend(identity | row for row in rows)
        dwell = dict(steps)["2_dwell"].dwell_seconds
        strict = dict(steps)["4_strict_order"]
        print(
            f"{file.relative}: smoothing {dict(steps)['0_smoothing']}, dwell {dwell:g}s, "
            f"strict order dwell {strict.dwell_seconds:g}s hold {strict.hold_interruptions}"
        )

    pd.DataFrame(metrics).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(detector).to_csv(args.output_dir / "detector.csv", index=False)
    print(f"Wrote {len(metrics)} rows to {args.output_dir / 'metrics.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
