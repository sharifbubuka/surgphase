import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from surgphase.config import (
    DEMO_RECOGNIZER_FILE,
    EMBEDDINGS_DIR,
    HMM_PSEUDOCOUNT,
    MODEL_NUM_FRAMES,
    MODEL_WEIGHTS_DIR,
    MODELS,
    PHASE_GROUP_FILE,
    PREPROCESSORS,
    PROMPT_STYLES,
    PROMPTS_FILE,
    RECOGNIZERS_DIR,
    ROOT_DIR,
    SMOOTHING_SECONDS,
    TEMPORAL_METHODS,
    ZERO_SHOT_TEMPERATURE,
)
from surgphase.data import (
    EncodingSpec,
    PhaseGroup,
    Prompts,
    Surgery,
    load_phase_group,
    load_prompts,
    load_surgeries,
    ordered_phases,
)
from surgphase.eval import (
    MetricsResult,
    leave_one_surgery_out,
    predictions_file,
    save_predictions,
    score,
)
from surgphase.finetuning import (
    HEAD_TYPES,
    SequenceHead,
    SequenceHeadConfig,
    TrainingConfig,
    build_head,
    fit,
    fit_sequence,
    frame_split,
    predict_logits,
    sequence_split,
)
from surgphase.inference import RecognizerSpec, load_or_encode, save_recognizer
from surgphase.models import BaseVisionLanguageModel, default_device, find_weights, load_model
from surgphase.temporal import HMM_METHODS, Decoding, PhaseHMM, decodings, leave_one_out_hmms
from surgphase.zeroshot import phase_prompts, text_classifier, zero_shot_probabilities

SOURCES = ("zeroshot", "frame_head", "sequence_head")
HEAD_SOURCES = ("frame_head", "sequence_head")
PROTOCOLS = ("loso", "test")


@dataclass(frozen=True)
class Selection:
    variant: str
    seed: str | None
    decoding: Decoding
    f1_macro: float


@dataclass(frozen=True)
class Prediction:
    source: str
    variant: str
    surgery_id: str
    probabilities: np.ndarray
    seed: str | None = None

    @property
    def file_variant(self) -> str:
        if self.seed is None:
            return self.variant
        if self.seed == "ensemble":
            return f"{self.variant}_ensemble"
        return f"{self.variant}_seed{self.seed}"


@dataclass(frozen=True)
class EvaluationRecord:
    phase_group: str
    spec: EncodingSpec
    fps: float
    prediction: Prediction
    decoding: Decoding
    metrics: MetricsResult
    predictions_file: Path

    def to_row(self) -> dict:
        return {
            "phase_group": self.phase_group,
            "model": self.spec.model,
            "preprocessor": self.spec.preprocessor,
            "fps": self.fps,
            "clip_length": self.spec.clip_length,
            "clip_stride": self.spec.clip_stride,
            "source": self.prediction.source,
            "variant": self.prediction.variant,
            "seed": self.prediction.seed,
            "surgery_id": self.prediction.surgery_id,
            **asdict(self.decoding),
            **asdict(self.metrics),
            "predictions_file": self.predictions_file.as_posix(),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate models per surgery from cached embeddings: probabilities from each "
        "source, every temporal decoding, one CSV row per (model, fps, source, decoding, surgery). "
        "Writes <output-dir>/metrics.csv, <output-dir>/run.json and per-frame probabilities under "
        "<output-dir>/predictions (the predictions_file column points at them)."
    )
    parser.add_argument("--annotations", type=Path, required=True, help="Annotated frames CSV")
    parser.add_argument(
        "--protocol",
        choices=PROTOCOLS,
        default="loso",
        help="loso: leave-one-surgery-out over the train split; test: train once on the train "
        "split with the configuration chosen in --selection and score the test split",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        nargs="+",
        help="LOSO metrics.csv files the test protocol picks each model's best configuration from",
    )
    parser.add_argument("--recognizers-dir", type=Path, default=RECOGNIZERS_DIR)
    parser.add_argument("--demo-file", type=Path, default=DEMO_RECOGNIZER_FILE)
    parser.add_argument("--fps", type=float, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_NUM_FRAMES), default=MODELS)
    parser.add_argument(
        "--surgeries", nargs="+", help="Default: every train-split surgery in the CSV (loso only)"
    )
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument(
        "--prompt-styles",
        nargs="+",
        choices=PROMPT_STYLES,
        default=PROMPT_STYLES,
        help="Zero-shot is run per style and with all of them combined",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=PROMPTS_FILE,
        help="Zero-shot prompts JSON keyed by phase id",
    )
    parser.add_argument("--temperature", type=float, default=ZERO_SHOT_TEMPERATURE)
    parser.add_argument("--head-types", nargs="+", choices=HEAD_TYPES, default=["linear"])
    parser.add_argument(
        "--class-weights", action="store_true", help="Weight head losses by inverse phase frequency"
    )
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--sequence-stages", type=int, default=SequenceHeadConfig.num_stages)
    parser.add_argument("--sequence-layers", type=int, default=SequenceHeadConfig.num_layers)
    parser.add_argument(
        "--sequence-lr", type=float, default=5e-4, help="Learning rate for sequence heads"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
        help="Heads are trained once per seed; with several seeds every seed and their "
        "probability average (seed 'ensemble') are evaluated",
    )
    parser.add_argument(
        "--temporal-methods", nargs="+", choices=TEMPORAL_METHODS, default=TEMPORAL_METHODS
    )
    parser.add_argument("--smoothing-seconds", type=float, nargs="+", default=SMOOTHING_SECONDS)
    parser.add_argument("--hmm-pseudocount", type=float, default=HMM_PSEUDOCOUNT)
    parser.add_argument("--preprocessor", choices=PREPROCESSORS, default="native")
    parser.add_argument("--clip-stride", type=int, default=1)
    parser.add_argument("--frames-root", type=Path, default=ROOT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--weights-dir", type=Path, default=MODEL_WEIGHTS_DIR)
    parser.add_argument("--output-dir", type=Path, required=True, help="Run directory")
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--batch-size", type=int, help="Default: 64 for image models, 4 for clip models"
    )
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    if args.protocol == "test" and not args.selection:
        parser.error("--protocol test needs --selection")
    return args


def zeroshot_predictions(
    args: argparse.Namespace,
    encoder: BaseVisionLanguageModel,
    phase_group: PhaseGroup,
    prompts: dict[str, Prompts],
    embeddings: dict[str, torch.Tensor],
    variants: list[list[str]],
) -> Iterator[Prediction]:
    for styles in variants:
        classifier = text_classifier(encoder, phase_prompts(phase_group, prompts, styles))
        for surgery_id, surgery_embeddings in embeddings.items():
            yield Prediction(
                "zeroshot",
                "+".join(styles),
                surgery_id,
                zero_shot_probabilities(encoder, surgery_embeddings, classifier, args.temperature),
            )


def prompt_style_variants(styles: list[str]) -> list[list[str]]:
    variants = [[style] for style in styles]
    if len(styles) > 1:
        variants.append(list(styles))
    return variants


def seeded_predictions(
    seeds: list[int], source: str, variant: str, surgery_id: str, probabilities: list[np.ndarray]
) -> Iterator[Prediction]:
    if len(seeds) == 1:
        yield Prediction(source, variant, surgery_id, probabilities[0])
        return
    for seed, member in zip(seeds, probabilities, strict=True):
        yield Prediction(source, variant, surgery_id, member, str(seed))
    yield Prediction(source, variant, surgery_id, np.mean(probabilities, axis=0), "ensemble")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def tcn_variant(stages: int, layers: int) -> str:
    return f"tcn{stages}x{layers}"


def parse_tcn_variant(variant: str) -> tuple[int, int]:
    stages, layers = variant.removeprefix("tcn").split("x")
    return int(stages), int(layers)


def head_variants(args: argparse.Namespace, source: str) -> list[str]:
    if source == "frame_head":
        return list(args.head_types)
    return [tcn_variant(args.sequence_stages, args.sequence_layers)]


def train_heads(
    args: argparse.Namespace,
    source: str,
    variant: str,
    surgeries: dict[str, Surgery],
    embeddings: dict[str, torch.Tensor],
    train: list[str],
    val: str,
    num_phases: int,
) -> list[torch.nn.Module]:
    embedding_dim = next(iter(embeddings.values())).shape[1]
    heads = []
    for seed in args.seeds:
        set_seed(seed)
        if source == "frame_head":
            head = build_head(variant, embedding_dim, num_phases)
            fit(
                head,
                frame_split(surgeries, embeddings, train),
                frame_split(surgeries, embeddings, [val]),
                num_phases,
                TrainingConfig(epochs=args.epochs, class_weights=args.class_weights),
                args.device,
            )
        else:
            stages, layers = parse_tcn_variant(variant)
            head = SequenceHead(
                SequenceHeadConfig(
                    embedding_dim=embedding_dim,
                    num_phases=num_phases,
                    num_stages=stages,
                    num_layers=layers,
                )
            )
            fit_sequence(
                head,
                sequence_split(surgeries, embeddings, train),
                sequence_split(surgeries, embeddings, [val]),
                num_phases,
                TrainingConfig(
                    epochs=args.epochs, lr=args.sequence_lr, class_weights=args.class_weights
                ),
                args.device,
            )
        heads.append(head)
    return heads


def head_probabilities(
    heads: list[torch.nn.Module], embeddings: torch.Tensor, device: str
) -> list[np.ndarray]:
    return [predict_logits(head, embeddings, device).softmax(dim=1).numpy() for head in heads]


def loso_head_predictions(
    args: argparse.Namespace,
    source: str,
    surgeries: dict[str, Surgery],
    embeddings: dict[str, torch.Tensor],
    num_phases: int,
) -> Iterator[Prediction]:
    for variant in head_variants(args, source):
        for fold in leave_one_surgery_out(list(surgeries)):
            heads = train_heads(
                args, source, variant, surgeries, embeddings, list(fold.train), fold.val, num_phases
            )
            yield from seeded_predictions(
                args.seeds,
                source,
                variant,
                fold.held_out,
                head_probabilities(heads, embeddings[fold.held_out], args.device),
            )


def evaluate_predictions(
    surgeries: dict[str, Surgery],
    predictions: Iterator[Prediction],
    phase_group: PhaseGroup,
    spec: EncodingSpec,
    fps: float,
    predictions_dir: Path,
    variants: list[Decoding],
    hmms: dict[str, PhaseHMM],
) -> list[EvaluationRecord]:
    probabilities = defaultdict(dict)
    records = []
    for prediction in predictions:
        surgery = surgeries[prediction.surgery_id]
        file = predictions_file(spec, fps, prediction.source, prediction.file_variant)
        probabilities[file][surgery.id] = prediction.probabilities.astype(np.float32)
        for decoding in variants:
            hmm = hmms[surgery.id] if decoding.method in HMM_METHODS else None
            labels = decoding.apply(prediction.probabilities, surgery.fps, hmm)
            records.append(
                EvaluationRecord(
                    phase_group.name,
                    spec,
                    fps,
                    prediction,
                    decoding,
                    score(surgery.labels, labels, surgery.fps),
                    file,
                )
            )
    for file, per_surgery in probabilities.items():
        save_predictions(predictions_dir / file, per_surgery)
    return records


def select_configurations(
    selection_files: list[Path], train_ids: list[str], test_ids: list[str], ensemble: bool
) -> dict[tuple[str, str], Selection]:
    rows = pd.concat(
        [pd.read_csv(path, dtype={"seed": "string"}) for path in selection_files], ignore_index=True
    )
    leaked = sorted(set(rows["surgery_id"]) & set(test_ids))
    if leaked:
        raise ValueError(f"selection results contain test surgeries {leaked}")
    rows["seed"] = rows["seed"].fillna("")
    rows["window_seconds"] = rows["window_seconds"].astype(float)
    selections = {}
    for (model, source), group in rows.groupby(["model", "source"]):
        if source in HEAD_SOURCES:
            group = group[group["seed"] == ("ensemble" if ensemble else "")]
        scores = group.groupby(["variant", "seed", "method", "window_seconds"], dropna=False)[
            "f1_macro"
        ].agg(["mean", "count"])
        scores = scores[scores["count"] == len(train_ids)]
        if scores.empty:
            continue
        variant, seed, method, window = scores["mean"].idxmax()
        selections[(model, source)] = Selection(
            variant,
            seed or None,
            Decoding(method, None if pd.isna(window) else float(window)),
            float(scores["mean"].max()),
        )
    return selections


def report_best(model_name: str, fps: float, source: str, records: list[EvaluationRecord]) -> None:
    per_config = defaultdict(list)
    for record in records:
        per_config[(record.prediction.variant, record.prediction.seed, record.decoding)].append(
            record.metrics.f1_macro
        )
    (variant, seed, decoding), scores = max(per_config.items(), key=lambda item: np.mean(item[1]))
    print(
        f"{model_name} @ {fps:g} fps {source}: {len(records)} rows, highest mean f1_macro over "
        f"{len(scores)} surgeries {np.mean(scores):.3f} ({variant}, seed {seed}, "
        f"{decoding.method}, window {decoding.window_seconds})"
    )


def main() -> int:
    args = parse_args()
    phase_group = load_phase_group(PHASE_GROUP_FILE)
    prompts = load_prompts(args.prompts)
    num_phases = len(phase_group.phases)
    phase_ids = tuple(phase.id for phase in ordered_phases(phase_group))
    predictions_dir = args.output_dir / "predictions"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.json").open("w", encoding="utf-8") as file:
        json.dump(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            file,
            indent=2,
            default=str,
        )
    records = []
    recognizers = []
    for fps in args.fps:

        def surgeries_in(
            split: str, surgery_ids: list[str] | None = None, fps: float = fps
        ) -> dict[str, Surgery]:
            return load_surgeries(
                args.annotations,
                phase_group,
                args.frames_root,
                fps,
                surgery_ids,
                split=split,
            )

        train = surgeries_in("train", args.surgeries if args.protocol == "loso" else None)
        test = surgeries_in("test") if args.protocol == "test" else {}
        surgeries = {**train, **test}
        train_ids = list(train)
        if args.protocol == "loso":
            scored = train
            hmms = leave_one_out_hmms(
                {s.id: s.labels for s in train.values()}, num_phases, args.hmm_pseudocount
            )
            all_decodings = decodings(args.temporal_methods, args.smoothing_seconds)
        else:
            scored = test
            hmm = PhaseHMM.fit([s.labels for s in train.values()], num_phases, args.hmm_pseudocount)
            hmms = dict.fromkeys(test, hmm)
            selections = select_configurations(
                args.selection, train_ids, list(test), len(args.seeds) > 1
            )
            print(f"Test protocol: train on {train_ids}, score {list(test)}")

        for model_name in args.models:
            spec = EncodingSpec.for_model(model_name, args.preprocessor, args.clip_stride)
            weights = find_weights(args.weights_dir, model_name)

            @cache
            def encoder(model_name=model_name, weights=weights):
                return load_model(model_name, args.device, weights, args.preprocessor)

            embeddings = {
                surgery_id: load_or_encode(
                    args.cache_dir,
                    spec,
                    surgery,
                    encoder,
                    args.batch_size or spec.batch_size,
                    args.num_workers,
                )
                for surgery_id, surgery in surgeries.items()
            }
            scored_embeddings = {surgery_id: embeddings[surgery_id] for surgery_id in scored}
            for source in args.sources:
                selection = None
                variants = all_decodings if args.protocol == "loso" else None
                if args.protocol == "test":
                    selection = selections.get((model_name, source))
                    if selection is None:
                        print(f"{model_name} {source}: no LOSO selection, skipping")
                        continue
                    variants = [selection.decoding]
                if source == "zeroshot":
                    if not isinstance(encoder(), BaseVisionLanguageModel):
                        print(f"{model_name} has no text encoder: skipping zeroshot")
                        continue
                    styles = (
                        prompt_style_variants(args.prompt_styles)
                        if selection is None
                        else [selection.variant.split("+")]
                    )
                    predictions = zeroshot_predictions(
                        args, encoder(), phase_group, prompts, scored_embeddings, styles
                    )
                elif selection is None:
                    predictions = loso_head_predictions(args, source, train, embeddings, num_phases)
                else:
                    val = train_ids[-1]
                    heads = train_heads(
                        args,
                        source,
                        selection.variant,
                        surgeries,
                        embeddings,
                        train_ids[:-1],
                        val,
                        num_phases,
                    )
                    predictions = (
                        prediction
                        for surgery_id in test
                        for prediction in seeded_predictions(
                            args.seeds,
                            source,
                            selection.variant,
                            surgery_id,
                            head_probabilities(heads, embeddings[surgery_id], args.device),
                        )
                        if prediction.seed == selection.seed
                    )
                    recognizer_spec = RecognizerSpec(
                        encoding=spec,
                        fps=fps,
                        source=source,
                        variant=selection.variant,
                        seeds=tuple(args.seeds),
                        decoding=selection.decoding,
                        phase_ids=phase_ids,
                        train_surgeries=tuple(train_ids[:-1]),
                        val_surgery=val,
                        selection_f1_macro=selection.f1_macro,
                    )
                    directory = save_recognizer(
                        args.recognizers_dir / model_name / source / selection.variant,
                        recognizer_spec,
                        heads,
                        hmm if selection.decoding.method in HMM_METHODS else None,
                    )
                    recognizers.append((selection.f1_macro, directory, recognizer_spec))
                new_records = evaluate_predictions(
                    scored, predictions, phase_group, spec, fps, predictions_dir, variants, hmms
                )
                if not new_records:
                    continue
                records += new_records
                report_best(model_name, fps, source, new_records)
            encoder.cache_clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    metrics_path = args.output_dir / "metrics.csv"
    pd.DataFrame([record.to_row() for record in records]).to_csv(metrics_path, index=False)
    print(f"Wrote {len(records)} rows to {metrics_path}")
    if recognizers:
        f1_macro, directory, recognizer_spec = max(recognizers, key=lambda item: item[0])
        args.demo_file.parent.mkdir(parents=True, exist_ok=True)
        args.demo_file.write_text(
            json.dumps(
                {
                    "recognizer": (
                        directory.resolve().relative_to(ROOT_DIR).as_posix()
                        if directory.resolve().is_relative_to(ROOT_DIR)
                        else directory.resolve().as_posix()
                    ),
                    "model": recognizer_spec.encoding.model,
                    "source": recognizer_spec.source,
                    "variant": recognizer_spec.variant,
                    "selection_f1_macro": f1_macro,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Demo recognizer: {directory} (LOSO f1_macro {f1_macro:.3f}) -> {args.demo_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
