import json
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from surgphase.data.encoding import EncodingSpec
from surgphase.finetuning.head import PhaseHead, load_head, save_head
from surgphase.finetuning.sequence_head import SequenceHead
from surgphase.models.base import BaseVideoEncoder
from surgphase.temporal import Decoding, OnlineDecoder, PhaseHMM
from surgphase.zeroshot.interruptions import detect_interruptions

RECOGNIZER_FILE = "recognizer.json"
HMM_FILE = "hmm.npz"


@dataclass(frozen=True)
class RecognizerSpec:
    encoding: EncodingSpec
    fps: float
    source: str
    variant: str
    seeds: tuple[int, ...]
    decoding: Decoding
    phase_ids: tuple[str, ...]
    train_surgeries: tuple[str, ...]
    val_surgery: str
    selection_f1_macro: float

    def to_json(self) -> dict:
        return {
            **asdict(self),
            "seeds": list(self.seeds),
            "phase_ids": list(self.phase_ids),
            "train_surgeries": list(self.train_surgeries),
        }

    @classmethod
    def from_json(cls, data: dict) -> "RecognizerSpec":
        return cls(
            encoding=EncodingSpec(**data["encoding"]),
            fps=float(data["fps"]),
            source=data["source"],
            variant=data["variant"],
            seeds=tuple(data["seeds"]),
            decoding=Decoding(**data["decoding"]),
            phase_ids=tuple(data["phase_ids"]),
            train_surgeries=tuple(data["train_surgeries"]),
            val_surgery=data["val_surgery"],
            selection_f1_macro=float(data["selection_f1_macro"]),
        )


def save_recognizer(
    directory: str | Path,
    spec: RecognizerSpec,
    heads: Sequence[PhaseHead | SequenceHead],
    hmm: PhaseHMM | None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if len(heads) != len(spec.seeds):
        raise ValueError(f"{len(heads)} heads for {len(spec.seeds)} seeds")
    for seed, head in zip(spec.seeds, heads, strict=True):
        save_head(head, directory / f"seed{seed}.pt")
    if hmm is not None:
        np.savez(
            directory / HMM_FILE, transition=hmm.transition, initial=hmm.initial, prior=hmm.prior
        )
    (directory / RECOGNIZER_FILE).write_text(json.dumps(spec.to_json(), indent=2), encoding="utf-8")
    return directory


def load_recognizer(
    directory: str | Path, device: str | torch.device = "cpu"
) -> tuple[RecognizerSpec, list[PhaseHead | SequenceHead], PhaseHMM | None]:
    directory = Path(directory)
    spec = RecognizerSpec.from_json(json.loads((directory / RECOGNIZER_FILE).read_text("utf-8")))
    heads = [load_head(directory / f"seed{seed}.pt", device) for seed in spec.seeds]
    hmm = None
    if (directory / HMM_FILE).is_file():
        with np.load(directory / HMM_FILE) as data:
            hmm = PhaseHMM(data["transition"], data["initial"], data["prior"])
    return spec, heads, hmm


@dataclass(frozen=True)
class Recognition:
    index: int
    probabilities: np.ndarray
    smoothed: np.ndarray
    phase_index: int
    warming_up: bool
    interrupted: bool


class OnlineRecognizer:
    def __init__(
        self,
        encoder: BaseVideoEncoder,
        spec: RecognizerSpec,
        heads: Sequence[PhaseHead | SequenceHead],
        hmm: PhaseHMM | None,
        interruption_classifier: torch.Tensor | None = None,
        interruption_threshold: float = 0.0,
    ):
        if encoder.name != spec.encoding.model:
            raise ValueError(f"encoder {encoder.name} does not match {spec.encoding.model}")
        self.encoder = encoder
        self.spec = spec
        self.heads = [head.to(encoder.device).eval() for head in heads]
        if spec.decoding.hold_interruptions and interruption_classifier is None:
            raise ValueError("holding interruptions needs an interruption classifier")
        self.interruption_classifier = interruption_classifier
        self.interruption_threshold = interruption_threshold
        self.decoder = OnlineDecoder(spec.decoding, spec.fps, hmm)
        self.history = (spec.encoding.clip_length - 1) * spec.encoding.clip_stride + 1
        self.offsets = (
            torch.arange(spec.encoding.clip_length - 1, -1, -1) * spec.encoding.clip_stride
        )
        self.reset()

    @property
    def is_sequence_model(self) -> bool:
        return all(getattr(head, "is_sequence_model", False) for head in self.heads)

    def reset(self) -> None:
        self.frames: deque[torch.Tensor] = deque(maxlen=self.history)
        self.embeddings: list[torch.Tensor] = []
        self.index = -1
        self.decoder.reset()

    @torch.no_grad()
    def step(self, frame: Image.Image) -> Recognition:
        self.index += 1
        self.frames.append(self.encoder.preprocessor(frame.convert("RGB")))
        buffer = torch.stack(list(self.frames))
        positions = (len(buffer) - 1 - self.offsets).clamp(min=0)
        embedding = self.encoder.encode_video(buffer[positions].unsqueeze(0)).float()[0]
        self.embeddings.append(embedding.to(self.encoder.device))
        if self.is_sequence_model:
            sequence = torch.stack(self.embeddings)
            logits = [head(sequence)[-1] for head in self.heads]
        else:
            logits = [
                head(embedding.unsqueeze(0).to(self.encoder.device))[0] for head in self.heads
            ]
        probabilities = torch.stack([item.softmax(dim=0) for item in logits]).mean(dim=0)
        probabilities = probabilities.cpu().numpy().astype(np.float64)
        interrupted = self.interruption_classifier is not None and bool(
            detect_interruptions(
                self.encoder,
                embedding.unsqueeze(0).to(self.encoder.device),
                self.interruption_classifier,
                self.interruption_threshold,
            )[0]
        )
        phase_index = self.decoder.update(probabilities, interrupted)
        smoothed = probabilities if self.decoder.smoothed is None else self.decoder.smoothed
        return Recognition(
            index=self.index,
            probabilities=probabilities,
            smoothed=smoothed,
            phase_index=phase_index,
            interrupted=interrupted,
            warming_up=self.index + 1 < self.spec.encoding.clip_length,
        )
