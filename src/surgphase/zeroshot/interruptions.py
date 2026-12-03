import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve

from surgphase.models.base import BaseVisionLanguageModel
from surgphase.zeroshot.classifier import text_classifier

INTERRUPTION_CLASSES = ("operating", "interrupted")


def load_interruption_prompts(file_path: str | Path) -> list[list[str]]:
    with Path(file_path).open(encoding="utf-8") as file:
        prompts = json.load(file)
    return [prompts[name] for name in INTERRUPTION_CLASSES]


def interruption_classifier(
    model: BaseVisionLanguageModel, prompts: list[list[str]]
) -> torch.Tensor:
    return text_classifier(model, prompts)


@torch.no_grad()
def interruption_scores(
    model: BaseVisionLanguageModel, video_embeddings: torch.Tensor, classifier: torch.Tensor
) -> np.ndarray:
    video = F.normalize(model.project_video(video_embeddings).float(), dim=-1)
    similarity = video @ classifier.to(video.device).T
    interrupted = similarity[:, INTERRUPTION_CLASSES.index("interrupted")]
    operating = similarity[:, INTERRUPTION_CLASSES.index("operating")]
    return (interrupted - operating).cpu().numpy()


def detect_interruptions(
    model: BaseVisionLanguageModel,
    video_embeddings: torch.Tensor,
    classifier: torch.Tensor,
    threshold: float = 0.0,
) -> np.ndarray:
    return interruption_scores(model, video_embeddings, classifier) > threshold


def calibrate_threshold(
    scores: Sequence[np.ndarray], interrupted: Sequence[np.ndarray], beta: float
) -> float:
    precision, recall, thresholds = precision_recall_curve(
        np.concatenate(interrupted), np.concatenate(scores)
    )
    weight = beta**2
    denominator = weight * precision[:-1] + recall[:-1]
    f_beta = np.divide(
        (1 + weight) * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(np.nextafter(thresholds[int(np.argmax(f_beta))], -np.inf))
