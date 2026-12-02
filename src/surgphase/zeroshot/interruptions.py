import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
def detect_interruptions(
    model: BaseVisionLanguageModel, video_embeddings: torch.Tensor, classifier: torch.Tensor
) -> np.ndarray:
    video = F.normalize(model.project_video(video_embeddings).float(), dim=-1)
    return (video @ classifier.T).argmax(dim=1).numpy() == INTERRUPTION_CLASSES.index("interrupted")
