from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)

from surgphase.config import BOUNDARY_TOLERANCE_SECONDS


@dataclass
class MetricsResult:
    accuracy: float
    f1_macro: float
    iou: float
    precision: float
    recall: float
    false_switch_rate: float
    boundary_delay: float
    missed_boundaries: float
    edit_score: float
    f1_at_10: float
    f1_at_25: float
    f1_at_50: float

    def __repr__(self) -> str:
        return (
            f"MetricsResult(\n"
            f"  accuracy={self.accuracy:.4f},\n"
            f"  f1_macro={self.f1_macro:.4f},\n"
            f"  iou={self.iou:.4f},\n"
            f"  precision={self.precision:.4f},\n"
            f"  recall={self.recall:.4f},\n"
            f"  false_switch_rate={self.false_switch_rate:.4f},\n"
            f"  boundary_delay={self.boundary_delay:.4f},\n"
            f"  missed_boundaries={self.missed_boundaries:.4f},\n"
            f"  edit_score={self.edit_score:.4f},\n"
            f"  f1_at_10={self.f1_at_10:.4f},\n"
            f"  f1_at_25={self.f1_at_25:.4f},\n"
            f"  f1_at_50={self.f1_at_50:.4f}\n"
            f")"
        )


class Metric(Protocol):
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float: ...


class Accuracy:
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return accuracy_score(y_true, y_pred)


class Precision:
    def __init__(self, average: str = "macro"):
        self.average = average

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return precision_score(y_true, y_pred, average=self.average, zero_division=0)


class Recall:
    def __init__(self, average: str = "macro"):
        self.average = average

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return recall_score(y_true, y_pred, average=self.average, zero_division=0)


class F1Macro:
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return f1_score(y_true, y_pred, average="macro", zero_division=0)


class IntersectionOverUnion:
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return jaccard_score(y_true, y_pred, average="macro", zero_division=0)


class Segments(NamedTuple):
    labels: np.ndarray
    starts: np.ndarray
    ends: np.ndarray


def segments(labels: np.ndarray) -> Segments:
    labels = np.asarray(labels)
    if labels.size == 0:
        empty = np.array([], dtype=int)
        return Segments(labels[:0], empty, empty)
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    ends = np.r_[starts[1:], labels.size]
    return Segments(labels[starts], starts, ends)


def transitions(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    if labels.size == 0:
        return np.array([], dtype=int), labels[:0]
    starts = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    return starts, labels[starts]


class TransitionMatch(NamedTuple):
    delays: np.ndarray
    false_switches: int
    missed_boundaries: int


def match_transitions(
    y_true: np.ndarray, y_pred: np.ndarray, fps: float, tolerance_seconds: float
) -> TransitionMatch:
    boundaries, true_phases = transitions(y_true)
    switches, predicted_phases = transitions(y_pred)
    tolerance = tolerance_seconds * fps
    matched = np.zeros(len(switches), dtype=bool)
    delays = []
    for boundary, phase in zip(boundaries, true_phases, strict=True):
        distance = np.abs(switches - boundary).astype(float)
        candidates = (predicted_phases == phase) & ~matched & (distance <= tolerance)
        if not candidates.any():
            continue
        best = int(np.argmin(np.where(candidates, distance, np.inf)))
        matched[best] = True
        delays.append((switches[best] - boundary) / fps)
    return TransitionMatch(
        np.asarray(delays, dtype=float),
        int((~matched).sum()),
        len(boundaries) - len(delays),
    )


class FalseSwitchRate:
    def __init__(self, fps: float, tolerance_seconds: float = BOUNDARY_TOLERANCE_SECONDS):
        self.fps = fps
        self.tolerance_seconds = tolerance_seconds

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        hours = len(y_pred) / self.fps / 3600
        if hours == 0:
            return 0.0
        match = match_transitions(y_true, y_pred, self.fps, self.tolerance_seconds)
        return match.false_switches / hours


class BoundaryDelay:
    def __init__(self, fps: float, tolerance_seconds: float = BOUNDARY_TOLERANCE_SECONDS):
        self.fps = fps
        self.tolerance_seconds = tolerance_seconds

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        delays = match_transitions(y_true, y_pred, self.fps, self.tolerance_seconds).delays
        return float(delays.mean()) if delays.size else float("nan")


class MissedBoundaries:
    def __init__(self, fps: float, tolerance_seconds: float = BOUNDARY_TOLERANCE_SECONDS):
        self.fps = fps
        self.tolerance_seconds = tolerance_seconds

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        match = match_transitions(y_true, y_pred, self.fps, self.tolerance_seconds)
        return float(match.missed_boundaries)


class EditScore:
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        true_segments = segments(y_true).labels
        pred_segments = segments(y_pred).labels
        longest = max(len(true_segments), len(pred_segments))
        if longest == 0:
            return 1.0
        previous = np.arange(len(true_segments) + 1)
        for i, pred_label in enumerate(pred_segments, start=1):
            current = np.empty_like(previous)
            current[0] = i
            substitution = previous[:-1] + (true_segments != pred_label)
            for j in range(1, len(previous)):
                current[j] = min(previous[j] + 1, current[j - 1] + 1, substitution[j - 1])
            previous = current
        return float(1 - previous[-1] / longest)


class SegmentalF1:
    def __init__(self, overlap: float):
        self.overlap = overlap

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        true_labels, true_starts, true_ends = segments(y_true)
        pred_labels, pred_starts, pred_ends = segments(y_pred)
        if len(true_labels) == 0 and len(pred_labels) == 0:
            return 1.0
        matched = np.zeros(len(true_labels), dtype=bool)
        true_positives = 0
        for label, start, end in zip(pred_labels, pred_starts, pred_ends, strict=True):
            intersection = np.minimum(end, true_ends) - np.maximum(start, true_starts)
            union = np.maximum(end, true_ends) - np.minimum(start, true_starts)
            iou = np.where(true_labels == label, intersection.clip(min=0) / union, 0.0)
            best = int(iou.argmax()) if iou.size else -1
            if best >= 0 and iou[best] >= self.overlap and not matched[best]:
                matched[best] = True
                true_positives += 1
        false_positives = len(pred_labels) - true_positives
        false_negatives = len(true_labels) - true_positives
        denominator = 2 * true_positives + false_positives + false_negatives
        return float(2 * true_positives / denominator) if denominator else 0.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, fps: float) -> MetricsResult:
    match = match_transitions(y_true, y_pred, fps, BOUNDARY_TOLERANCE_SECONDS)
    hours = len(y_pred) / fps / 3600
    return MetricsResult(
        accuracy=Accuracy().compute(y_true, y_pred),
        f1_macro=F1Macro().compute(y_true, y_pred),
        iou=IntersectionOverUnion().compute(y_true, y_pred),
        precision=Precision().compute(y_true, y_pred),
        recall=Recall().compute(y_true, y_pred),
        false_switch_rate=match.false_switches / hours if hours else 0.0,
        boundary_delay=float(match.delays.mean()) if match.delays.size else float("nan"),
        missed_boundaries=float(match.missed_boundaries),
        edit_score=EditScore().compute(y_true, y_pred),
        f1_at_10=SegmentalF1(0.10).compute(y_true, y_pred),
        f1_at_25=SegmentalF1(0.25).compute(y_true, y_pred),
        f1_at_50=SegmentalF1(0.50).compute(y_true, y_pred),
    )
