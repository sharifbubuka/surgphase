from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from surgphase.config import TEMPORAL_METHODS
from surgphase.temporal.hmm import PhaseHMM
from surgphase.temporal.smoothing import (
    exponential_moving_average,
    moving_average,
    moving_median,
)

WINDOWED_METHODS = ("moving_average", "moving_median", "exponential_moving_average")
HMM_METHODS = ("hmm_filter",)


def smooth(
    probabilities: np.ndarray,
    method: str,
    window: int | None = None,
    hmm: PhaseHMM | None = None,
) -> np.ndarray:
    if method not in TEMPORAL_METHODS:
        raise ValueError(f"method must be one of {TEMPORAL_METHODS}, got {method!r}")
    if method in WINDOWED_METHODS and window is None:
        raise ValueError(f"{method} needs a window")
    if method in HMM_METHODS and hmm is None:
        raise ValueError(f"{method} needs a fitted PhaseHMM")

    if method == "none":
        return probabilities
    if method == "moving_average":
        return moving_average(probabilities, window)
    if method == "moving_median":
        return moving_median(probabilities, window)
    if method == "exponential_moving_average":
        return exponential_moving_average(probabilities, window)
    return hmm.filter(probabilities)


def decode(
    probabilities: np.ndarray,
    method: str,
    window: int | None = None,
    hmm: PhaseHMM | None = None,
) -> np.ndarray:
    return smooth(probabilities, method, window, hmm).argmax(axis=1)


@dataclass(frozen=True)
class Decoding:
    method: str
    window_seconds: float | None = None

    def window(self, fps: float) -> int | None:
        if self.window_seconds is None:
            return None
        return max(1, round(self.window_seconds * fps))

    def smooth(
        self, probabilities: np.ndarray, fps: float, hmm: PhaseHMM | None = None
    ) -> np.ndarray:
        return smooth(probabilities, self.method, self.window(fps), hmm)

    def apply(
        self, probabilities: np.ndarray, fps: float, hmm: PhaseHMM | None = None
    ) -> np.ndarray:
        return decode(probabilities, self.method, self.window(fps), hmm)


class OnlineSmoother:
    def __init__(self, decoding: Decoding, fps: float, hmm: PhaseHMM | None = None):
        if decoding.method in HMM_METHODS and hmm is None:
            raise ValueError(f"{decoding.method} needs a fitted PhaseHMM")
        self.decoding = decoding
        self.window = decoding.window(fps)
        self.hmm = hmm
        self.reset()

    def reset(self) -> None:
        self.recent: deque[np.ndarray] = deque(maxlen=self.window or 1)
        self.average: np.ndarray | None = None
        self.belief = None if self.hmm is None else self.hmm.initial

    def update(self, probabilities: np.ndarray) -> np.ndarray:
        method = self.decoding.method
        if method == "none":
            return probabilities
        if method == "exponential_moving_average":
            alpha = 2 / (self.window + 1)
            self.average = (
                probabilities
                if self.average is None
                else alpha * probabilities + (1 - alpha) * self.average
            )
            return self.average
        if method in HMM_METHODS:
            posterior, self.belief = self.hmm.filter_step(self.belief, probabilities)
            return posterior
        self.recent.append(probabilities)
        return smooth(np.stack(self.recent), method, self.window)[-1]


def decodings(methods: Sequence[str], smoothing_seconds: Sequence[float]) -> list[Decoding]:
    return [
        Decoding(method, seconds)
        for method in methods
        for seconds in (smoothing_seconds if method in WINDOWED_METHODS else [None])
    ]
