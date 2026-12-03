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
HMM_METHODS = ("hmm_filter", "hmm_forward")
FIRST_PHASE = 0


def _method_hmm(method: str, hmm: PhaseHMM | None) -> PhaseHMM | None:
    if method not in HMM_METHODS:
        return None
    if hmm is None:
        raise ValueError(f"{method} needs a fitted PhaseHMM")
    return hmm.left_to_right() if method == "hmm_forward" else hmm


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
    method_hmm = _method_hmm(method, hmm)

    if method == "none":
        return probabilities
    if method == "moving_average":
        return moving_average(probabilities, window)
    if method == "moving_median":
        return moving_median(probabilities, window)
    if method == "exponential_moving_average":
        return exponential_moving_average(probabilities, window)
    return method_hmm.filter(probabilities)


def decode(
    probabilities: np.ndarray,
    method: str,
    window: int | None = None,
    hmm: PhaseHMM | None = None,
) -> np.ndarray:
    return smooth(probabilities, method, window, hmm).argmax(axis=1)


class PhaseDecision:
    def __init__(self, dwell: int = 1, forward_only: bool = False, strict_order: bool = False):
        if dwell < 1:
            raise ValueError(f"dwell must be >= 1, got {dwell}")
        if forward_only and strict_order:
            raise ValueError("strict_order already moves forward only; set one of the two")
        self.dwell = dwell
        self.forward_only = forward_only
        self.strict_order = strict_order
        self.reset()

    def reset(self) -> None:
        self.current: int | None = None
        self.candidate: int | None = None
        self.count = 0

    def update(self, probabilities: np.ndarray) -> int:
        probabilities = np.asarray(probabilities, dtype=float)
        if self.strict_order:
            return self._step_in_order(int(probabilities.argmax()))
        if self.forward_only and self.current is not None:
            probabilities = np.where(
                np.arange(len(probabilities)) >= self.current, probabilities, -np.inf
            )
        top = int(probabilities.argmax())
        if self.current is None:
            self.current = top
        elif top == self.current:
            self.candidate, self.count = None, 0
        else:
            self.count = self.count + 1 if top == self.candidate else 1
            self.candidate = top
            if self.count >= self.dwell:
                self.current, self.candidate, self.count = top, None, 0
        return self.current

    def _step_in_order(self, top: int) -> int:
        if self.current is None:
            self.current = FIRST_PHASE
        if top > self.current:
            self.count += 1
            if self.count >= self.dwell:
                self.current, self.count = self.current + 1, 0
        else:
            self.count = 0
        return self.current


def decide(
    probabilities: np.ndarray,
    dwell: int = 1,
    forward_only: bool = False,
    strict_order: bool = False,
) -> np.ndarray:
    decision = PhaseDecision(dwell, forward_only, strict_order)
    return np.array([decision.update(frame) for frame in probabilities], dtype=int)


def hold(labels: np.ndarray, interrupted: np.ndarray) -> np.ndarray:
    held = np.full(len(interrupted), FIRST_PHASE, dtype=int)
    kept = np.flatnonzero(~interrupted)
    held[kept] = labels
    last = np.maximum.accumulate(np.where(~interrupted, np.arange(len(interrupted)), -1))
    held[interrupted] = np.where(last[interrupted] >= 0, held[last[interrupted]], FIRST_PHASE)
    return held


@dataclass(frozen=True)
class Decoding:
    method: str
    window_seconds: float | None = None
    dwell_seconds: float | None = None
    forward_only: bool = False
    hold_interruptions: bool = False
    strict_order: bool = False

    def window(self, fps: float) -> int | None:
        if self.window_seconds is None:
            return None
        return max(1, round(self.window_seconds * fps))

    def dwell(self, fps: float) -> int:
        if self.dwell_seconds is None:
            return 1
        return max(1, round(self.dwell_seconds * fps))

    def smooth(
        self, probabilities: np.ndarray, fps: float, hmm: PhaseHMM | None = None
    ) -> np.ndarray:
        return smooth(probabilities, self.method, self.window(fps), hmm)

    def apply(
        self,
        probabilities: np.ndarray,
        fps: float,
        hmm: PhaseHMM | None = None,
        interrupted: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self.hold_interruptions:
            return self._decide(self.smooth(probabilities, fps, hmm), fps)
        if interrupted is None:
            raise ValueError("hold_interruptions needs an interrupted mask")
        interrupted = np.asarray(interrupted, dtype=bool)
        if interrupted.shape != (len(probabilities),):
            raise ValueError(
                f"interrupted {interrupted.shape} does not match {probabilities.shape}"
            )
        if interrupted.all():
            return np.full(len(probabilities), FIRST_PHASE, dtype=int)
        kept = probabilities[~interrupted]
        return hold(self._decide(self.smooth(kept, fps, hmm), fps), interrupted)

    def _decide(self, smoothed: np.ndarray, fps: float) -> np.ndarray:
        return decide(smoothed, self.dwell(fps), self.forward_only, self.strict_order)


class OnlineSmoother:
    def __init__(self, decoding: Decoding, fps: float, hmm: PhaseHMM | None = None):
        self.decoding = decoding
        self.window = decoding.window(fps)
        self.hmm = _method_hmm(decoding.method, hmm)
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


class OnlineDecoder:
    def __init__(self, decoding: Decoding, fps: float, hmm: PhaseHMM | None = None):
        self.decoding = decoding
        self.smoother = OnlineSmoother(decoding, fps, hmm)
        self.decision = PhaseDecision(
            decoding.dwell(fps), decoding.forward_only, decoding.strict_order
        )
        self.reset()

    def reset(self) -> None:
        self.smoother.reset()
        self.decision.reset()
        self.smoothed: np.ndarray | None = None

    @property
    def phase(self) -> int:
        return FIRST_PHASE if self.decision.current is None else self.decision.current

    def update(self, probabilities: np.ndarray, interrupted: bool = False) -> int:
        if self.decoding.hold_interruptions and interrupted:
            return self.phase
        self.smoothed = self.smoother.update(probabilities)
        return self.decision.update(self.smoothed)


def decodings(methods: Sequence[str], smoothing_seconds: Sequence[float]) -> list[Decoding]:
    return [
        Decoding(method, seconds)
        for method in methods
        for seconds in (smoothing_seconds if method in WINDOWED_METHODS else [None])
    ]
