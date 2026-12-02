import time
from dataclasses import dataclass

from PIL import Image

from surgphase.data import Surgery
from surgphase.inference import OnlineRecognizer


@dataclass(frozen=True)
class FrameResult:
    index: int
    phase_index: int
    probabilities: list[float]
    smoothed: list[float]
    warming_up: bool
    interrupted: bool
    latency_ms: float

    def to_message(self) -> dict:
        return {"type": "recognition", **self.__dict__}


class RecognitionSession:
    def __init__(self, recognizer: OnlineRecognizer, surgery: Surgery):
        self.recognizer = recognizer
        self.surgery = surgery
        self.recognizer.reset()

    @property
    def next_index(self) -> int:
        return self.recognizer.index + 1

    @property
    def finished(self) -> bool:
        return self.next_index >= len(self.surgery.frame_paths)

    def step(self) -> FrameResult:
        if self.finished:
            raise IndexError(f"{self.surgery.id} has no frame {self.next_index}")
        start = time.perf_counter()
        with Image.open(self.surgery.frame_paths[self.next_index]) as frame:
            recognition = self.recognizer.step(frame)
        return FrameResult(
            index=recognition.index,
            phase_index=recognition.phase_index,
            probabilities=recognition.probabilities.round(4).tolist(),
            smoothed=recognition.smoothed.round(4).tolist(),
            warming_up=recognition.warming_up,
            interrupted=recognition.interrupted,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
