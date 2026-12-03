import time
from dataclasses import dataclass

from surgphase.demo.stream import LiveVideo
from surgphase.demo.videos import DemoVideo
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
    def __init__(self, recognizer: OnlineRecognizer, video: DemoVideo):
        self.recognizer = recognizer
        self.video = video
        self.live = LiveVideo(video.path, video.fps)
        self.recognizer.reset()

    @property
    def next_index(self) -> int:
        return self.recognizer.index + 1

    @property
    def finished(self) -> bool:
        return self.next_index >= self.video.samples

    def step(self) -> FrameResult:
        if self.finished:
            raise IndexError(f"{self.video.id} has no sample {self.next_index}")
        start = time.perf_counter()
        recognition = self.recognizer.step(self.live.next_sample())
        return FrameResult(
            index=recognition.index,
            phase_index=recognition.phase_index,
            probabilities=recognition.probabilities.round(4).tolist(),
            smoothed=recognition.smoothed.round(4).tolist(),
            warming_up=recognition.warming_up,
            interrupted=recognition.interrupted,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    def close(self) -> None:
        self.live.close()
