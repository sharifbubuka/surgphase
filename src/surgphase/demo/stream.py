import math
from dataclasses import dataclass
from pathlib import Path

import av
from PIL import Image


@dataclass(frozen=True)
class VideoInfo:
    codec: str
    seconds: float

    def samples(self, fps: float) -> int:
        return math.floor(self.seconds * fps + 0.5)


def probe_video(path: str | Path) -> VideoInfo:
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{Path(path).name} has no video stream")
        stream = container.streams.video[0]
        if container.duration is not None:
            seconds = container.duration / av.time_base
        elif stream.duration is not None:
            seconds = float(stream.duration * stream.time_base)
        else:
            raise ValueError(f"{Path(path).name} has no duration")
        return VideoInfo(stream.codec_context.name, seconds)


class LiveVideo:
    def __init__(self, path: str | Path, fps: float):
        self.container = av.open(str(path))
        stream = self.container.streams.video[0]
        stream.thread_type = "AUTO"
        self.frames = self.container.decode(stream)
        self.fps = fps
        self.index = -1
        self.current: av.VideoFrame | None = None
        self.pending: av.VideoFrame | None = None

    def next_sample(self) -> Image.Image:
        self.index += 1
        cutoff = (self.index + 0.5) / self.fps
        while True:
            if self.pending is None:
                self.pending = next(self.frames, None)
                if self.pending is None:
                    break
            if self.pending.time >= cutoff:
                break
            self.current, self.pending = self.pending, None
        if self.current is None:
            raise EOFError(f"no frame before {cutoff:.2f} s")
        return self.current.to_image()

    def close(self) -> None:
        self.container.close()
