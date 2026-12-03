import re
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from surgphase.data import Surgery
from surgphase.demo.stream import probe_video

UPLOAD_FORMATS = {
    ".mp4": ("video/mp4", {"h264"}),
    ".webm": ("video/webm", {"vp8", "vp9", "av1"}),
}


class UploadError(ValueError):
    pass


class UploadClash(UploadError):
    pass


@dataclass(frozen=True)
class DemoVideo:
    id: str
    path: Path
    kind: str
    samples: int
    fps: float
    labels: np.ndarray | None = None

    @property
    def media_type(self) -> str:
        return UPLOAD_FORMATS[self.path.suffix.lower()][0]

    def summary(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "frames": self.samples,
            "fps": self.fps,
            "has_ground_truth": self.labels is not None,
        }


def upload_id(filename: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", Path(filename).stem.lower()).strip("-")


class VideoLibrary:
    def __init__(
        self,
        tests: dict[str, Surgery],
        videos_dir: str | Path,
        uploads_dir: str | Path,
        fps: float,
    ):
        self.fps = fps
        self.uploads_dir = Path(uploads_dir)
        self.tests = {}
        for surgery in tests.values():
            path = Path(videos_dir) / f"{surgery.id}.mp4"
            if not path.is_file():
                raise FileNotFoundError(f"no video for test surgery {surgery.id} at {path}")
            samples = probe_video(path).samples(fps)
            if samples != len(surgery.labels):
                raise ValueError(
                    f"{surgery.id}: video gives {samples} samples at {fps:g} fps "
                    f"but has {len(surgery.labels)} labels"
                )
            self.tests[surgery.id] = DemoVideo(
                surgery.id, path, "test", samples, fps, surgery.labels
            )

    def uploads(self) -> list[DemoVideo]:
        if not self.uploads_dir.is_dir():
            return []
        return [
            DemoVideo(path.stem, path, "upload", probe_video(path).samples(self.fps), self.fps)
            for path in sorted(self.uploads_dir.iterdir())
            if path.is_file()
            and not path.name.startswith(".")
            and path.suffix.lower() in UPLOAD_FORMATS
        ]

    def all(self) -> list[DemoVideo]:
        return [*self.tests.values(), *self.uploads()]

    def get(self, video_id: str) -> DemoVideo | None:
        return next((video for video in self.all() if video.id == video_id), None)

    def add(self, filename: str, source: str | Path) -> DemoVideo:
        suffix = Path(filename).suffix.lower()
        if suffix not in UPLOAD_FORMATS:
            raise UploadError(
                f"{filename}: only {', '.join(sorted(UPLOAD_FORMATS))} videos can be uploaded"
            )
        video_id = upload_id(filename)
        if not video_id:
            raise UploadError(f"{filename}: the name has no letters or digits")
        if self.get(video_id) is not None:
            raise UploadClash(f"{video_id} already exists; rename the file and upload it again")
        try:
            info = probe_video(source)
        except (av.FFmpegError, ValueError, OSError) as error:
            raise UploadError(f"{filename} could not be decoded as a video") from error
        codecs = UPLOAD_FORMATS[suffix][1]
        if info.codec not in codecs:
            raise UploadError(
                f"{filename} is encoded as {info.codec}; browsers play {suffix} only as "
                f"{' or '.join(sorted(codecs))}"
            )
        if info.samples(self.fps) < 1:
            raise UploadError(f"{filename} is shorter than one sample at {self.fps:g} fps")
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        path = self.uploads_dir / f"{video_id}{suffix}"
        Path(source).replace(path)
        return DemoVideo(video_id, path, "upload", info.samples(self.fps), self.fps)

    def delete(self, video_id: str) -> bool:
        video = self.get(video_id)
        if video is None or video.kind != "upload":
            return False
        video.path.unlink()
        return True
