import json
from pathlib import Path

import numpy as np


def _seconds(timestamp: str) -> float:
    seconds = 0.0
    for part in timestamp.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def load_interruptions(file_path: str | Path) -> list[tuple[float, float]]:
    with Path(file_path).open(encoding="utf-8") as file:
        records = json.load(file).get("interruptions", [])
    return [(_seconds(record["start_time"]), _seconds(record["end_time"])) for record in records]


def interruption_mask(
    interruptions: list[tuple[float, float]], num_frames: int, fps: float
) -> np.ndarray:
    times = np.arange(num_frames) / fps
    mask = np.zeros(num_frames, dtype=bool)
    for start, end in interruptions:
        mask |= (times >= start) & (times < end)
    return mask
