import argparse
from pathlib import Path

import uvicorn

from surgphase.config import (
    ANNOTATIONS_FILE,
    DEMO_RECOGNIZER_FILE,
    ROOT_DIR,
    TEMPORAL_METHODS,
    UPLOADS_DIR,
    VIDEOS_DIR,
)
from surgphase.demo import create_app, resolve_recognizer
from surgphase.models import default_device
from surgphase.temporal import Decoding


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve the online phase recognition demo on the test surgeries and uploaded videos"
    )
    parser.add_argument(
        "--recognizer",
        type=Path,
        help=f"Recognizer directory. Default: the one named in {DEMO_RECOGNIZER_FILE}",
    )
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_FILE)
    parser.add_argument("--frames-root", type=Path, default=ROOT_DIR)
    parser.add_argument("--videos-dir", type=Path, default=VIDEOS_DIR)
    parser.add_argument("--uploads-dir", type=Path, default=UPLOADS_DIR)
    parser.add_argument("--frontend-dir", type=Path, default=ROOT_DIR / "frontend/dist")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument(
        "--method",
        choices=TEMPORAL_METHODS,
        help="Override the recognizer's decoding; the options below need it",
    )
    parser.add_argument("--window-seconds", type=float)
    parser.add_argument("--dwell-seconds", type=float)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--hold-interruptions", action="store_true")
    parser.add_argument("--strict-order", action="store_true")
    args = parser.parse_args()
    decoding = None
    if args.method is not None:
        decoding = Decoding(
            args.method,
            args.window_seconds,
            args.dwell_seconds,
            args.forward_only,
            args.hold_interruptions,
            args.strict_order,
        )
    app = create_app(
        args.recognizer or resolve_recognizer(DEMO_RECOGNIZER_FILE),
        args.annotations,
        args.frames_root,
        args.videos_dir,
        args.uploads_dir,
        args.device,
        args.frontend_dir,
        decoding,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
