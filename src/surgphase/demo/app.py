import asyncio
import contextlib
import json
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from surgphase.config import (
    EMBEDDINGS_DIR,
    HMM_PSEUDOCOUNT,
    INTERRUPTION_F_BETA,
    INTERRUPTION_PROMPTS_FILE,
    MODEL_WEIGHTS_DIR,
    PHASE_GROUP_FILE,
    ROOT_DIR,
)
from surgphase.data import (
    interruption_mask,
    load_interruptions,
    load_phase_group,
    load_surgeries,
    ordered_phases,
)
from surgphase.demo.session import RecognitionSession
from surgphase.demo.videos import UploadClash, UploadError, VideoLibrary
from surgphase.inference import OnlineRecognizer, load_or_encode, load_recognizer
from surgphase.models import BaseVisionLanguageModel, find_weights, load_model
from surgphase.temporal import HMM_METHODS, Decoding, PhaseHMM
from surgphase.viz import phase_colors
from surgphase.zeroshot import (
    calibrate_threshold,
    interruption_classifier,
    interruption_scores,
    load_interruption_prompts,
)


def resolve_recognizer(demo_file: str | Path) -> Path:
    path = Path(json.loads(Path(demo_file).read_text("utf-8"))["recognizer"])
    return path if path.is_absolute() else ROOT_DIR / path


def create_app(
    recognizer_dir: str | Path,
    annotations_file: str | Path,
    frames_root: str | Path,
    videos_dir: str | Path,
    uploads_dir: str | Path,
    device: str,
    frontend_dir: str | Path | None = None,
    decoding: Decoding | None = None,
) -> FastAPI:
    spec, heads, hmm = load_recognizer(recognizer_dir, device)
    if decoding is not None:
        spec = replace(spec, decoding=decoding)
    phase_group = load_phase_group(PHASE_GROUP_FILE)
    phases = ordered_phases(phase_group)
    if tuple(phase.id for phase in phases) != spec.phase_ids:
        raise ValueError(f"recognizer phases {spec.phase_ids} differ from {PHASE_GROUP_FILE}")
    surgeries = load_surgeries(annotations_file, phase_group, frames_root, spec.fps, split="test")
    train = load_surgeries(annotations_file, phase_group, frames_root, spec.fps, split="train")
    library = VideoLibrary(surgeries, videos_dir, uploads_dir, spec.fps)
    if spec.decoding.method in HMM_METHODS and hmm is None:
        hmm = PhaseHMM.fit(
            [surgery.labels for surgery in train.values()], len(phases), HMM_PSEUDOCOUNT
        )
    encoder = load_model(
        spec.encoding.model,
        device,
        find_weights(MODEL_WEIGHTS_DIR, spec.encoding.model),
        spec.encoding.preprocessor,
    )
    classifier, threshold = None, 0.0
    if spec.decoding.hold_interruptions:
        if not isinstance(encoder, BaseVisionLanguageModel):
            raise ValueError(f"{spec.encoding.model} has no text encoder to detect interruptions")
        classifier = interruption_classifier(
            encoder, load_interruption_prompts(INTERRUPTION_PROMPTS_FILE)
        )
        threshold = calibrate_threshold(
            [
                interruption_scores(
                    encoder,
                    load_or_encode(
                        EMBEDDINGS_DIR,
                        spec.encoding,
                        surgery,
                        lambda: encoder,
                        spec.encoding.batch_size,
                        0,
                    ),
                    classifier,
                )
                for surgery in train.values()
            ],
            [
                interruption_mask(
                    load_interruptions(Path(annotations_file).parent / f"{surgery.id}.json"),
                    len(surgery.labels),
                    surgery.fps,
                )
                for surgery in train.values()
            ],
            INTERRUPTION_F_BETA,
        )
    recognizer = OnlineRecognizer(encoder, spec, heads, hmm, classifier, threshold)
    in_use = asyncio.Lock()
    ids = [phase.id for phase in phases]
    colors = phase_colors(len(ids), neutral_phase=None)

    app = FastAPI(title="Online surgical phase recognition")

    def video_or_404(video_id: str):
        video = library.get(video_id)
        if video is None:
            raise HTTPException(404, f"no video {video_id}")
        return video

    @app.get("/api/config")
    def config() -> dict:
        return {
            "model": spec.encoding.model,
            "preprocessor": spec.encoding.preprocessor,
            "clip_length": spec.encoding.clip_length,
            "source": spec.source,
            "variant": spec.variant,
            "seeds": list(spec.seeds),
            "decoding": asdict(spec.decoding),
            "fps": spec.fps,
            "selection_f1_macro": spec.selection_f1_macro,
            "train_surgeries": list(spec.train_surgeries),
            "val_surgery": spec.val_surgery,
            "test_surgeries": list(surgeries),
            "phases": [
                {"id": phase.id, "name": phase.name, "color": color}
                for phase, color in zip(phases, colors, strict=True)
            ],
        }

    @app.get("/api/videos")
    def list_videos() -> list[dict]:
        return [video.summary() for video in library.all()]

    @app.get("/api/videos/{video_id}/ground-truth")
    def ground_truth(video_id: str) -> dict:
        video = video_or_404(video_id)
        if video.labels is None:
            raise HTTPException(404, f"{video_id} has no ground truth")
        return {"surgery_id": video.id, "labels": video.labels.tolist()}

    @app.get("/api/videos/{video_id}")
    def video_file(video_id: str) -> FileResponse:
        video = video_or_404(video_id)
        return FileResponse(video.path, media_type=video.media_type)

    @app.post("/api/uploads", status_code=201)
    async def upload(name: str, request: Request) -> dict:
        Path(uploads_dir).mkdir(parents=True, exist_ok=True)
        incoming = Path(uploads_dir) / f".incoming-{uuid.uuid4().hex}"
        try:
            with incoming.open("wb") as file:
                async for chunk in request.stream():
                    file.write(chunk)
            video = await run_in_threadpool(library.add, name, incoming)
        except UploadClash as error:
            raise HTTPException(409, str(error)) from error
        except UploadError as error:
            raise HTTPException(400, str(error)) from error
        finally:
            incoming.unlink(missing_ok=True)
        return video.summary()

    @app.delete("/api/uploads/{video_id}", status_code=204)
    def delete_upload(video_id: str) -> Response:
        if not library.delete(video_id):
            raise HTTPException(404, f"{video_id} is not an uploaded video")
        return Response(status_code=204)

    @app.websocket("/api/recognize")
    async def recognize(websocket: WebSocket) -> None:
        await websocket.accept()
        if in_use.locked():
            await websocket.send_json({"type": "error", "message": "the demo is in use"})
            await websocket.close()
            return
        async with in_use:
            state = {"session": None, "target": -1, "stopped": False}
            wake = asyncio.Event()

            async def process() -> None:
                while not state["stopped"]:
                    await wake.wait()
                    wake.clear()
                    session = state["session"]
                    while (
                        not state["stopped"]
                        and session is not None
                        and session.next_index <= state["target"]
                    ):
                        if session.finished:
                            await websocket.send_json({"type": "finished"})
                            break
                        result = await run_in_threadpool(session.step)
                        await websocket.send_json(result.to_message())

            async def stop(worker: asyncio.Task) -> None:
                state["stopped"] = True
                wake.set()
                await worker
                if state["session"] is not None:
                    state["session"].close()
                    state["session"] = None

            worker = asyncio.create_task(process())
            try:
                while True:
                    message = await websocket.receive_json()
                    if message.get("type") == "start":
                        video = await run_in_threadpool(library.get, message.get("surgery"))
                        if video is None:
                            await websocket.send_json({"type": "error", "message": "unknown video"})
                            continue
                        await stop(worker)
                        state["session"] = await run_in_threadpool(
                            RecognitionSession, recognizer, video
                        )
                        state["target"] = -1
                        state["stopped"] = False
                        worker = asyncio.create_task(process())
                        await websocket.send_json(
                            {
                                "type": "started",
                                "surgery": video.id,
                                "frames": video.samples,
                            }
                        )
                    elif message.get("type") == "advance" and state["session"] is not None:
                        state["target"] = max(state["target"], int(message["until"]))
                        wake.set()
            except WebSocketDisconnect:
                pass
            finally:
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await stop(worker)

    if frontend_dir is not None and Path(frontend_dir).is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    return app
