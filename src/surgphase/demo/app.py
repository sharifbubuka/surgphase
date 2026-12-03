import asyncio
import contextlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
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

    def surgery_or_404(surgery_id: str):
        if surgery_id not in surgeries:
            raise HTTPException(404, f"{surgery_id} is not a test surgery")
        return surgeries[surgery_id]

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

    @app.get("/api/surgeries")
    def list_surgeries() -> list[dict]:
        return [
            {"id": surgery.id, "frames": len(surgery.frame_paths), "fps": surgery.fps}
            for surgery in surgeries.values()
        ]

    @app.get("/api/surgeries/{surgery_id}/ground-truth")
    def ground_truth(surgery_id: str) -> dict:
        surgery = surgery_or_404(surgery_id)
        return {"surgery_id": surgery.id, "labels": surgery.labels.tolist()}

    @app.get("/api/videos/{surgery_id}")
    def video(surgery_id: str) -> FileResponse:
        surgery_or_404(surgery_id)
        path = Path(videos_dir) / f"{surgery_id}.mp4"
        if not path.is_file():
            raise HTTPException(404, f"no video for {surgery_id}")
        return FileResponse(path, media_type="video/mp4")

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

            worker = asyncio.create_task(process())
            try:
                while True:
                    message = await websocket.receive_json()
                    if message.get("type") == "start":
                        surgery = surgeries.get(message.get("surgery"))
                        if surgery is None:
                            await websocket.send_json(
                                {"type": "error", "message": "unknown test surgery"}
                            )
                            continue
                        await stop(worker)
                        state["session"] = await run_in_threadpool(
                            RecognitionSession, recognizer, surgery
                        )
                        state["target"] = -1
                        state["stopped"] = False
                        worker = asyncio.create_task(process())
                        await websocket.send_json(
                            {
                                "type": "started",
                                "surgery": surgery.id,
                                "frames": len(surgery.frame_paths),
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
