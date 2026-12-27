"""FastAPI entrypoint: GET / (service info), POST /predict (image analysis).

Run from the repository root:
    uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
or from inside backend/:
    uvicorn main:app --reload --host 127.0.0.1 --port 8000
The frontend UI is also served at /app.
"""

from __future__ import annotations

import io
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

# Support running as `uvicorn main:app` from inside backend/ as well as
# `uvicorn backend.main:app` from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from backend.gradcam import (
    describe_heatmap,
    encode_jpeg_data_url,
    make_gradcam_heatmap,
    overlay_heatmap,
)
from backend.llm import generate_interpretation
from backend.model import (
    DEFAULT_CLASSES,
    DEFAULT_MODEL_PATH,
    build_demo_model,
    load_model,
)
from backend.rag import KnowledgeBase
from backend.utils import IMG_SIZE, load_image_bytes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("cervical_ai")

FRONTEND_DIR = PROJECT_ROOT / "frontend"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG"}
DISCLAIMER = (
    "Research and educational decision-support prototype only. Not a medical device; "
    "every output requires review by a qualified clinician."
)

MODEL = None
CLASSES: list[str] = list(DEFAULT_CLASSES)
MODEL_INFO: dict = {"mode": "demo", "architecture": "EfficientNetB0", "path": None}
KB: KnowledgeBase | None = None


def init_resources() -> None:
    """Build the knowledge base and load (or demo-initialise) the CNN."""
    global MODEL, CLASSES, MODEL_INFO, KB

    KB = KnowledgeBase()
    logger.info("Knowledge base ready: %s", KB.describe())

    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    if model_path.exists():
        try:
            model, classes = load_model(model_path)
            MODEL, CLASSES = model, classes
            MODEL_INFO = {
                "mode": "trained",
                "architecture": "EfficientNetB0",
                "path": str(model_path),
            }
            logger.info("Loaded trained model from %s (%d classes).", model_path, len(classes))
            return
        except Exception:
            logger.exception("Failed to load %s; falling back to demo mode.", model_path)

    MODEL = build_demo_model(len(DEFAULT_CLASSES))
    CLASSES = list(DEFAULT_CLASSES)
    MODEL_INFO = {"mode": "demo", "architecture": "EfficientNetB0", "path": None}
    logger.warning(
        "No trained model found at %s - running in DEMO mode with an untrained architecture.",
        model_path,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_resources()
    yield


app = FastAPI(
    title="Cervical Cancer Screening Extensible AI System",
    version="1.0.0",
    description=(
        "Explainable cervical cytology screening API: EfficientNetB0 classification, "
        "Grad-CAM visual explanations, FAISS guideline retrieval and LLM interpretation."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    """Service information and runtime status."""
    return {
        "name": "Cervical Cancer Screening Extensible AI System",
        "version": app.version,
        "mode": MODEL_INFO["mode"],
        "model": {"architecture": MODEL_INFO["architecture"], "classes": CLASSES},
        "knowledge_base": KB.describe() if KB else {"documents": 0, "backend": "not-ready"},
        "llm": "openai" if os.environ.get("OPENAI_API_KEY") else "mock",
        "endpoints": {
            "predict": "POST /predict (multipart form field: image)",
            "predict_path": "POST /predict/path (JSON {path}; local machine only)",
            "docs": "GET /docs",
            "ui": "GET /app/",
        },
        "disclaimer": DISCLAIMER,
    }


@app.get("/health")
def health() -> dict:
    ready = MODEL is not None and KB is not None
    return {"status": "ok" if ready else "starting", "mode": MODEL_INFO["mode"]}


def _is_loopback(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in {"127.0.0.1", "::1", "localhost", "testclient"}


async def _analyze_image(data: bytes) -> dict:
    """Classify, explain and interpret one image; raises HTTPException on bad input."""
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload - send an image file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = probe.format
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Could not read image; upload a PNG or JPEG.") from exc
    if image_format not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image format {image_format!r}; upload a PNG or JPEG.",
        )

    try:
        array = load_image_bytes(data, IMG_SIZE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    started = time.perf_counter()
    try:
        raw_probs = MODEL(array, training=False).numpy()[0]
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    probs = [float(p) for p in raw_probs]
    pred_index = int(np.argmax(probs))
    label = CLASSES[pred_index] if pred_index < len(CLASSES) else f"Class {pred_index}"
    confidence = probs[pred_index]
    ranked = sorted(
        ({"label": name, "probability": round(probs[i], 4)} for i, name in enumerate(CLASSES)),
        key=lambda item: item["probability"],
        reverse=True,
    )
    probabilities = {item["label"]: item["probability"] for item in ranked}

    try:
        heatmap, _ = make_gradcam_heatmap(array, MODEL, pred_index=pred_index)
        original_rgb = np.clip(array[0], 0, 255).astype(np.uint8)
        overlay = overlay_heatmap(original_rgb, heatmap)
        gradcam_payload = {
            "overlay": encode_jpeg_data_url(overlay),
            "region": describe_heatmap(heatmap),
        }
    except Exception as exc:
        logger.exception("Grad-CAM failed")
        gradcam_payload = {"overlay": None, "region": {"summary": f"Grad-CAM unavailable: {exc}"}}

    try:
        guidelines = KB.search(f"{label} cervical cytology management follow-up guideline", k=3)
    except Exception:
        logger.exception("Retrieval failed")
        guidelines = []

    interpretation = generate_interpretation(
        label=label,
        confidence=confidence,
        probabilities=probabilities,
        guidelines=guidelines,
        gradcam=gradcam_payload["region"],
        mode=MODEL_INFO["mode"],
    )

    return {
        "prediction": {
            "label": label,
            "confidence": round(confidence, 4),
            "index": pred_index,
            "probabilities": ranked,
        },
        "gradcam": gradcam_payload,
        "retrieval": guidelines,
        "interpretation": interpretation,
        "meta": {
            "mode": MODEL_INFO["mode"],
            "model": MODEL_INFO["architecture"],
            "llm": interpretation["generated_by"],
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "disclaimer": DISCLAIMER,
        },
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict:
    """Classify a cytology image, explain it visually and in text."""
    if MODEL is None or KB is None:
        raise HTTPException(status_code=503, detail="Service is still starting, retry shortly.")
    data = await image.read(MAX_UPLOAD_BYTES + 1)
    return await _analyze_image(data)


@app.post("/predict/path")
async def predict_from_path(payload: dict, request: Request) -> dict:
    """Local-demo convenience: analyse an image by file path on this computer.

    Only accepted from loopback clients (the browser on the same machine) so a
    deployed instance cannot be used to read files from its host.
    """
    if MODEL is None or KB is None:
        raise HTTPException(status_code=503, detail="Service is still starting, retry shortly.")
    if not _is_loopback(request):
        raise HTTPException(
            status_code=403, detail="Path analysis is only available from the local machine."
        )
    raw_path = str(payload.get("path", "")).strip()
    if not raw_path:
        raise HTTPException(status_code=400, detail="Provide the 'path' of a PNG or JPEG image.")

    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        path = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=404, detail=f"Image not found at {raw_path}.") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found at {raw_path}.")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    return await _analyze_image(path.read_bytes())


if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
