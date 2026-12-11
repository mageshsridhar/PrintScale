"""Local-only FastAPI server for PrintScale Studio (binds strictly to 127.0.0.1)."""

from __future__ import annotations

import io
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .engine import (
    AVAILABLE_MODELS,
    OutputFormat,
    PrintJobConfig,
    PrintJobResult,
    SuperResEngine,
    encode_print_image,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "static"

MAX_STORED_JOBS = 3


@dataclass
class JobRecord:
    job_id: str
    original_filename: str
    config: PrintJobConfig
    status: Literal["queued", "running", "done", "error"] = "queued"
    progress: float = 0.0
    message: str = "Queued..."
    error: Optional[str] = None
    result: Optional[PrintJobResult] = None
    upscaled_preview_bytes: Optional[bytes] = None
    baseline_preview_bytes: Optional[bytes] = None
    created_at: float = field(default_factory=time.time)


class JobStore:
    def __init__(self, max_jobs: int = MAX_STORED_JOBS) -> None:
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, JobRecord] = OrderedDict()
        self._max_jobs = max_jobs

    def add(self, record: JobRecord) -> None:
        with self._lock:
            self._jobs[record.job_id] = record
            # Evict oldest completed/errored jobs if over capacity
            while len(self._jobs) > self._max_jobs:
                oldest_key = None
                for k, v in self._jobs.items():
                    if v.status in ("done", "error"):
                        oldest_key = k
                        break
                if oldest_key is None:
                    break
                self._jobs.pop(oldest_key, None)

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)


app = FastAPI(title="PrintScale Local Studio", docs_url=None, redoc_url=None)
engine = SuperResEngine()
store = JobStore()


@app.get("/api/system")
def system_info() -> dict:
    return {
        "device": engine.device.type.upper(),
        "local_only": True,
        "models": engine.list_models(),
    }


def _safe_stem(filename: str) -> str:
    stem = Path(filename or "image").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or "image"


def _run_job_thread(record: JobRecord, image_bytes: bytes) -> None:
    record.status = "running"

    def on_progress(pct: float, msg: str) -> None:
        record.progress = max(0.0, min(1.0, float(pct)))
        record.message = msg

    try:
        result = engine.process(image_bytes, record.config, progress_cb=on_progress)
        record.result = result

        # Encode lossless previews for authentic 1:1 / 200% pixel inspection
        on_progress(0.96, "Preparing lossless comparison previews...")
        up_buf = io.BytesIO()
        result.upscaled_image.save(up_buf, format="PNG", compress_level=1)
        record.upscaled_preview_bytes = up_buf.getvalue()

        base_buf = io.BytesIO()
        result.baseline_image.save(base_buf, format="PNG", compress_level=1)
        record.baseline_preview_bytes = base_buf.getvalue()

        record.progress = 1.0
        record.message = f"Complete in {result.elapsed_seconds:.1f}s"
        record.status = "done"
    except Exception as exc:
        record.status = "error"
        record.error = str(exc)
        record.message = f"Error: {exc}"


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    model_id: str = Form("realesrgan-x4plus"),
    framing_mode: str = Form("crop"),
    print_width_in: float = Form(12.0),
    print_height_in: float = Form(12.0),
    dpi: int = Form(300),
    crop_center_x: float = Form(0.5),
    crop_center_y: float = Form(0.5),
    crop_zoom: float = Form(1.0),
    mat_border_in: float = Form(0.0),
    mat_color: str = Form("#FFFFFF"),
    scale_factor: int = Form(4),
    auto_multipass: bool = Form(True),
    ai_strength: float = Form(1.0),
    print_sharpen: float = Form(12.0),
    tile_size: int = Form(512),
) -> JSONResponse:
    if model_id not in AVAILABLE_MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model_id: {model_id}")
    if framing_mode not in ("crop", "fit", "original"):
        raise HTTPException(status_code=400, detail="Invalid framing_mode")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    config = PrintJobConfig(
        model_id=model_id,
        framing_mode=framing_mode,  # type: ignore[arg-type]
        print_width_in=max(1.0, min(60.0, float(print_width_in))),
        print_height_in=max(1.0, min(60.0, float(print_height_in))),
        dpi=max(72, min(600, int(dpi))),
        crop_center_x=max(0.0, min(1.0, float(crop_center_x))),
        crop_center_y=max(0.0, min(1.0, float(crop_center_y))),
        crop_zoom=max(1.0, min(4.0, float(crop_zoom))),
        mat_border_in=max(0.0, min(6.0, float(mat_border_in))),
        mat_color=mat_color,
        scale_factor=2 if int(scale_factor) == 2 else 4,
        auto_multipass=bool(auto_multipass),
        ai_strength=max(0.0, min(1.0, float(ai_strength))),
        print_sharpen=max(0.0, min(100.0, float(print_sharpen))),
        tile_size=max(128, min(1024, int(tile_size))),
    )

    job_id = uuid.uuid4().hex[:12]
    record = JobRecord(
        job_id=job_id,
        original_filename=file.filename or "image.png",
        config=config,
    )
    store.add(record)

    thread = threading.Thread(
        target=_run_job_thread,
        args=(record, image_bytes),
        daemon=True,
    )
    thread.start()

    return JSONResponse({"job_id": job_id, "status": record.status})


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    record = store.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    payload: dict = {
        "job_id": record.job_id,
        "status": record.status,
        "progress": round(record.progress, 4),
        "message": record.message,
        "error": record.error,
    }

    if record.status == "done" and record.result is not None:
        res = record.result
        payload["result"] = {
            "source_size": list(res.source_size),
            "cropped_source_size": list(res.cropped_source_size),
            "ai_raw_size": list(res.ai_raw_size),
            "final_size": list(res.final_size),
            "dpi": res.dpi,
            "print_width_in": round(res.final_size[0] / res.dpi, 2),
            "print_height_in": round(res.final_size[1] / res.dpi, 2),
            "effective_dpi_before_upscale": res.effective_dpi_before_upscale,
            "effective_dpi_after_ai": res.effective_dpi_after_ai,
            "passes_run": res.passes_run,
            "device_used": res.device_used,
            "elapsed_seconds": res.elapsed_seconds,
            "has_icc_profile": res.icc_profile is not None,
            "upscaled_url": f"/api/jobs/{job_id}/preview/upscaled",
            "baseline_url": f"/api/jobs/{job_id}/preview/baseline",
        }
    return payload


@app.get("/api/jobs/{job_id}/preview/{variant}")
def get_preview(job_id: str, variant: Literal["upscaled", "baseline"]) -> Response:
    record = store.get(job_id)
    if record is None or record.status != "done":
        raise HTTPException(status_code=404, detail="Preview not ready")
    data = (
        record.upscaled_preview_bytes
        if variant == "upscaled"
        else record.baseline_preview_bytes
    )
    if not data:
        raise HTTPException(status_code=404, detail="Preview unavailable")
    return Response(
        content=data,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/jobs/{job_id}/download")
def download_job(
    job_id: str,
    format: OutputFormat = Query("png"),
    quality: int = Query(96, ge=80, le=100),
) -> Response:
    record = store.get(job_id)
    if record is None or record.status != "done" or record.result is None:
        raise HTTPException(status_code=404, detail="Job not ready for download")

    res = record.result
    data, media_type, ext = encode_print_image(
        res.upscaled_image,
        fmt=format,
        dpi=res.dpi,
        icc_profile=res.icc_profile,
        jpeg_quality=quality,
    )

    stem = _safe_stem(record.original_filename)
    cfg = record.config
    if cfg.framing_mode in ("crop", "fit"):
        w_str = f"{cfg.print_width_in:g}"
        h_str = f"{cfg.print_height_in:g}"
        suffix = f"{w_str}x{h_str}in_{res.dpi}dpi"
    else:
        suffix = f"{cfg.scale_factor}x_{res.dpi}dpi"

    filename = f"{stem}_{suffix}.{ext}"
    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(data)),
        },
    )


if STATIC_DIR.exists():
    # Mount static directory at root (after /api/* routes) so relative paths work
    # identically on both local FastAPI and GitHub Pages.
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
