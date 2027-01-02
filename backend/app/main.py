"""FastAPI local backend service and shared dispatcher for HTTP and File-Queue IPC."""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import secrets
import shutil
import signal
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from pydantic import ValidationError

from .config import AppSettings, get_settings
from .hardware import HardwareInfo, HardwareProfile, detect_hardware, resolve_profile
from .image_pipeline import (
    alpha_safe_upscale,
    build_draft_context_preview,
    composite_zero_bleed,
    compute_mask_coverage,
    compute_spatial_hint,
    compute_tile_grid,
    crop_native_1to1_rgba,
    detect_disjoint_mask_islands,
    enhance_upscaled_micro_acutance,
    exact_fit_rgba,
    has_transparency,
    is_expand_intent,
    is_inverted_background_mask,
    load_mask,
    load_rgba,
    pad_native_1to1_rgba,
    pad_to_aspect_rgba,
    prepare_global_overview,
    prepare_inpaint_mask_and_init,
    prepare_inpaint_mask_and_init_1to1,
    prepare_reference_image,
    resolve_inference_expand_px,
    resolve_mask_context_mode,
    resolve_mask_expand_px,
    save_rgba,
    stitch_refined_tiles,
    strip_negative_prompt_block,
    transfer_highfreq_micro_detail,
    unpad_aspect_rgba,
    wrap_prompt_with_context,
)
from .ipc_watcher import FileIPCWatcher, write_json_atomic
from .planner import (
    ResolutionPlan,
    compute_canvas_snap_bbox,
    get_supported_render_tiers,
    next_lower_tier,
    plan_resolution,
)
from .presets import ModelPreset, PresetRegistry, UpscalerPreset
from .schemas import (
    CancelJobResponse,
    DraftCandidate,
    DraftRequest,
    DraftResponse,
    ErrorResponse,
    FinalRequest,
    FinalResponse,
    FreeVramResponse,
    HealthResponse,
    JobState,
    JobStatusResponse,
    PlanRequest,
    PlanResponse,
    PresetsResponse,
    StatusResponse,
)
from .sd_runner import GenerationRequest, SDRunner, is_vram_oom_error

logger = logging.getLogger(__name__)

APP_VERSION = "0.2.0"

_CONSOLE_STREAM: Any = None


def _attach_visible_windows_console() -> bool:
    """Allocate and show a native Windows console window when `QWEN_SHOW_CONSOLE=1`."""
    global _CONSOLE_STREAM
    if os.name != "nt" or os.environ.get("QWEN_SHOW_CONSOLE") != "1":
        return False
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        u32 = ctypes.windll.user32
        hwnd = k32.GetConsoleWindow()
        visible = bool(u32.IsWindowVisible(hwnd)) if hwnd else False
        if hwnd and not visible:
            k32.FreeConsole()
            k32.AllocConsole()
        elif not hwnd:
            k32.AllocConsole()

        hwnd = k32.GetConsoleWindow()
        if hwnd:
            u32.ShowWindow(hwnd, 5)
            k32.SetConsoleTitleW("Qwen Studio Backend")

        con_out = open("CONOUT$", "w", encoding="utf-8", buffering=1)
        _CONSOLE_STREAM = con_out
        sys.stdout = con_out
        sys.stderr = con_out

        for logger_name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
            target_logger = logging.getLogger(logger_name)
            for handler in target_logger.handlers:
                if isinstance(handler, logging.StreamHandler):
                    handler.stream = con_out

        _log_stage("Backend console attached — waiting for requests from Photoshop...")
        return True
    except Exception:
        return False


def _log_stage(message: str) -> None:
    """Print a concise timestamped pipeline stage line to Python stdout."""
    try:
        print(f"[{time.strftime('%H:%M:%S')}] [QWEN] {message}", file=sys.stdout, flush=True)
    except OSError:
        pass


def _resolve_portable_path(raw_path: str | None, settings: AppSettings) -> Path | None:
    """Resolve a host path across native Windows and Linux Docker container mounts."""
    if not raw_path:
        return None
    direct = Path(raw_path)
    if direct.exists():
        return direct

    normalized = str(raw_path).replace("\\", "/")
    mappings = (
        ("/runtime/jobs/", settings.work_dir),
        ("/runtime/ipc/", settings.ipc_dir),
        ("/models/", settings.models_dir),
    )
    for marker, base_dir in mappings:
        idx = normalized.lower().find(marker)
        if idx >= 0:
            rel = normalized[idx + len(marker) :].lstrip("/")
            if rel:
                candidate = base_dir / rel
                if candidate.exists():
                    return candidate
    return direct


def _summarize_runtime_error(exc: Exception) -> str:
    """Extract a concise, user-readable message from backend/sd-cli exceptions."""
    text = str(exc or "").strip()
    if not text:
        return exc.__class__.__name__

    err_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("[E]")
    ]
    if err_lines:
        concise = " | ".join(err_lines[:2])
        concise = re.sub(r"\s+---\s+[\w.]+:\d+", "", concise)
        low = concise.lower()
        if (
            "read tensor data failed" in low
            or "workspace allocation" in low
            or "insufficient reported host memory" in low
        ):
            concise += (
                " (Low free RAM/virtual memory while Photoshop is open. "
                "Close unused apps or restart backend with segmented disk streaming.)"
            )
        return concise

    first_line = text.splitlines()[0].strip()
    return first_line[:360] if first_line else exc.__class__.__name__


def _schedule_process_shutdown(
    delay_sec: float = 0.25,
    on_before_exit: Any = None,
) -> None:
    """Trigger reliable process shutdown shortly after responding to `/shutdown`."""
    pid = os.getpid()

    def _terminate() -> None:
        if callable(on_before_exit):
            try:
                on_before_exit()
            except Exception:
                pass
        if os.name == "nt":
            os._exit(0)
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    timer = threading.Timer(max(0.05, delay_sec), _terminate)
    timer.daemon = True
    timer.start()


class JobCancelledError(RuntimeError):
    """Raised internally when a job is cancelled by the user."""


class NotFoundError(LookupError):
    """Raised when a session, job, preset, or input file cannot be found."""


class BackendService:
    """Core orchestration service shared identically by FastAPI routes and File-Queue IPC."""

    _MAX_JOB_RECORDS = 200
    _MAX_CANCELLED_IDS = 200
    _HW_CACHE_TTL_SEC = 30.0

    def __init__(
        self,
        settings: AppSettings,
        runner: SDRunner | Any | None = None,
        registry: PresetRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry or PresetRegistry(settings.presets_dir)
        self.runner = runner if runner is not None else SDRunner(settings)
        self.ipc_watcher: FileIPCWatcher | None = None
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancelled_jobs: dict[str, None] = {}
        self._hw_cache: tuple[float, HardwareInfo] | None = None

    def attach_ipc_watcher(self, watcher: FileIPCWatcher | None) -> None:
        """Attach the active File-Queue IPC watcher for live progress mirroring."""
        self.ipc_watcher = watcher

    def terminate_all_processes(self) -> int:
        """Terminate any live backend subprocesses and run garbage collection."""
        terminated = 0
        terminate_fn = getattr(self.runner, "terminate_all", None)
        if callable(terminate_fn):
            try:
                terminated = int(terminate_fn() or 0)
            except Exception:
                logger.warning("Failed to terminate all runner subprocesses", exc_info=True)
        gc.collect()
        return terminated

    def prune_old_jobs(self, keep: int = 30) -> int:
        """Remove oldest job session directories under `work_dir`, keeping the latest `keep`."""
        work_dir = self.settings.work_dir
        if not work_dir.is_dir():
            return 0
        keep_n = max(0, int(keep))
        with self._lock:
            active_sessions = {
                str(rec["session_id"])
                for rec in self._jobs.values()
                if rec.get("session_id") and rec.get("status") in ("queued", "running")
            }
        entries: list[tuple[float, Path]] = []
        for child in work_dir.iterdir():
            if not child.is_dir():
                continue
            try:
                mtime = child.stat().st_mtime
            except OSError:
                continue
            entries.append((mtime, child))
        entries.sort(key=lambda item: item[0], reverse=True)
        removed = 0
        for _, child in entries[keep_n:]:
            if child.name in active_sessions:
                continue
            try:
                shutil.rmtree(child, ignore_errors=False)
                removed += 1
            except OSError:
                logger.debug("Could not prune old job directory: %s", child)
        return removed

    def _prune_memory_locked(self) -> None:
        if len(self._jobs) > self._MAX_JOB_RECORDS:
            removable = [
                (rec.get("updated_at", 0.0), jid)
                for jid, rec in self._jobs.items()
                if rec.get("status") not in ("queued", "running")
            ]
            removable.sort(key=lambda item: item[0])
            excess = len(self._jobs) - self._MAX_JOB_RECORDS
            for _, jid in removable[:excess]:
                self._jobs.pop(jid, None)
        while len(self._cancelled_jobs) > self._MAX_CANCELLED_IDS:
            oldest = next(iter(self._cancelled_jobs))
            self._cancelled_jobs.pop(oldest, None)

    def _get_hardware_and_profile(
        self,
        requested_profile: str | None = None,
        force_refresh: bool = False,
    ) -> tuple[HardwareInfo, HardwareProfile]:
        now = time.monotonic()
        with self._lock:
            cached = self._hw_cache
        if force_refresh or cached is None or (now - cached[0]) >= self._HW_CACHE_TTL_SEC:
            hw = detect_hardware()
            with self._lock:
                self._hw_cache = (now, hw)
        else:
            hw = cached[1]
        target = requested_profile or self.settings.hardware_profile
        profile = resolve_profile(target, hw)
        return hw, profile

    def _get_model_preset(self, preset_id: str | None = None) -> ModelPreset:
        target_id = preset_id or self.settings.default_model_preset
        try:
            preset = self.registry.get_model(target_id)
        except KeyError as exc:
            raise NotFoundError(f"Model preset not found: {target_id}") from exc
        if preset is None:
            raise NotFoundError(f"Model preset not found: {target_id}")
        return preset

    def _get_upscaler_preset(self, preset_id: str | None = None) -> UpscalerPreset:
        target_id = preset_id or self.settings.default_upscaler_preset
        try:
            preset = self.registry.get_upscaler(target_id)
        except KeyError as exc:
            raise NotFoundError(f"Upscaler preset not found: {target_id}") from exc
        if preset is None:
            raise NotFoundError(f"Upscaler preset not found: {target_id}")
        return preset

    @staticmethod
    def _compute_progress(
        status: str,
        step: int,
        total_steps: int,
        stage: str = "",
    ) -> int:
        if status == "completed":
            return 100
        if status == "queued":
            return 0
        if stage == "Encode" and step == 0:
            return 15
        if stage == "Prompt" and step == 0:
            return 22
        if stage == "Decode":
            return 90
        if stage == "Upscale":
            return 94
        if stage == "Blend":
            return 97
        if total_steps > 0:
            if step <= 0:
                return 25 if stage == "Diffusion" else 10
            return max(25, min(88, int(round(25.0 + (step / float(total_steps)) * 60.0))))
        if status == "running":
            return 10
        return 0

    @staticmethod
    def _infer_stage(status: str, message: str) -> str:
        lower = message.lower()
        if "upscal" in lower:
            return "Upscale"
        if "composite" in lower or "zero-bleed" in lower or "blend" in lower:
            return "Blend"
        if "vae decoding" in lower or "decode" in lower:
            return "Decode"
        if "prompt" in lower or "qwen3-vl" in lower:
            return "Prompt"
        if "vae encoding" in lower or "encode" in lower or "plan" in lower or "prepar" in lower:
            return "Encode"
        if "diffusion" in lower or "sampling" in lower:
            return "Diffusion"
        if "export" in lower:
            return "Export"
        if "import" in lower or status == "completed":
            return "Import" if "import" in lower else "Decode"
        if status == "queued":
            return "Queued"
        return "Diffusion"

    def _create_job(
        self,
        kind: str,
        session_id: str | None = None,
        job_id: str | None = None,
    ) -> str:
        resolved_id = (job_id or "").strip() or uuid.uuid4().hex[:12]
        now = time.time()
        record = {
            "job_id": resolved_id,
            "session_id": session_id,
            "kind": kind,
            "status": "queued",
            "stage": "Queued",
            "progress": 0,
            "step": 0,
            "total_steps": 0,
            "message": "Queued",
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._jobs[resolved_id] = record
            self._prune_memory_locked()
        self._publish_progress(record)
        return resolved_id

    def _update_job(
        self,
        job_id: str,
        *,
        status: JobState | None = None,
        step: int | None = None,
        total_steps: int | None = None,
        stage: str | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record = self._jobs[job_id]
            if status is not None:
                record["status"] = status
            if step is not None:
                record["step"] = int(step)
            if total_steps is not None:
                record["total_steps"] = int(total_steps)
            if message is not None:
                record["message"] = message
            if result is not None:
                record["result"] = result
            if error is not None:
                record["error"] = error
            record["stage"] = stage or self._infer_stage(record["status"], record["message"])
            record["progress"] = self._compute_progress(
                record["status"], record["step"], record["total_steps"], record["stage"]
            )
            record["updated_at"] = time.time()
            snapshot = dict(record)
        self._publish_progress(snapshot)
        return snapshot

    def _publish_progress(self, record: dict[str, Any]) -> None:
        watcher = self.ipc_watcher
        if watcher is None:
            return
        try:
            watcher.write_progress(
                record["job_id"],
                {
                    "status": record["status"],
                    "session_id": record.get("session_id"),
                    "kind": record.get("kind"),
                    "stage": record.get("stage", "Queued"),
                    "progress": record.get("progress", 0),
                    "step": record["step"],
                    "total_steps": record["total_steps"],
                    "message": record["message"],
                    "error": record.get("error"),
                    "updated_at": record["updated_at"],
                },
            )
        except Exception:
            logger.debug("Failed to publish IPC progress for job %s", record["job_id"])

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancelled_jobs

    def _active_job_ids(self) -> list[str]:
        with self._lock:
            return [
                jid
                for jid, rec in self._jobs.items()
                if rec["status"] in ("queued", "running")
            ]

    def _detect_preserve_rgba(
        self,
        mode: str,
        explicit_override: bool | None,
        local_crop_path: str | None,
        prompt: str = "",
    ) -> tuple[bool, bool]:
        """Return `(detected_has_transparency, effective_preserve_rgba)`."""
        detected = False
        crop_file = _resolve_portable_path(local_crop_path, self.settings)
        if crop_file is not None and crop_file.is_file():
            detected = has_transparency(load_rgba(crop_file))
        if explicit_override is not None:
            return detected, bool(explicit_override)
        if mode == "generative_expand" or is_expand_intent(prompt):
            return detected, False
        return detected, detected

    @staticmethod
    def _allocate_seeds(requested_seeds: list[int] | None, count: int) -> list[int]:
        seeds: list[int] = []
        seen: set[int] = set()
        for value in requested_seeds or []:
            ival = int(value) & 0x7FFFFFFF
            if ival not in seen:
                seeds.append(ival)
                seen.add(ival)
            if len(seeds) >= count:
                return seeds
        while len(seeds) < count:
            candidate = secrets.randbelow(2_147_483_646) + 1
            if candidate not in seen:
                seeds.append(candidate)
                seen.add(candidate)
        return seeds

    def health(self) -> HealthResponse:
        """Return basic liveness info."""
        ipc_enabled = bool(self.ipc_watcher is not None and self.ipc_watcher.is_running)
        return HealthResponse(status="ok", version=APP_VERSION, ipc_enabled=ipc_enabled)

    def status(self) -> StatusResponse:
        """Return hardware profile, engine status, and active jobs."""
        hw, profile = self._get_hardware_and_profile()
        active = self._active_job_ids()
        ipc_enabled = bool(self.ipc_watcher is not None and self.ipc_watcher.is_running)
        return StatusResponse(
            status="busy" if active else "ready",
            hardware=hw.model_dump(),
            profile=profile.model_dump(),
            engine_mode=profile.engine_mode,
            active_jobs=active,
            default_model_preset=self.settings.default_model_preset,
            default_upscaler_preset=self.settings.default_upscaler_preset,
            ipc_enabled=ipc_enabled,
            ipc_dir=str(self.settings.ipc_dir),
        )

    def presets(self) -> PresetsResponse:
        """List all configured model presets, upscaler presets, and model-native render tiers."""
        models = [m.model_dump() for m in self.registry.list_models()]
        upscalers = [u.model_dump() for u in self.registry.list_upscalers()]
        return PresetsResponse(
            models=models,
            upscalers=upscalers,
            render_tiers=get_supported_render_tiers(),
            default_model_preset=self.settings.default_model_preset,
            default_upscaler_preset=self.settings.default_upscaler_preset,
        )

    def _effective_vram_safety_cap(self, requested: bool | None) -> bool:
        if requested is not None:
            return bool(requested)
        return bool(self.settings.enable_vram_safety_cap)

    def plan(self, req: PlanRequest) -> PlanResponse:
        """Compute the mask-driven 4-tier resolution plan, spatial hint, and RGBA state."""
        _, profile = self._get_hardware_and_profile(req.hardware_profile)
        preset = self._get_model_preset(req.model_preset_id)
        res_plan = plan_resolution(
            mask_w=req.mask_w,
            mask_h=req.mask_h,
            doc_w=req.doc_w,
            doc_h=req.doc_h,
            profile=profile,
            base_padding_ratio=req.base_padding_ratio,
            final_steps=req.final_steps or preset.steps,
            draft_steps=req.draft_steps or preset.draft_steps,
            draft_tier=req.draft_tier,
            render_tier=req.render_tier,
        )
        spatial_hint = (
            compute_spatial_hint(req.bbox, req.doc_w, req.doc_h) if req.bbox else ""
        )
        detected, preserve = self._detect_preserve_rgba(
            mode=req.mode,
            explicit_override=req.preserve_rgba,
            local_crop_path=req.local_crop_path,
        )
        effective_max_dim = profile.max_render_dim
        snap_bbox: list[int] | None = None
        if not res_plan.needs_upscale and req.bbox is not None:
            snap_bbox = compute_canvas_snap_bbox(
                req.bbox.as_list(),
                req.doc_w,
                req.doc_h,
                res_plan.final_w,
                res_plan.final_h,
            )
        return PlanResponse(
            plan=res_plan.model_dump(),
            spatial_hint=spatial_hint,
            has_transparency=detected,
            preserve_rgba=preserve,
            profile_name=profile.name,
            max_render_dim=effective_max_dim,
            snap_bbox=snap_bbox,
        )

    def _prepare_session_refs(
        self,
        req: DraftRequest,
        session_dir: Path,
        profile: HardwareProfile,
    ) -> tuple[list[Path], list[dict[str, str]]]:
        """Validate, orient, resize, and normalize user reference inputs for a session."""
        raw_specs: list[tuple[str, str, str]] = []
        if req.ref_specs:
            for spec in req.ref_specs:
                raw_specs.append((spec.path, spec.role, spec.note))
        else:
            for raw_path in req.ref_image_paths:
                raw_specs.append((raw_path, "auto", ""))

        max_ref_side = 768 if profile.name == "ultra_low" else 1024
        refs_dir = session_dir / "refs"
        prepared_paths: list[Path] = []
        prepared_specs: list[dict[str, str]] = []
        for raw_path, role, note in raw_specs[:10]:
            resolved = _resolve_portable_path(raw_path, self.settings)
            if resolved is None or not resolved.is_file():
                logger.warning("Skipping missing reference image: %s", raw_path)
                continue
            out_path = refs_dir / f"ref_{len(prepared_paths) + 1}.png"
            try:
                prepare_reference_image(resolved, out_path, max_side=max_ref_side)
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable reference image %s: %s", resolved, exc
                )
                continue
            prepared_paths.append(out_path)
            prepared_specs.append(
                {"path": str(out_path), "role": str(role or "auto"), "note": str(note or "")}
            )
        return prepared_paths, prepared_specs

    def run_draft(self, req: DraftRequest) -> DraftResponse:
        """Execute Stage 1: generate fast draft preview candidates with distinct saved seeds."""
        session_id = uuid.uuid4().hex[:12]
        job_id = self._create_job("draft", session_id=session_id, job_id=req.job_id)
        session_dir = self.settings.work_dir / session_id
        drafts_dir = session_dir / "drafts"
        drafts_dir.mkdir(parents=True, exist_ok=True)
        draft_started = time.monotonic()

        try:
            self._update_job(job_id, status="running", message="Planning draft candidates")
            _, profile = self._get_hardware_and_profile(req.hardware_profile)
            preset = self._get_model_preset(req.model_preset_id)

            is_asset_mode = req.mode == "create_asset"
            effective_mask_expand_px = 0
            effective_context_mode: str | None = None
            has_scene_preserve_mask = False
            extra_refs, extra_ref_specs = self._prepare_session_refs(req, session_dir, profile)
            if is_asset_mode:
                asset_w = req.width or req.doc_w
                asset_h = req.height or req.doc_h
                anchor_bbox: list[int] | None = None
                selection_bbox_list: list[int] | None = None
                res_plan = plan_resolution(
                    mask_w=asset_w,
                    mask_h=asset_h,
                    doc_w=asset_w,
                    doc_h=asset_h,
                    profile=profile,
                    base_padding_ratio=0.0,
                    final_steps=req.final_steps or preset.steps,
                    draft_steps=req.draft_steps or preset.draft_steps,
                    draft_tier=req.draft_tier,
                    render_tier=req.render_tier,
                )
                spatial_hint = ""
                effective_preserve_rgba = bool(
                    (True if req.preserve_rgba is None else req.preserve_rgba)
                    and preset.supports_rgba
                )
                overview_clean: Path | None = None
                draft_init_path: Path | None = None
                draft_mask_path: Path | None = None
                draft_strength: float | None = None
                has_masked_hole_ref = False
                draft_ref_images: list[Path] = list(extra_refs)
            else:
                anchor_bbox = req.bbox.as_list() if req.bbox else None
                selection_bbox_list = (
                    req.selection_bbox.as_list() if req.selection_bbox else None
                )
                plan_padding_ratio = req.base_padding_ratio
                if (
                    req.bbox is not None
                    and req.selection_bbox is not None
                    and req.bbox.width >= req.selection_bbox.width
                    and req.bbox.height >= req.selection_bbox.height
                ):
                    mask_w = req.bbox.width
                    mask_h = req.bbox.height
                    plan_padding_ratio = 0.0
                    hint_bbox = req.selection_bbox
                elif req.selection_bbox is not None:
                    mask_w = req.selection_bbox.width
                    mask_h = req.selection_bbox.height
                    hint_bbox = req.selection_bbox
                elif req.bbox is not None:
                    mask_w = req.bbox.width
                    mask_h = req.bbox.height
                    hint_bbox = req.bbox
                else:
                    mask_w = req.width or req.doc_w
                    mask_h = req.height or req.doc_h
                    hint_bbox = None

                res_plan = plan_resolution(
                    mask_w=mask_w,
                    mask_h=mask_h,
                    doc_w=req.doc_w,
                    doc_h=req.doc_h,
                    profile=profile,
                    base_padding_ratio=plan_padding_ratio,
                    final_steps=req.final_steps or preset.steps,
                    draft_steps=req.draft_steps or preset.draft_steps,
                    draft_tier=req.draft_tier,
                    render_tier=req.render_tier,
                )

                spatial_hint = (
                    compute_spatial_hint(hint_bbox, req.doc_w, req.doc_h) if hint_bbox else ""
                )
                _, preserve_rgba = self._detect_preserve_rgba(
                    mode=req.mode,
                    explicit_override=req.preserve_rgba,
                    local_crop_path=req.local_crop_path,
                    prompt=req.prompt,
                )
                effective_preserve_rgba = bool(preserve_rgba and preset.supports_rgba)

                resolved_crop = _resolve_portable_path(req.local_crop_path, self.settings)
                if req.local_crop_path and (resolved_crop is None or not resolved_crop.is_file()):
                    raise NotFoundError(f"local_crop_path not found: {req.local_crop_path}")

                overview_clean = None
                if req.global_overview_path and not res_plan.skip_global_overview:
                    overview_src = _resolve_portable_path(req.global_overview_path, self.settings)
                    if overview_src is not None and overview_src.is_file():
                        overview_clean = session_dir / "global_overview.png"
                        prepare_global_overview(
                            overview_src, max_dim=512, output_path=overview_clean
                        )

                resolved_mask = _resolve_portable_path(req.local_mask_path, self.settings)
                masked_mode = req.mode in (
                    "generative_fill",
                    "generative_expand",
                    "multi_reference",
                )
                draft_init_path = None
                draft_mask_path = None
                draft_masked_ref_path: Path | None = None
                draft_strength = None
                has_masked_hole_ref = False
                draft_ref_images = []

                effective_mode = req.mode
                if (
                    masked_mode
                    and effective_mode == "generative_expand"
                    and resolved_crop is not None
                    and resolved_mask is not None
                    and resolved_crop.is_file()
                    and resolved_mask.is_file()
                    and not is_expand_intent(req.prompt)
                ):
                    crop_rgba_chk = load_rgba(resolved_crop)
                    mask_arr_chk = load_mask(
                        resolved_mask,
                        target_size=(crop_rgba_chk.shape[1], crop_rgba_chk.shape[0]),
                    )
                    inside_chk = mask_arr_chk > 127
                    has_transparent_inside = (
                        bool(np.any(crop_rgba_chk[inside_chk, 3] < 250))
                        if bool(np.any(inside_chk))
                        else False
                    )
                    if not has_transparent_inside:
                        effective_mode = "generative_fill"
                        _log_stage(
                            "MODE GUARD downgraded false generative_expand -> generative_fill (opaque selection)"
                        )

                is_expand_like = (effective_mode == "generative_expand") or is_expand_intent(req.prompt)
                expand_mode_key = "generative_expand" if is_expand_like else effective_mode

                if (
                    masked_mode
                    and resolved_crop is not None
                    and resolved_mask is not None
                    and resolved_crop.is_file()
                    and resolved_mask.is_file()
                ):
                    if (not req.smooth_edge) or (
                        effective_preserve_rgba
                        and (req.mask_expand_px is None or req.mask_expand_px < 0)
                    ):
                        effective_mask_expand_px = 0
                    else:
                        effective_mask_expand_px = resolve_mask_expand_px(
                            resolved_mask,
                            req.mask_expand_px,
                            mode=expand_mode_key,
                            lock_original_alpha=False,
                        )
                    if effective_preserve_rgba and (
                        req.mask_expand_px is None or req.mask_expand_px < 0
                    ):
                        infer_expand_px = 0
                    else:
                        infer_expand_px = resolve_inference_expand_px(
                            resolved_mask,
                            effective_mask_expand_px,
                            res_plan.draft_w,
                            res_plan.draft_h,
                            mode=expand_mode_key,
                            lock_original_alpha=False,
                            requested_expand_px=req.mask_expand_px,
                        )
                    mask_coverage = compute_mask_coverage(resolved_mask)
                    is_inv_bg = (
                        False
                        if is_expand_like
                        else is_inverted_background_mask(resolved_mask)
                    )
                    effective_context_mode = resolve_mask_context_mode(
                        req.mask_context_mode,
                        mask_coverage,
                        req.prompt,
                        mode=effective_mode,
                        is_inverted_bg=is_inv_bg,
                    )
                    draft_init_path, draft_mask_path, draft_masked_ref_path = (
                        prepare_inpaint_mask_and_init(
                            local_crop_path=resolved_crop,
                            local_mask_path=resolved_mask,
                            target_w=res_plan.draft_w,
                            target_h=res_plan.draft_h,
                            out_dir=session_dir / "conditioning",
                            prefix="draft",
                            mask_expand_px=infer_expand_px,
                            soft_ref_edge_sigma=1.5 if infer_expand_px > 0 else 0.0,
                        )
                    )
                    if effective_context_mode == "preserve_scene":
                        draft_ref_images.append(draft_init_path)
                        has_masked_hole_ref = False
                        has_scene_preserve_mask = True
                    else:
                        draft_ref_images.append(draft_masked_ref_path)
                        has_masked_hole_ref = True
                        has_scene_preserve_mask = False
                    if overview_clean is not None:
                        draft_ref_images.append(overview_clean)
                    draft_ref_images.extend(extra_refs)
                    draft_strength = req.inpaint_strength
                elif req.mode == "global_edit" and resolved_crop is not None and resolved_crop.is_file():
                    draft_global_init = session_dir / "conditioning" / "draft_global_init.png"
                    padded_draft, _ = pad_to_aspect_rgba(
                        resolved_crop, res_plan.draft_w, res_plan.draft_h
                    )
                    save_rgba(padded_draft, draft_global_init)
                    draft_ref_images.append(draft_global_init)
                    if overview_clean is not None:
                        draft_ref_images.append(overview_clean)
                    draft_ref_images.extend(extra_refs)
                    if req.global_edit_strength < 0.99:
                        draft_init_path = draft_global_init
                        draft_strength = req.global_edit_strength
                    else:
                        draft_init_path = None
                        draft_strength = None
                else:
                    if resolved_crop is not None and resolved_crop.is_file():
                        draft_ref_images.append(resolved_crop)
                    if overview_clean is not None:
                        draft_ref_images.append(overview_clean)
                    draft_ref_images.extend(extra_refs)

            effective_mode = req.mode if is_asset_mode else effective_mode
            wrapped_prompt = wrap_prompt_with_context(
                prompt=req.prompt,
                spatial_hint=spatial_hint,
                preserve_rgba=effective_preserve_rgba,
                rgba_prefix=preset.rgba_prefix,
                rgba_suffix=preset.rgba_suffix,
                mode=effective_mode,
                has_masked_hole_ref=has_masked_hole_ref,
                has_scene_preserve_mask=has_scene_preserve_mask,
                has_overview_ref=bool(overview_clean is not None),
                extra_ref_count=len(extra_refs),
                extra_ref_roles=[s["role"] for s in extra_ref_specs],
                native_prompt_boost=bool(req.native_prompt_boost),
            )

            seeds = self._allocate_seeds(req.seeds, req.num_candidates)
            total_steps = max(1, len(seeds) * res_plan.draft_steps)
            _log_stage(
                f"DRAFT START session={session_id} mode={effective_mode} "
                f"ctx={effective_context_mode or 'none'} "
                f"crop={res_plan.crop_w}x{res_plan.crop_h} -> draft={res_plan.draft_w}x{res_plan.draft_h} "
                f"tier={res_plan.tier} candidates={len(seeds)}"
            )
            self._update_job(
                job_id,
                step=0,
                total_steps=total_steps,
                message=f"Generating {len(seeds)} draft candidates",
            )

            context_before_path: Path | None = None
            context_mask_rect: list[float] | None = None
            ctx_rgba_arr = None
            orig_crop_arr = None
            orig_mask_arr = None
            ctx_bbox_list: list[int] | None = None
            if (
                not is_asset_mode
                and req.context_preview_path
                and req.context_bbox is not None
                and req.bbox is not None
                and resolved_crop is not None
                and resolved_mask is not None
                and resolved_crop.is_file()
                and resolved_mask.is_file()
            ):
                resolved_ctx = _resolve_portable_path(req.context_preview_path, self.settings)
                if resolved_ctx is not None and resolved_ctx.is_file():
                    ctx_rgba_arr = load_rgba(resolved_ctx)
                    orig_crop_arr = load_rgba(resolved_crop)
                    orig_mask_arr = load_mask(
                        resolved_mask,
                        target_size=(orig_crop_arr.shape[1], orig_crop_arr.shape[0]),
                    )
                    ctx_bbox_list = req.context_bbox.as_list()
                    context_before_path = session_dir / "context_before.png"
                    save_rgba(ctx_rgba_arr, context_before_path)
                    hb = hint_bbox or req.bbox
                    cx1, cy1, cx2, cy2 = ctx_bbox_list
                    cw = float(max(1, cx2 - cx1))
                    ch = float(max(1, cy2 - cy1))
                    rx1 = max(0.0, min(1.0, (hb.x1 - cx1) / cw))
                    ry1 = max(0.0, min(1.0, (hb.y1 - cy1) / ch))
                    rx2 = max(0.0, min(1.0, (hb.x2 - cx1) / cw))
                    ry2 = max(0.0, min(1.0, (hb.y2 - cy1) / ch))
                    context_mask_rect = [
                        round(rx1, 5),
                        round(ry1, 5),
                        round(rx2, 5),
                        round(ry2, 5),
                    ]

            draft_fallback_used = False
            candidates: list[DraftCandidate] = []
            for idx, seed in enumerate(seeds):
                if self._is_cancelled(job_id):
                    raise JobCancelledError(f"Job {job_id} was cancelled")

                out_path = drafts_dir / f"draft_{idx}_seed_{seed}.png"
                base_step = idx * res_plan.draft_steps

                def _on_progress(
                    step: int,
                    _sub_total: int,
                    msg: str,
                    _offset: int = base_step,
                    _idx: int = idx,
                ) -> None:
                    if step == 0 and _sub_total == 0:
                        self._update_job(
                            job_id,
                            message=f"Draft {_idx + 1}/{len(seeds)}: {msg}",
                        )
                        return
                    self._update_job(
                        job_id,
                        step=_offset + max(0, step),
                        total_steps=total_steps,
                        message=f"Draft {_idx + 1}/{len(seeds)}: {msg}",
                    )

                _log_stage(f"DRAFT {idx + 1}/{len(seeds)} seed={seed}")
                while True:
                    gen_req = GenerationRequest(
                        prompt=wrapped_prompt,
                        width=res_plan.draft_w,
                        height=res_plan.draft_h,
                        steps=res_plan.draft_steps,
                        seed=seed,
                        ref_images=draft_ref_images,
                        output_path=out_path,
                        preserve_rgba=effective_preserve_rgba,
                        is_draft=True,
                        init_image=draft_init_path,
                        mask_image=draft_mask_path,
                        strength=draft_strength,
                        cfg_scale=req.cfg_scale,
                        sampler=req.sampler,
                    )
                    try:
                        generated_path = Path(
                            self.runner.run_generation(
                                job_id, gen_req, preset, profile, on_progress=_on_progress
                            )
                        )
                        break
                    except RuntimeError as exc:
                        if (
                            draft_fallback_used
                            or not is_vram_oom_error(exc)
                            or self._is_cancelled(job_id)
                            or max(res_plan.draft_w, res_plan.draft_h) <= 640
                        ):
                            raise
                        draft_fallback_used = True
                        fallback_plan = plan_resolution(
                            mask_w=res_plan.crop_w,
                            mask_h=res_plan.crop_h,
                            doc_w=req.doc_w,
                            doc_h=req.doc_h,
                            profile=profile,
                            base_padding_ratio=0.0,
                            final_steps=req.final_steps or preset.steps,
                            draft_steps=res_plan.draft_steps,
                            draft_tier="0.5K",
                            render_tier=res_plan.tier if req.render_tier != "auto" else "auto",
                        )
                        if (fallback_plan.draft_w, fallback_plan.draft_h) == (
                            res_plan.draft_w,
                            res_plan.draft_h,
                        ):
                            raise
                        _log_stage(
                            f"DRAFT VRAM OOM at {res_plan.draft_w}x{res_plan.draft_h} -> "
                            f"stepping down draft to 0.5K ({fallback_plan.draft_w}x{fallback_plan.draft_h})"
                        )
                        self._update_job(
                            job_id,
                            step=base_step,
                            total_steps=total_steps,
                            message=(
                                f"VRAM OOM at {res_plan.draft_w}x{res_plan.draft_h}; "
                                f"retrying draft at 0.5K ({fallback_plan.draft_w}x{fallback_plan.draft_h})..."
                            ),
                        )
                        res_plan = res_plan.model_copy(
                            update={
                                "draft_w": fallback_plan.draft_w,
                                "draft_h": fallback_plan.draft_h,
                            }
                        )
                        if (
                            not is_asset_mode
                            and masked_mode
                            and resolved_crop is not None
                            and resolved_mask is not None
                            and resolved_crop.is_file()
                            and resolved_mask.is_file()
                        ):
                            if effective_preserve_rgba and (
                                req.mask_expand_px is None or req.mask_expand_px < 0
                            ):
                                fb_infer_expand_px = 0
                            else:
                                fb_infer_expand_px = resolve_inference_expand_px(
                                    resolved_mask,
                                    effective_mask_expand_px,
                                    res_plan.draft_w,
                                    res_plan.draft_h,
                                    mode=expand_mode_key,
                                    lock_original_alpha=False,
                                    requested_expand_px=req.mask_expand_px,
                                )
                            draft_init_path, draft_mask_path, draft_masked_ref_path = (
                                prepare_inpaint_mask_and_init(
                                    local_crop_path=resolved_crop,
                                    local_mask_path=resolved_mask,
                                    target_w=res_plan.draft_w,
                                    target_h=res_plan.draft_h,
                                    out_dir=session_dir / "conditioning",
                                    prefix="draft_safe",
                                    mask_expand_px=fb_infer_expand_px,
                                    soft_ref_edge_sigma=1.5 if fb_infer_expand_px > 0 else 0.0,
                                )
                            )
                            draft_ref_images = [
                                draft_init_path
                                if effective_context_mode == "preserve_scene"
                                else draft_masked_ref_path
                            ]
                            if overview_clean is not None:
                                draft_ref_images.append(overview_clean)
                            draft_ref_images.extend(extra_refs)
                        elif (
                            not is_asset_mode
                            and req.mode == "global_edit"
                            and resolved_crop is not None
                            and resolved_crop.is_file()
                        ):
                            draft_global_safe = (
                                session_dir / "conditioning" / "draft_global_safe.png"
                            )
                            padded_safe, _ = pad_to_aspect_rgba(
                                resolved_crop, res_plan.draft_w, res_plan.draft_h
                            )
                            save_rgba(padded_safe, draft_global_safe)
                            draft_ref_images = [draft_global_safe]
                            if overview_clean is not None:
                                draft_ref_images.append(overview_clean)
                            draft_ref_images.extend(extra_refs)
                            draft_init_path = (
                                draft_global_safe if req.global_edit_strength < 0.99 else None
                            )
                cand_context_path: str | None = None
                if (
                    ctx_rgba_arr is not None
                    and orig_crop_arr is not None
                    and orig_mask_arr is not None
                    and ctx_bbox_list is not None
                    and anchor_bbox is not None
                ):
                    try:
                        ctx_comp = build_draft_context_preview(
                            context_rgba=ctx_rgba_arr,
                            context_bbox=ctx_bbox_list,
                            local_crop_rgba=orig_crop_arr,
                            local_mask=orig_mask_arr,
                            anchor_bbox=anchor_bbox,
                            draft_rgba=generated_path,
                            feather_px=4,
                            edge_blend=True,
                            mask_expand_px=effective_mask_expand_px,
                            smooth_edge=bool(req.smooth_edge),
                            skip_inverted_bg=(not is_expand_like),
                        )
                        ctx_out = drafts_dir / f"draft_{idx}_seed_{seed}_context.png"
                        save_rgba(ctx_comp, ctx_out)
                        cand_context_path = str(ctx_out)
                    except Exception:
                        logger.warning(
                            "Failed to build wide context preview for draft %s",
                            idx,
                            exc_info=True,
                        )
                candidates.append(
                    DraftCandidate(
                        index=idx,
                        seed=seed,
                        preview_path=str(generated_path),
                        context_preview_path=cand_context_path,
                        width=res_plan.draft_w,
                        height=res_plan.draft_h,
                    )
                )
                self._update_job(
                    job_id,
                    step=(idx + 1) * res_plan.draft_steps,
                    total_steps=total_steps,
                    message=f"Completed draft {idx + 1}/{len(seeds)}",
                )

            session_path = session_dir / "session.json"
            session_data = {
                "session_id": session_id,
                "draft_job_id": job_id,
                "mode": effective_mode,
                "prompt": req.prompt,
                "wrapped_prompt": wrapped_prompt,
                "doc_w": req.doc_w,
                "doc_h": req.doc_h,
                "target_w": (req.width or res_plan.final_w) if is_asset_mode else None,
                "target_h": (req.height or res_plan.final_h) if is_asset_mode else None,
                "anchor_bbox": anchor_bbox,
                "selection_bbox": selection_bbox_list,
                "local_crop_path": (
                    None
                    if is_asset_mode
                    else (
                        str(_resolve_portable_path(req.local_crop_path, self.settings))
                        if req.local_crop_path
                        else None
                    )
                ),
                "local_mask_path": (
                    None
                    if is_asset_mode
                    else (
                        str(_resolve_portable_path(req.local_mask_path, self.settings))
                        if req.local_mask_path
                        else None
                    )
                ),
                "native_prompt_boost": bool(req.native_prompt_boost),
                "global_overview_path": (
                    None
                    if is_asset_mode
                    else (
                        str(overview_clean)
                        if overview_clean is not None and overview_clean.is_file()
                        else None
                    )
                ),
                "ref_images": [str(p) for p in draft_ref_images],
                "extra_ref_images": [str(p) for p in extra_refs],
                "extra_ref_specs": extra_ref_specs,
                "has_overview_ref": bool(overview_clean is not None),
                "has_masked_hole_ref": has_masked_hole_ref,
                "has_scene_preserve_mask": has_scene_preserve_mask,
                "has_mask_ref": has_masked_hole_ref,
                "mask_context_mode": effective_context_mode,
                "requested_mask_context_mode": req.mask_context_mode,
                "model_preset_id": preset.id,
                "upscaler_preset_id": req.upscaler_preset_id
                or self.settings.default_upscaler_preset,
                "preserve_rgba": effective_preserve_rgba,
                "mask_expand_px": effective_mask_expand_px,
                "requested_mask_expand_px": req.mask_expand_px,
                "smooth_edge": bool(req.smooth_edge),
                "render_tier": req.render_tier,
                "cfg_scale": req.cfg_scale,
                "sampler": req.sampler,
                "inpaint_strength": req.inpaint_strength,
                "global_edit_strength": req.global_edit_strength,
                "spatial_hint": spatial_hint,
                "plan": res_plan.model_dump(),
                "context_before_path": str(context_before_path) if context_before_path is not None else None,
                "context_mask_rect": context_mask_rect,
                "candidates": [c.model_dump() for c in candidates],
                "created_at": time.time(),
            }
            write_json_atomic(session_path, session_data)

            response = DraftResponse(
                job_id=job_id,
                session_id=session_id,
                status="completed",
                mode=effective_mode,
                candidates=candidates,
                plan=res_plan.model_dump(),
                spatial_hint=spatial_hint,
                preserve_rgba=effective_preserve_rgba,
                mask_context_mode=effective_context_mode,
                mask_expand_px=effective_mask_expand_px,
                smooth_edge=bool(req.smooth_edge),
                anchor_bbox=anchor_bbox,
                context_before_path=str(context_before_path) if context_before_path is not None else None,
                context_mask_rect=context_mask_rect,
                session_path=str(session_path),
            )
            _log_stage(
                f"DRAFT DONE session={session_id} candidates={len(candidates)} "
                f"elapsed={time.monotonic() - draft_started:.1f}s"
            )
            self._update_job(
                job_id,
                status="completed",
                step=total_steps,
                total_steps=total_steps,
                message="Drafts ready",
                result=response.model_dump(),
            )
            return response

        except JobCancelledError as exc:
            self._update_job(job_id, status="cancelled", message=str(exc), error=str(exc))
            raise
        except RuntimeError as exc:
            if self._is_cancelled(job_id) or "was cancelled" in str(exc).lower():
                cancel_exc = JobCancelledError(str(exc))
                self._update_job(
                    job_id, status="cancelled", message=str(cancel_exc), error=str(cancel_exc)
                )
                raise cancel_exc from exc
            self._update_job(job_id, status="failed", message=str(exc), error=str(exc))
            raise
        except Exception as exc:
            self._update_job(job_id, status="failed", message=str(exc), error=str(exc))
            raise

    def run_final(self, req: FinalRequest) -> FinalResponse:
        """Execute Stage 2: seed-locked full-quality render, upscale if Zone 3, and composite."""
        session_dir = self.settings.work_dir / req.session_id
        session_path = session_dir / "session.json"
        if not session_path.is_file():
            raise NotFoundError(f"Session not found: {req.session_id}")

        session_data = json.loads(session_path.read_text(encoding="utf-8"))
        job_id = self._create_job("final", session_id=req.session_id, job_id=req.job_id)
        final_dir = session_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        final_started = time.monotonic()

        try:
            self._update_job(job_id, status="running", message="Preparing full-quality render")
            _, profile = self._get_hardware_and_profile(req.hardware_profile)
            preset = self._get_model_preset(session_data.get("model_preset_id"))
            effective_cfg = (
                req.cfg_scale
                if req.cfg_scale is not None
                else session_data.get("cfg_scale")
            )
            effective_sampler = req.sampler or session_data.get("sampler")
            res_plan = ResolutionPlan.model_validate(session_data["plan"])
            effective_render_tier = (
                req.render_tier
                if req.render_tier != "auto"
                else str(session_data.get("render_tier", "auto"))
            )
            if effective_render_tier != "auto" and effective_render_tier != res_plan.tier:
                res_plan = plan_resolution(
                    mask_w=res_plan.crop_w,
                    mask_h=res_plan.crop_h,
                    doc_w=int(session_data.get("doc_w", res_plan.crop_w)),
                    doc_h=int(session_data.get("doc_h", res_plan.crop_h)),
                    profile=profile,
                    base_padding_ratio=0.0,
                    final_steps=req.final_steps or res_plan.final_steps,
                    draft_steps=res_plan.draft_steps,
                    render_tier=effective_render_tier,  # type: ignore[arg-type]
                )

            mode = str(session_data.get("mode", "generative_fill"))
            spatial_hint = str(session_data.get("spatial_hint", ""))
            preserve_rgba = (
                bool(req.preserve_rgba_override)
                if req.preserve_rgba_override is not None
                else bool(session_data.get("preserve_rgba", False))
            )
            preserve_rgba = bool(preserve_rgba and preset.supports_rgba)

            is_asset_mode = mode == "create_asset"
            local_crop_str = None if is_asset_mode else session_data.get("local_crop_path")
            local_mask_str = None if is_asset_mode else session_data.get("local_mask_path")
            overview_str = None if is_asset_mode else session_data.get("global_overview_path")
            local_crop_path = _resolve_portable_path(local_crop_str, self.settings)
            local_mask_path = _resolve_portable_path(local_mask_str, self.settings)
            overview_path = _resolve_portable_path(overview_str, self.settings)
            anchor_bbox = None if is_asset_mode else session_data.get("anchor_bbox")

            extra_ref_images: list[Path] = []
            extra_ref_roles: list[str] = []
            if session_data.get("extra_ref_specs"):
                for spec in session_data["extra_ref_specs"]:
                    if not isinstance(spec, dict):
                        continue
                    p = _resolve_portable_path(spec.get("path"), self.settings)
                    if p is not None and p.is_file():
                        extra_ref_images.append(p)
                        extra_ref_roles.append(str(spec.get("role") or "auto"))
            elif "extra_ref_images" in session_data:
                for raw_p in session_data.get("extra_ref_images", []):
                    p = _resolve_portable_path(raw_p, self.settings)
                    if p is not None and p.is_file():
                        extra_ref_images.append(p)
                        extra_ref_roles.append("auto")
            else:
                skip_names = {"_mask_l.png", "_ref_masked.png"}
                for raw_p in session_data.get("ref_images", []):
                    if raw_p in (local_crop_str, overview_str) or any(
                        raw_p.endswith(suffix) for suffix in skip_names
                    ):
                        continue
                    p = _resolve_portable_path(raw_p, self.settings)
                    if p is not None and p.is_file():
                        extra_ref_images.append(p)
                        extra_ref_roles.append("auto")

            masked_mode = (not is_asset_mode) and mode in (
                "generative_fill",
                "generative_expand",
                "multi_reference",
            )
            has_masked_hole_ref = bool(
                masked_mode
                and local_crop_path is not None
                and local_mask_path is not None
                and local_crop_path.is_file()
                and local_mask_path.is_file()
            )
            use_overview_ref = bool(
                (not is_asset_mode)
                and overview_path is not None
                and overview_path.is_file()
                and not res_plan.skip_global_overview
                and session_data.get("has_overview_ref", True)
            )

            prompt_for_ctx = (
                req.prompt_override
                if req.prompt_override is not None
                else str(session_data.get("prompt", ""))
            )
            is_expand_like = (mode == "generative_expand") or is_expand_intent(prompt_for_ctx)
            expand_mode_key = "generative_expand" if is_expand_like else mode

            effective_smooth_edge = bool(req.smooth_edge)
            if is_asset_mode or req.lock_original_alpha or (not effective_smooth_edge) or mode in (
                "text_to_image",
                "global_edit",
                "generative_expand",
            ) or is_expand_like:
                effective_mask_expand_px = 0
            elif (
                req.mask_expand_px is not None
                and req.mask_expand_px >= 0
                and local_mask_path is not None
                and local_mask_path.is_file()
            ):
                effective_mask_expand_px = resolve_mask_expand_px(
                    local_mask_path,
                    req.mask_expand_px,
                    mode=expand_mode_key,
                    lock_original_alpha=False,
                )
            elif (
                not bool(session_data.get("smooth_edge", True))
                and not preserve_rgba
                and local_mask_path is not None
                and local_mask_path.is_file()
            ):
                effective_mask_expand_px = resolve_mask_expand_px(
                    local_mask_path,
                    req.mask_expand_px,
                    mode=expand_mode_key,
                    lock_original_alpha=False,
                )
            else:
                effective_mask_expand_px = int(session_data.get("mask_expand_px", 0) or 0)

            req_exp = (
                req.mask_expand_px
                if req.mask_expand_px is not None
                else session_data.get("requested_mask_expand_px")
            )
            if is_asset_mode or req.lock_original_alpha or (
                preserve_rgba and (req_exp is None or int(req_exp) < 0)
            ):
                infer_expand_px = 0
            elif local_mask_path is not None and local_mask_path.is_file():
                infer_expand_px = resolve_inference_expand_px(
                    local_mask_path,
                    effective_mask_expand_px,
                    res_plan.final_w,
                    res_plan.final_h,
                    mode=expand_mode_key,
                    lock_original_alpha=False,
                    requested_expand_px=req_exp,
                )
            else:
                infer_expand_px = 0

            final_ref_images: list[Path] = []
            final_init_path: Path | None = None
            final_mask_path: Path | None = None
            global_pad_box: tuple[int, int, int, int] | None = None
            final_native_pad_box: tuple[int, int, int, int] | None = None
            strength: float | None = None
            req_ctx_mode = (
                req.mask_context_mode
                or session_data.get("requested_mask_context_mode")
                or "auto"
            )
            effective_context_mode: str | None = None
            has_scene_preserve_mask = False
            use_hole_ref = False

            if is_asset_mode:
                final_ref_images.extend(extra_ref_images)
            elif has_masked_hole_ref and local_crop_path is not None and local_mask_path is not None:
                mask_coverage = compute_mask_coverage(local_mask_path)
                is_inv_bg = (
                    False
                    if is_expand_like
                    else is_inverted_background_mask(local_mask_path)
                )
                effective_context_mode = resolve_mask_context_mode(
                    req_ctx_mode,
                    mask_coverage,
                    prompt_for_ctx,
                    mode=mode,
                    is_inverted_bg=is_inv_bg,
                )
                has_scene_preserve_mask = effective_context_mode == "preserve_scene"
                use_hole_ref = not has_scene_preserve_mask
                _crop_h, _crop_w = load_rgba(local_crop_path).shape[:2]
                if (
                    not res_plan.needs_upscale
                    and _crop_w <= res_plan.final_w
                    and _crop_h <= res_plan.final_h
                    and (_crop_w, _crop_h) != (res_plan.final_w, res_plan.final_h)
                ):
                    (
                        final_init_path,
                        final_mask_path,
                        final_masked_ref_path,
                        final_native_pad_box,
                    ) = prepare_inpaint_mask_and_init_1to1(
                        local_crop_path=local_crop_path,
                        local_mask_path=local_mask_path,
                        target_w=res_plan.final_w,
                        target_h=res_plan.final_h,
                        out_dir=final_dir / "conditioning",
                        prefix=f"final_seed_{req.seed}",
                        mask_expand_px=infer_expand_px,
                        soft_ref_edge_sigma=1.5 if infer_expand_px > 0 else 0.0,
                    )
                else:
                    final_init_path, final_mask_path, final_masked_ref_path = (
                        prepare_inpaint_mask_and_init(
                            local_crop_path=local_crop_path,
                            local_mask_path=local_mask_path,
                            target_w=res_plan.final_w,
                            target_h=res_plan.final_h,
                            out_dir=final_dir / "conditioning",
                            prefix=f"final_seed_{req.seed}",
                            mask_expand_px=infer_expand_px,
                            soft_ref_edge_sigma=1.5 if infer_expand_px > 0 else 0.0,
                        )
                    )
                if has_scene_preserve_mask:
                    final_ref_images.append(final_init_path)
                else:
                    final_ref_images.append(final_masked_ref_path)
                if use_overview_ref and overview_path is not None:
                    final_ref_images.append(overview_path)
                final_ref_images.extend(extra_ref_images)
                strength = req.inpaint_strength
            elif mode == "global_edit" and local_crop_path is not None and local_crop_path.is_file():
                final_global_init = (
                    final_dir / "conditioning" / f"final_seed_{req.seed}_global_init.png"
                )
                _g_src = load_rgba(local_crop_path)
                _g_h, _g_w = _g_src.shape[:2]
                if (
                    not res_plan.needs_upscale
                    and _g_w <= res_plan.final_w
                    and _g_h <= res_plan.final_h
                ):
                    padded_final, final_native_pad_box = pad_native_1to1_rgba(
                        _g_src, res_plan.final_w, res_plan.final_h
                    )
                else:
                    padded_final, global_pad_box = pad_to_aspect_rgba(
                        _g_src, res_plan.final_w, res_plan.final_h
                    )
                save_rgba(padded_final, final_global_init)
                final_ref_images.append(final_global_init)
                if use_overview_ref and overview_path is not None:
                    final_ref_images.append(overview_path)
                final_ref_images.extend(extra_ref_images)
                if req.global_edit_strength < 0.99:
                    final_init_path = final_global_init
                    strength = req.global_edit_strength
                else:
                    final_init_path = None
                    strength = None
            else:
                if local_crop_path is not None and local_crop_path.is_file():
                    final_ref_images.append(local_crop_path)
                if use_overview_ref and overview_path is not None:
                    final_ref_images.append(overview_path)
                final_ref_images.extend(extra_ref_images)

            init_image: Path | None = final_init_path
            layout_lock_cand_path: Path | None = None
            if req.strict_layout_lock:
                for cand in session_data.get("candidates", []):
                    if int(cand.get("seed", -1)) == int(req.seed):
                        cand_path = _resolve_portable_path(
                            cand.get("preview_path"), self.settings
                        )
                        if cand_path is not None and cand_path.is_file():
                            layout_lock_cand_path = cand_path
                            layout_lock_init = (
                                final_dir
                                / "conditioning"
                                / f"final_seed_{req.seed}_layout_lock_init.png"
                            )
                            save_rgba(
                                exact_fit_rgba(
                                    load_rgba(cand_path),
                                    res_plan.final_w,
                                    res_plan.final_h,
                                ),
                                layout_lock_init,
                            )
                            init_image = layout_lock_init
                            strength = req.layout_lock_strength
                        break

            effective_native_boost = (
                bool(req.native_prompt_boost)
                if req.native_prompt_boost is not None
                else bool(session_data.get("native_prompt_boost", True))
            )
            ctx_mode_changed = (
                req.mask_context_mode is not None
                and effective_context_mode is not None
                and effective_context_mode != session_data.get("mask_context_mode")
            )
            if req.prompt_override is not None or ctx_mode_changed:
                wrapped_prompt = wrap_prompt_with_context(
                    prompt=prompt_for_ctx,
                    spatial_hint=spatial_hint,
                    preserve_rgba=preserve_rgba,
                    rgba_prefix=preset.rgba_prefix,
                    rgba_suffix=preset.rgba_suffix,
                    mode=mode,
                    has_masked_hole_ref=use_hole_ref,
                    has_scene_preserve_mask=has_scene_preserve_mask,
                    has_overview_ref=use_overview_ref,
                    extra_ref_count=len(extra_ref_images),
                    extra_ref_roles=extra_ref_roles,
                    native_prompt_boost=effective_native_boost,
                )
            else:
                wrapped_prompt = str(session_data.get("wrapped_prompt") or session_data.get("prompt", ""))

            final_steps = req.final_steps or res_plan.final_steps
            _log_stage(
                f"FINAL START session={req.session_id} seed={req.seed} "
                f"tier={res_plan.tier} render={res_plan.final_w}x{res_plan.final_h} "
                f"upscale={res_plan.needs_upscale} tiled_refine={req.tiled_refine} "
                f"ctx={effective_context_mode or 'none'}"
            )
            upscaled = False
            tiled_refined = False
            islands_processed = 1
            composite_applied = False
            final_rgba: np.ndarray | None = None

            # Automatic Multi-Island Decomposition: render disjoint Zone 3 islands at native 1:1.
            if (
                res_plan.needs_upscale
                and not is_asset_mode
                and not req.strict_layout_lock
                and local_crop_path is not None
                and local_mask_path is not None
                and local_crop_path.is_file()
                and local_mask_path.is_file()
            ):
                orig_rgba_check = load_rgba(local_crop_path)
                chk_h, chk_w = orig_rgba_check.shape[:2]
                max_island_dim = 2048
                islands = detect_disjoint_mask_islands(
                    local_mask_path,
                    padding_ratio=0.35,
                    max_render_dim=max_island_dim,
                )
                if islands:
                    _log_stage(
                        f"MULTI-ISLAND detected={len(islands)} islands -> rendering native 1:1"
                    )
                    full_mask_arr = load_mask(local_mask_path, target_size=(chk_w, chk_h))
                    assembled = np.zeros((chk_h, chk_w, 4), dtype=np.uint8)
                    for idx, (ix1, iy1, ix2, iy2) in enumerate(islands):
                        if self._is_cancelled(job_id):
                            raise JobCancelledError(f"Job {job_id} was cancelled")
                        island_dir = final_dir / f"island_{idx}"
                        island_dir.mkdir(parents=True, exist_ok=True)
                        island_crop_arr = orig_rgba_check[iy1:iy2, ix1:ix2]
                        island_mask_arr = full_mask_arr[iy1:iy2, ix1:ix2]
                        island_crop_path = island_dir / "crop.png"
                        island_mask_path = island_dir / "mask.png"
                        save_rgba(island_crop_arr, island_crop_path)
                        from PIL import Image as _PILImage

                        _PILImage.fromarray(island_mask_arr, mode="L").save(
                            island_mask_path, format="PNG"
                        )
                        sub_plan = plan_resolution(
                            mask_w=ix2 - ix1,
                            mask_h=iy2 - iy1,
                            doc_w=chk_w,
                            doc_h=chk_h,
                            profile=profile,
                            base_padding_ratio=0.0,
                            final_steps=final_steps,
                            draft_steps=res_plan.draft_steps,
                        )
                        if not effective_smooth_edge or (
                            preserve_rgba and (req_exp is None or int(req_exp) < 0)
                        ):
                            sub_eff_exp = 0
                        else:
                            sub_eff_exp = resolve_mask_expand_px(
                                island_mask_path,
                                req_exp,
                                mode=expand_mode_key,
                                lock_original_alpha=req.lock_original_alpha,
                            )
                        if req.lock_original_alpha or (
                            preserve_rgba and (req_exp is None or int(req_exp) < 0)
                        ):
                            sub_inf_exp = 0
                        else:
                            sub_inf_exp = resolve_inference_expand_px(
                                island_mask_path,
                                sub_eff_exp,
                                sub_plan.final_w,
                                sub_plan.final_h,
                                mode=expand_mode_key,
                                lock_original_alpha=req.lock_original_alpha,
                                requested_expand_px=req_exp,
                            )
                        sub_cov = compute_mask_coverage(island_mask_path)
                        sub_inv_bg = (
                            False
                            if is_expand_like
                            else is_inverted_background_mask(island_mask_path)
                        )
                        sub_ctx_mode = resolve_mask_context_mode(
                            req_ctx_mode,
                            sub_cov,
                            prompt_for_ctx,
                            mode=mode,
                            is_inverted_bg=sub_inv_bg,
                        )
                        sub_init, sub_mask_l, sub_masked_ref = prepare_inpaint_mask_and_init(
                            local_crop_path=island_crop_path,
                            local_mask_path=island_mask_path,
                            target_w=sub_plan.final_w,
                            target_h=sub_plan.final_h,
                            out_dir=island_dir / "conditioning",
                            prefix=f"island_{idx}",
                            mask_expand_px=sub_inf_exp,
                            soft_ref_edge_sigma=1.5 if sub_inf_exp > 0 else 0.0,
                        )
                        sub_refs: list[Path] = [
                            sub_init if sub_ctx_mode == "preserve_scene" else sub_masked_ref
                        ]
                        if use_overview_ref and overview_path is not None:
                            sub_refs.append(overview_path)
                        sub_refs.extend(extra_ref_images)
                        sub_prompt = wrap_prompt_with_context(
                            prompt=prompt_for_ctx,
                            spatial_hint=compute_spatial_hint(
                                [ix1, iy1, ix2, iy2], chk_w, chk_h
                            ),
                            preserve_rgba=preserve_rgba,
                            rgba_prefix=preset.rgba_prefix,
                            rgba_suffix=preset.rgba_suffix,
                            mode=mode,
                            has_masked_hole_ref=(sub_ctx_mode == "gray_hole"),
                            has_scene_preserve_mask=(sub_ctx_mode == "preserve_scene"),
                            has_overview_ref=use_overview_ref,
                            extra_ref_count=len(extra_ref_images),
                            extra_ref_roles=extra_ref_roles,
                            native_prompt_boost=effective_native_boost,
                        )
                        sub_seed = int(req.seed) + idx
                        sub_out = island_dir / f"raw_seed_{sub_seed}.png"
                        sub_req = GenerationRequest(
                            prompt=sub_prompt,
                            width=sub_plan.final_w,
                            height=sub_plan.final_h,
                            steps=final_steps,
                            seed=sub_seed,
                            ref_images=sub_refs,
                            output_path=sub_out,
                            preserve_rgba=preserve_rgba,
                            is_draft=False,
                            init_image=sub_init,
                            mask_image=sub_mask_l,
                            strength=req.inpaint_strength,
                            cfg_scale=effective_cfg,
                            sampler=effective_sampler,
                        )
                        self._update_job(
                            job_id,
                            step=int(round((idx / float(len(islands))) * final_steps)),
                            total_steps=final_steps,
                            message=f"Rendering disjoint island {idx + 1}/{len(islands)} (native 1:1)",
                        )
                        sub_gen_path = Path(
                            self.runner.run_generation(job_id, sub_req, preset, profile)
                        )
                        sub_comp = composite_zero_bleed(
                            original_rgba=island_crop_arr,
                            generated_rgba=sub_gen_path,
                            mask_alpha=island_mask_arr,
                            crop_w=ix2 - ix1,
                            crop_h=iy2 - iy1,
                            feather_px=req.feather_px,
                            edge_blend=req.effective_edge_blend,
                            ring_px=req.ring_px,
                            color_match_strength=req.effective_color_match_strength,
                            grain_match=req.grain_match,
                            grain_strength=req.grain_strength,
                            lock_original_alpha=req.lock_original_alpha,
                            seed=sub_seed,
                            mask_expand_px=sub_eff_exp,
                            smooth_edge=effective_smooth_edge,
                            skip_inverted_bg=(not is_expand_like),
                        )
                        vis = sub_comp[:, :, 3] > 0
                        dst_slice = assembled[iy1:iy2, ix1:ix2]
                        dst_slice[vis] = sub_comp[vis]
                    final_rgba = assembled
                    upscaled = False
                    tiled_refined = False
                    composite_applied = True
                    islands_processed = len(islands)

            if final_rgba is None:
                raw_out = final_dir / f"raw_seed_{req.seed}.png"

                self._update_job(
                    job_id,
                    step=0,
                    total_steps=final_steps,
                    message="Rendering seed-locked final image",
                )

                def _on_progress(step: int, total: int, msg: str) -> None:
                    if step == 0 and total == 0:
                        self._update_job(job_id, message=msg)
                        return
                    self._update_job(
                        job_id,
                        step=max(0, step),
                        total_steps=max(1, total),
                        message=msg,
                    )

                raw_result_path: Path | None = None
                while True:
                    gen_req = GenerationRequest(
                        prompt=wrapped_prompt,
                        width=res_plan.final_w,
                        height=res_plan.final_h,
                        steps=final_steps,
                        seed=req.seed,
                        ref_images=final_ref_images,
                        output_path=raw_out,
                        preserve_rgba=preserve_rgba,
                        is_draft=False,
                        init_image=init_image,
                        mask_image=final_mask_path,
                        strength=strength,
                        cfg_scale=effective_cfg,
                        sampler=effective_sampler,
                    )
                    try:
                        raw_result_path = Path(
                            self.runner.run_generation(
                                job_id, gen_req, preset, profile, on_progress=_on_progress
                            )
                        )
                        break
                    except RuntimeError as exc:
                        if not is_vram_oom_error(exc) or self._is_cancelled(job_id):
                            raise
                        lower_tier = next_lower_tier(res_plan.tier)
                        if lower_tier is None:
                            raise
                        fallback_plan = plan_resolution(
                            mask_w=res_plan.crop_w,
                            mask_h=res_plan.crop_h,
                            doc_w=int(session_data["doc_w"]),
                            doc_h=int(session_data["doc_h"]),
                            profile=profile,
                            base_padding_ratio=0.0,
                            final_steps=final_steps,
                            draft_steps=res_plan.draft_steps,
                            render_tier=lower_tier,
                        )
                        while (
                            (fallback_plan.final_w, fallback_plan.final_h)
                            == (res_plan.final_w, res_plan.final_h)
                        ):
                            next_down = next_lower_tier(fallback_plan.tier)
                            if next_down is None:
                                raise exc
                            fallback_plan = plan_resolution(
                                mask_w=res_plan.crop_w,
                                mask_h=res_plan.crop_h,
                                doc_w=int(session_data["doc_w"]),
                                doc_h=int(session_data["doc_h"]),
                                profile=profile,
                                base_padding_ratio=0.0,
                                final_steps=final_steps,
                                draft_steps=res_plan.draft_steps,
                                render_tier=next_down,
                            )
                        _log_stage(
                            f"VRAM OOM at {res_plan.final_w}x{res_plan.final_h} -> "
                            f"stepping down to Tier {fallback_plan.tier} "
                            f"({fallback_plan.final_w}x{fallback_plan.final_h})"
                        )
                        self._update_job(
                            job_id,
                            step=0,
                            total_steps=final_steps,
                            message=(
                                f"VRAM OOM at {res_plan.final_w}x{res_plan.final_h}; "
                                f"retrying at Tier {fallback_plan.tier} "
                                f"({fallback_plan.final_w}x{fallback_plan.final_h})..."
                            ),
                        )
                        prev_init_path = final_init_path
                        final_native_pad_box = None
                        global_pad_box = None
                        res_plan = fallback_plan
                        if (
                            has_masked_hole_ref
                            and local_crop_path is not None
                            and local_mask_path is not None
                        ):
                            _fb_h, _fb_w = load_rgba(local_crop_path).shape[:2]
                            if (
                                not res_plan.needs_upscale
                                and _fb_w <= res_plan.final_w
                                and _fb_h <= res_plan.final_h
                                and (_fb_w, _fb_h) != (res_plan.final_w, res_plan.final_h)
                            ):
                                (
                                    final_init_path,
                                    final_mask_path,
                                    final_masked_ref_path,
                                    final_native_pad_box,
                                ) = prepare_inpaint_mask_and_init_1to1(
                                    local_crop_path=local_crop_path,
                                    local_mask_path=local_mask_path,
                                    target_w=res_plan.final_w,
                                    target_h=res_plan.final_h,
                                    out_dir=final_dir / "conditioning",
                                    prefix=f"final_seed_{req.seed}_safe_{res_plan.tier}",
                                    mask_expand_px=infer_expand_px,
                                    soft_ref_edge_sigma=1.5 if infer_expand_px > 0 else 0.0,
                                )
                            else:
                                final_init_path, final_mask_path, final_masked_ref_path = (
                                    prepare_inpaint_mask_and_init(
                                        local_crop_path=local_crop_path,
                                        local_mask_path=local_mask_path,
                                        target_w=res_plan.final_w,
                                        target_h=res_plan.final_h,
                                        out_dir=final_dir / "conditioning",
                                        prefix=f"final_seed_{req.seed}_safe_{res_plan.tier}",
                                        mask_expand_px=infer_expand_px,
                                        soft_ref_edge_sigma=1.5 if infer_expand_px > 0 else 0.0,
                                    )
                                )
                            final_ref_images = [
                                final_init_path
                                if has_scene_preserve_mask
                                else final_masked_ref_path
                            ]
                            if use_overview_ref and overview_path is not None:
                                final_ref_images.append(overview_path)
                            final_ref_images.extend(extra_ref_images)
                            if not (req.strict_layout_lock and init_image != prev_init_path):
                                init_image = final_init_path
                        elif (
                            mode == "global_edit"
                            and local_crop_path is not None
                            and local_crop_path.is_file()
                        ):
                            final_global_safe = (
                                final_dir
                                / "conditioning"
                                / f"final_seed_{req.seed}_global_safe_{res_plan.tier}.png"
                            )
                            _g_fb = load_rgba(local_crop_path)
                            _g_fb_h, _g_fb_w = _g_fb.shape[:2]
                            if (
                                not res_plan.needs_upscale
                                and _g_fb_w <= res_plan.final_w
                                and _g_fb_h <= res_plan.final_h
                            ):
                                padded_safe, final_native_pad_box = pad_native_1to1_rgba(
                                    _g_fb, res_plan.final_w, res_plan.final_h
                                )
                            else:
                                padded_safe, global_pad_box = pad_to_aspect_rgba(
                                    _g_fb, res_plan.final_w, res_plan.final_h
                                )
                            save_rgba(padded_safe, final_global_safe)
                            if req.global_edit_strength < 0.99:
                                final_init_path = final_global_safe
                            else:
                                final_init_path = None
                            final_ref_images = [final_global_safe]
                            if use_overview_ref and overview_path is not None:
                                final_ref_images.append(overview_path)
                            final_ref_images.extend(extra_ref_images)
                            if not (req.strict_layout_lock and layout_lock_cand_path is not None):
                                init_image = final_init_path
                        if req.strict_layout_lock and layout_lock_cand_path is not None:
                            layout_lock_safe = (
                                final_dir
                                / "conditioning"
                                / f"final_seed_{req.seed}_layout_lock_safe_{res_plan.tier}.png"
                            )
                            save_rgba(
                                exact_fit_rgba(
                                    load_rgba(layout_lock_cand_path),
                                    res_plan.final_w,
                                    res_plan.final_h,
                                ),
                                layout_lock_safe,
                            )
                            init_image = layout_lock_safe
                if raw_result_path is None:
                    raise RuntimeError("Final generation produced no output path")
                if self._is_cancelled(job_id):
                    raise JobCancelledError(f"Job {job_id} was cancelled")

                # Determine exact target pixel dimensions.
                orig_rgba = None
                if is_asset_mode:
                    target_w = int(session_data.get("target_w") or res_plan.final_w)
                    target_h = int(session_data.get("target_h") or res_plan.final_h)
                elif local_crop_path is not None and local_crop_path.is_file():
                    orig_rgba = load_rgba(local_crop_path)
                    target_h, target_w = orig_rgba.shape[:2]
                elif anchor_bbox and len(anchor_bbox) == 4:
                    target_w = int(anchor_bbox[2]) - int(anchor_bbox[0])
                    target_h = int(anchor_bbox[3]) - int(anchor_bbox[1])
                else:
                    target_w = res_plan.crop_w
                    target_h = res_plan.crop_h

                gen_rgba = load_rgba(raw_result_path)
                if final_native_pad_box is not None:
                    gen_rgba = crop_native_1to1_rgba(gen_rgba, final_native_pad_box)
                elif global_pad_box is not None:
                    if res_plan.needs_upscale:
                        pl, pt, sw, sh = global_pad_box
                        gen_rgba = gen_rgba[pt : pt + sh, pl : pl + sw]
                    else:
                        gen_rgba = unpad_aspect_rgba(gen_rgba, global_pad_box, target_w, target_h)
                if res_plan.needs_upscale:
                    upscaler = self._get_upscaler_preset(
                        req.upscaler_preset_id or session_data.get("upscaler_preset_id")
                    )
                    _log_stage(
                        f"UPSCALE START model={upscaler.id} -> {target_w}x{target_h}"
                    )
                    self._update_job(
                        job_id,
                        step=final_steps,
                        total_steps=final_steps,
                        message=f"Upscaling with {upscaler.id} (alpha-safe tiled)",
                    )

                    def _upscale_cb(in_path: Path, out_path: Path) -> Path:
                        return Path(
                            self.runner.run_upscale(job_id, in_path, out_path, upscaler, profile)
                        )

                    gen_rgba = alpha_safe_upscale(
                        img_rgba=gen_rgba,
                        target_w=target_w,
                        target_h=target_h,
                        upscale_rgb_fn=_upscale_cb,
                        temp_dir=final_dir / "upscale_tmp",
                    )
                    upscaled = True
                    _log_stage(f"UPSCALE DONE -> {target_w}x{target_h}")

                    # Optional Pass 2 Hi-Res Tiled Refine for large Zone 3 masks (> 2.5 MP, >= 1.45x).
                    if (
                        req.tiled_refine
                        and res_plan.upscale_factor >= 1.45
                        and (target_w * target_h) > 2_500_000
                        and not is_asset_mode
                    ):
                        tile_overlap = 192
                        tiles = compute_tile_grid(
                            target_w,
                            target_h,
                            mask_alpha=local_mask_path,
                            tile_size=1024,
                            overlap=tile_overlap,
                        )
                        if tiles:
                            _log_stage(
                                f"TILED-REFINE START tiles={len(tiles)} overlap={tile_overlap} strength={req.tiled_refine_strength}"
                            )
                            clean_base = (
                                strip_negative_prompt_block(prompt_for_ctx)
                                if effective_native_boost and prompt_for_ctx
                                else prompt_for_ctx.strip()
                            )
                            refine_prompt = (
                                "Gently restore natural photographic textures and subtle fine "
                                "details in <image1> while strictly preserving smooth surfaces, "
                                "exact composition, geometry, lighting, and colors."
                            )
                            if clean_base:
                                refine_prompt += f" {clean_base[:260]}"
                            tiles_dir = final_dir / "tiled_refine"
                            tiles_dir.mkdir(parents=True, exist_ok=True)
                            refined_tiles: list[tuple[tuple[int, int, int, int], Path]] = []
                            try:
                                for t_idx, (tx1, ty1, tx2, ty2) in enumerate(tiles):
                                    if self._is_cancelled(job_id):
                                        raise JobCancelledError(f"Job {job_id} was cancelled")
                                    rw = max(256, int(round((tx2 - tx1) / 32.0)) * 32)
                                    rh = max(256, int(round((ty2 - ty1) / 32.0)) * 32)
                                    tile_in = tiles_dir / f"tile_{t_idx}_in.png"
                                    tile_out = tiles_dir / f"tile_{t_idx}_out.png"
                                    save_rgba(
                                        exact_fit_rgba(gen_rgba[ty1:ty2, tx1:tx2], rw, rh),
                                        tile_in,
                                    )
                                    self._update_job(
                                        job_id,
                                        step=final_steps,
                                        total_steps=final_steps,
                                        message=f"Hi-Res Tiled Refine {t_idx + 1}/{len(tiles)}",
                                    )
                                    t_req = GenerationRequest(
                                        prompt=refine_prompt,
                                        width=rw,
                                        height=rh,
                                        steps=final_steps,
                                        seed=req.seed,
                                        ref_images=[tile_in],
                                        output_path=tile_out,
                                        preserve_rgba=preserve_rgba,
                                        is_draft=False,
                                        init_image=tile_in,
                                        mask_image=None,
                                        strength=req.tiled_refine_strength,
                                        cfg_scale=effective_cfg,
                                        sampler=effective_sampler,
                                    )
                                    _log_stage(
                                        f"TILED-REFINE {t_idx + 1}/{len(tiles)} box=({tx1},{ty1},{tx2},{ty2}) render={rw}x{rh}"
                                    )
                                    returned_tile = Path(
                                        self.runner.run_generation(job_id, t_req, preset, profile)
                                    )
                                    refined_tiles.append(((tx1, ty1, tx2, ty2), returned_tile))
                                gen_rgba = stitch_refined_tiles(
                                    gen_rgba,
                                    refined_tiles,
                                    overlap=tile_overlap,
                                    lab_anchor_sigma=40.0,
                                )
                                tiled_refined = True
                            except RuntimeError as exc:
                                if not is_vram_oom_error(exc) or self._is_cancelled(job_id):
                                    raise
                                _log_stage(
                                    "TILED-REFINE VRAM OOM -> keeping clean ESRGAN-upscaled output"
                                )
                                self._update_job(
                                    job_id,
                                    step=final_steps,
                                    total_steps=final_steps,
                                    message="Tiled Refine skipped (VRAM limit); keeping ESRGAN upscale",
                                )
                                tiled_refined = False

                if (
                    upscaled
                    and not tiled_refined
                    and not is_asset_mode
                    and res_plan.upscale_factor > 1.15
                ):
                    gen_rgba = enhance_upscaled_micro_acutance(
                        gen_rgba,
                        mask_alpha=local_mask_path if (local_mask_path and local_mask_path.is_file()) else None,
                        amount=0.28,
                        sigma=1.1,
                    )
                    if (
                        orig_rgba is not None
                        and (has_scene_preserve_mask or mode == "global_edit")
                        and not is_expand_like
                    ):
                        hf_strength = 0.30 if mode == "global_edit" else 0.65
                        hf_gate_de = 12.0 if mode == "global_edit" else 22.0
                        gen_rgba = transfer_highfreq_micro_detail(
                            orig_rgba,
                            gen_rgba,
                            mask_alpha=local_mask_path if (local_mask_path and local_mask_path.is_file()) else None,
                            sigma=1.8,
                            strength=hf_strength,
                            change_gate_delta_e=hf_gate_de,
                        )
                        _log_stage("DETAIL-RESTORE applied micro-acutance + frequency separation")
                    else:
                        _log_stage("DETAIL-RESTORE applied halo-free micro-acutance")

                if (
                    orig_rgba is not None
                    and local_mask_path is not None
                    and local_mask_path.is_file()
                ):
                    _log_stage("COMPOSITE 5-layer zero-bleed blend")
                    self._update_job(
                        job_id,
                        step=final_steps,
                        total_steps=final_steps,
                        message="Applying 5-layer zero-bleed composite",
                    )
                    final_rgba = composite_zero_bleed(
                        original_rgba=orig_rgba,
                        generated_rgba=gen_rgba,
                        mask_alpha=local_mask_path,
                        crop_w=target_w,
                        crop_h=target_h,
                        feather_px=req.feather_px,
                        edge_blend=req.effective_edge_blend,
                        ring_px=req.ring_px,
                        color_match_strength=req.effective_color_match_strength,
                        grain_match=req.grain_match,
                        grain_strength=req.grain_strength,
                        lock_original_alpha=req.lock_original_alpha,
                        seed=req.seed,
                        mask_expand_px=effective_mask_expand_px,
                        smooth_edge=effective_smooth_edge,
                        skip_inverted_bg=(not is_expand_like),
                    )
                    composite_applied = True
                else:
                    final_rgba = exact_fit_rgba(gen_rgba, target_w, target_h)

            final_out = final_dir / f"final_seed_{req.seed}.png"
            save_rgba(final_rgba, final_out)

            response = FinalResponse(
                job_id=job_id,
                session_id=req.session_id,
                status="completed",
                seed=req.seed,
                output_path=str(final_out),
                width=int(final_rgba.shape[1]),
                height=int(final_rgba.shape[0]),
                anchor_bbox=anchor_bbox,
                upscaled=upscaled,
                tiled_refined=tiled_refined,
                islands_processed=islands_processed,
                preserve_rgba=preserve_rgba,
                mask_expand_px=effective_mask_expand_px,
                smooth_edge=effective_smooth_edge,
                plan=res_plan.model_dump(),
                composite_applied=composite_applied,
            )
            _log_stage(
                f"FINAL DONE session={req.session_id} out={int(final_rgba.shape[1])}x{int(final_rgba.shape[0])} "
                f"upscaled={upscaled} tiled_refined={tiled_refined} islands={islands_processed} "
                f"elapsed={time.monotonic() - final_started:.1f}s"
            )
            self._update_job(
                job_id,
                status="completed",
                step=final_steps,
                total_steps=final_steps,
                message="Final image ready",
                result=response.model_dump(),
            )
            return response

        except JobCancelledError as exc:
            self._update_job(job_id, status="cancelled", message=str(exc), error=str(exc))
            raise
        except RuntimeError as exc:
            if self._is_cancelled(job_id) or "was cancelled" in str(exc).lower():
                cancel_exc = JobCancelledError(str(exc))
                self._update_job(
                    job_id, status="cancelled", message=str(cancel_exc), error=str(cancel_exc)
                )
                raise cancel_exc from exc
            self._update_job(job_id, status="failed", message=str(exc), error=str(exc))
            raise
        except Exception as exc:
            self._update_job(job_id, status="failed", message=str(exc), error=str(exc))
            raise

    def get_job(self, job_id: str) -> JobStatusResponse:
        """Return live or completed status record for `job_id`."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise NotFoundError(f"Job not found: {job_id}")
            return JobStatusResponse.model_validate(record)

    def cancel_job(self, job_id: str) -> CancelJobResponse:
        """Request cancellation of a running or queued job."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise NotFoundError(f"Job not found: {job_id}")
            self._cancelled_jobs[job_id] = None
            self._prune_memory_locked()

        runner_cancelled = False
        try:
            runner_cancelled = bool(self.runner.cancel(job_id))
        except Exception:
            logger.debug("Runner cancel failed for %s", job_id)

        with self._lock:
            current_status = self._jobs[job_id]["status"]
        if current_status in ("queued", "running"):
            self._update_job(job_id, status="cancelled", message="Cancelled by user")
            current_status = "cancelled"

        return CancelJobResponse(
            job_id=job_id,
            cancelled=bool(runner_cancelled or current_status == "cancelled"),
            status=current_status,
        )

    def free_vram(self) -> FreeVramResponse:
        """Release cached model weights / VRAM held by the underlying engine."""
        freed = bool(self.runner.free_vram())
        collected = gc.collect()
        return FreeVramResponse(
            freed=freed,
            message=(
                f"VRAM released (gc collected {collected} objects)"
                if freed
                else "No active VRAM reservation to release"
            ),
        )

    def dispatch_action(self, action: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Dispatch a File-Queue IPC action through the exact same service layer as HTTP."""
        normalized = action.strip().lower().lstrip("/")
        try:
            if normalized == "health":
                return 200, self.health().model_dump()
            if normalized == "status":
                return 200, self.status().model_dump()
            if normalized == "presets":
                return 200, self.presets().model_dump()
            if normalized == "plan":
                return 200, self.plan(PlanRequest.model_validate(payload)).model_dump()
            if normalized in ("draft", "jobs/draft"):
                return 200, self.run_draft(DraftRequest.model_validate(payload)).model_dump()
            if normalized in ("final", "jobs/final"):
                return 200, self.run_final(FinalRequest.model_validate(payload)).model_dump()
            if normalized in ("job_status", "jobs/status", "job"):
                job_id = str(payload.get("job_id") or "")
                if not job_id:
                    return 400, ErrorResponse(
                        error="missing_job_id", detail="Field 'job_id' is required", status_code=400
                    ).model_dump()
                return 200, self.get_job(job_id).model_dump()
            if normalized in ("cancel", "jobs/cancel"):
                job_id = str(payload.get("job_id") or "")
                if not job_id:
                    return 400, ErrorResponse(
                        error="missing_job_id", detail="Field 'job_id' is required", status_code=400
                    ).model_dump()
                return 200, self.cancel_job(job_id).model_dump()
            if normalized in ("free_vram", "vram/free"):
                return 200, self.free_vram().model_dump()
            if normalized == "shutdown":
                def _before_ipc_exit() -> None:
                    if self.ipc_watcher is not None:
                        self.ipc_watcher.stop()
                    self.terminate_all_processes()

                _schedule_process_shutdown(on_before_exit=_before_ipc_exit)
                return 200, {"ok": True, "message": "Backend shutting down"}
            # Support REST-style dynamic paths used by the ES5 CEP File-IPC client.
            if normalized.startswith("jobs/"):
                parts = normalized.split("/")
                if len(parts) == 3 and parts[2] == "cancel" and parts[1]:
                    return 200, self.cancel_job(parts[1]).model_dump()
                if len(parts) == 2 and parts[1] not in ("draft", "final", "status", "cancel"):
                    return 200, self.get_job(parts[1]).model_dump()
            return 404, ErrorResponse(
                error="unknown_action",
                detail=f"Unsupported IPC action: {action}",
                status_code=404,
            ).model_dump()
        except ValidationError as exc:
            return 422, ErrorResponse(
                error="validation_error",
                detail=str(exc),
                status_code=422,
            ).model_dump()
        except NotFoundError as exc:
            return 404, ErrorResponse(
                error="not_found",
                detail=str(exc),
                status_code=404,
            ).model_dump()
        except JobCancelledError as exc:
            return 409, ErrorResponse(
                error="job_cancelled",
                detail=str(exc),
                status_code=409,
            ).model_dump()
        except Exception as exc:
            logger.exception("IPC action '%s' failed", action)
            return 500, ErrorResponse(
                error="internal_error",
                detail=str(exc),
                status_code=500,
            ).model_dump()


def create_app(
    settings: AppSettings | None = None,
    runner: SDRunner | Any | None = None,
    start_ipc: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI backend application."""
    resolved_settings = settings or get_settings()
    service = BackendService(settings=resolved_settings, runner=runner)
    ipc_watcher = FileIPCWatcher(
        ipc_dir=resolved_settings.ipc_dir,
        dispatcher=service.dispatch_action,
    )
    service.attach_ipc_watcher(ipc_watcher)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        resolved_settings.work_dir.mkdir(parents=True, exist_ok=True)
        resolved_settings.ipc_dir.mkdir(parents=True, exist_ok=True)
        service.prune_old_jobs(keep=30)
        if start_ipc:
            _attach_visible_windows_console()
            ipc_watcher.start()
        try:
            yield
        finally:
            if start_ipc:
                ipc_watcher.stop()
            service.terminate_all_processes()

    application = FastAPI(
        title="Qwen Image Local Backend",
        version=APP_VERSION,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.service = service
    application.state.ipc_watcher = ipc_watcher

    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^(https?://(localhost|127\.0\.0\.1)(:\d+)?|null)$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    def _http_error(status_code: int, code: str, detail: str) -> HTTPException:
        return HTTPException(
            status_code=status_code,
            detail=ErrorResponse(error=code, detail=detail, status_code=status_code).model_dump(),
        )

    @application.exception_handler(NotFoundError)
    async def _handle_not_found(_request: Any, exc: NotFoundError) -> JSONResponse:
        body = ErrorResponse(error="not_found", detail=str(exc), status_code=404)
        return JSONResponse(status_code=404, content=body.model_dump())

    @application.exception_handler(Exception)
    async def _handle_unexpected(_request: Any, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend exception")
        body = ErrorResponse(
            error="internal_error",
            detail=_summarize_runtime_error(exc),
            status_code=500,
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    @application.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return service.health()

    @application.get("/status", response_model=StatusResponse)
    def get_status() -> StatusResponse:
        return service.status()

    @application.get("/presets", response_model=PresetsResponse)
    def get_presets() -> PresetsResponse:
        return service.presets()

    @application.post("/plan", response_model=PlanResponse)
    def post_plan(req: PlanRequest) -> PlanResponse:
        return service.plan(req)

    @application.post("/jobs/draft", response_model=DraftResponse)
    def post_draft(req: DraftRequest) -> DraftResponse:
        try:
            return service.run_draft(req)
        except JobCancelledError as exc:
            raise _http_error(409, "job_cancelled", str(exc)) from exc
        except RuntimeError as exc:
            raise _http_error(500, "generation_failed", _summarize_runtime_error(exc)) from exc

    @application.post("/jobs/final", response_model=FinalResponse)
    def post_final(req: FinalRequest) -> FinalResponse:
        try:
            return service.run_final(req)
        except JobCancelledError as exc:
            raise _http_error(409, "job_cancelled", str(exc)) from exc
        except RuntimeError as exc:
            raise _http_error(500, "generation_failed", _summarize_runtime_error(exc)) from exc

    @application.get("/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse:
        return service.get_job(job_id)

    @application.post("/jobs/{job_id}/cancel", response_model=CancelJobResponse)
    def post_cancel(job_id: str) -> CancelJobResponse:
        return service.cancel_job(job_id)

    @application.post("/vram/free", response_model=FreeVramResponse)
    def post_free_vram() -> FreeVramResponse:
        return service.free_vram()

    @application.post("/shutdown")
    def post_shutdown() -> dict[str, Any]:
        def _before_http_exit() -> None:
            ipc_watcher.stop()
            service.terminate_all_processes()

        _schedule_process_shutdown(on_before_exit=_before_http_exit)
        return {"ok": True, "message": "Backend shutting down"}

    return application


app = create_app(start_ipc=True)
