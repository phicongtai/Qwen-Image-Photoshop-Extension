"""Integration tests for FastAPI endpoints and atomic File-Queue IPC round-trips."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import AppSettings
from backend.app.main import create_app
from backend.app.presets import ModelPreset, UpscalerPreset
from backend.app.sd_runner import GenerationRequest


class MockSDRunner:
    """Lightweight deterministic mock implementing the `SDRunner` contract."""

    def __init__(self) -> None:
        self.generation_calls: list[GenerationRequest] = []
        self.upscale_calls: list[tuple[Path, Path, str]] = []
        self.cancelled_jobs: list[str] = []
        self.freed_count: int = 0

    def build_cli_command(self, req: GenerationRequest, preset: ModelPreset, profile: Any) -> list[str]:
        return ["mock-sd-cli", "--seed", str(req.seed), "--model", preset.id]

    def build_upscale_command(
        self, input_path: Path, output_path: Path, upscaler: UpscalerPreset, profile: Any
    ) -> list[str]:
        return ["mock-sd-cli", "--upscale-model", upscaler.id, "-i", str(input_path), "-o", str(output_path)]

    def run_generation(
        self,
        job_id: str,
        req: GenerationRequest,
        preset: ModelPreset,
        profile: Any,
        on_progress: Any = None,
    ) -> Path:
        self.generation_calls.append(req)
        req.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Deterministic synthetic RGBA image derived from seed so draft/final differ visibly by seed.
        rng = np.random.default_rng(req.seed & 0xFFFFFFFF)
        base_color = rng.integers(80, 220, size=(3,), dtype=np.uint8)
        img = np.zeros((req.height, req.width, 4), dtype=np.uint8)
        img[:, :, :3] = base_color
        img[:, :, 3] = 255
        if req.preserve_rgba:
            # Leave an outer transparent ring to verify end-to-end RGBA preservation.
            img[: max(2, req.height // 8), :, 3] = 0
            img[-max(2, req.height // 8) :, :, 3] = 0
            img[:, : max(2, req.width // 8), 3] = 0
            img[:, -max(2, req.width // 8) :, 3] = 0
            # Semi-transparent border strip inside.
            pad_y = max(2, req.height // 8)
            img[pad_y : pad_y + 4, :, 3] = 160

        Image.fromarray(img, mode="RGBA").save(req.output_path, format="PNG")
        if on_progress is not None:
            on_progress(req.steps, req.steps, "Mock complete")
        return req.output_path

    def run_upscale(
        self,
        job_id: str,
        input_path: Path,
        output_path: Path,
        upscaler: UpscalerPreset,
        profile: Any,
    ) -> Path:
        self.upscale_calls.append((input_path, output_path, upscaler.id))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(input_path) as im:
            up = im.resize((im.width * 2, im.height * 2), resample=Image.Resampling.BILINEAR)
            up.save(output_path, format="PNG")
        return output_path

    def cancel(self, job_id: str) -> bool:
        self.cancelled_jobs.append(job_id)
        return True

    def free_vram(self) -> bool:
        self.freed_count += 1
        return True


def _make_settings(tmp_path: Path) -> AppSettings:
    presets_dir = _REPO_ROOT / "backend" / "presets"
    return AppSettings(
        project_root=_REPO_ROOT,
        backend_host="127.0.0.1",
        backend_port=0,
        models_dir=tmp_path / "models",
        upscalers_dir=tmp_path / "upscalers",
        sd_bin_dir=tmp_path / "bin",
        sd_cli_bin="sd-cli",
        sd_server_bin="sd-server",
        ipc_dir=tmp_path / "ipc",
        work_dir=tmp_path / "work",
        presets_dir=presets_dir,
        hardware_profile="ultra_low",
        default_model_preset="qwen-image-2.1-turbo-q6k",
        default_upscaler_preset="4x-lsdir-plus",
        sd_server_idle_unload_sec=60,
    )


def _create_crop_and_mask(tmp_path: Path, w: int, h: int, transparent: bool = False) -> tuple[Path, Path, Path]:
    crop_path = tmp_path / "local_crop.png"
    mask_path = tmp_path / "local_mask.png"
    overview_path = tmp_path / "global_overview.png"

    crop = np.full((h, w, 4), [120, 140, 160, 255], dtype=np.uint8)
    if transparent:
        crop[:16, :, 3] = 0
    Image.fromarray(crop, mode="RGBA").save(crop_path, format="PNG")

    mask = np.zeros((h, w), dtype=np.uint8)
    margin_x = max(8, w // 6)
    margin_y = max(8, h // 6)
    mask[margin_y : h - margin_y, margin_x : w - margin_x] = 255
    Image.fromarray(mask, mode="L").save(mask_path, format="PNG")

    overview = np.full((512, 768, 4), [90, 120, 150, 255], dtype=np.uint8)
    Image.fromarray(overview, mode="RGBA").save(overview_path, format="PNG")

    return crop_path, mask_path, overview_path


def test_http_endpoints_full_two_stage_workflow(tmp_path: Path) -> None:
    """Exercise health, status, presets, plan, 3-candidate draft, final HQ + zero-bleed, and vram."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    crop_path, mask_path, overview_path = _create_crop_and_mask(
        tmp_path, w=640, h=480, transparent=True
    )

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_status = client.get("/status")
        assert r_status.status_code == 200
        assert r_status.json()["profile"]["name"] == "ultra_low"

        r_presets = client.get("/presets")
        assert r_presets.status_code == 200
        model_ids = [m["id"] for m in r_presets.json()["models"]]
        assert "qwen-image-2.1-turbo-q6k" in model_ids

        r_plan = client.post(
            "/plan",
            json={
                "mode": "generative_fill",
                "doc_w": 2000,
                "doc_h": 1500,
                "mask_w": 640,
                "mask_h": 480,
                "bbox": {"x1": 100, "y1": 200, "x2": 740, "y2": 680},
                "local_crop_path": str(crop_path),
            },
        )
        assert r_plan.status_code == 200
        plan_body = r_plan.json()
        assert plan_body["has_transparency"] is True
        assert plan_body["preserve_rgba"] is True
        assert plan_body["spatial_hint"] != ""

        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "a glass lantern",
                "doc_w": 2000,
                "doc_h": 1500,
                "bbox": {"x1": 100, "y1": 200, "x2": 740, "y2": 680},
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "num_candidates": 3,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert len(draft["candidates"]) == 3
        seeds = [c["seed"] for c in draft["candidates"]]
        assert len(set(seeds)) == 3
        assert Path(draft["session_path"]).is_file()
        assert draft["preserve_rgba"] is True
        assert len(runner.generation_calls) == 3
        assert all(call.is_draft is True for call in runner.generation_calls)

        chosen_seed = seeds[1]
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": chosen_seed,
                "edge_blend": True,
                "feather_px": 4,
                "grain_match": True,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["seed"] == chosen_seed
        assert final["anchor_bbox"] == [100, 200, 740, 680]
        assert final["width"] == 640
        assert final["height"] == 480
        assert final["composite_applied"] is True
        assert Path(final["output_path"]).is_file()

        # Verify strict zero-bleed on final PNG outside the mask.
        final_arr = np.array(Image.open(final["output_path"]).convert("RGBA"))
        mask_arr = np.array(Image.open(mask_path).convert("L"))
        assert int(np.count_nonzero(final_arr[mask_arr == 0, 3])) == 0

        r_job = client.get(f"/jobs/{final['job_id']}")
        assert r_job.status_code == 200
        assert r_job.json()["status"] == "completed"

        r_cancel = client.post(f"/jobs/{final['job_id']}/cancel")
        assert r_cancel.status_code == 200
        assert final["job_id"] in runner.cancelled_jobs

        r_free = client.post("/vram/free")
        assert r_free.status_code == 200
        assert r_free.json()["freed"] is True
        assert runner.freed_count == 1


def test_zone3_triggers_alpha_safe_upscale(tmp_path: Path) -> None:
    """Verify masks exceeding Model 2K Max (or opt-in VRAM cap) invoke `run_upscale`."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    crop_path, mask_path, overview_path = _create_crop_and_mask(
        tmp_path, w=1280, h=960, transparent=True
    )

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "detailed botanical illustration",
                "doc_w": 3000,
                "doc_h": 2000,
                "bbox": {"x1": 200, "y1": 150, "x2": 1480, "y2": 1110},
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "num_candidates": 1,
                "render_tier": "1K",
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["plan"]["zone"] == "zone3_cap_and_upscale"
        assert draft["plan"]["needs_upscale"] is True
        assert draft["plan"]["tier"] == "1K"

        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "strict_layout_lock": True,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["upscaled"] is True
        assert len(runner.upscale_calls) == 1
        assert final["width"] == 1280
        assert final["height"] == 960
        assert runner.generation_calls[-1].init_image is not None


def test_file_queue_ipc_atomic_round_trip(tmp_path: Path) -> None:
    """Confirm File-Queue IPC handles requests atomically and writes progress + responses."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)
    watcher = app.state.ipc_watcher
    watcher.ensure_dirs()

    req_dir = settings.ipc_dir / "requests"
    resp_dir = settings.ipc_dir / "responses"
    prog_dir = settings.ipc_dir / "progress"

    # Drop a health request and a plan request.
    (req_dir / "req-health.json").write_text(
        json.dumps({"id": "req-health", "action": "health", "payload": {}}),
        encoding="utf-8",
    )
    (req_dir / "req-draft.json").write_text(
        json.dumps(
            {
                "id": "req-draft",
                "action": "draft",
                "payload": {
                    "mode": "text_to_image",
                    "prompt": "minimalist ceramic lamp",
                    "doc_w": 768,
                    "doc_h": 768,
                    "num_candidates": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    # Hidden temp file must be ignored by watcher.
    (req_dir / ".pending.json").write_text("{not-json", encoding="utf-8")

    count = watcher.process_once()
    assert count == 2
    assert not (req_dir / "req-health.json").exists()
    assert not (req_dir / "req-draft.json").exists()
    assert (req_dir / ".pending.json").exists()

    health_resp = json.loads((resp_dir / "req-health.json").read_text(encoding="utf-8"))
    assert health_resp["ok"] is True
    assert health_resp["data"]["status"] == "ok"

    draft_resp = json.loads((resp_dir / "req-draft.json").read_text(encoding="utf-8"))
    assert draft_resp["ok"] is True
    job_id = draft_resp["data"]["job_id"]
    assert len(draft_resp["data"]["candidates"]) == 2

    progress_file = prog_dir / f"{job_id}.json"
    assert progress_file.is_file()
    progress_data = json.loads(progress_file.read_text(encoding="utf-8"))
    assert progress_data["status"] == "completed"


def test_health_version_and_shutdown_endpoint(tmp_path: Path, monkeypatch: Any) -> None:
    """Confirm `/health` reports v0.2.0 and `/shutdown` triggers scheduled shutdown."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    called: list[bool] = []
    monkeypatch.setattr(
        "backend.app.main._schedule_process_shutdown",
        lambda *_args, **_kwargs: called.append(True),
    )

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["version"] == "0.2.0"

        r_shutdown = client.post("/shutdown")
        assert r_shutdown.status_code == 200
        assert r_shutdown.json()["ok"] is True
        assert called == [True]


def test_schedule_process_shutdown_windows_exits_after_callback(monkeypatch: Any) -> None:
    """Confirm `_schedule_process_shutdown` runs `on_before_exit` and calls `os._exit(0)` on `nt`."""
    from backend.app.main import _schedule_process_shutdown

    events: list[str] = []

    class _ImmediateTimer:
        def __init__(self, _interval: float, fn: Any) -> None:
            self._fn = fn
            self.daemon = False

        def start(self) -> None:
            self._fn()

    monkeypatch.setattr("backend.app.main.threading.Timer", _ImmediateTimer)
    monkeypatch.setattr("backend.app.main.os.name", "nt")
    monkeypatch.setattr("backend.app.main.os._exit", lambda code: events.append(f"exit:{code}"))

    _schedule_process_shutdown(delay_sec=0.01, on_before_exit=lambda: events.append("cleanup"))
    assert events == ["cleanup", "exit:0"]


def test_generation_runtime_error_returns_structured_json_500(tmp_path: Path) -> None:
    """Confirm `RuntimeError` from `sd-cli` returns JSON 500 with concise `[E]` detail."""

    class FailingRunner(MockSDRunner):
        def run_generation(self, *args: Any, **kwargs: Any) -> Path:
            raise RuntimeError(
                "stable-diffusion.cpp exited with code 1.\n"
                "[I] loading tensors\n"
                "[E] read tensor data failed: 'model.gguf' --- model_loader.cpp:1450\n"
                "[E] LLM prompt encoding failed --- llm_conditioner.cpp:542\n"
            )

    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, runner=FailingRunner(), start_ipc=False)

    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.post(
            "/jobs/draft",
            json={
                "mode": "create_asset",
                "prompt": "test icon",
                "doc_w": 512,
                "doc_h": 512,
            },
        )
        assert res.status_code == 500
        body = res.json()
        detail = body["detail"]["detail"]
        assert "read tensor data failed" in detail
        assert "Low free RAM/virtual memory" in detail


def test_portable_path_mapping_and_workspace_allocation_summary(tmp_path: Path) -> None:
    """Ensure Windows host job paths remap cleanly onto backend `work_dir` (Docker mode)."""
    from backend.app.main import _resolve_portable_path, _summarize_runtime_error

    settings = _make_settings(tmp_path)
    target = settings.work_dir / "session_abc" / "local_crop.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"ok")

    win_style_path = "X:/workspace/runtime/jobs/session_abc/local_crop.png"
    resolved = _resolve_portable_path(win_style_path, settings)
    assert resolved == target

    msg = _summarize_runtime_error(
        RuntimeError(
            "[E] qwen3vl segment 1/1 (graph) failed during workspace allocation --- execution_engine.cpp:734\n"
            "[E] LLM prompt encoding failed --- llm_conditioner.cpp:542"
        )
    )
    assert "workspace allocation" in msg
    assert "Low free RAM/virtual memory" in msg


def test_edge_clipped_bbox_avoids_double_padding_tier_overshoot(tmp_path: Path) -> None:
    """When Photoshop provides an already canvas-clipped `bbox`, do not re-pad `selection_bbox`."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)
    crop_path, mask_path, overview_path = _create_crop_and_mask(tmp_path, 697, 1526)

    with TestClient(app) as client:
        res = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "remove stand",
                "doc_w": 5072,
                "doc_h": 2853,
                "bbox": [4375, 0, 5072, 1526],
                "selection_bbox": [4556, 106, 5072, 1158],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "base_padding_ratio": 0.35,
            },
        )
        assert res.status_code == 200
        plan = res.json()["plan"]
        # Clipped crop is 697x1526 (not unclipped padded 877x1788).
        assert plan["crop_w"] == 697
        assert plan["crop_h"] == 1526


def test_draft_builds_wide_context_previews_and_mask_rect(tmp_path: Path) -> None:
    """Draft endpoint composites wide-context previews and returns normalized mask rect."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)
    crop_path, mask_path, overview_path = _create_crop_and_mask(tmp_path, 200, 200)
    ctx_path = tmp_path / "context_preview.png"
    Image.fromarray(np.full((400, 400, 4), [60, 70, 90, 255], dtype=np.uint8), mode="RGBA").save(ctx_path)

    with TestClient(app) as client:
        res = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "clean background",
                "doc_w": 1000,
                "doc_h": 1000,
                "bbox": [300, 300, 500, 500],
                "selection_bbox": [350, 350, 450, 450],
                "context_bbox": [200, 200, 600, 600],
                "context_preview_path": str(ctx_path),
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "num_candidates": 2,
                "seed": 11,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["context_before_path"] is not None
        assert Path(data["context_before_path"]).is_file()
        assert data["context_mask_rect"] == [0.375, 0.375, 0.625, 0.625]
        for cand in data["candidates"]:
            assert cand["context_preview_path"] is not None
            assert Path(cand["context_preview_path"]).is_file()


def test_draft_and_final_propagate_auto_mask_expand_px(tmp_path: Path) -> None:
    """Draft auto-resolves mask_expand_px, saves to session, and propagates to Final."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    # 600x600 crop with 400x400 mask -> min(400,400)*0.01 = 4 px auto expand, 100 px exterior margin.
    crop_path, mask_path, overview_path = _create_crop_and_mask(tmp_path, 600, 600, transparent=False)

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "clean background",
                "doc_w": 1200,
                "doc_h": 1200,
                "bbox": [200, 200, 800, 800],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "num_candidates": 1,
                "mask_expand_px": -1,
                "smooth_edge": True,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["mask_expand_px"] == 4
        assert draft["smooth_edge"] is True

        # Final with auto (-1) reuses session's mask_expand_px = 4.
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "mask_expand_px": -1,
                "smooth_edge": True,
                "edge_blend": False,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["mask_expand_px"] == 4
        assert final["smooth_edge"] is True

        final_arr = np.array(Image.open(final["output_path"]).convert("RGBA"))
        # Mask starts at x=100; dilated ring extends outward by 4 px -> x=98 must have smooth halo alpha.
        assert 0 < int(final_arr[300, 98, 3]) < 255
        # Far outside dilated ring (x=50) must stay strictly zero.
        assert int(final_arr[300, 50, 3]) == 0

        # smooth_edge=False forces mask_expand_px == 0 and crisp exact mask clipping.
        r_sharp = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "mask_expand_px": -1,
                "smooth_edge": False,
                "edge_blend": False,
            },
        )
        assert r_sharp.status_code == 200
        assert r_sharp.json()["mask_expand_px"] == 0
        assert r_sharp.json()["smooth_edge"] is False
        sharp_arr = np.array(Image.open(r_sharp.json()["output_path"]).convert("RGBA"))
        assert int(sharp_arr[300, 98, 3]) == 0

        # Explicit 0 overrides back to strict exact mask.
        r_exact = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "mask_expand_px": 0,
                "edge_blend": False,
            },
        )
        assert r_exact.status_code == 200
        assert r_exact.json()["mask_expand_px"] == 0
        exact_arr = np.array(Image.open(r_exact.json()["output_path"]).convert("RGBA"))
        assert int(exact_arr[300, 98, 3]) == 0

        # lock_original_alpha=True forces 0 even when explicit positive value is sent.
        r_locked = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "mask_expand_px": 16,
                "lock_original_alpha": True,
            },
        )
        assert r_locked.status_code == 200
        assert r_locked.json()["mask_expand_px"] == 0


def test_large_mask_scene_preserving_and_draft_tier_1k(tmp_path: Path) -> None:
    """Large mask (>=45%) with edit prompt switches to Scene-Preserving init ref and supports 1K draft."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    crop_arr = np.full((600, 600, 4), [95, 110, 125, 255], dtype=np.uint8)
    mask_arr = np.zeros((600, 600), dtype=np.uint8)
    mask_arr[60:540, 60:540] = 255  # 64% coverage (>= 45%)
    crop_path = tmp_path / "large_crop.png"
    mask_path = tmp_path / "large_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_plan = client.post(
            "/plan",
            json={
                "mode": "generative_fill",
                "doc_w": 2400,
                "doc_h": 2400,
                "mask_w": 1800,
                "mask_h": 1800,
                "draft_tier": "1K",
            },
        )
        assert r_plan.status_code == 200
        assert max(r_plan.json()["plan"]["draft_w"], r_plan.json()["plan"]["draft_h"]) >= 1024

        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "clean up venue clutter while keeping original lighting",
                "doc_w": 2400,
                "doc_h": 2400,
                "bbox": [300, 300, 2100, 2100],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "mask_context_mode": "auto",
                "draft_tier": "1K",
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["mask_context_mode"] == "preserve_scene"
        assert draft["mask_expand_px"] == 0
        assert max(draft["candidates"][0]["width"], draft["candidates"][0]["height"]) >= 1024
        gen_req = runner.generation_calls[0]
        assert Path(gen_req.ref_images[0]).name.endswith("_init.png")
        assert "solid gray" not in gen_req.prompt.lower()


def test_zone3_disjoint_multi_island_renders_native_without_upscale(tmp_path: Path) -> None:
    """Disjoint Zone 3 mask islands render independently at native 1:1 with zero upscale."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    w, h = 2800, 2800
    crop_arr = np.full((h, w, 4), [70, 80, 95, 255], dtype=np.uint8)
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[120:360, 120:360] = 255
    mask_arr[2300:2540, 2300:2540] = 255
    crop_path = tmp_path / "islands_crop.png"
    mask_path = tmp_path / "islands_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "clean corner clutter",
                "doc_w": w,
                "doc_h": h,
                "bbox": [0, 0, w, h],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["plan"]["needs_upscale"] is True

        runner.generation_calls.clear()
        runner.upscale_calls.clear()
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["islands_processed"] == 2
        assert final["upscaled"] is False
        assert final["tiled_refined"] is False
        assert len(runner.generation_calls) == 2
        assert len(runner.upscale_calls) == 0

        out_arr = np.array(Image.open(final["output_path"]).convert("RGBA"))
        assert out_arr.shape == (h, w, 4)
        # Pixels between disjoint islands must remain strictly transparent.
        assert int(out_arr[1400, 1400, 3]) == 0
        assert int(out_arr[240, 240, 3]) == 255
        assert int(out_arr[2420, 2420, 3]) == 255


def test_zone3_contiguous_tiled_refine_runs_pass2_and_stitches(tmp_path: Path) -> None:
    """Contiguous Zone 3 mask auto-enables Pass 2 tiled refine by default and allows explicit opt-out."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    w, h = 3000, 3000
    crop_arr = np.full((h, w, 4), [80, 90, 100, 255], dtype=np.uint8)
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[200:2800, 200:2800] = 255  # Single contiguous Zone 3 large mask (> 2K)
    crop_path = tmp_path / "z3_crop.png"
    mask_path = tmp_path / "z3_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "clean hall architecture",
                "doc_w": w,
                "doc_h": h,
                "bbox": [0, 0, w, h],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["plan"]["needs_upscale"] is True

        runner.generation_calls.clear()
        runner.upscale_calls.clear()
        # Omit tiled_refine to verify Pass 2 tiled refine is OFF by default (fast ONNX + detail restore).
        r_default = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_default.status_code == 200
        default_final = r_default.json()
        assert default_final["upscaled"] is True
        assert default_final["tiled_refined"] is False
        assert len(runner.generation_calls) == 1
        assert len(runner.upscale_calls) == 1

        # Explicit opt-in tiled_refine=True runs Pass 2 tile calls and stitches cleanly.
        runner.generation_calls.clear()
        runner.upscale_calls.clear()
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "tiled_refine": True,
                "tiled_refine_strength": 0.35,
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["upscaled"] is True
        assert final["tiled_refined"] is True
        assert final["islands_processed"] == 1
        assert final["width"] == w and final["height"] == h
        assert len(runner.upscale_calls) == 1
        # 1 Pass-1 call + >= 4 Pass-2 tile calls with strength == 0.35.
        assert len(runner.generation_calls) >= 5
        tile_calls = runner.generation_calls[1:]
        assert all(req.strength == 0.35 and req.mask_image is None for req in tile_calls)


def test_final_auto_recovers_from_cuda_oom_to_safe_tier(tmp_path: Path) -> None:
    """When Pass 1 hits CUDA OOM above `vram_safety_max_dim`, Final auto-retries at safe 1K tier."""
    settings = _make_settings(tmp_path)
    oom_triggered = {"done": False}

    class OOMOnceRunner(MockSDRunner):
        def run_generation(
            self,
            job_id: str,
            req: GenerationRequest,
            preset: ModelPreset,
            profile: Any,
            on_progress: Any = None,
        ) -> Path:
            if not req.is_draft and not oom_triggered["done"]:
                oom_triggered["done"] = True
                self.generation_calls.append(req)
                raise RuntimeError(
                    "ggml_backend_cuda_alloc_buffer: allocating 8545.88 MiB on device 0: "
                    "cudaMalloc failed: out of memory"
                )
            return super().run_generation(job_id, req, preset, profile, on_progress=on_progress)

    runner = OOMOnceRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    w, h = 2680, 3418
    crop_arr = np.full((h, w, 4), [70, 80, 95, 255], dtype=np.uint8)
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[200:3200, 200:2480] = 255
    crop_path = tmp_path / "oom_crop.png"
    mask_path = tmp_path / "oom_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "realistic brushed metal texture",
                "doc_w": 3744,
                "doc_h": 5616,
                "bbox": [0, 1438, 2680, 4856],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
                "vram_safety_cap": False,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["plan"]["tier"] == "2K"

        runner.generation_calls.clear()
        runner.upscale_calls.clear()
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "tiled_refine": False,
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["status"] == "completed"
        assert final["upscaled"] is True
        assert final["plan"]["tier"] == "1.5K"
        assert final["plan"]["vram_safety_cap_applied"] is False
        assert final["width"] == w and final["height"] == h
        assert len(runner.generation_calls) == 2
        assert max(runner.generation_calls[0].width, runner.generation_calls[0].height) > 2048
        assert max(runner.generation_calls[1].width, runner.generation_calls[1].height) <= 2048


def test_final_tiled_refine_oom_falls_back_to_esrgan_cleanly(tmp_path: Path) -> None:
    """When Pass 2 Hi-Res Tiled Refine hits CUDA OOM, Final still returns the ESRGAN output."""
    settings = _make_settings(tmp_path)

    class TiledOOMRunner(MockSDRunner):
        def run_generation(
            self,
            job_id: str,
            req: GenerationRequest,
            preset: ModelPreset,
            profile: Any,
            on_progress: Any = None,
        ) -> Path:
            # Pass 2 refine tiles have mask_image=None and strength < 1.0.
            if not req.is_draft and req.mask_image is None and req.strength == 0.35:
                self.generation_calls.append(req)
                raise RuntimeError("ggml_galloc_reserve_n_impl: failed to allocate CUDA0 buffer")
            return super().run_generation(job_id, req, preset, profile, on_progress=on_progress)

    runner = TiledOOMRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    w, h = 2680, 3418
    crop_arr = np.full((h, w, 4), [70, 80, 95, 255], dtype=np.uint8)
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[200:3200, 200:2480] = 255
    crop_path = tmp_path / "tile_oom_crop.png"
    mask_path = tmp_path / "tile_oom_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "clean studio background",
                "doc_w": w,
                "doc_h": h,
                "bbox": [0, 0, w, h],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
                "render_tier": "1K",
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["plan"]["needs_upscale"] is True
        assert draft["plan"]["tier"] == "1K"

        runner.generation_calls.clear()
        runner.upscale_calls.clear()
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "tiled_refine": True,
                "tiled_refine_strength": 0.35,
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["status"] == "completed"
        assert final["upscaled"] is True
        assert final["tiled_refined"] is False
        assert final["width"] == w and final["height"] == h
        assert len(runner.upscale_calls) == 1


def test_modest_upscale_auto_selects_x2plus_and_skips_tiled_refine_below_25mp(
    tmp_path: Path,
) -> None:
    """Opaque 1920x1080 Zone 3 edit keeps RGBA off, auto-picks 2x upscaler, and skips Tiled Refine."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    w, h = 1920, 1080  # 2.07 MP (> 1.73 MP relaxed budget, <= 2.5 MP refine threshold)
    crop_arr = np.full((h, w, 4), [90, 110, 130, 255], dtype=np.uint8)
    mask_arr = np.full((h, w), 255, dtype=np.uint8)
    crop_path = tmp_path / "fhd_opaque_crop.png"
    mask_path = tmp_path / "fhd_opaque_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "global_edit",
                "prompt": "enhance natural stone texture",
                "doc_w": w,
                "doc_h": h,
                "bbox": [0, 0, w, h],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
                "preserve_rgba": None,
                "render_tier": "1K",
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["preserve_rgba"] is False
        assert draft["plan"]["needs_upscale"] is True
        assert draft["plan"]["upscale_factor"] <= 1.8
        assert "background is transparent" not in runner.generation_calls[0].prompt.lower()
        assert len(runner.generation_calls[0].ref_images) >= 1
        assert runner.generation_calls[0].init_image is None
        assert runner.generation_calls[0].strength is None

        runner.generation_calls.clear()
        runner.upscale_calls.clear()
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "tiled_refine": True,
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["upscaled"] is True
        assert final["tiled_refined"] is False
        assert final["preserve_rgba"] is False
        assert len(runner.upscale_calls) == 1
        assert runner.upscale_calls[0][2] == "4x-lsdir-plus"
        assert len(runner.generation_calls) == 1
        assert len(runner.generation_calls[0].ref_images) >= 1
        assert runner.generation_calls[0].init_image is None
        assert runner.generation_calls[0].strength is None


def test_native_1to1_canvas_snap_and_zero_resample_under_2k(tmp_path: Path) -> None:
    """A 1600x1600 mask inside 4000x3000 returns 2048x2048 snap_bbox and runs 1:1 with no upscale."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    crop_arr = np.full((1600, 1600, 4), [110, 130, 150, 255], dtype=np.uint8)
    mask_arr = np.zeros((1600, 1600), dtype=np.uint8)
    mask_arr[300:1300, 300:1300] = 255
    crop_path = tmp_path / "m1600_crop.png"
    mask_path = tmp_path / "m1600_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_plan = client.post(
            "/plan",
            json={
                "mask_w": 1600,
                "mask_h": 1600,
                "doc_w": 4000,
                "doc_h": 3000,
                "bbox": [1200, 700, 2800, 2300],
                "padding_ratio": 0.0,
            },
        )
        assert r_plan.status_code == 200
        plan_body = r_plan.json()
        assert plan_body["plan"]["tier"] == "2K"
        assert plan_body["plan"]["needs_upscale"] is False
        assert plan_body["snap_bbox"] == [976, 476, 3024, 2524]

        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "weathered mossy stone",
                "doc_w": 4000,
                "doc_h": 3000,
                "bbox": [1200, 700, 2800, 2300],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["plan"]["needs_upscale"] is False

        runner.generation_calls.clear()
        runner.upscale_calls.clear()
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final.status_code == 200
        final = r_final.json()
        assert final["upscaled"] is False
        assert (final["width"], final["height"]) == (1600, 1600)
        assert len(runner.upscale_calls) == 0
        assert (runner.generation_calls[0].width, runner.generation_calls[0].height) == (
            2048,
            2048,
        )


def test_custom_tuning_overrides_propagate_through_draft_and_final(tmp_path: Path) -> None:
    """User-supplied cfg_scale, sampler, inpaint_strength, and global_edit_strength reach SDRunner."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    crop_path, mask_path, overview_path = _create_crop_and_mask(tmp_path, 512, 512)
    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "clean hair strands",
                "doc_w": 1024,
                "doc_h": 1024,
                "bbox": [100, 100, 612, 612],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
                "cfg_scale": 1.8,
                "sampler": "heun",
                "inpaint_strength": 0.85,
                "global_edit_strength": 0.60,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        d_call = runner.generation_calls[0]
        assert d_call.cfg_scale == 1.8
        assert d_call.sampler == "heun"
        assert d_call.strength == 0.85

        runner.generation_calls.clear()
        r_final = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "cfg_scale": 2.1,
                "sampler": "dpm++2m",
                "inpaint_strength": 0.75,
                "global_edit_strength": 0.55,
            },
        )
        assert r_final.status_code == 200
        f_call = runner.generation_calls[0]
        assert f_call.cfg_scale == 2.1
        assert f_call.sampler == "dpm++2m"
        assert f_call.strength == 0.75


def test_global_edit_explicit_strength_and_strict_layout_lock_resize(tmp_path: Path) -> None:
    """Explicit global_edit_strength < 0.99 uses init_image, and strict_layout_lock pre-resizes draft."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    w, h = 1920, 1080
    crop_arr = np.full((h, w, 4), [90, 110, 130, 255], dtype=np.uint8)
    mask_arr = np.full((h, w), 255, dtype=np.uint8)
    crop_path = tmp_path / "ge_crop.png"
    mask_path = tmp_path / "ge_mask.png"
    Image.fromarray(crop_arr, mode="RGBA").save(crop_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "global_edit",
                "prompt": "transform sand into lush meadow",
                "doc_w": w,
                "doc_h": h,
                "bbox": [0, 0, w, h],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
                "render_tier": "1K",
                "global_edit_strength": 0.70,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        d_call = runner.generation_calls[0]
        assert d_call.init_image is not None
        assert d_call.strength == 0.70

        runner.generation_calls.clear()
        r_final_explicit = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "global_edit_strength": 0.70,
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final_explicit.status_code == 200
        f_explicit = runner.generation_calls[0]
        assert f_explicit.init_image is not None
        assert f_explicit.strength == 0.70

        runner.generation_calls.clear()
        r_final_lock = client.post(
            "/jobs/final",
            json={
                "session_id": draft["session_id"],
                "seed": draft["candidates"][0]["seed"],
                "strict_layout_lock": True,
                "layout_lock_strength": 0.60,
                "edge_blend": False,
                "mask_expand_px": 0,
            },
        )
        assert r_final_lock.status_code == 200
        f_lock = runner.generation_calls[0]
        assert f_lock.init_image is not None
        assert f_lock.strength == 0.60
        with Image.open(f_lock.init_image) as lock_img:
            assert lock_img.size == (draft["plan"]["final_w"], draft["plan"]["final_h"])


def test_expand_intent_disables_auto_preserve_rgba_on_transparent_border(
    tmp_path: Path,
) -> None:
    """Transparent outpainting borders must not auto-enable preserve_rgba for expand prompts."""
    settings = _make_settings(tmp_path)
    runner = MockSDRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)
    crop_path, mask_path, overview_path = _create_crop_and_mask(
        tmp_path, 512, 512, transparent=True
    )
    expand_prompt = (
        "Seamlessly extend and outpaint the scene beyond the original image borders."
    )

    with TestClient(app) as client:
        r_draft = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": expand_prompt,
                "doc_w": 1024,
                "doc_h": 1024,
                "bbox": [100, 100, 612, 612],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "num_candidates": 1,
                "base_padding_ratio": 0.0,
            },
        )
        assert r_draft.status_code == 200
        draft = r_draft.json()
        assert draft["preserve_rgba"] is False
        assert draft["mask_context_mode"] == "gray_hole"
