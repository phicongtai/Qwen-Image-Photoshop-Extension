"""Cross-layer integration tests verifying CEP <-> Backend <-> Asset Manifest parity."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.app.config import AppSettings
from backend.app.ipc_watcher import FileIPCWatcher, write_json_atomic
from backend.app.main import create_app
from backend.app.presets import PresetRegistry


class _DeterministicMockRunner:
    """Lightweight mock runner writing deterministic 32-bit RGBA PNG outputs."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.upscale_calls: list[dict[str, Any]] = []
        self.cancelled: list[str] = []

    def run_generation(
        self,
        job_id: str,
        req: Any,
        preset: Any,
        profile: Any,
        on_progress: Any = None,
    ) -> Path:
        self.calls.append(
            {
                "job_id": job_id,
                "seed": req.seed,
                "width": req.width,
                "height": req.height,
                "steps": req.steps,
                "is_draft": req.is_draft,
                "preserve_rgba": req.preserve_rgba,
                "prompt": req.prompt,
                "ref_images": [str(p) for p in req.ref_images],
                "ref_count": len(req.ref_images),
                "init_image": str(req.init_image) if req.init_image else None,
                "mask_image": str(req.mask_image) if req.mask_image else None,
                "strength": req.strength,
                "profile": profile.name,
            }
        )
        if on_progress is not None:
            on_progress(max(1, req.steps // 2), req.steps, "Sampling")
            on_progress(req.steps, req.steps, "Done")
        img = np.zeros((req.height, req.width, 4), dtype=np.uint8)
        img[:, :, 0] = 180
        img[:, :, 1] = 110
        img[:, :, 2] = 90
        img[:, :, 3] = 255
        if req.preserve_rgba:
            img[: max(1, req.height // 6), :, 3] = 0
        req.output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img, mode="RGBA").save(req.output_path)
        return req.output_path

    def run_upscale(
        self,
        job_id: str,
        input_path: Path,
        output_path: Path,
        upscaler: Any,
        profile: Any,
    ) -> Path:
        self.upscale_calls.append({"job_id": job_id, "upscaler": upscaler.id})
        src = Image.open(input_path).convert("RGB")
        up = src.resize((src.width * 2, src.height * 2), Image.Resampling.LANCZOS)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        up.save(output_path)
        return output_path

    def cancel(self, job_id: str) -> bool:
        self.cancelled.append(job_id)
        return True

    def free_vram(self) -> bool:
        return True


def _make_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        project_root=_REPO_ROOT,
        backend_host="127.0.0.1",
        backend_port=8765,
        models_dir=tmp_path / "models",
        upscalers_dir=tmp_path / "models" / "upscalers",
        sd_bin_dir=tmp_path / "bin",
        sd_cli_bin="sd-cli",
        sd_server_bin="sd-server",
        ipc_dir=tmp_path / "ipc",
        work_dir=tmp_path / "jobs",
        presets_dir=_REPO_ROOT / "backend" / "presets",
        hardware_profile="ultra_low",
        default_model_preset="qwen-image-2.1-turbo-q6k",
        default_upscaler_preset="4x-lsdir-plus",
        sd_server_idle_unload_sec=60,
    )


def _create_dual_view_fixture(tmp_path: Path, w: int = 320, h: int = 240) -> tuple[Path, Path, Path]:
    crop = np.full((h, w, 4), [140, 100, 80, 255], dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40 : h - 40, 50 : w - 50] = 255
    overview = np.full((300, 400, 4), [120, 95, 75, 255], dtype=np.uint8)

    crop_path = tmp_path / "local_crop.png"
    mask_path = tmp_path / "local_mask.png"
    overview_path = tmp_path / "global_overview.png"
    Image.fromarray(crop, mode="RGBA").save(crop_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    Image.fromarray(overview, mode="RGBA").save(overview_path)
    return crop_path, mask_path, overview_path


def test_cep_http_payload_contract_end_to_end(tmp_path: Path) -> None:
    """Verify exact JSON payload shapes emitted by CEP `app.js` work end-to-end over HTTP."""
    settings = _make_settings(tmp_path)
    runner = _DeterministicMockRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)
    crop_path, mask_path, overview_path = _create_dual_view_fixture(tmp_path)

    with TestClient(app) as client:
        # 1. Exact CEP POST /plan payload: default mask-driven 2K (exceeds 2K only -> upscale)
        plan_res = client.post(
            "/plan",
            json={
                "mask_w": 1800,
                "mask_h": 1200,
                "doc_w": 4000,
                "doc_h": 3000,
                "bbox": [400, 600, 2200, 1800],
                "hardware_profile": "ultra_low",
                "vram_safety_cap": False,
                "padding_ratio": 0.35,
                "draft_steps": 4,
                "final_steps": 8,
            },
        )
        assert plan_res.status_code == 200
        plan_body = plan_res.json()
        assert plan_body["profile_name"] == "ultra_low"
        assert plan_body["max_render_dim"] == 2048
        assert plan_body["plan"]["tier"] == "2K"
        assert plan_body["plan"]["zone"] == "zone3_cap_and_upscale"
        assert plan_body["plan"]["needs_upscale"] is True
        assert plan_body["plan"]["vram_warning"] is None

        # 1b. Presets endpoint exposes all 4 model-native render tiers
        presets_res = client.get("/presets")
        assert presets_res.status_code == 200
        assert [t["name"] for t in presets_res.json()["render_tiers"]] == ["0.5K", "1K", "1.5K", "2K"]

        # 1c. Explicit render_tier lets user choose 1K manually (no hardware-based cap)
        manual_res = client.post(
            "/plan",
            json={
                "mask_w": 1600,
                "mask_h": 1600,
                "doc_w": 4000,
                "doc_h": 3000,
                "hardware_profile": "ultra_low",
                "render_tier": "1K",
                "padding_ratio": 0.0,
            },
        )
        assert manual_res.status_code == 200
        manual_body = manual_res.json()
        assert manual_body["max_render_dim"] == 2048
        assert manual_body["plan"]["tier"] == "1K"
        assert manual_body["plan"]["vram_safety_cap_applied"] is False
        assert manual_body["plan"]["vram_warning"] is None

        # 2. Exact CEP POST /jobs/draft payload with custom job_id, ref_images, model_preset, seed
        draft_res = client.post(
            "/jobs/draft",
            json={
                "job_id": "draft_cep_001",
                "mode": "generative_fill",
                "prompt": "add a warm desk lamp",
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "ref_images": [],
                "bbox": [100, 120, 420, 360],
                "doc_w": 1600,
                "doc_h": 1200,
                "preserve_rgba": False,
                "model_preset": "qwen-image-2.1-turbo-q6k",
                "upscaler_preset": "4x-lsdir-plus",
                "hardware_profile": "mid",
                "draft_steps": 4,
                "final_steps": 8,
                "padding_ratio": 0.35,
                "mask_expand_px": 0,
                "seed": 42,
            },
        )
        assert draft_res.status_code == 200
        draft_body = draft_res.json()
        assert draft_body["job_id"] == "draft_cep_001"
        assert draft_body["anchor_bbox"] == [100, 120, 420, 360]
        assert [c["seed"] for c in draft_body["candidates"]] == [42, 43, 44]
        assert runner.calls[0]["profile"] == "mid"

        # 3. Verify GET /jobs/{job_id} returns stage & progress fields expected by CEP progress bar
        job_res = client.get("/jobs/draft_cep_001")
        assert job_res.status_code == 200
        job_body = job_res.json()
        assert job_body["progress"] == 100
        assert "stage" in job_body and job_body["stage"]

        # 4. Exact CEP POST /jobs/final payload with string edge_blend mode
        for blend_mode in ("delta_lab", "feather"):
            final_id = f"final_cep_{blend_mode}"
            final_res = client.post(
                "/jobs/final",
                json={
                    "job_id": final_id,
                    "session_id": draft_body["session_id"],
                    "seed": 43,
                    "strict_layout_lock": False,
                    "lock_original_alpha": False,
                    "edge_blend": blend_mode,
                    "feather_px": 6,
                    "grain_match": True,
                    "final_steps": 8,
                    "upscaler_preset": "4x-lsdir-plus",
                    "hardware_profile": "ultra_low",
                },
            )
            assert final_res.status_code == 200
            final_body = final_res.json()
            assert final_body["job_id"] == final_id
            assert final_body["anchor_bbox"] == [100, 120, 420, 360]
            assert final_body["composite_applied"] is True
            assert (final_body["width"], final_body["height"]) == (320, 240)

            out_rgba = np.array(Image.open(final_body["output_path"]))
            mask_arr = np.array(Image.open(mask_path))
            assert out_rgba.shape == (240, 320, 4)
            # Zero-bleed invariant: exterior pixels MUST remain strictly transparent.
            assert int(out_rgba[:, :, 3][mask_arr == 0].max()) == 0


def test_cep_rest_style_file_ipc_envelopes(tmp_path: Path) -> None:
    """Verify REST-style `endpoint` envelopes from `ipc_client.js` dispatch cleanly."""
    settings = _make_settings(tmp_path)
    runner = _DeterministicMockRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)
    service = app.state.service
    watcher = FileIPCWatcher(ipc_dir=settings.ipc_dir, dispatcher=service.dispatch_action)
    service.attach_ipc_watcher(watcher)
    crop_path, mask_path, overview_path = _create_dual_view_fixture(tmp_path)

    def _roundtrip(req_id: str, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        write_json_atomic(
            watcher.requests_dir / f"{req_id}.json",
            {"id": req_id, "endpoint": endpoint, "payload": payload},
        )
        watcher.process_once()
        res_path = watcher.responses_dir / f"{req_id}.json"
        assert res_path.is_file(), f"Missing IPC response for {req_id}"
        return json.loads(res_path.read_text(encoding="utf-8"))

    health = _roundtrip("r1", "/health", {})
    assert health["ok"] is True and health["data"]["status"] == "ok"

    draft = _roundtrip(
        "r2",
        "/jobs/draft",
        {
            "job_id": "ipc_draft_1",
            "mode": "generative_fill",
            "prompt": "wooden vase",
            "local_crop_path": str(crop_path),
            "local_mask_path": str(mask_path),
            "global_overview_path": str(overview_path),
            "bbox": [10, 20, 330, 260],
            "doc_w": 1000,
            "doc_h": 800,
            "padding_ratio": 0.35,
            "seed": 7,
        },
    )
    assert draft["ok"] is True
    assert draft["data"]["job_id"] == "ipc_draft_1"

    status = _roundtrip("r3", "/jobs/ipc_draft_1", {})
    assert status["ok"] is True
    assert status["data"]["status"] == "completed"
    assert status["data"]["progress"] == 100

    cancel = _roundtrip("r4", "/jobs/ipc_draft_1/cancel", {})
    assert cancel["ok"] is True
    assert cancel["data"]["job_id"] == "ipc_draft_1"


def test_preset_and_download_manifest_filename_parity() -> None:
    """Ensure every filename referenced in bundled presets matches `download_assets.py`."""
    script_path = _REPO_ROOT / "scripts" / "download_assets.py"
    spec = importlib.util.spec_from_file_location("download_assets", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["download_assets"] = module
    spec.loader.exec_module(module)

    manifest_files = {entry.filename for entry in module.ASSET_MANIFEST}
    registry = PresetRegistry(_REPO_ROOT / "backend" / "presets")

    for model in registry.list_models():
        assert model.diffusion_model in manifest_files, f"Missing {model.diffusion_model}"
        assert model.llm in manifest_files, f"Missing {model.llm}"
        assert model.llm_vision in manifest_files, f"Missing {model.llm_vision}"
        assert model.vae in manifest_files, f"Missing {model.vae}"

    for upscaler in registry.list_upscalers():
        assert upscaler.filename in manifest_files, f"Missing {upscaler.filename}"


def test_arbitrary_donut_mask_conditioned_in_draft_and_final_sd_calls(tmp_path: Path) -> None:
    """Ensure arbitrary donut mask with center hole is sent to SDRunner and strictly clipped."""
    import cv2

    settings = _make_settings(tmp_path)
    runner = _DeterministicMockRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    w, h = 256, 256
    crop = np.full((h, w, 4), [110, 120, 130, 255], dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), 100, 255, thickness=-1)
    cv2.circle(mask, (w // 2, h // 2), 42, 0, thickness=-1)
    overview = np.full((300, 300, 4), [100, 110, 120, 255], dtype=np.uint8)

    crop_path = tmp_path / "donut_crop.png"
    mask_path = tmp_path / "donut_mask.png"
    overview_path = tmp_path / "donut_overview.png"
    Image.fromarray(crop, mode="RGBA").save(crop_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    Image.fromarray(overview, mode="RGBA").save(overview_path)

    with TestClient(app) as client:
        draft_res = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "emerald wreath",
                "doc_w": 1200,
                "doc_h": 1200,
                "bbox": [100, 100, 356, 356],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "num_candidates": 1,
                "mask_expand_px": 0,
                "seed": 11,
            },
        )
        assert draft_res.status_code == 200
        draft_call = runner.calls[0]
        assert draft_call["init_image"] is not None
        assert draft_call["mask_image"] is not None
        assert draft_call["strength"] == 1.0
        # Ref #1 must be gray-hole masked crop; raw crop and mask_l must NOT be passed as -r.
        assert draft_call["ref_images"][0].endswith("draft_ref_masked.png")
        assert draft_call["ref_images"][1].endswith("global_overview.png")
        assert draft_call["mask_image"] not in draft_call["ref_images"]
        assert str(crop_path) not in draft_call["ref_images"]
        assert "<image1>" in draft_call["prompt"]
        assert "<image2>" in draft_call["prompt"]
        assert "solid gray masked region" in draft_call["prompt"]
        assert "do not copy unrelated" in draft_call["prompt"]

        with Image.open(draft_call["mask_image"]) as m_img:
            assert m_img.mode == "L"
            assert m_img.size == (draft_call["width"], draft_call["height"])
            m_arr = np.array(m_img)
            assert int(m_arr[m_arr.shape[0] // 2, m_arr.shape[1] // 2]) == 0
            assert int(m_arr[m_arr.shape[0] // 2, m_arr.shape[1] // 4]) == 255

        final_res = client.post(
            "/jobs/final",
            json={
                "session_id": draft_res.json()["session_id"],
                "seed": 11,
                "edge_blend": "delta_lab",
                "feather_px": 4,
            },
        )
        assert final_res.status_code == 200
        final_call = runner.calls[1]
        assert final_call["init_image"] is not None
        assert final_call["mask_image"] is not None
        assert final_call["strength"] == 1.0
        assert final_call["ref_images"][0].endswith("final_seed_11_ref_masked.png")
        assert final_call["mask_image"] not in final_call["ref_images"]
        assert str(crop_path) not in final_call["ref_images"]

        out_rgba = np.array(Image.open(final_res.json()["output_path"]))
        assert out_rgba.shape == (h, w, 4)
        # Exterior and interior center hole MUST both be strictly alpha=0.
        assert int(out_rgba[:, :, 3][mask == 0].max()) == 0
        assert int(out_rgba[h // 2, w // 2, 3]) == 0
        assert int(out_rgba[h // 2, w // 2 - 70, 3]) > 200


def test_empty_prompt_auto_remove_and_no_double_padding(tmp_path: Path) -> None:
    """Empty prompt defaults to object removal and `selection_bbox` prevents double padding."""
    settings = _make_settings(tmp_path)
    runner = _DeterministicMockRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)
    crop_path, mask_path, overview_path = _create_dual_view_fixture(tmp_path)

    with TestClient(app) as client:
        draft_res = client.post(
            "/jobs/draft",
            json={
                "mode": "generative_fill",
                "prompt": "",
                "doc_w": 5072,
                "doc_h": 2853,
                "bbox": [652, 0, 2352, 1565],
                "selection_bbox": [1002, 0, 2002, 1159],
                "local_crop_path": str(crop_path),
                "local_mask_path": str(mask_path),
                "global_overview_path": str(overview_path),
                "padding_ratio": 0.35,
                "num_candidates": 1,
                "seed": 7,
            },
        )
        assert draft_res.status_code == 200
        plan = draft_res.json()["plan"]
        # Uses canvas-clipped bbox 1700x1565 once (no double padding or phantom top-edge overshoot).
        assert plan["crop_w"] == 1700
        assert plan["crop_h"] == 1565
        assert plan["needs_upscale"] is False
        assert "remove any unwanted objects completely" in runner.calls[0]["prompt"].lower()

        # Text-to-image still rejects empty prompts.
        t2i_res = client.post(
            "/jobs/draft",
            json={
                "mode": "text_to_image",
                "prompt": "   ",
                "doc_w": 1024,
                "doc_h": 1024,
            },
        )
        assert t2i_res.status_code == 422


def test_create_asset_mask_free_text_and_image_rgba_end_to_end(tmp_path: Path) -> None:
    """Verify `create_asset` runs strictly mask-free for Text-only and Text+Image RGBA."""
    settings = _make_settings(tmp_path)
    runner = _DeterministicMockRunner()
    app = create_app(settings=settings, runner=runner, start_ipc=False)

    ref_path = tmp_path / "input_prop.png"
    Image.fromarray(np.full((256, 256, 4), [220, 120, 80, 255], dtype=np.uint8), mode="RGBA").save(ref_path)

    with TestClient(app) as client:
        # Empty prompt rejected for create_asset.
        empty_res = client.post(
            "/jobs/draft",
            json={"mode": "create_asset", "prompt": "  ", "doc_w": 1024, "doc_h": 1024},
        )
        assert empty_res.status_code == 422

        # 1) Pure Text-to-Image RGBA asset (no mask, no refs)
        d1 = client.post(
            "/jobs/draft",
            json={
                "mode": "create_asset",
                "prompt": "glowing sapphire badge icon",
                "doc_w": 1024,
                "doc_h": 1024,
                "width": 1024,
                "height": 1024,
                "padding_ratio": 0.0,
                "ref_images": [],
                "preserve_rgba": True,
                "num_candidates": 2,
                "seed": 50,
            },
        )
        assert d1.status_code == 200
        d1_body = d1.json()
        assert d1_body["anchor_bbox"] is None
        assert d1_body["preserve_rgba"] is True
        c1 = runner.calls[0]
        assert c1["init_image"] is None
        assert c1["mask_image"] is None
        assert c1["ref_images"] == []
        assert c1["preserve_rgba"] is True
        assert "alpha channel" in c1["prompt"].lower()

        f1 = client.post(
            "/jobs/final",
            json={"session_id": d1_body["session_id"], "seed": 50, "hardware_profile": "high"},
        )
        assert f1.status_code == 200
        f1_body = f1.json()
        assert f1_body["composite_applied"] is False
        assert f1_body["anchor_bbox"] is None
        assert f1_body["preserve_rgba"] is True
        assert (f1_body["width"], f1_body["height"]) == (1024, 1024)
        with Image.open(f1_body["output_path"]) as im:
            assert im.mode == "RGBA"
            assert im.size == (1024, 1024)

        # 2) Text + Image RGBA asset (no mask, 1 ref image)
        d2 = client.post(
            "/jobs/draft",
            json={
                "mode": "create_asset",
                "prompt": "stylized 3D game icon version",
                "doc_w": 1024,
                "doc_h": 1024,
                "width": 1024,
                "height": 1024,
                "ref_images": [str(ref_path)],
                "preserve_rgba": True,
                "num_candidates": 1,
                "seed": 77,
            },
        )
        assert d2.status_code == 200
        c2 = runner.calls[-1]
        assert c2["init_image"] is None
        assert c2["mask_image"] is None
        assert len(c2["ref_images"]) == 1
        staged_ref = Path(c2["ref_images"][0])
        assert staged_ref.is_file()
        assert staged_ref.parent == Path(d2.json()["session_path"]).parent / "refs"
        assert staged_ref.name == "ref_1.png"
        assert "Using <image1> as reference" in c2["prompt"]

        f2 = client.post(
            "/jobs/final",
            json={"session_id": d2.json()["session_id"], "seed": 77, "hardware_profile": "high"},
        )
        assert f2.status_code == 200
        assert f2.json()["composite_applied"] is False
        assert runner.calls[-1]["ref_images"] == [str(staged_ref)]
