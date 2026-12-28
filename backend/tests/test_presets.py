"""Tests for preset registry and bundled Qwen-Image/upscaler preset definitions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.app.config import get_settings
from backend.app.presets import PresetRegistry


def test_bundled_model_presets_match_qwen_turbo_spec() -> None:
    settings = get_settings()
    registry = PresetRegistry(settings.presets_dir)
    models = {m.id: m for m in registry.list_models()}

    assert "qwen-image-2.1-turbo-q4km" in models
    assert "qwen-image-2.1-turbo-q6k" in models
    assert "qwen-image-2.1-turbo-q3kxl" in models

    expected_sigmas = "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"
    for preset_id in (
        "qwen-image-2.1-turbo-q4km",
        "qwen-image-2.1-turbo-q6k",
        "qwen-image-2.1-turbo-q3kxl",
    ):
        preset = registry.get_model(preset_id)
        assert preset.sigmas == expected_sigmas
        assert preset.draft_sigmas == expected_sigmas
        assert preset.steps == 8
        assert preset.draft_steps == 8
        assert preset.cfg_scale == 1.0
        assert preset.sampler == "euler"
        assert preset.supports_rgba is True
        assert preset.rgba_prefix == "This is an RGBA image with transparency. "
        assert preset.rgba_suffix == " The image has alpha channel and the background is transparent."


def test_bundled_upscaler_presets_include_required_models() -> None:
    settings = get_settings()
    registry = PresetRegistry(settings.presets_dir)
    upscalers = {u.id: u for u in registry.list_upscalers()}

    for expected_id in (
        "4x-nmkd-siax-200k",
        "realesrgan-x4plus",
        "4x-ultrasharp",
        "realesrgan-x2plus",
    ):
        assert expected_id in upscalers
        assert registry.get_upscaler(expected_id).tile_size == 128


def test_registry_missing_preset_raises_key_error(tmp_path: Path) -> None:
    registry = PresetRegistry(tmp_path)
    with pytest.raises(KeyError, match="Unknown model preset"):
        registry.get_model("missing-model")
    with pytest.raises(KeyError, match="Unknown upscaler preset"):
        registry.get_upscaler("missing-upscaler")


def test_registry_loads_custom_single_object_json(tmp_path: Path) -> None:
    (tmp_path / "custom_upscaler.json").write_text(
        json.dumps(
            {
                "id": "custom-2x",
                "name": "Custom 2x",
                "filename": "custom_2x.pth",
                "scale": 2,
                "tile_size": 256,
                "recommended_for": "Testing",
            }
        ),
        encoding="utf-8",
    )
    registry = PresetRegistry(tmp_path)
    upscaler = registry.get_upscaler("custom-2x")
    assert upscaler.scale == 2
    assert upscaler.tile_size == 256


def test_get_settings_reads_dotenv_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BACKEND_PORT=9001\nHARDWARE_PROFILE=mid\nMODELS_DIR=custom_models\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("BACKEND_PORT", raising=False)
    monkeypatch.delenv("MODELS_DIR", raising=False)
    monkeypatch.setenv("HARDWARE_PROFILE", "high")

    settings = get_settings(env_file=env_file)
    assert settings.backend_port == 9001
    assert settings.hardware_profile == "high"
    assert settings.models_dir == (settings.project_root / "custom_models").resolve()

