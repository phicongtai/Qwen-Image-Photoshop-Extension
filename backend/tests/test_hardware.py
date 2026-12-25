"""Tests for cross-platform hardware detection and profile resolution."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.app.hardware import HardwareInfo, detect_hardware, resolve_profile


def test_resolve_profile_ultra_low_boundary_and_cpu() -> None:
    low_gpu = HardwareInfo(gpu_name="Test GPU 4G", vram_mb=4096, ram_mb=16384, backend_type="cuda")
    borderline = HardwareInfo(gpu_name="Test GPU 6G", vram_mb=6144, ram_mb=16384, backend_type="cuda")
    cpu_only = HardwareInfo(gpu_name="CPU", vram_mb=0, ram_mb=16384, backend_type="cpu")

    for hw in (low_gpu, borderline, cpu_only):
        profile = resolve_profile("auto", hw=hw)
        assert profile.name == "ultra_low"
        assert profile.engine_mode == "sd_cli"
        assert profile.max_render_dim == 2048
        assert profile.vram_safety_max_dim == 1024
        assert profile.draft_dim == 512
        assert "--attn-type" in profile.sd_flags
        assert "flash" in profile.sd_flags
        assert "--diffusion-fa" not in profile.sd_flags
        assert "--offload-to-cpu" in profile.sd_flags
        assert "--clip-on-cpu" not in profile.sd_flags
        assert "--vae-tiling" in profile.sd_flags
        assert "--mmap" in profile.sd_flags
        assert "--params-backend" in profile.sd_flags
        assert "disk" in profile.sd_flags
        assert "--segmented-compute" in profile.sd_flags
        assert "on" in profile.sd_flags
        assert profile.clip_on_cpu is False
        assert profile.offload_to_cpu is True
        assert profile.diffusion_fa is True
        assert profile.vae_tiling is True
        assert profile.prefix_cache_type == "q8_0"


def test_resolve_profile_mid_tier() -> None:
    hw_low = HardwareInfo(gpu_name="Test GPU 8G", vram_mb=6145, ram_mb=32768, backend_type="cuda")
    hw_high = HardwareInfo(gpu_name="Test GPU 14G", vram_mb=14336, ram_mb=32768, backend_type="cuda")

    for hw in (hw_low, hw_high):
        profile = resolve_profile("auto", hw=hw)
        assert profile.name == "mid"
        assert profile.engine_mode == "sd_cli"
        assert profile.max_render_dim == 2048
        assert profile.vram_safety_max_dim == 1536
        assert profile.draft_dim == 512
        assert "--attn-type" in profile.sd_flags
        assert "flash" in profile.sd_flags
        assert "--diffusion-fa" not in profile.sd_flags
        assert "--offload-to-cpu" in profile.sd_flags
        assert "--vae-tiling" in profile.sd_flags
        assert "--clip-on-cpu" not in profile.sd_flags
        assert profile.prefix_cache_type == "f16"


def test_resolve_profile_high_tier() -> None:
    hw = HardwareInfo(gpu_name="Test GPU 24G", vram_mb=24576, ram_mb=65536, backend_type="cuda")
    profile = resolve_profile("auto", hw=hw)
    assert profile.name == "high"
    assert profile.engine_mode == "sd_server"
    assert profile.max_render_dim == 2048
    assert profile.vram_safety_max_dim == 2048
    assert profile.draft_dim == 512
    assert "--attn-type" in profile.sd_flags
    assert "flash" in profile.sd_flags
    assert "--diffusion-fa" not in profile.sd_flags
    assert profile.offload_to_cpu is False
    assert profile.clip_on_cpu is False
    assert profile.vae_tiling is False
    assert profile.prefix_cache_type == "f16"


def test_resolve_profile_explicit_override_and_invalid() -> None:
    assert resolve_profile("high").name == "high"
    assert resolve_profile("MID").name == "mid"
    assert resolve_profile("ultra_low").name == "ultra_low"

    with pytest.raises(ValueError, match="Unknown hardware profile"):
        resolve_profile("invalid_tier")


def test_detect_hardware_cuda_picks_largest_gpu() -> None:
    mock_result = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="Small GPU, 4096\nLarge GPU, 16384\n",
        stderr="",
    )
    with patch("backend.app.hardware.subprocess.run", return_value=mock_result), patch(
        "backend.app.hardware._detect_ram_mb", return_value=32768
    ):
        hw = detect_hardware()

    assert hw.backend_type == "cuda"
    assert hw.gpu_name == "Large GPU"
    assert hw.vram_mb == 16384
    assert hw.ram_mb == 32768


def test_detect_hardware_falls_back_to_vulkan_and_cpu() -> None:
    def vulkan_only(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError("nvidia-smi not found")
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="GPU0:\n\tdeviceName = Mock Vulkan GPU\n",
            stderr="",
        )

    with patch("backend.app.hardware.subprocess.run", side_effect=vulkan_only), patch(
        "backend.app.hardware._detect_ram_mb", return_value=16384
    ):
        hw = detect_hardware()
    assert hw.backend_type == "vulkan"
    assert hw.gpu_name == "Mock Vulkan GPU"

    with patch("backend.app.hardware.subprocess.run", side_effect=FileNotFoundError), patch(
        "backend.app.hardware._detect_ram_mb", return_value=16384
    ):
        hw_cpu = detect_hardware()
    assert hw_cpu.backend_type == "cpu"
    assert hw_cpu.gpu_name == "CPU"
    assert hw_cpu.vram_mb == 0
