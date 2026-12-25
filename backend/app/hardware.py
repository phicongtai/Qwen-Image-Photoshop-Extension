"""Cross-platform hardware detection and adaptive VRAM profile resolution."""

from __future__ import annotations

import ctypes
import platform
import re
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class HardwareInfo(BaseModel):
    """Detected host GPU, VRAM, system RAM, and preferred compute backend."""

    gpu_name: str
    vram_mb: int
    ram_mb: int
    backend_type: Literal["cuda", "vulkan", "cpu"]


class HardwareProfile(BaseModel):
    """Execution profile tuning engine mode and memory flags.

    Resolution selection is mask-driven up to the model's native 2K baseline
    (`max_render_dim=2048`) by default. `vram_safety_max_dim` is used only when
    the user opts into VRAM Safety Cap or to emit non-blocking warnings.
    """

    name: Literal["ultra_low", "mid", "high"]
    engine_mode: Literal["sd_cli", "sd_server"]
    max_render_dim: int = 2048
    vram_safety_max_dim: int = 2048
    draft_dim: int = 512
    sd_flags: list[str]
    vae_on_cpu: bool
    clip_on_cpu: bool
    offload_to_cpu: bool
    diffusion_fa: bool
    vae_tiling: bool
    prefix_cache_type: str


_ULTRA_LOW_VRAM_CEILING_MB = 6144
_MID_VRAM_CEILING_MB = 14336


def _detect_ram_mb() -> int:
    system = platform.system()
    try:
        if system == "Windows":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys // (1024 * 1024))
        elif system == "Linux":
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        match = re.search(r"(\d+)", line)
                        if match:
                            return int(match.group(1)) // 1024
        elif system == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip().isdigit():
                return int(result.stdout.strip()) // (1024 * 1024)
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return 0
    return 0


def _detect_cuda_gpu() -> tuple[str, int] | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0 or not result.stdout.strip():
        return None

    best_gpu: tuple[str, int] | None = None
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            vram_mb = int(float(parts[1]))
        except ValueError:
            continue
        if best_gpu is None or vram_mb > best_gpu[1]:
            best_gpu = (name, vram_mb)
    return best_gpu


def _detect_vulkan_gpu() -> tuple[str, int] | None:
    try:
        result = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0 or not result.stdout.strip():
        return None

    match = re.search(r"deviceName\s*=\s*(.+)", result.stdout)
    if not match:
        return None
    name = match.group(1).strip()
    if not name:
        return None
    return (name, 0)


def detect_hardware() -> HardwareInfo:
    """Detect available GPU backend (CUDA -> Vulkan -> CPU) and system RAM."""
    ram_mb = _detect_ram_mb()

    cuda_gpu = _detect_cuda_gpu()
    if cuda_gpu is not None:
        return HardwareInfo(
            gpu_name=cuda_gpu[0],
            vram_mb=cuda_gpu[1],
            ram_mb=ram_mb,
            backend_type="cuda",
        )

    vulkan_gpu = _detect_vulkan_gpu()
    if vulkan_gpu is not None:
        return HardwareInfo(
            gpu_name=vulkan_gpu[0],
            vram_mb=vulkan_gpu[1],
            ram_mb=ram_mb,
            backend_type="vulkan",
        )

    return HardwareInfo(
        gpu_name="CPU",
        vram_mb=0,
        ram_mb=ram_mb,
        backend_type="cpu",
    )


def _build_profile(tier: Literal["ultra_low", "mid", "high"]) -> HardwareProfile:
    if tier == "ultra_low":
        return HardwareProfile(
            name="ultra_low",
            engine_mode="sd_cli",
            max_render_dim=2048,
            vram_safety_max_dim=1024,
            draft_dim=512,
            sd_flags=[
                "--attn-type",
                "flash",
                "--offload-to-cpu",
                "--vae-tiling",
                "--mmap",
                "--params-backend",
                "disk",
                "--segmented-compute",
                "on",
            ],
            vae_on_cpu=False,
            clip_on_cpu=False,
            offload_to_cpu=True,
            diffusion_fa=True,
            vae_tiling=True,
            prefix_cache_type="q8_0",
        )
    if tier == "mid":
        return HardwareProfile(
            name="mid",
            engine_mode="sd_cli",
            max_render_dim=2048,
            vram_safety_max_dim=1536,
            draft_dim=512,
            sd_flags=["--attn-type", "flash", "--offload-to-cpu", "--vae-tiling", "--mmap"],
            vae_on_cpu=False,
            clip_on_cpu=False,
            offload_to_cpu=True,
            diffusion_fa=True,
            vae_tiling=True,
            prefix_cache_type="f16",
        )
    return HardwareProfile(
        name="high",
        engine_mode="sd_server",
        max_render_dim=2048,
        vram_safety_max_dim=2048,
        draft_dim=512,
        sd_flags=["--attn-type", "flash"],
        vae_on_cpu=False,
        clip_on_cpu=False,
        offload_to_cpu=False,
        diffusion_fa=True,
        vae_tiling=False,
        prefix_cache_type="f16",
    )


def resolve_profile(
    requested: str = "auto",
    hw: HardwareInfo | None = None,
) -> HardwareProfile:
    """Resolve a HardwareProfile from an explicit tier name or detected hardware."""
    normalized = (requested or "auto").strip().lower()
    if normalized == "auto":
        info = hw if hw is not None else detect_hardware()
        if info.backend_type == "cpu" or info.vram_mb <= _ULTRA_LOW_VRAM_CEILING_MB:
            return _build_profile("ultra_low")
        if info.vram_mb <= _MID_VRAM_CEILING_MB:
            return _build_profile("mid")
        return _build_profile("high")

    if normalized in ("ultra_low", "mid", "high"):
        return _build_profile(normalized)  # type: ignore[arg-type]

    raise ValueError(
        f"Unknown hardware profile {requested!r}. Expected one of: auto, ultra_low, mid, high."
    )
