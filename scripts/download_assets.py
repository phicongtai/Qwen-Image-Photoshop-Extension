#!/usr/bin/env python3
"""Optional CLI helper to download model weights, upscalers, and binaries.

Runtime execution remains 100% offline. Nothing is downloaded unless this script
is explicitly invoked without ``--dry-run`` or ``--list``. All paths and URLs
can be overridden via ``.env``, environment variables, or CLI flags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AssetSpec:
    """Describes a downloadable asset entry in the manifest."""

    key: str
    component: str
    target_kind: str  # "models", "upscalers", or "sd_bin"
    filename: str
    url: str
    description: str
    backend: Optional[str] = None
    extract_zip: bool = False
    sha256: Optional[str] = None


# Clean, centralized manifest. Override any URL via ASSET_URL_<KEY_UPPER> env var
# or --url-override KEY=URL when using local mirrors or newer upstream tags.
ASSET_MANIFEST: List[AssetSpec] = [
    AssetSpec(
        key="model_q4km",
        component="model-q4km",
        target_kind="models",
        filename="qwen-image-2.1-turbo-Q4_K_M.gguf",
        url=(
            "https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/"
            "resolve/main/qwen-image-2.1-turbo-Q4_K_M.gguf"
        ),
        description="Qwen-Image-2.1-Turbo DiT denoiser (Q4_K_M, balanced quality/VRAM).",
    ),
    AssetSpec(
        key="model_q6k",
        component="model-q6k",
        target_kind="models",
        filename="qwen-image-2.1-turbo-Q6_K.gguf",
        url=(
            "https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/"
            "resolve/main/qwen-image-2.1-turbo-Q6_K.gguf"
        ),
        description="Qwen-Image-2.1-Turbo DiT denoiser (Q6_K, high fidelity).",
    ),
    AssetSpec(
        key="model_q3kxl",
        component="model-q3kxl",
        target_kind="models",
        filename="qwen-image-2.1-turbo-Q3_K_XL.gguf",
        url=(
            "https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/"
            "resolve/main/qwen-image-2.1-turbo-Q3_K_XL.gguf"
        ),
        description="Qwen-Image-2.1-Turbo DiT denoiser (Q3_K_XL, ultra-low VRAM).",
    ),
    AssetSpec(
        key="llm_q4km",
        component="llm",
        target_kind="models",
        filename="Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
        url=(
            "https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/"
            "resolve/main/Qwen3-VL-8B-Instruct-Q4_K_M.gguf"
        ),
        description="Qwen3-VL-8B-Instruct multimodal text encoder (Q4_K_M).",
    ),
    AssetSpec(
        key="mmproj_f16",
        component="mmproj",
        target_kind="models",
        filename="mmproj-Qwen3-VL-8B-Instruct-F16.gguf",
        url=(
            "https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/"
            "resolve/main/mmproj-F16.gguf"
        ),
        description="Qwen3-VL vision projector required for image editing and multi-reference.",
    ),
    AssetSpec(
        key="vae_bf16",
        component="vae",
        target_kind="models",
        filename="qwen_image_2.1_vae_bf16.safetensors",
        url=(
            "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/"
            "resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors"
        ),
        description="Qwen-Image-2.1 VAE decoder/encoder (bf16 safetensors).",
    ),
    AssetSpec(
        key="upscaler_4x_nmkd_siax_200k",
        component="upscalers",
        target_kind="upscalers",
        filename="4x_NMKD-Siax_200k.pth",
        url=(
            "https://huggingface.co/uwg/upscaler/resolve/main/"
            "ESRGAN/4x_NMKD-Siax_200k.pth"
        ),
        description="Default photo-balanced 4x ESRGAN upscaler (recommended for general edits).",
    ),
    AssetSpec(
        key="upscaler_realesrgan_x4plus",
        component="upscalers",
        target_kind="upscalers",
        filename="RealESRGAN_x4plus.pth",
        url=(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/"
            "v0.1.0/RealESRGAN_x4plus.pth"
        ),
        description="Real-ESRGAN x4plus general photographic upscaler.",
    ),
    AssetSpec(
        key="upscaler_4x_ultrasharp",
        component="upscalers",
        target_kind="upscalers",
        filename="4x-UltraSharp.pth",
        url=(
            "https://huggingface.co/Kim2091/UltraSharp/resolve/main/"
            "4x-UltraSharp.pth"
        ),
        description="High-detail 4x ESRGAN upscaler for crisp textures and illustration.",
    ),
    AssetSpec(
        key="upscaler_realesrgan_x2plus",
        component="upscalers",
        target_kind="upscalers",
        filename="RealESRGAN_x2plus.pth",
        url=(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/"
            "v0.2.1/RealESRGAN_x2plus.pth"
        ),
        description="Real-ESRGAN x2plus lightweight upscaler for modest Zone 3 enlargement.",
    ),
    AssetSpec(
        key="sd_cpp_cuda",
        component="sd-cpp",
        target_kind="sd_bin",
        filename="sd-bin-win-cuda12-x64.zip",
        url="https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest",
        description="Prebuilt stable-diffusion.cpp Windows CUDA 12 binary archive (GitHub latest release).",
        backend="cuda",
        extract_zip=True,
    ),
    AssetSpec(
        key="sd_cpp_vulkan",
        component="sd-cpp",
        target_kind="sd_bin",
        filename="sd-bin-win-vulkan-x64.zip",
        url="https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest",
        description="Prebuilt stable-diffusion.cpp Windows Vulkan binary archive (GitHub latest release).",
        backend="vulkan",
        extract_zip=True,
    ),
    AssetSpec(
        key="sd_cpp_cpu",
        component="sd-cpp",
        target_kind="sd_bin",
        filename="sd-bin-win-avx2-x64.zip",
        url="https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest",
        description="Prebuilt stable-diffusion.cpp Windows CPU AVX2 binary archive (GitHub latest release).",
        backend="cpu",
        extract_zip=True,
    ),
]

COMPONENT_CHOICES: Tuple[str, ...] = (
    "sd-cpp",
    "model-q4km",
    "model-q6k",
    "model-q3kxl",
    "llm",
    "mmproj",
    "vae",
    "upscalers",
    "all",
)

BACKEND_ASSET_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "cuda": ("bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip"),
    "vulkan": ("bin-win-vulkan-x64.zip",),
    "cpu": ("bin-win-avx2-x64.zip", "bin-win-noavx-x64.zip"),
}

USER_AGENT = "Qwen-Image-Photoshop-Extension-AssetHelper/1.0"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def get_project_root() -> Path:
    """Resolve repository root dynamically relative to this script."""
    return Path(__file__).resolve().parent.parent


def load_dotenv(dotenv_path: Path) -> Dict[str, str]:
    """Minimal stdlib .env parser (no external dependencies)."""
    env_map: Dict[str, str] = {}
    if not dotenv_path.is_file():
        return env_map
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            env_map[key] = val
    return env_map


def get_setting(env_map: Dict[str, str], key: str, default: str) -> str:
    """Resolve setting from process environment, then .env, then default."""
    proc_val = os.environ.get(key)
    if proc_val and proc_val.strip():
        return proc_val.strip()
    file_val = env_map.get(key)
    if file_val and file_val.strip():
        return file_val.strip()
    return default


def resolve_dir(project_root: Path, raw_path: str) -> Path:
    """Resolve relative directory settings against the project root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()


def parse_url_overrides(items: Sequence[str]) -> Dict[str, str]:
    """Parse repeatable KEY=URL CLI override flags."""
    overrides: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --url-override '{item}': expected KEY=URL")
        key, url = item.split("=", 1)
        key = key.strip().lower()
        url = url.strip()
        if not key or not url:
            raise ValueError(f"Invalid --url-override '{item}': empty key or URL")
        overrides[key] = url
    return overrides


def resolve_asset_url(
    spec: AssetSpec,
    cli_overrides: Dict[str, str],
    env_map: Dict[str, str],
) -> str:
    """Resolve effective download URL with CLI and env override precedence."""
    if spec.key.lower() in cli_overrides:
        return cli_overrides[spec.key.lower()]
    env_key = f"ASSET_URL_{spec.key.upper()}"
    return get_setting(env_map, env_key, spec.url)


def expand_components(raw_components: Sequence[str]) -> List[str]:
    """Flatten comma-separated and repeated --component flags."""
    expanded: List[str] = []
    for entry in raw_components:
        for token in entry.split(","):
            comp = token.strip().lower()
            if not comp:
                continue
            if comp not in COMPONENT_CHOICES:
                raise ValueError(
                    f"Unknown component '{comp}'. Valid values: {', '.join(COMPONENT_CHOICES)}"
                )
            expanded.append(comp)
    if not expanded:
        return ["all"]
    if "all" in expanded:
        return ["sd-cpp", "model-q4km", "model-q6k", "model-q3kxl", "llm", "mmproj", "vae", "upscalers"]
    seen = set()
    ordered: List[str] = []
    for comp in expanded:
        if comp not in seen:
            seen.add(comp)
            ordered.append(comp)
    return ordered


def select_assets(components: Iterable[str], backend: str) -> List[AssetSpec]:
    """Select manifest items matching requested components and backend."""
    comp_set = set(components)
    selected: List[AssetSpec] = []
    for spec in ASSET_MANIFEST:
        if spec.component not in comp_set:
            continue
        if spec.backend is not None and spec.backend != backend:
            continue
        selected.append(spec)
    return selected


def format_bytes(size: int) -> str:
    """Format byte size cleanly for human-readable output."""
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(size)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{size} B"


def resolve_github_release_urls(api_url: str, backend: str) -> List[Tuple[str, str]]:
    """Query GitHub latest release API for matching stable-diffusion.cpp ZIP assets."""
    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    assets = payload.get("assets", [])
    patterns = BACKEND_ASSET_PATTERNS.get(backend, ())
    matched: List[Tuple[str, str]] = []
    for pattern in patterns:
        for asset in assets:
            name = str(asset.get("name", ""))
            dl_url = str(asset.get("browser_download_url", ""))
            if name.endswith(pattern) and dl_url:
                matched.append((name, dl_url))
                break
    return matched


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> List[Path]:
    """Extract a ZIP archive while guarding against path traversal (Zip Slip)."""
    dest_root = dest_dir.resolve()
    extracted: List[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_path = (dest_root / info.filename).resolve()
            if dest_root != member_path and dest_root not in member_path.parents:
                raise RuntimeError(f"Blocked unsafe ZIP entry path: {info.filename}")
            zf.extract(info, dest_root)
            extracted.append(member_path)
    return extracted


def download_atomic(url: str, dest_path: Path, expected_sha256: Optional[str] = None) -> Tuple[int, str]:
    """Download URL to a .part file, verify optional SHA-256, and rename atomically."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as out_file:
            content_len_hdr = resp.headers.get("Content-Length")
            expected_len = int(content_len_hdr) if content_len_hdr and content_len_hdr.isdigit() else 0
            last_pct = -1
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out_file.write(chunk)
                hasher.update(chunk)
                total_bytes += len(chunk)
                if expected_len > 0:
                    pct = int((total_bytes * 100) / expected_len)
                    if pct >= last_pct + 10 or pct == 100:
                        print(f"  Progress: {pct:3d}% ({format_bytes(total_bytes)} / {format_bytes(expected_len)})")
                        last_pct = pct
        digest = hasher.hexdigest()
        if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {dest_path.name}: expected {expected_sha256}, got {digest}"
            )
        os.replace(part_path, dest_path)
        return total_bytes, digest
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Optional offline-first asset downloader for Qwen-Image-Photoshop-Extension. "
            "Downloads into configured MODELS_DIR, UPSCALERS_DIR, and SD_BIN_DIR."
        )
    )
    parser.add_argument(
        "--component",
        action="append",
        default=[],
        help=(
            "Component(s) to download (repeatable or comma-separated): "
            + ", ".join(COMPONENT_CHOICES)
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("cuda", "vulkan", "cpu"),
        default="cuda",
        help="Binary backend variant for sd-cpp (default: cuda).",
    )
    parser.add_argument("--models-dir", default=None, help="Override MODELS_DIR target path.")
    parser.add_argument("--upscalers-dir", default=None, help="Override UPSCALERS_DIR target path.")
    parser.add_argument("--sd-bin-dir", default=None, help="Override SD_BIN_DIR target path.")
    parser.add_argument(
        "--url-override",
        action="append",
        default=[],
        help="Override manifest URL as KEY=URL (repeatable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without making network requests or writing files.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all entries in the asset manifest and exit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    project_root = get_project_root()
    env_map = load_dotenv(project_root / ".env")

    if args.list:
        print("Available manifest assets:")
        for spec in ASSET_MANIFEST:
            backend_tag = f" [{spec.backend}]" if spec.backend else ""
            print(f"  - {spec.key:<28} ({spec.component}{backend_tag}) -> {spec.filename}")
            print(f"      {spec.description}")
        return 0

    try:
        components = expand_components(args.component)
        cli_overrides = parse_url_overrides(args.url_override)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    models_dir = resolve_dir(
        project_root,
        args.models_dir or get_setting(env_map, "MODELS_DIR", "models"),
    )
    upscalers_dir = resolve_dir(
        project_root,
        args.upscalers_dir or get_setting(env_map, "UPSCALERS_DIR", "models/upscalers"),
    )
    sd_bin_dir = resolve_dir(
        project_root,
        args.sd_bin_dir or get_setting(env_map, "SD_BIN_DIR", "bin/stable-diffusion.cpp"),
    )
    dir_map = {
        "models": models_dir,
        "upscalers": upscalers_dir,
        "sd_bin": sd_bin_dir,
    }

    assets = select_assets(components, args.backend)
    if not assets:
        print("[INFO] No assets matched the requested selection.")
        return 0

    print(f"Project root  : {project_root}")
    print(f"Models dir    : {models_dir}")
    print(f"Upscalers dir : {upscalers_dir}")
    print(f"SD bin dir    : {sd_bin_dir}")
    print(f"Backend       : {args.backend}")
    print(f"Mode          : {'DRY-RUN (no network)' if args.dry_run else 'DOWNLOAD'}")
    print("")

    failures = 0
    for spec in assets:
        target_dir = dir_map[spec.target_kind]
        url = resolve_asset_url(spec, cli_overrides, env_map)
        dest_path = target_dir / spec.filename
        print(f"[{spec.key}] {spec.description}")
        print(f"  Destination : {dest_path}")
        print(f"  Source URL  : {url}")

        if args.dry_run:
            if spec.extract_zip:
                print(f"  Action      : Would download archive and extract into {target_dir}")
            else:
                print("  Action      : Would download atomically via .part file")
            print("")
            continue

        try:
            if "api.github.com/repos/" in url and spec.extract_zip:
                matched = resolve_github_release_urls(url, spec.backend or args.backend)
                if not matched:
                    raise RuntimeError(
                        f"No matching release asset found for backend '{args.backend}' at {url}"
                    )
                for asset_name, asset_url in matched:
                    archive_dest = target_dir / asset_name
                    print(f"  Fetching archive: {asset_name}")
                    size, digest = download_atomic(asset_url, archive_dest, spec.sha256)
                    print(f"  Saved {format_bytes(size)} | SHA-256: {digest}")
                    extracted = safe_extract_zip(archive_dest, target_dir)
                    print(f"  Extracted {len(extracted)} entries into {target_dir}")
            else:
                size, digest = download_atomic(url, dest_path, spec.sha256)
                print(f"  Saved {format_bytes(size)} | SHA-256: {digest}")
                if spec.extract_zip:
                    extracted = safe_extract_zip(dest_path, target_dir)
                    print(f"  Extracted {len(extracted)} entries into {target_dir}")
        except (urllib.error.URLError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
            failures += 1
            print(f"  [ERROR] Failed to fetch {spec.key}: {exc}", file=sys.stderr)
        print("")

    if failures > 0:
        print(f"[WARN] Completed with {failures} failed asset(s).", file=sys.stderr)
        return 1
    print("[OK] Asset operation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
