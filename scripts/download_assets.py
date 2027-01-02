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
import re
import shutil
import subprocess
import sys
import time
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
        key="upscaler_4x_ultrasharp_v2_lite",
        component="upscalers",
        target_kind="upscalers",
        filename="4x-UltraSharpV2_Lite_fp16_op17.onnx",
        url=(
            "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/"
            "4x-UltraSharpV2_Lite_fp16_op17.onnx"
        ),
        description="Default 4x RealPLKSR ONNX upscaler for crisp 4K-5K photos and general scenes.",
    ),
    AssetSpec(
        key="upscaler_4x_lsdir_plus",
        component="upscalers",
        target_kind="upscalers",
        filename="4xLSDIRplus.safetensors",
        url=(
            "https://huggingface.co/easygoing0114/AI_upscalers/resolve/"
            "ed0a8acf8756129fbd1002c4bf62d838db65d9cb/4xLSDIRplus.safetensors"
        ),
        description="Default 4x RRDBNet upscaler for large environments, landscapes, and 3D-to-photo scenes.",
    ),
    AssetSpec(
        key="upscaler_4x_nomos8k_sc",
        component="upscalers",
        target_kind="upscalers",
        filename="4xNomos8kSC.safetensors",
        url=(
            "https://huggingface.co/Phips/4xNomos8kSC/resolve/main/"
            "4xNomos8kSC.safetensors"
        ),
        description="4x RRDBNet upscaler for close-up textures, portraits, cosplay, and fine surface detail.",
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
    "model-q6k",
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
SD_VERSION_META_FILE = ".version.json"
_COMMIT_HEX_RE = re.compile(r"([0-9a-fA-F]{7,40})$")
_CLI_COMMIT_RE = re.compile(r"\bcommit\s+([0-9a-fA-F]{7,40})\b", re.IGNORECASE)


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
        return ["sd-cpp", "model-q6k", "llm", "mmproj", "vae", "upscalers"]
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


_VIRTUAL_ADAPTER_RE = re.compile(
    r"(Microsoft\s+Basic\s+Display|Remote\s+Display|Virtual|Citrix|VMware|Parsec|Hyper-V|Mirror|Indirect|RDP)",
    re.IGNORECASE,
)


def detect_backend() -> str:
    """Auto-detect compute backend: cuda via nvidia-smi, else vulkan (real GPU) or cpu."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and any(line.strip() for line in proc.stdout.splitlines()):
                return "cuda"
        except (OSError, subprocess.SubprocessError):
            pass

    if os.name == "nt":
        ps_exe = shutil.which("powershell")
        if ps_exe:
            ps_query = (
                "Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop | "
                "Where-Object { $_.Name -and ($_.AdapterRAM -gt 0) } | "
                "ForEach-Object { $_.Name.ToString().Trim() }"
            )
            try:
                proc = subprocess.run(
                    [ps_exe, "-NoProfile", "-Command", ps_query],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if proc.returncode == 0:
                    for raw in proc.stdout.splitlines():
                        name = raw.strip()
                        if name and not _VIRTUAL_ADAPTER_RE.search(name):
                            return "vulkan"
            except (OSError, subprocess.SubprocessError):
                pass
    else:
        vulkaninfo = shutil.which("vulkaninfo")
        if vulkaninfo:
            try:
                proc = subprocess.run(
                    [vulkaninfo, "--summary"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if proc.returncode == 0:
                    return "vulkan"
            except (OSError, subprocess.SubprocessError):
                pass

    return "cpu"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of an existing file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_content_range_total(header_val: Optional[str]) -> int:
    """Extract total byte length from a Content-Range header, or 0 if unknown."""
    if not header_val or "/" not in header_val:
        return 0
    total_part = header_val.rsplit("/", 1)[1].strip()
    return int(total_part) if total_part.isdigit() else 0


def is_valid_existing_file(path: Path, expected_sha256: Optional[str] = None) -> bool:
    """Return True if file exists, is non-empty, and matches expected SHA-256 when set."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size <= 0:
            return False
    except OSError:
        return False
    if expected_sha256:
        try:
            digest = compute_sha256(path)
            return digest.lower() == expected_sha256.strip().lower()
        except OSError:
            return False
    return True


def extract_commit_from_tag(tag_name: str) -> str:
    """Extract trailing 7-40 hex commit hash from a GitHub release tag."""
    if not tag_name:
        return ""
    match = _COMMIT_HEX_RE.search(tag_name.strip())
    return match.group(1).lower() if match else ""


def read_sd_version_meta(sd_bin_dir: Path) -> Dict[str, str]:
    """Read persisted stable-diffusion.cpp version metadata if present."""
    meta_path = sd_bin_dir / SD_VERSION_META_FILE
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) if not isinstance(v, list) else v for k, v in data.items()}  # type: ignore[return-value]
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return {}


def write_sd_version_meta(
    sd_bin_dir: Path,
    tag_name: str,
    commit: str,
    published_at: str,
    backend: str,
    assets: List[str],
) -> None:
    """Atomically write stable-diffusion.cpp version metadata to SD_BIN_DIR."""
    sd_bin_dir.mkdir(parents=True, exist_ok=True)
    meta_path = sd_bin_dir / SD_VERSION_META_FILE
    tmp_path = meta_path.with_name(meta_path.name + ".tmp")
    payload = {
        "tag_name": tag_name,
        "commit": commit.lower() if commit else "",
        "published_at": published_at,
        "backend": backend,
        "assets": list(assets),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, meta_path)


def get_local_sd_version(sd_cli_path: Path, sd_bin_dir: Path) -> Tuple[str, str]:
    """Return (tag_name, commit) for the local stable-diffusion.cpp installation."""
    meta = read_sd_version_meta(sd_bin_dir)
    tag_name = str(meta.get("tag_name", "")).strip()
    commit = str(meta.get("commit", "")).strip().lower()

    if sd_cli_path.is_file():
        try:
            proc = subprocess.run(
                [str(sd_cli_path), "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            match = _CLI_COMMIT_RE.search(combined)
            if match:
                cli_commit = match.group(1).lower()
                if not commit:
                    commit = cli_commit
        except (OSError, subprocess.SubprocessError):
            pass

    if not commit and tag_name:
        commit = extract_commit_from_tag(tag_name)
    return tag_name, commit


def is_sd_version_match(local_tag: str, local_commit: str, remote_tag: str, remote_commit: str) -> bool:
    """Compare local and remote release tag/commit (case-insensitive prefix match on 7+ hex)."""
    if local_commit and remote_commit:
        lc = local_commit.lower()
        rc = remote_commit.lower()
        if len(lc) >= 7 and len(rc) >= 7 and (lc.startswith(rc) or rc.startswith(lc)):
            return True
        if lc != rc:
            return False
    if local_tag and remote_tag:
        return local_tag.strip().lower() == remote_tag.strip().lower()
    return False


def resolve_github_release_info(api_url: str, backend: str) -> Dict[str, object]:
    """Query GitHub latest release API and return release metadata plus matching ZIP assets."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    gh_token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    req = urllib.request.Request(api_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    tag_name = str(payload.get("tag_name", "")).strip()
    published_at = str(payload.get("published_at", "")).strip()
    commit = extract_commit_from_tag(tag_name)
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
    return {
        "tag_name": tag_name,
        "commit": commit,
        "published_at": published_at,
        "assets": matched,
    }


def resolve_github_release_urls(api_url: str, backend: str) -> List[Tuple[str, str]]:
    """Query GitHub latest release API for matching stable-diffusion.cpp ZIP assets."""
    info = resolve_github_release_info(api_url, backend)
    return list(info["assets"])  # type: ignore[arg-type]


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


def download_atomic(
    url: str,
    dest_path: Path,
    expected_sha256: Optional[str] = None,
    _retry_416: bool = True,
) -> Tuple[int, str]:
    """Download URL to a .part file with Range resume, verify size/SHA-256, and rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    existing_size = 0
    if part_path.is_file():
        try:
            existing_size = part_path.stat().st_size
        except OSError:
            existing_size = 0

    headers: Dict[str, str] = {"User-Agent": USER_AGENT}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"
        print(f"  Resuming from {format_bytes(existing_size)} ({part_path.name})")

    req = urllib.request.Request(url, headers=headers)

    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_size > 0:
            range_total = parse_content_range_total(exc.headers.get("Content-Range"))
            if range_total > 0 and existing_size == range_total:
                digest = compute_sha256(part_path)
                if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
                    part_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 mismatch for {dest_path.name}: expected {expected_sha256}, got {digest}"
                    )
                os.replace(part_path, dest_path)
                return existing_size, digest
            if _retry_416:
                print("  [WARN] Existing .part size rejected by server (HTTP 416); restarting download.")
                part_path.unlink(missing_ok=True)
                return download_atomic(url, dest_path, expected_sha256, _retry_416=False)
        raise

    with resp:
        status = getattr(resp, "status", 200)
        content_len_hdr = resp.headers.get("Content-Length")
        content_len = int(content_len_hdr) if content_len_hdr and content_len_hdr.isdigit() else 0

        if status == 206 and existing_size > 0:
            mode = "ab"
            total_bytes = existing_size
            range_total = parse_content_range_total(resp.headers.get("Content-Range"))
            if range_total > 0:
                expected_len = range_total
            elif content_len > 0:
                expected_len = existing_size + content_len
            else:
                expected_len = 0
        else:
            if existing_size > 0:
                print("  [INFO] Server returned HTTP 200 (no Range support); restarting from byte 0.")
            mode = "wb"
            total_bytes = 0
            expected_len = content_len

        last_pct = -5
        last_report_ts = time.monotonic()

        with open(part_path, mode) as out_file:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out_file.write(chunk)
                total_bytes += len(chunk)
                now = time.monotonic()
                if expected_len > 0:
                    pct = int((total_bytes * 100) / expected_len)
                    if pct >= last_pct + 5 or pct == 100 or (now - last_report_ts) >= 5.0:
                        print(
                            f"  Progress: {pct:3d}% ({format_bytes(total_bytes)} / {format_bytes(expected_len)})",
                            flush=True,
                        )
                        last_pct = pct
                        last_report_ts = now
                elif (now - last_report_ts) >= 5.0:
                    print(f"  Progress: {format_bytes(total_bytes)} downloaded", flush=True)
                    last_report_ts = now

    if expected_len > 0 and total_bytes != expected_len:
        raise RuntimeError(
            f"Incomplete download for {dest_path.name}: received {total_bytes} bytes, "
            f"expected {expected_len} bytes. Re-run to resume from {part_path.name}."
        )

    digest = compute_sha256(part_path)
    if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
        part_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {dest_path.name}: expected {expected_sha256}, got {digest}"
        )

    os.replace(part_path, dest_path)
    return total_bytes, digest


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
        choices=("auto", "cuda", "vulkan", "cpu"),
        default="auto",
        help="Binary backend variant for sd-cpp (default: auto).",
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
        "--force",
        action="store_true",
        help="Re-download assets even if valid target files or binaries already exist.",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Retain downloaded .zip archives after extraction instead of deleting them.",
    )
    parser.add_argument(
        "--check-updates",
        action="store_true",
        help="Check GitHub latest release for existing sd-cpp binaries and update if outdated.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check and report version status without downloading or modifying files.",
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

    effective_backend = detect_backend() if args.backend == "auto" else args.backend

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
    default_sd_cli = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    sd_cli_bin = get_setting(env_map, "SD_CLI_BIN", default_sd_cli)
    dir_map = {
        "models": models_dir,
        "upscalers": upscalers_dir,
        "sd_bin": sd_bin_dir,
    }

    assets = select_assets(components, effective_backend)
    if not assets:
        print("[INFO] No assets matched the requested selection.")
        return 0

    backend_display = (
        f"{effective_backend} (auto-detected)" if args.backend == "auto" else effective_backend
    )
    print(f"Project root  : {project_root}")
    print(f"Models dir    : {models_dir}")
    print(f"Upscalers dir : {upscalers_dir}")
    print(f"SD bin dir    : {sd_bin_dir}")
    print(f"Backend       : {backend_display}")
    mode_label = (
        "DRY-RUN (no network)"
        if args.dry_run
        else ("CHECK-ONLY (no downloads)" if args.check_only else "DOWNLOAD")
    )
    print(f"Mode          : {mode_label}")
    if args.check_updates and not args.dry_run:
        print("Update check  : ON (sd-cpp compared against latest GitHub release)")
    if args.force:
        print("Force         : ON (re-downloading existing files)")
    print("")

    failures = 0
    for spec in assets:
        target_dir = dir_map[spec.target_kind]
        url = resolve_asset_url(spec, cli_overrides, env_map)
        dest_path = target_dir / spec.filename
        print(f"[{spec.key}] {spec.description}")
        print(f"  Destination : {dest_path}")
        print(f"  Source URL  : {url}")

        is_github_sd = spec.extract_zip and spec.target_kind == "sd_bin" and "api.github.com/repos/" in url
        sd_cli_path = target_dir / sd_cli_bin
        prefetched_release: Optional[Dict[str, object]] = None

        # --check-only: report version status without downloading or modifying files.
        if args.check_only:
            if is_github_sd:
                if is_valid_existing_file(sd_cli_path):
                    local_tag, local_commit = get_local_sd_version(sd_cli_path, target_dir)
                    local_desc = local_tag or (f"commit {local_commit}" if local_commit else "unknown")
                else:
                    local_tag, local_commit, local_desc = "", "", "missing"
                if args.dry_run:
                    print(f"  [DRY-RUN] Local: {local_desc} (would query latest GitHub release)")
                    print("")
                    continue
                try:
                    info = resolve_github_release_info(url, spec.backend or effective_backend)
                    remote_tag = str(info.get("tag_name", ""))
                    remote_commit = str(info.get("commit", ""))
                    if local_desc == "missing":
                        print(f"  [MISSING] stable-diffusion.cpp not installed (latest={remote_tag})")
                    elif is_sd_version_match(local_tag, local_commit, remote_tag, remote_commit):
                        print(f"  [UP-TO-DATE] stable-diffusion.cpp ({remote_tag}, commit {remote_commit or local_commit})")
                    else:
                        print(f"  [UPDATE AVAILABLE] stable-diffusion.cpp: local={local_desc} -> latest={remote_tag}")
                except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
                    print(f"  [WARN] Could not check latest release ({exc}); local={local_desc}")
            else:
                if is_valid_existing_file(dest_path, spec.sha256):
                    print(f"  [OK] Present ({format_bytes(dest_path.stat().st_size)})")
                else:
                    print(f"  [MISSING] {dest_path}")
            print("")
            continue

        # Skip already-present valid assets unless --force is passed (or --check-updates finds newer sd-cpp).
        if not args.force:
            if spec.extract_zip and spec.target_kind == "sd_bin":
                if is_valid_existing_file(sd_cli_path):
                    if args.check_updates and is_github_sd and not args.dry_run:
                        local_tag, local_commit = get_local_sd_version(sd_cli_path, target_dir)
                        local_desc = local_tag or (f"commit {local_commit}" if local_commit else "unknown")
                        try:
                            info = resolve_github_release_info(url, spec.backend or effective_backend)
                            remote_tag = str(info.get("tag_name", ""))
                            remote_commit = str(info.get("commit", ""))
                            remote_pub = str(info.get("published_at", ""))
                            if is_sd_version_match(local_tag, local_commit, remote_tag, remote_commit):
                                print(
                                    f"  [UP-TO-DATE] stable-diffusion.cpp ({remote_tag}, commit {remote_commit or local_commit})"
                                )
                                if not (target_dir / SD_VERSION_META_FILE).is_file():
                                    write_sd_version_meta(
                                        target_dir,
                                        remote_tag,
                                        remote_commit or local_commit,
                                        remote_pub,
                                        spec.backend or effective_backend,
                                        [],
                                    )
                                print("")
                                continue
                            print(
                                f"  [UPDATE AVAILABLE] stable-diffusion.cpp: local={local_desc} -> latest={remote_tag}"
                            )
                            prefetched_release = info
                        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
                            print(
                                f"  [WARN] Could not check latest release ({exc}); keeping existing binary."
                            )
                            print("")
                            continue
                    else:
                        if args.dry_run and args.check_updates and is_github_sd:
                            print(
                                f"  [DRY-RUN] Binary present: {sd_cli_path} (would check latest GitHub release)"
                            )
                        else:
                            print(f"  [SKIP] Binary already present: {sd_cli_path} (use --force to re-download)")
                        print("")
                        continue
            elif is_valid_existing_file(dest_path, spec.sha256):
                size_str = format_bytes(dest_path.stat().st_size)
                print(f"  [SKIP] Valid file already present ({size_str}) (use --force to re-download)")
                print("")
                continue

        if args.dry_run:
            if spec.extract_zip:
                keep_note = " (keep archive)" if args.keep_archives else " and remove archive"
                print(f"  Action      : Would download archive, extract into {target_dir}{keep_note}")
            else:
                part_path = dest_path.with_name(dest_path.name + ".part")
                if part_path.is_file() and part_path.stat().st_size > 0:
                    print(
                        f"  Action      : Would resume download from {format_bytes(part_path.stat().st_size)} via {part_path.name}"
                    )
                else:
                    print("  Action      : Would download atomically via .part file")
            print("")
            continue

        try:
            if "api.github.com/repos/" in url and spec.extract_zip:
                info = prefetched_release or resolve_github_release_info(
                    url, spec.backend or effective_backend
                )
                matched = list(info.get("assets", []))  # type: ignore[arg-type]
                if not matched:
                    raise RuntimeError(
                        f"No matching release asset found for backend '{effective_backend}' at {url}"
                    )
                fetched_names: List[str] = []
                for asset_name, asset_url in matched:
                    archive_dest = target_dir / asset_name
                    print(f"  Fetching archive: {asset_name}")
                    size, digest = download_atomic(asset_url, archive_dest, spec.sha256)
                    print(f"  Saved {format_bytes(size)} | SHA-256: {digest}")
                    extracted = safe_extract_zip(archive_dest, target_dir)
                    print(f"  Extracted {len(extracted)} entries into {target_dir}")
                    fetched_names.append(asset_name)
                    if not args.keep_archives and archive_dest.is_file():
                        archive_dest.unlink()
                        print(f"  Removed archive: {archive_dest.name}")
                remote_tag = str(info.get("tag_name", ""))
                remote_commit = str(info.get("commit", ""))
                remote_pub = str(info.get("published_at", ""))
                if remote_tag or remote_commit:
                    write_sd_version_meta(
                        target_dir,
                        remote_tag,
                        remote_commit,
                        remote_pub,
                        spec.backend or effective_backend,
                        fetched_names,
                    )
                    print(f"  Recorded version: {remote_tag or remote_commit} ({SD_VERSION_META_FILE})")
            else:
                size, digest = download_atomic(url, dest_path, spec.sha256)
                print(f"  Saved {format_bytes(size)} | SHA-256: {digest}")
                if spec.extract_zip:
                    extracted = safe_extract_zip(dest_path, target_dir)
                    print(f"  Extracted {len(extracted)} entries into {target_dir}")
                    if not args.keep_archives and dest_path.is_file():
                        dest_path.unlink()
                        print(f"  Removed archive: {dest_path.name}")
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
