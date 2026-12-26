"""Subprocess runner and command builder for stable-diffusion.cpp."""

from __future__ import annotations

import gc
import re
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from .config import AppSettings, get_settings
from .hardware import HardwareProfile
from .presets import ModelPreset, UpscalerPreset


_PROGRESS_RE = re.compile(r"(?:step\s+|[\|\s])(\d+)\s*/\s*(\d+)", re.IGNORECASE)

_VRAM_OOM_MARKERS = (
    "out of memory",
    "cudamalloc failed",
    "failed to allocate cuda",
    "failed to allocate vulkan",
    "failed to reserve graph buffers",
    "vk_error_out_of_device_memory",
)


def is_vram_oom_error(exc: BaseException | str) -> bool:
    """Return True when an exception or stderr tail indicates GPU/VRAM OOM."""
    text = str(exc).lower()
    return any(marker in text for marker in _VRAM_OOM_MARKERS)


def _emit_console(message: str) -> None:
    """Print a timestamped live log line to stdout without crashing detached hosts."""
    try:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stdout, flush=True)
    except OSError:
        pass


def _iter_output_lines(stream: object) -> Iterator[str]:
    """Yield lines delimited by either `\n` or `\r` so progress bars stream live."""
    read_fn = getattr(stream, "read", None)
    if callable(read_fn):
        buf: list[str] = []
        while True:
            ch = read_fn(1)
            if not ch:
                if buf:
                    yield "".join(buf)
                break
            if ch in ("\r", "\n"):
                if buf:
                    yield "".join(buf)
                    buf.clear()
            else:
                buf.append(str(ch))
        return

    for item in stream:  # type: ignore[union-attr]
        text = str(item)
        for part in re.split(r"[\r\n]+", text):
            if part:
                yield part


class GenerationRequest(BaseModel):
    """Parameters passed to stable-diffusion.cpp for a single render job."""

    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    ref_images: list[Path] = Field(default_factory=list)
    output_path: Path
    preserve_rgba: bool = False
    is_draft: bool = False
    init_image: Path | None = None
    mask_image: Path | None = None
    strength: float | None = None


class SDRunner:
    """Builds and executes `sd-cli` generation and tiled upscale commands."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings if settings is not None else get_settings()
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._cancelled: set[str] = set()
        self._server_proc: subprocess.Popen[str] | None = None

    def _cli_binary(self) -> Path:
        return self.settings.sd_bin_dir / self.settings.sd_cli_bin

    def _format_prompt(self, prompt: str, preset: ModelPreset, preserve_rgba: bool) -> str:
        text = prompt.strip()
        if not (preserve_rgba and preset.supports_rgba):
            return text
        if preset.rgba_prefix and not text.startswith(preset.rgba_prefix.strip()):
            text = f"{preset.rgba_prefix}{text}"
        if preset.rgba_suffix and not text.endswith(preset.rgba_suffix.strip()):
            text = f"{text}{preset.rgba_suffix}"
        return text

    def build_cli_command(
        self,
        req: GenerationRequest,
        preset: ModelPreset,
        profile: HardwareProfile,
    ) -> list[str]:
        """Construct the full `sd-cli` argument list for a generation request."""
        models_dir = self.settings.models_dir
        sigmas = preset.draft_sigmas if (req.is_draft and preset.draft_sigmas) else preset.sigmas
        formatted_prompt = self._format_prompt(req.prompt, preset, req.preserve_rgba)

        cmd: list[str] = [
            str(self._cli_binary()),
            "--diffusion-model",
            str(models_dir / preset.diffusion_model),
            "--llm",
            str(models_dir / preset.llm),
            "--llm_vision",
            str(models_dir / preset.llm_vision),
            "--vae",
            str(models_dir / preset.vae),
            "-p",
            formatted_prompt,
            "-W",
            str(req.width),
            "-H",
            str(req.height),
            "--steps",
            str(req.steps),
            "--cfg-scale",
            str(preset.cfg_scale),
            "--sampling-method",
            preset.sampler,
            "-s",
            str(req.seed),
        ]

        if sigmas:
            cmd.extend(["--sigmas", sigmas])

        for ref in req.ref_images:
            cmd.extend(["-r", str(ref)])

        if req.init_image is not None:
            cmd.extend(["-i", str(req.init_image)])
        if req.mask_image is not None:
            cmd.extend(["--mask", str(req.mask_image)])
        if req.strength is not None:
            cmd.extend(["--strength", str(req.strength)])

        enable_vae_tiling = bool(profile.vae_tiling and max(req.width, req.height) > 1024)
        flags: list[str] = [
            f for f in profile.sd_flags if enable_vae_tiling or f != "--vae-tiling"
        ]
        if (
            profile.diffusion_fa
            and "--attn-type" not in flags
            and "--diffusion-fa" not in flags
        ):
            flags.extend(["--attn-type", "flash"])
        flag_checks = (
            (profile.offload_to_cpu, "--offload-to-cpu"),
            (profile.clip_on_cpu, "--clip-on-cpu"),
            (profile.vae_on_cpu, "--vae-on-cpu"),
            (enable_vae_tiling, "--vae-tiling"),
        )
        for enabled, flag in flag_checks:
            if enabled and flag not in flags:
                flags.append(flag)
        if enable_vae_tiling and "--vae-tile-size" not in flags:
            flags.extend(["--vae-tile-size", "1024"])
        cmd.extend(flags)

        if profile.prefix_cache_type:
            is_within_1k = (
                max(req.width, req.height) <= 1376
                and (req.width * req.height) <= 1_150_000
            )
            effective_cache_type = "f16" if is_within_1k else profile.prefix_cache_type
            cmd.extend(["--model-args", f"qwen_image_2_1_prefix_cache_type={effective_cache_type}"])

        if preset.extra_args:
            cmd.extend(preset.extra_args)

        cmd.extend(["-o", str(req.output_path)])
        return cmd

    def build_upscale_command(
        self,
        input_path: Path,
        output_path: Path,
        upscaler: UpscalerPreset,
        profile: HardwareProfile,
    ) -> list[str]:
        """Construct the `sd-cli` argument list for tiled ESRGAN upscaling."""
        _ = profile
        model_path = self.settings.upscalers_dir / upscaler.filename
        return [
            str(self._cli_binary()),
            "-M",
            "upscale",
            "--upscale-model",
            str(model_path),
            "--upscale-tile-size",
            str(upscaler.tile_size),
            "-i",
            str(input_path),
            "-o",
            str(output_path),
        ]

    def _run_subprocess(
        self,
        job_id: str,
        cmd: list[str],
        on_progress: Callable[[int, int, str], None] | None = None,
        label: str = "sd-cli",
        heartbeat_sec: float = 10.0,
    ) -> None:
        with self._lock:
            if job_id in self._cancelled:
                self._cancelled.discard(job_id)
                raise RuntimeError(f"Job {job_id!r} was cancelled.")

        tail: deque[str] = deque(maxlen=40)
        stage = "init"
        started = time.monotonic()
        hb_lock = threading.Lock()
        last_activity = started
        last_stage_msg = "Initializing..."
        stop_hb = threading.Event()
        returncode = -1

        def _heartbeat() -> None:
            interval = max(1.0, float(heartbeat_sec))
            while not stop_hb.wait(interval):
                now = time.monotonic()
                with hb_lock:
                    idle = now - last_activity
                    cur_stage = stage
                    cur_msg = last_stage_msg
                if idle >= interval:
                    elapsed = int(round(now - started))
                    _emit_console(f"[{label}] ... working (stage={cur_stage}, elapsed={elapsed}s)")
                    if on_progress is not None and cur_stage in (
                        "sampling",
                        "prompt_encode",
                        "vae_encode",
                        "vae_decode",
                    ):
                        on_progress(0, 0, f"{cur_msg} ({elapsed}s)")

        with self._gpu_lock:
            with self._lock:
                if job_id in self._cancelled:
                    self._cancelled.discard(job_id)
                    raise RuntimeError(f"Job {job_id!r} was cancelled.")

            _emit_console(f"[{label}] START job={job_id}")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with self._lock:
                self._processes[job_id] = proc
                already_cancelled = job_id in self._cancelled

            if already_cancelled:
                self._terminate_process(proc)

            hb_thread = threading.Thread(target=_heartbeat, daemon=True)
            hb_thread.start()

            try:
                if proc.stdout is not None:
                    for raw_line in _iter_output_lines(proc.stdout):
                        line = raw_line.strip()
                        if not line:
                            continue
                        tail.append(line)
                        _emit_console(f"[{label}] {line}")
                        with hb_lock:
                            last_activity = time.monotonic()
                        lower = line.lower()

                        if "vae_encode completed" in lower:
                            stage = "prompt_encode"
                            with hb_lock:
                                last_stage_msg = "Encoding prompt & vision (Qwen3-VL)..."
                            if on_progress is not None:
                                on_progress(0, 0, last_stage_msg)
                            continue
                        if "loading" in lower and "vae" in lower and stage == "init":
                            stage = "vae_encode"
                            with hb_lock:
                                last_stage_msg = "VAE encoding inputs..."
                            if on_progress is not None:
                                on_progress(0, 0, last_stage_msg)
                            continue
                        if "encode_prompt completed" in lower:
                            with hb_lock:
                                last_stage_msg = "Starting diffusion sampling..."
                            if on_progress is not None:
                                on_progress(0, 0, last_stage_msg)
                            continue
                        if "sampling started" in lower:
                            stage = "sampling"
                            with hb_lock:
                                last_stage_msg = "Diffusion step 1 (building prefix cache...)"
                            if on_progress is not None:
                                on_progress(0, 0, last_stage_msg)
                            continue
                        if "sample completed" in lower:
                            stage = "vae_decode"
                            with hb_lock:
                                last_stage_msg = "VAE decoding image..."
                            if on_progress is not None:
                                on_progress(0, 0, last_stage_msg)
                            continue

                        if on_progress is not None:
                            match = _PROGRESS_RE.search(line)
                            if not match:
                                continue
                            if stage in ("vae_encode", "vae_decode"):
                                continue
                            if stage == "sampling" or (stage == "init" and "step " in lower):
                                current = int(match.group(1))
                                total = int(match.group(2))
                                step_msg = f"Diffusion step {current}/{total}"
                                with hb_lock:
                                    last_stage_msg = step_msg
                                on_progress(current, total, step_msg)
                returncode = proc.wait()
            finally:
                stop_hb.set()
                hb_thread.join(timeout=1.5)
                elapsed_s = time.monotonic() - started
                _emit_console(
                    f"[{label}] DONE job={job_id} exit={returncode} elapsed={elapsed_s:.1f}s"
                )
                with self._lock:
                    self._processes.pop(job_id, None)
                    was_cancelled = job_id in self._cancelled
                    self._cancelled.discard(job_id)

        if was_cancelled:
            raise RuntimeError(f"Job {job_id!r} was cancelled.")
        if returncode != 0:
            snippet = "\n".join(tail)
            raise RuntimeError(
                f"stable-diffusion.cpp exited with code {returncode} for job {job_id!r}.\n{snippet}"
            )

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def run_generation(
        self,
        job_id: str,
        req: GenerationRequest,
        preset: ModelPreset,
        profile: HardwareProfile,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> Path:
        """Execute a generation job via `sd-cli` and return the output image path."""
        req.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self.build_cli_command(req, preset, profile)
        label = f"sd-cli {req.width}x{req.height} s={req.seed}"
        self._run_subprocess(job_id, cmd, on_progress=on_progress, label=label)
        return req.output_path

    def run_upscale(
        self,
        job_id: str,
        input_path: Path,
        output_path: Path,
        upscaler: UpscalerPreset,
        profile: HardwareProfile,
    ) -> Path:
        """Execute a tiled ESRGAN upscale job via `sd-cli` and return the output path."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self.build_upscale_command(input_path, output_path, upscaler, profile)
        self._run_subprocess(job_id, cmd, label=f"sd-upscale {upscaler.id}")
        return output_path

    def cancel(self, job_id: str) -> bool:
        """Cancel a running subprocess for `job_id`. Returns True if a live job was stopped."""
        with self._lock:
            proc = self._processes.get(job_id)
            if proc is None or proc.poll() is not None:
                return False
            self._cancelled.add(job_id)

        self._terminate_process(proc)
        return True

    def free_vram(self) -> bool:
        """Stop any resident `sd-server` process and trigger Python garbage collection."""
        with self._lock:
            server = self._server_proc
            self._server_proc = None

        try:
            if server is not None:
                self._terminate_process(server)
            gc.collect()
            return True
        except (OSError, subprocess.SubprocessError):
            return False
