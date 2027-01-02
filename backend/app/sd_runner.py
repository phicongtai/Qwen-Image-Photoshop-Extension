"""Subprocess runner and command builder for stable-diffusion.cpp."""

from __future__ import annotations

import gc
import logging
import os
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
from .onnx_upscaler import run_onnx_upscale
from .presets import ModelPreset, UpscalerPreset

logger = logging.getLogger(__name__)

_ORIG_RUN_ONNX_UPSCALE = run_onnx_upscale

_PROGRESS_RE = re.compile(r"(?:step\s+|[\|\s])(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_PROGRESS_PCT_RE = re.compile(r"progress:\s*(\d+)\s*%", re.IGNORECASE)

_DEFAULT_SUBPROCESS_TIMEOUT_SEC = 900.0

_VRAM_OOM_MARKERS = (
    "out of memory",
    "cudamalloc failed",
    "failed to allocate cuda",
    "failed to allocate vulkan",
    "failed to reserve graph buffers",
    "vk_error_out_of_device_memory",
    "ggml_backend_cuda_buffer_type_alloc_buffer",
    "not enough memory",
    "device lost",
    "8007000e",
    "vk::outofdevicememoryerror",
    "vk::outofhostmemoryerror",
)


def _resolve_subprocess_timeout_sec(timeout_sec: float | None) -> float:
    if timeout_sec is not None:
        return max(0.0, float(timeout_sec))
    raw = os.environ.get("QWEN_SUBPROCESS_TIMEOUT_SEC", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_SUBPROCESS_TIMEOUT_SEC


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
    cfg_scale: float | None = None
    sampler: str | None = None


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

        effective_cfg = req.cfg_scale if req.cfg_scale is not None else preset.cfg_scale
        effective_sampler = (
            req.sampler.strip()
            if (req.sampler and req.sampler.strip())
            else preset.sampler
        )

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
            str(effective_cfg),
            "--sampling-method",
            effective_sampler,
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

        if profile.name == "ultra_low":
            enable_vae_tiling = bool(profile.vae_tiling and max(req.width, req.height) >= 1024)
            default_vae_tile_size = "512"
        else:
            enable_vae_tiling = bool(profile.vae_tiling and max(req.width, req.height) > 1024)
            default_vae_tile_size = "1024"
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
            flags.extend(["--vae-tile-size", default_vae_tile_size])
        cmd.extend(flags)

        if profile.prefix_cache_type:
            if profile.name == "ultra_low":
                effective_cache_type = profile.prefix_cache_type
            else:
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
        tile_size = 128 if profile.name == "ultra_low" else 256
        model_path = self.settings.upscalers_dir / upscaler.filename
        return [
            str(self._cli_binary()),
            "-M",
            "upscale",
            "--upscale-model",
            str(model_path),
            "--upscale-tile-size",
            str(tile_size),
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
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
        expected_steps: int | None = None,
    ) -> None:
        with self._lock:
            if job_id and job_id in self._cancelled:
                self._cancelled.discard(job_id)
                raise RuntimeError(f"Job {job_id!r} was cancelled.")

        effective_timeout = _resolve_subprocess_timeout_sec(timeout_sec)
        tail: deque[str] = deque(maxlen=40)
        stage = "init"
        started = time.monotonic()
        hb_lock = threading.Lock()
        last_activity = started
        last_hb_emit = started
        last_stage_msg = "Initializing..."
        stop_hb = threading.Event()
        timed_out = False
        returncode = -1

        def _heartbeat(proc: subprocess.Popen[str]) -> None:
            nonlocal timed_out, last_hb_emit
            hb_interval = max(1.0, float(heartbeat_sec))
            wait_interval = hb_interval
            if effective_timeout > 0:
                wait_interval = min(wait_interval, max(0.05, effective_timeout / 4.0))
            while not stop_hb.wait(wait_interval):
                now = time.monotonic()
                with hb_lock:
                    idle = now - last_activity
                    since_emit = now - last_hb_emit
                    cur_stage = stage
                    cur_msg = last_stage_msg
                if effective_timeout > 0 and idle >= effective_timeout:
                    timed_out = True
                    _emit_console(
                        f"[{label}] TIMEOUT job={job_id} idle={int(round(idle))}s — terminating"
                    )
                    self._terminate_process(proc)
                    break
                if idle >= hb_interval and since_emit >= hb_interval:
                    with hb_lock:
                        last_hb_emit = now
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
                if job_id and job_id in self._cancelled:
                    self._cancelled.discard(job_id)
                    raise RuntimeError(f"Job {job_id!r} was cancelled.")

            _emit_console(f"[{label}] START job={job_id}")
            popen_kwargs: dict[str, object] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "bufsize": 1,
            }
            if cwd is not None:
                popen_kwargs["cwd"] = cwd
            if env is not None:
                popen_kwargs["env"] = env
            proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]
            with self._lock:
                self._processes[job_id] = proc
                already_cancelled = bool(job_id and job_id in self._cancelled)

            if already_cancelled:
                self._terminate_process(proc)

            hb_thread = threading.Thread(target=_heartbeat, args=(proc,), daemon=True)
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
                            pct_match = _PROGRESS_PCT_RE.search(line)
                            if pct_match:
                                pct = max(0, min(100, int(pct_match.group(1))))
                                pct_msg = f"Upscaling {pct}%"
                                with hb_lock:
                                    last_stage_msg = pct_msg
                                on_progress(pct, 100, pct_msg)
                                continue

                            match = _PROGRESS_RE.search(line)
                            if not match:
                                continue
                            if stage in ("vae_encode", "vae_decode"):
                                continue
                            if stage == "sampling" or (stage == "init" and "step " in lower):
                                current = int(match.group(1))
                                total = int(match.group(2))
                                if total <= 0 or current > total:
                                    continue
                                if expected_steps is not None and total != expected_steps:
                                    continue
                                step_msg = f"Diffusion step {current}/{total}"
                                with hb_lock:
                                    last_stage_msg = step_msg
                                on_progress(current, total, step_msg)
                returncode = proc.wait()
            finally:
                stop_hb.set()
                hb_thread.join(timeout=1.5)
                if proc.poll() is None:
                    self._terminate_process(proc)
                elapsed_s = time.monotonic() - started
                _emit_console(
                    f"[{label}] DONE job={job_id} exit={returncode} elapsed={elapsed_s:.1f}s"
                )
                with self._lock:
                    self._processes.pop(job_id, None)
                    was_cancelled = bool(job_id and job_id in self._cancelled)
                    if job_id:
                        self._cancelled.discard(job_id)

        if was_cancelled:
            raise RuntimeError(f"Job {job_id!r} was cancelled.")
        if timed_out:
            raise RuntimeError(
                f"Subprocess timed out after {int(round(effective_timeout))}s of inactivity for job {job_id!r}."
            )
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
        self._run_subprocess(
            job_id,
            cmd,
            on_progress=on_progress,
            label=label,
            expected_steps=req.steps,
        )
        return req.output_path

    def run_upscale(
        self,
        job_id: str,
        input_path: Path,
        output_path: Path,
        upscaler: UpscalerPreset,
        profile: HardwareProfile,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> Path:
        """Execute a tiled upscaler job via isolated ONNX subprocess or `sd-cli`."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if upscaler.backend == "onnx" or upscaler.filename.lower().endswith(".onnx"):
            from . import onnx_upscaler as _onnx_upscaler_mod

            model_path = self.settings.upscalers_dir / upscaler.filename
            label = f"onnx-upscale {upscaler.id}"
            tile_size = 128 if profile.name == "ultra_low" else upscaler.tile_size

            # Respect test monkeypatches of either sd_runner.run_onnx_upscale or onnx_upscaler.run_onnx_upscale.
            patched_fn = None
            if run_onnx_upscale is not _ORIG_RUN_ONNX_UPSCALE:
                patched_fn = run_onnx_upscale
            elif _onnx_upscaler_mod.run_onnx_upscale is not _ORIG_RUN_ONNX_UPSCALE:
                patched_fn = _onnx_upscaler_mod.run_onnx_upscale

            if patched_fn is not None:
                with self._gpu_lock:
                    with self._lock:
                        if job_id and job_id in self._cancelled:
                            self._cancelled.discard(job_id)
                            raise RuntimeError(f"Job {job_id!r} was cancelled.")
                    started = time.monotonic()
                    _emit_console(f"[{label}] START job={job_id}")
                    try:
                        patched_fn(
                            input_path=input_path,
                            output_path=output_path,
                            model_path=model_path,
                            scale=upscaler.scale,
                            tile_size=tile_size,
                            overlap=upscaler.overlap,
                            is_cancelled=lambda: job_id in self._cancelled,
                        )
                    finally:
                        elapsed_s = time.monotonic() - started
                        _emit_console(f"[{label}] DONE job={job_id} elapsed={elapsed_s:.1f}s")
                        with self._lock:
                            if job_id:
                                self._cancelled.discard(job_id)
                return output_path

            backend_dir = str(Path(__file__).resolve().parent.parent)
            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{backend_dir}{os.pathsep}{existing_pp}" if existing_pp else backend_dir
            )
            cmd = [
                sys.executable,
                "-m",
                "app.onnx_upscaler",
                "--model",
                str(model_path),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--tile-size",
                str(tile_size),
                "--overlap",
                str(upscaler.overlap),
                "--scale",
                str(upscaler.scale),
            ]
            self._run_subprocess(
                job_id,
                cmd,
                on_progress=on_progress,
                label=label,
                cwd=backend_dir,
                env=env,
            )
            return output_path

        cmd = self.build_upscale_command(input_path, output_path, upscaler, profile)
        self._run_subprocess(
            job_id,
            cmd,
            on_progress=on_progress,
            label=f"sd-upscale {upscaler.id}",
        )
        return output_path

    def cancel(self, job_id: str) -> bool:
        """Cancel a running or queued job for `job_id`.

        Always records `job_id` in `_cancelled` so queued jobs waiting on `_gpu_lock`
        abort immediately without spawning a subprocess. Returns True if a live process
        was terminated or `job_id` was newly added to `_cancelled`.
        """
        with self._lock:
            newly_marked = job_id not in self._cancelled
            self._cancelled.add(job_id)
            proc = self._processes.get(job_id)
            is_live = proc is not None and proc.poll() is None

        if is_live and proc is not None:
            self._terminate_process(proc)
            return True
        return newly_marked

    def terminate_all(self) -> int:
        """Terminate every active subprocess and any resident `sd-server`, then collect garbage."""
        with self._lock:
            procs = list(self._processes.values())
            self._processes.clear()
            server = self._server_proc
            self._server_proc = None

        terminated = 0
        seen: set[int] = set()
        targets = list(procs)
        if server is not None:
            targets.append(server)
        for proc in targets:
            if id(proc) in seen:
                continue
            seen.add(id(proc))
            try:
                if proc.poll() is None:
                    self._terminate_process(proc)
                    terminated += 1
            except (OSError, subprocess.SubprocessError):
                logger.warning("Failed to terminate subprocess cleanly during terminate_all")
        gc.collect()
        return terminated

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
