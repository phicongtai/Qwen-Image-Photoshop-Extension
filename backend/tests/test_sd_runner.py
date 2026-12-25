"""Tests for SDRunner command building, execution, progress parsing, and cancellation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.app.config import get_settings
from backend.app.hardware import resolve_profile
from backend.app.presets import PresetRegistry
from backend.app.sd_runner import GenerationRequest, SDRunner


def _make_runner(tmp_path: Path) -> tuple[SDRunner, PresetRegistry]:
    settings = get_settings()
    settings = settings.model_copy(
        update={
            "models_dir": tmp_path / "models",
            "upscalers_dir": tmp_path / "models" / "upscalers",
            "sd_bin_dir": tmp_path / "bin",
            "work_dir": tmp_path / "jobs",
        }
    )
    registry = PresetRegistry(settings.presets_dir)
    return SDRunner(settings=settings), registry


def test_build_cli_command_includes_rgba_refs_sigmas_and_profile_flags(tmp_path: Path) -> None:
    runner, registry = _make_runner(tmp_path)
    preset = registry.get_model("qwen-image-2.1-turbo-q4km")
    profile = resolve_profile("ultra_low")

    req = GenerationRequest(
        prompt="a ceramic teacup on wooden desk",
        width=1536,
        height=1536,
        steps=8,
        seed=42,
        ref_images=[tmp_path / "local.png", tmp_path / "overview.png"],
        output_path=tmp_path / "out.png",
        preserve_rgba=True,
        is_draft=False,
        init_image=tmp_path / "init.png",
        mask_image=tmp_path / "mask.png",
        strength=0.65,
    )

    cmd = runner.build_cli_command(req, preset, profile)

    assert "--diffusion-model" in cmd
    assert "--llm" in cmd
    assert "--llm_vision" in cmd
    assert "--vae" in cmd
    assert "--sigmas" in cmd
    assert preset.sigmas in cmd
    assert "--cfg-scale" in cmd
    assert "1.0" in cmd
    assert "--sampling-method" in cmd
    assert "euler" in cmd
    assert "-s" in cmd and "42" in cmd
    assert "-r" in cmd
    assert cmd.count("-r") == 2
    assert "-i" in cmd
    assert "--mask" in cmd
    assert "--strength" in cmd and "0.65" in cmd
    assert "--attn-type" in cmd
    assert cmd[cmd.index("--attn-type") + 1] == "flash"
    assert "--diffusion-fa" not in cmd
    assert "--offload-to-cpu" in cmd
    assert "--clip-on-cpu" not in cmd
    assert "--vae-tiling" in cmd
    assert "--vae-tile-size" in cmd
    assert cmd[cmd.index("--vae-tile-size") + 1] == "1024"
    assert "--mmap" in cmd
    assert "--params-backend" in cmd
    assert cmd[cmd.index("--params-backend") + 1] == "disk"
    assert "--segmented-compute" in cmd
    assert cmd[cmd.index("--segmented-compute") + 1] == "on"
    assert "--model-args" in cmd
    assert "qwen_image_2_1_prefix_cache_type=q8_0" in cmd
    assert "-o" in cmd

    prompt_idx = cmd.index("-p") + 1
    assert cmd[prompt_idx].startswith(preset.rgba_prefix)
    assert cmd[prompt_idx].endswith(preset.rgba_suffix)


def test_build_cli_command_uses_draft_sigmas_and_no_double_rgba_wrap(tmp_path: Path) -> None:
    runner, registry = _make_runner(tmp_path)
    preset = registry.get_model("qwen-image-2.1-turbo-q4km")
    profile = resolve_profile("high")

    already_wrapped = f"{preset.rgba_prefix}glass bottle{preset.rgba_suffix}"
    req = GenerationRequest(
        prompt=already_wrapped,
        width=512,
        height=512,
        steps=4,
        seed=7,
        ref_images=[],
        output_path=tmp_path / "draft.png",
        preserve_rgba=True,
        is_draft=True,
    )

    cmd = runner.build_cli_command(req, preset, profile)
    assert cmd[cmd.index("--sigmas") + 1] == preset.draft_sigmas
    prompt_text = cmd[cmd.index("-p") + 1]
    assert prompt_text.count(preset.rgba_prefix.strip()) == 1
    assert prompt_text.count(preset.rgba_suffix.strip()) == 1
    assert "--clip-on-cpu" not in cmd
    assert "--offload-to-cpu" not in cmd


def test_smart_vae_tiling_and_adaptive_prefix_cache(tmp_path: Path) -> None:
    runner, registry = _make_runner(tmp_path)
    preset = registry.get_model("qwen-image-2.1-turbo-q4km")
    profile = resolve_profile("ultra_low")

    # 1024x1024 (<= 1024px & <= 1K): no VAE tiling, f16 prefix cache.
    req_1k_sq = GenerationRequest(
        prompt="studio lamp",
        width=1024,
        height=1024,
        steps=8,
        seed=5,
        ref_images=[],
        output_path=tmp_path / "sq1k.png",
        is_draft=False,
    )
    cmd_sq = runner.build_cli_command(req_1k_sq, preset, profile)
    assert "--vae-tiling" not in cmd_sq
    assert "--vae-tile-size" not in cmd_sq
    assert "qwen_image_2_1_prefix_cache_type=f16" in cmd_sq

    # 640x1376 (max side > 1024px, area <= 1K): 1024px VAE tiling, f16 prefix cache.
    req_1k_tall = req_1k_sq.model_copy(
        update={"width": 640, "height": 1376, "output_path": tmp_path / "tall1k.png"}
    )
    cmd_tall = runner.build_cli_command(req_1k_tall, preset, profile)
    assert "--vae-tiling" in cmd_tall
    assert cmd_tall[cmd_tall.index("--vae-tile-size") + 1] == "1024"
    assert "qwen_image_2_1_prefix_cache_type=f16" in cmd_tall

    # 992x2048 (> 1K): 1024px VAE tiling, profile prefix cache fallback (q8_0).
    req_15k = req_1k_sq.model_copy(
        update={"width": 992, "height": 2048, "output_path": tmp_path / "tall15k.png"}
    )
    cmd_15k = runner.build_cli_command(req_15k, preset, profile)
    assert "--vae-tiling" in cmd_15k
    assert cmd_15k[cmd_15k.index("--vae-tile-size") + 1] == "1024"
    assert "qwen_image_2_1_prefix_cache_type=q8_0" in cmd_15k


def test_build_upscale_command(tmp_path: Path) -> None:
    runner, registry = _make_runner(tmp_path)
    upscaler = registry.get_upscaler("4x-nmkd-siax-200k")
    profile = resolve_profile("ultra_low")

    cmd = runner.build_upscale_command(
        tmp_path / "in.png",
        tmp_path / "up.png",
        upscaler,
        profile,
    )
    assert cmd[1:3] == ["-M", "upscale"]
    assert "--upscale-model" in cmd
    assert "--upscale-tile-size" in cmd
    assert cmd[cmd.index("--upscale-tile-size") + 1] == "128"
    assert "-i" in cmd
    assert "-o" in cmd


def test_run_generation_streams_progress_and_handles_failure(tmp_path: Path) -> None:
    runner, registry = _make_runner(tmp_path)
    preset = registry.get_model("qwen-image-2.1-turbo-q4km")
    profile = resolve_profile("ultra_low")
    req = GenerationRequest(
        prompt="studio lamp",
        width=512,
        height=512,
        steps=4,
        seed=1,
        ref_images=[],
        output_path=tmp_path / "sub" / "out.png",
    )

    fake_proc = MagicMock()
    fake_proc.stdout = iter(["loading model\n", "step 2/4\n", "step 4/4\n"])
    fake_proc.wait.return_value = 0
    fake_proc.poll.return_value = 0

    progress_events: list[tuple[int, int, str]] = []
    with patch("backend.app.sd_runner.subprocess.Popen", return_value=fake_proc):
        out = runner.run_generation(
            "job-1",
            req,
            preset,
            profile,
            on_progress=lambda cur, tot, msg: progress_events.append((cur, tot, msg)),
        )

    assert out == req.output_path
    assert req.output_path.parent.is_dir()
    assert [(e[0], e[1]) for e in progress_events] == [(2, 4), (4, 4)]

    fail_proc = MagicMock()
    fail_proc.stdout = iter(["error: out of memory\n"])
    fail_proc.wait.return_value = 1
    fail_proc.poll.return_value = 1
    with patch("backend.app.sd_runner.subprocess.Popen", return_value=fail_proc):
        with pytest.raises(RuntimeError, match="exited with code 1"):
            runner.run_generation("job-2", req, preset, profile)


def test_cancel_and_free_vram(tmp_path: Path) -> None:
    runner, _ = _make_runner(tmp_path)
    assert runner.cancel("nonexistent") is False

    live_proc = MagicMock()
    live_proc.poll.return_value = None
    live_proc.wait.return_value = -15
    runner._processes["active-job"] = live_proc

    assert runner.cancel("active-job") is True
    live_proc.terminate.assert_called_once()

    server_proc = MagicMock()
    server_proc.poll.return_value = None
    server_proc.wait.return_value = 0
    runner._server_proc = server_proc
    assert runner.free_vram() is True
    server_proc.terminate.assert_called_once()
    assert runner._server_proc is None


def test_stage_aware_progress_ignores_vae_tiles(tmp_path: Path) -> None:
    runner, registry = _make_runner(tmp_path)
    preset = registry.get_model("qwen-image-2.1-turbo-q4km")
    profile = resolve_profile("ultra_low")
    req = GenerationRequest(
        prompt="studio lamp",
        width=992,
        height=2048,
        steps=8,
        seed=42,
        ref_images=[],
        output_path=tmp_path / "staged.png",
    )

    lines = [
        "[I] loading 98/238 tensors from qwen_image_2.1_vae_bf16.safetensors\n",
        "|===>                                              |  1/14 - 3.29it/s\n",
        "|==================================================| 14/14 - 3.29it/s\n",
        "[I] vae_encode completed in 4.66 s\n",
        "[I] encode_prompt completed in 10.39 s\n",
        "[I] sampling started: method=euler, steps=8\n",
        "|======>                                           | 1/8 - 16.00s/it\n",
        "|==================================================| 8/8 - 16.00s/it\n",
        "[I] sample completed in 128.00 s\n",
        "|===>                                              |  1/14 - 1.10s/it\n",
        "|==================================================| 14/14 - 1.10s/it\n",
        "[I] vae_decode completed in 15.80 s\n",
    ]
    fake_proc = MagicMock()
    fake_proc.stdout = iter(lines)
    fake_proc.wait.return_value = 0
    fake_proc.poll.return_value = 0

    events: list[tuple[int, int, str]] = []
    with patch("backend.app.sd_runner.subprocess.Popen", return_value=fake_proc):
        runner.run_generation(
            "job-stage",
            req,
            preset,
            profile,
            on_progress=lambda cur, tot, msg: events.append((cur, tot, msg)),
        )

    step_events = [(c, t, m) for c, t, m in events if t > 0]
    assert step_events == [
        (1, 8, "Diffusion step 1/8"),
        (8, 8, "Diffusion step 8/8"),
    ]
    messages = [m for _, _, m in events]
    assert "VAE encoding inputs..." in messages
    assert "Encoding prompt & vision (Qwen3-VL)..." in messages
    assert "Starting diffusion sampling..." in messages
    assert "Diffusion step 1 (building prefix cache...)" in messages
    assert "VAE decoding image..." in messages


def test_gpu_lock_serializes_concurrent_generations(tmp_path: Path) -> None:
    import threading
    import time

    runner, registry = _make_runner(tmp_path)
    preset = registry.get_model("qwen-image-2.1-turbo-q4km")
    profile = resolve_profile("ultra_low")
    req1 = GenerationRequest(
        prompt="a",
        width=512,
        height=512,
        steps=4,
        seed=1,
        ref_images=[],
        output_path=tmp_path / "one.png",
    )
    req2 = req1.model_copy(update={"seed": 2, "output_path": tmp_path / "two.png"})

    state_lock = threading.Lock()
    active_count = 0
    max_active = 0

    def fake_popen(*_args: object, **_kwargs: object) -> MagicMock:
        nonlocal active_count, max_active
        with state_lock:
            active_count += 1
            if active_count > max_active:
                max_active = active_count

        proc = MagicMock()
        proc.stdout = iter(["step 4/4\n"])

        def fake_wait(timeout: float | None = None) -> int:
            nonlocal active_count
            _ = timeout
            time.sleep(0.08)
            with state_lock:
                active_count -= 1
            return 0

        proc.wait.side_effect = fake_wait
        proc.poll.return_value = 0
        return proc

    errors: list[Exception] = []

    def worker(job_id: str, req: GenerationRequest) -> None:
        try:
            runner.run_generation(job_id, req, preset, profile)
        except Exception as exc:
            errors.append(exc)

    with patch("backend.app.sd_runner.subprocess.Popen", side_effect=fake_popen):
        t1 = threading.Thread(target=worker, args=("job-a", req1))
        t2 = threading.Thread(target=worker, args=("job-b", req2))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

    assert not errors
    assert max_active == 1


def test_iter_output_lines_handles_cr_progress_and_emits_console(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `\r`-delimited sd-cli progress bars parse live steps and print to stdout."""
    import io

    runner, registry = _make_runner(tmp_path)
    preset = registry.get_model("qwen-image-2.1-turbo-q4km")
    profile = resolve_profile("ultra_low")
    req = GenerationRequest(
        prompt="studio lamp",
        width=512,
        height=512,
        steps=8,
        seed=9,
        ref_images=[],
        output_path=tmp_path / "cr_out.png",
    )

    stream = io.StringIO(
        "[I] sampling started: method=euler, steps=8\r"
        "|===>| 1/8 - 10.0s/it\r"
        "|====| 2/8 - 9.5s/it\r"
        "[I] sample completed in 19.5 s\n"
    )
    fake_proc = MagicMock()
    fake_proc.stdout = stream
    fake_proc.wait.return_value = 0
    fake_proc.poll.return_value = 0

    events: list[tuple[int, int, str]] = []
    with patch("backend.app.sd_runner.subprocess.Popen", return_value=fake_proc):
        runner.run_generation(
            "job-cr",
            req,
            preset,
            profile,
            on_progress=lambda cur, tot, msg: events.append((cur, tot, msg)),
        )

    step_events = [(c, t) for c, t, _ in events if t > 0]
    assert step_events == [(1, 8), (2, 8)]

    stdout = capsys.readouterr().out
    assert "[sd-cli 512x512 s=9] START job=job-cr" in stdout
    assert "[sd-cli 512x512 s=9] |===>| 1/8 - 10.0s/it" in stdout
    assert "[sd-cli 512x512 s=9] |====| 2/8 - 9.5s/it" in stdout
    assert "[sd-cli 512x512 s=9] DONE job=job-cr exit=0" in stdout
