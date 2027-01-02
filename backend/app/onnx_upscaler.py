"""Tiled ONNX super-resolution upscaler engine (DirectML / CUDA / CPU)."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .image_pipeline import _axis_spans, _cosine_ramp_1d

_PROVIDER_PRIORITY = (
    "DmlExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)


def select_onnx_providers(available: list[str] | None = None) -> list[str]:
    """Return ordered execution providers filtered to those available at runtime."""
    if available is None:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
    selected = [p for p in _PROVIDER_PRIORITY if p in available]
    return selected if selected else list(available)


def _create_session(model_path: Path, providers: list[str] | None = None) -> Any:
    """Create an ONNX Runtime InferenceSession preferring GPU providers."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is not installed. Install `onnxruntime-directml` (Windows) "
            "or `onnxruntime` (Linux/macOS) to use ONNX upscalers."
        ) from exc

    available = list(ort.get_available_providers())
    selected = [p for p in providers if p in available] if providers else []
    if not selected:
        selected = select_onnx_providers(available)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=selected)


def run_onnx_upscale(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    scale: int = 4,
    tile_size: int = 256,
    overlap: int = 16,
    is_cancelled: Callable[[], bool] | None = None,
    session_factory: Callable[[Path], Any] | None = None,
    providers: list[str] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Run tiled cosine-blended ONNX RGB upscaling and save PNG to `output_path`."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    mdl_path = Path(model_path)
    if not mdl_path.is_file():
        raise FileNotFoundError(f"ONNX upscaler model not found: {mdl_path}")

    with Image.open(in_path) as src_img:
        rgb_u8 = np.array(src_img.convert("RGB"), dtype=np.uint8)

    h, w = rgb_u8.shape[:2]
    sc = max(1, int(scale))
    ts = max(32, int(tile_size))
    ov = max(0, min(ts // 2, int(overlap)))

    out_h = h * sc
    out_w = w * sc
    img_f = rgb_u8.astype(np.float32) / 255.0

    xs = _axis_spans(w, ts, ov)
    ys = _axis_spans(h, ts, ov)
    total_tiles = max(1, len(xs) * len(ys))
    done_tiles = 0

    acc_rgb = np.zeros((out_h, out_w, 3), dtype=np.float32)
    acc_w = np.zeros((out_h, out_w), dtype=np.float32)

    sess = None
    try:
        if session_factory is not None:
            sess = session_factory(mdl_path)
        else:
            sess = _create_session(mdl_path, providers=providers)
        in_meta = sess.get_inputs()[0]
        in_name = in_meta.name
        in_type_str = str(getattr(in_meta, "type", "tensor(float)")).lower()
        np_dtype = np.float16 if "float16" in in_type_str else np.float32

        for y1, y2 in ys:
            for x1, x2 in xs:
                if is_cancelled is not None and is_cancelled():
                    raise RuntimeError("ONNX upscale cancelled.")

                tile_hwc = img_f[y1:y2, x1:x2]
                inp = np.transpose(tile_hwc, (2, 0, 1))[None, ...].astype(np_dtype, copy=False)
                raw_out = sess.run(None, {in_name: inp})[0]
                if raw_out.ndim == 4:
                    raw_out = raw_out[0]
                tile_out = np.transpose(raw_out, (1, 2, 0)).astype(np.float32, copy=False)
                tile_out = np.nan_to_num(tile_out, nan=0.0, posinf=1.0, neginf=0.0)
                tile_out = np.clip(tile_out, 0.0, 1.0)

                ox1, oy1, ox2, oy2 = x1 * sc, y1 * sc, x2 * sc, y2 * sc
                exp_h, exp_w = oy2 - oy1, ox2 - ox1
                if tile_out.shape[0] != exp_h or tile_out.shape[1] != exp_w:
                    raise RuntimeError(
                        f"ONNX upscaler output shape mismatch: expected ({exp_h}, {exp_w}), "
                        f"got {tile_out.shape[:2]}"
                    )

                wx = _cosine_ramp_1d(exp_w, x1 > 0, x2 < w, ov * sc)
                wy = _cosine_ramp_1d(exp_h, y1 > 0, y2 < h, ov * sc)
                w2d = (wy[:, None] * wx[None, :]).astype(np.float32, copy=False)
                acc_rgb[oy1:oy2, ox1:ox2] += tile_out.astype(np.float32, copy=False) * w2d[:, :, None]
                acc_w[oy1:oy2, ox1:ox2] += w2d

                done_tiles += 1
                if on_progress is not None:
                    on_progress(done_tiles, total_tiles, f"Upscaling tile {done_tiles}/{total_tiles}")
    finally:
        sess = None
        gc.collect()

    safe_w = np.where(acc_w > 0.0, acc_w, np.float32(1.0))
    merged = np.clip(acc_rgb / safe_w[:, :, None], 0.0, 1.0)
    out_u8 = np.round(merged * 255.0).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(out_path, format="PNG")
    return out_path


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tiled ONNX super-resolution upscaler")
    parser.add_argument("--model", required=True, type=Path, help="Path to ONNX upscaler model")
    parser.add_argument("--input", required=True, type=Path, help="Path to input RGB image")
    parser.add_argument("--output", required=True, type=Path, help="Path to output PNG image")
    parser.add_argument("--tile-size", type=int, default=256, help="Input tile size in pixels")
    parser.add_argument("--overlap", type=int, default=16, help="Tile overlap in input pixels")
    parser.add_argument("--scale", type=int, default=4, help="Upscaling factor")
    parser.add_argument(
        "--providers",
        type=str,
        default="",
        help="Optional comma-separated ONNX Runtime execution providers",
    )
    args = parser.parse_args(argv)
    providers = [p.strip() for p in args.providers.split(",") if p.strip()] or None

    def _print_progress(current: int, total: int, _message: str) -> None:
        pct = int(round((current / float(max(1, total))) * 100.0))
        print(f"progress: {pct}%", flush=True)

    run_onnx_upscale(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        scale=args.scale,
        tile_size=args.tile_size,
        overlap=args.overlap,
        providers=providers,
        on_progress=_print_progress,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
