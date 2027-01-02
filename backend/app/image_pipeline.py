"""Dual-View context prep, 5-layer zero-bleed compositing, and 32-bit RGBA pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import re
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps

ImageInput = Path | str | np.ndarray | Image.Image


def load_rgba(source: ImageInput) -> np.ndarray:
    """Load an image source as a contiguous uint8 RGBA array `(H, W, 4)`."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return np.dstack([arr, arr, arr, np.full_like(arr, 255)])
        if arr.ndim == 3 and arr.shape[2] == 3:
            alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
            return np.ascontiguousarray(np.concatenate([arr, alpha], axis=2))
        if arr.ndim == 3 and arr.shape[2] == 4:
            return np.ascontiguousarray(arr)
        raise ValueError(f"Unsupported ndarray shape for RGBA image: {arr.shape}")

    if isinstance(source, Image.Image):
        return np.ascontiguousarray(np.array(source.convert("RGBA"), dtype=np.uint8))

    path = Path(source)
    with Image.open(path) as img:
        return np.ascontiguousarray(np.array(img.convert("RGBA"), dtype=np.uint8))


def save_rgba(img_rgba: np.ndarray, output_path: Path | str) -> Path:
    """Save a uint8 RGBA array as a 32-bit PNG, creating parent directories as needed."""
    rgba = load_rgba(img_rgba)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out, format="PNG")
    return out


def load_mask(source: ImageInput, target_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load a mask as a contiguous uint8 2D array `(H, W)` with values in `[0, 255]`.

    For 4-channel RGBA images, the alpha channel is extracted as the mask when it
    contains any variation; otherwise luminance is used.
    """
    if isinstance(source, np.ndarray):
        arr = source
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            mask = arr
        elif arr.ndim == 3 and arr.shape[2] == 4:
            alpha = arr[:, :, 3]
            if np.any(alpha < 255):
                mask = alpha
            else:
                mask = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            mask = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            mask = arr[:, :, 0]
        else:
            raise ValueError(f"Unsupported mask ndarray shape: {arr.shape}")
    elif isinstance(source, Image.Image):
        mask = load_mask(np.array(source))
    else:
        with Image.open(Path(source)) as img:
            mask = load_mask(np.array(img))

    if target_size is not None:
        target_w, target_h = target_size
        if mask.shape[1] != target_w or mask.shape[0] != target_h:
            mask = np.array(
                Image.fromarray(mask, mode="L").resize(
                    (target_w, target_h), resample=Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
    return np.ascontiguousarray(mask)


def normalize_bbox(bbox: list[int] | tuple[int, int, int, int] | Any) -> tuple[int, int, int, int]:
    """Normalize bounding box to integer tuple `(x1, y1, x2, y2)`."""
    if hasattr(bbox, "as_list"):
        vals = bbox.as_list()
    else:
        vals = list(bbox)
    if len(vals) != 4:
        raise ValueError(f"Bounding box must contain 4 integers, got {len(vals)}")
    x1, y1, x2, y2 = (int(v) for v in vals)
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid integer bounding box: {(x1, y1, x2, y2)}")
    return (x1, y1, x2, y2)


def exact_fit_rgba(img_rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize a 32-bit RGBA image cleanly to exact `(target_w, target_h)` using premultiplied Lanczos."""
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target size must be positive, got ({target_w}, {target_h})")
    rgba = load_rgba(img_rgba)
    if rgba.shape[1] == target_w and rgba.shape[0] == target_h:
        return rgba

    # Resize RGB premultiplied by alpha to prevent dark/white fringe bleeding during resampling.
    rgb = rgba[:, :, :3].astype(np.float32)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    premul_rgb = rgb * alpha[:, :, None]

    resized_alpha = np.array(
        Image.fromarray(rgba[:, :, 3], mode="L").resize(
            (target_w, target_h), resample=Image.Resampling.LANCZOS
        ),
        dtype=np.float32,
    )
    alpha_norm = resized_alpha / 255.0

    # Dilate source RGB into zero-alpha pixels prior to un-premultiplying edge fallback.
    out_rgb = np.zeros((target_h, target_w, 3), dtype=np.float32)
    for ch in range(3):
        pil_ch = Image.fromarray(premul_rgb[:, :, ch], mode="F")
        resized_ch = np.array(
            pil_ch.resize((target_w, target_h), resample=Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        out_rgb[:, :, ch] = resized_ch

    valid = alpha_norm > (1.0 / 510.0)
    unpremul = np.zeros_like(out_rgb)
    unpremul[valid] = np.clip(out_rgb[valid] / alpha_norm[valid, None], 0.0, 255.0)

    out_rgba = np.empty((target_h, target_w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(np.round(unpremul), 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = np.clip(np.round(resized_alpha), 0, 255).astype(np.uint8)
    return out_rgba


def pad_to_aspect_rgba(
    img_rgba: ImageInput,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Uniformly scale and reflect-pad an RGBA image to `(target_w, target_h)` without stretching."""
    if target_w <= 0 or target_h <= 0:
        raise ValueError("Target dimensions must be positive integers.")
    rgba = load_rgba(img_rgba)
    src_h, src_w = rgba.shape[:2]
    scale = min(target_w / float(src_w), target_h / float(src_h))
    scaled_w = max(1, min(target_w, int(round(src_w * scale))))
    scaled_h = max(1, min(target_h, int(round(src_h * scale))))
    resized = exact_fit_rgba(rgba, scaled_w, scaled_h)

    pad_left = (target_w - scaled_w) // 2
    pad_right = target_w - scaled_w - pad_left
    pad_top = (target_h - scaled_h) // 2
    pad_bottom = target_h - scaled_h - pad_top
    if pad_left == 0 and pad_right == 0 and pad_top == 0 and pad_bottom == 0:
        return resized, (0, 0, target_w, target_h)

    border_mode = (
        cv2.BORDER_REFLECT_101
        if (scaled_w >= 2 and scaled_h >= 2)
        else cv2.BORDER_REPLICATE
    )
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=border_mode,
    )
    return padded, (pad_left, pad_top, scaled_w, scaled_h)


def unpad_aspect_rgba(
    img_rgba: ImageInput,
    pad_box: tuple[int, int, int, int],
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Crop the reflect-padded region back out and fit uniformly to `(target_w, target_h)`."""
    rgba = load_rgba(img_rgba)
    pad_left, pad_top, scaled_w, scaled_h = pad_box
    cropped = rgba[pad_top : pad_top + scaled_h, pad_left : pad_left + scaled_w]
    return exact_fit_rgba(cropped, target_w, target_h)


def pad_native_1to1_rgba(
    img_rgba: ImageInput,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Place an RGBA image 1:1 untouched inside `(target_w, target_h)` using reflect padding."""
    rgba = load_rgba(img_rgba)
    src_h, src_w = rgba.shape[:2]
    if src_w > target_w or src_h > target_h:
        raise ValueError(
            f"Source {src_w}x{src_h} exceeds target {target_w}x{target_h} for 1:1 native pad."
        )
    pad_left = (target_w - src_w) // 2
    pad_right = target_w - src_w - pad_left
    pad_top = (target_h - src_h) // 2
    pad_bottom = target_h - src_h - pad_top
    if pad_left == 0 and pad_right == 0 and pad_top == 0 and pad_bottom == 0:
        return rgba.copy(), (0, 0, src_w, src_h)

    border_mode = (
        cv2.BORDER_REFLECT_101 if (src_w >= 2 and src_h >= 2) else cv2.BORDER_REPLICATE
    )
    padded = cv2.copyMakeBorder(
        rgba,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=border_mode,
    )
    return padded, (pad_left, pad_top, src_w, src_h)


def crop_native_1to1_rgba(
    img_rgba: ImageInput,
    pad_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Slice out the exact 1:1 region defined by `pad_box` with zero resampling."""
    rgba = load_rgba(img_rgba)
    pad_left, pad_top, src_w, src_h = pad_box
    return rgba[pad_top : pad_top + src_h, pad_left : pad_left + src_w].copy()


def has_transparency(img_rgba: np.ndarray, threshold: int = 250) -> bool:
    """Return True if an RGBA image contains meaningful transparent pixels."""
    rgba = load_rgba(img_rgba)
    return bool(np.any(rgba[:, :, 3] < threshold))


def prepare_global_overview(
    image_path_or_array: ImageInput,
    max_dim: int = 512,
    output_path: Path | str | None = None,
) -> np.ndarray:
    """Create a clean, aspect-preserving RGBA full-canvas overview with no annotations."""
    if max_dim <= 0:
        raise ValueError(f"max_dim must be positive, got {max_dim}")
    rgba = load_rgba(image_path_or_array)
    h, w = rgba.shape[:2]
    longest = max(w, h)
    if longest > max_dim:
        scale = float(max_dim) / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        overview = exact_fit_rgba(rgba, new_w, new_h)
    else:
        overview = rgba.copy()

    if output_path is not None:
        save_rgba(overview, output_path)
    return overview


def compute_spatial_hint(
    bbox: list[int] | tuple[int, int, int, int] | Any,
    doc_w: int,
    doc_h: int,
) -> str:
    """Describe the relative canvas position of `bbox` as a concise natural-language hint."""
    if doc_w <= 0 or doc_h <= 0:
        raise ValueError(f"Document dimensions must be positive, got ({doc_w}, {doc_h})")
    x1, y1, x2, y2 = normalize_bbox(bbox)

    x1_pct = int(round(max(0.0, min(100.0, (x1 / float(doc_w)) * 100.0))))
    x2_pct = int(round(max(0.0, min(100.0, (x2 / float(doc_w)) * 100.0))))
    y1_pct = int(round(max(0.0, min(100.0, (y1 / float(doc_h)) * 100.0))))
    y2_pct = int(round(max(0.0, min(100.0, (y2 / float(doc_h)) * 100.0))))

    cx = (x1 + x2) / (2.0 * float(doc_w))
    cy = (y1 + y2) / (2.0 * float(doc_h))

    if cy < 0.33:
        vertical = "upper"
    elif cy > 0.67:
        vertical = "lower"
    else:
        vertical = "center"

    if cx < 0.33:
        horizontal = "left"
    elif cx > 0.67:
        horizontal = "right"
    else:
        horizontal = "center"

    if vertical == "center" and horizontal == "center":
        region = "center"
    elif vertical == "center":
        region = f"middle-{horizontal}"
    elif horizontal == "center":
        region = f"{vertical}-center"
    else:
        region = f"{vertical}-{horizontal}"

    return f"{region} [x: {x1_pct}%-{x2_pct}%, y: {y1_pct}%-{y2_pct}%]"


def dilate_rgb_into_transparent(img_rgba: np.ndarray, iterations: int = 6) -> np.ndarray:
    """Propagate visible edge RGB values into transparent pixels to prevent upscaler halos."""
    rgba = load_rgba(img_rgba).copy()
    if iterations <= 0:
        return rgba

    alpha = rgba[:, :, 3]
    valid = alpha > 0
    if not np.any(valid) or np.all(valid):
        return rgba

    rgb = rgba[:, :, :3].astype(np.float32)
    valid_mask = valid.astype(np.float32)
    kernel = np.ones((3, 3), dtype=np.float32)

    for _ in range(iterations):
        neighbor_count = cv2.filter2D(
            valid_mask, ddepth=cv2.CV_32F, kernel=kernel, borderType=cv2.BORDER_REPLICATE
        )
        fill_targets = (valid_mask == 0) & (neighbor_count > 0)
        if not np.any(fill_targets):
            break

        for ch in range(3):
            weighted_sum = cv2.filter2D(
                rgb[:, :, ch] * valid_mask,
                ddepth=cv2.CV_32F,
                kernel=kernel,
                borderType=cv2.BORDER_REPLICATE,
            )
            ch_arr = rgb[:, :, ch]
            ch_arr[fill_targets] = weighted_sum[fill_targets] / neighbor_count[fill_targets]

        valid_mask[fill_targets] = 1.0

    rgba[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return rgba


def alpha_safe_upscale(
    img_rgba: np.ndarray,
    target_w: int,
    target_h: int,
    upscale_rgb_fn: Callable[[Path, Path], Path],
    temp_dir: Path,
    dilation_iterations: int = 6,
    upscale_alpha_with_callback: bool = False,
) -> np.ndarray:
    """Upscale a 32-bit RGBA image without black/white halo artifacts on transparent edges.

    Steps:
    1. Dilate RGB edge colors into `alpha == 0` regions.
    2. Run `upscale_rgb_fn` on the opaque RGB proxy image.
    3. Upscale the alpha channel separately (Lanczos by default, or callback when enabled).
    4. Recombine RGB + Alpha into 32-bit RGBA and fit cleanly to exact `(target_w, target_h)`.
    """
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target size must be positive, got ({target_w}, {target_h})")

    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    rgba = load_rgba(img_rgba)
    dilated = dilate_rgb_into_transparent(rgba, iterations=dilation_iterations)

    rgb_in_path = temp_dir / "upscale_rgb_in.png"
    rgb_out_path = temp_dir / "upscale_rgb_out.png"
    Image.fromarray(dilated[:, :, :3], mode="RGB").save(rgb_in_path, format="PNG")

    returned_rgb_path = Path(upscale_rgb_fn(rgb_in_path, rgb_out_path))
    with Image.open(returned_rgb_path) as up_rgb_img:
        up_rgb = np.array(up_rgb_img.convert("RGB"), dtype=np.uint8)

    up_h, up_w = up_rgb.shape[:2]

    if upscale_alpha_with_callback and has_transparency(rgba, threshold=255):
        alpha_in_path = temp_dir / "upscale_alpha_in.png"
        alpha_out_path = temp_dir / "upscale_alpha_out.png"
        alpha_rgb = np.dstack([rgba[:, :, 3], rgba[:, :, 3], rgba[:, :, 3]])
        Image.fromarray(alpha_rgb, mode="RGB").save(alpha_in_path, format="PNG")
        returned_alpha_path = Path(upscale_rgb_fn(alpha_in_path, alpha_out_path))
        with Image.open(returned_alpha_path) as up_alpha_img:
            up_alpha = np.array(up_alpha_img.convert("L"), dtype=np.uint8)
        if up_alpha.shape[1] != up_w or up_alpha.shape[0] != up_h:
            up_alpha = np.array(
                Image.fromarray(up_alpha, mode="L").resize(
                    (up_w, up_h), resample=Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
    else:
        up_alpha = np.array(
            Image.fromarray(rgba[:, :, 3], mode="L").resize(
                (up_w, up_h), resample=Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )

    recombined = np.dstack([up_rgb, up_alpha])
    return exact_fit_rgba(recombined, target_w, target_h)


def _exterior_ring_mask(
    mask_alpha: np.ndarray,
    orig_alpha: np.ndarray,
    gen_alpha: np.ndarray,
    ring_px: int,
    alpha_threshold: int = 200,
) -> np.ndarray:
    """Return boolean mask of opaque pixels in the exterior ring (`mask_alpha == 0`)."""
    outside = mask_alpha == 0
    inside = ~outside
    if not np.any(inside) or not np.any(outside):
        return np.zeros_like(outside, dtype=bool)

    dist_from_inside = cv2.distanceTransform(
        outside.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
    )
    in_ring = outside & (dist_from_inside > 0.0) & (dist_from_inside <= float(max(1, ring_px)))
    opaque = (orig_alpha > alpha_threshold) & (gen_alpha > alpha_threshold)
    return in_ring & opaque


def _masked_gaussian_blur(
    img_f32: np.ndarray, valid_mask: np.ndarray, sigma: float
) -> np.ndarray:
    """Normalized Gaussian blur restricted strictly to `valid_mask` pixels."""
    w = valid_mask.astype(np.float32)
    num = cv2.GaussianBlur(img_f32 * w[:, :, None], (0, 0), sigmaX=sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigmaX=sigma)
    out = np.zeros_like(img_f32)
    ok = den > 1e-6
    out[ok] = num[ok] / den[ok, None]
    return out


def _is_inverted_background_mask(mask: np.ndarray) -> bool:
    """Return True when a large mask covers the canvas perimeter around an isolated subject."""
    coverage = float(np.count_nonzero(mask > 0)) / float(max(1, mask.size))
    if coverage < _LARGE_MASK_COVERAGE_THRESHOLD:
        return False
    border = np.concatenate(
        [mask[0, :] > 0, mask[-1, :] > 0, mask[:, 0] > 0, mask[:, -1] > 0]
    )
    border_ratio = float(np.mean(border)) if border.size > 0 else 0.0
    return border_ratio >= 0.35


def is_inverted_background_mask(mask_alpha: ImageInput) -> bool:
    """Public helper returning True when a large mask hugs the canvas perimeter around a subject."""
    mask = load_mask(mask_alpha)
    return _is_inverted_background_mask(mask)


def _solve_harmonic_field(
    seed_map: np.ndarray,
    weight_map: np.ndarray,
    scales: tuple[float, ...] = (6.0, 18.0, 54.0, 160.0, 360.0),
    decay_sigma: float = 180.0,
) -> np.ndarray:
    """Diffuse sparse boundary residuals smoothly with zero support-boundary cutoff cliff."""
    h, w = weight_map.shape[:2]
    acc_num = np.zeros((h, w, 3), dtype=np.float32)
    acc_den = np.zeros((h, w), dtype=np.float32)
    for idx, sig in enumerate(scales):
        ds = max(1, int(sig // 6))
        if ds > 1:
            sw, sh = max(4, w // ds), max(4, h // ds)
            r_s = cv2.resize(seed_map, (sw, sh), interpolation=cv2.INTER_AREA)
            w_s = cv2.resize(weight_map, (sw, sh), interpolation=cv2.INTER_AREA)
            r_blur = cv2.GaussianBlur(r_s, (0, 0), sigmaX=sig / ds)
            w_blur = cv2.GaussianBlur(w_s, (0, 0), sigmaX=sig / ds)
            r_blur = cv2.resize(r_blur, (w, h), interpolation=cv2.INTER_LINEAR)
            w_blur = cv2.resize(w_blur, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            r_blur = cv2.GaussianBlur(seed_map, (0, 0), sigmaX=sig)
            w_blur = cv2.GaussianBlur(weight_map, (0, 0), sigmaX=sig)
        prio = 8.0 ** (len(scales) - 1 - idx)
        acc_num += r_blur * prio
        acc_den += w_blur * prio

    # Smooth Tikhonov-regularized division eliminates any binary cutoff cliff at kernel support edge.
    field = acc_num / (acc_den[:, :, None] + 1e-4)

    # Smooth C-infinity distance envelope tapers residuals to zero far from seeded boundaries.
    has_seed = weight_map > 1e-6
    if np.any(has_seed) and float(decay_sigma) > 0.0:
        dist_from_seed = cv2.distanceTransform(
            (~has_seed).astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
        )
        envelope = np.exp(-0.5 * (dist_from_seed / float(decay_sigma)) ** 2).astype(np.float32)
        field = field * envelope[:, :, None]
    else:
        field.fill(0.0)
    return field


def _compute_masked_grad(
    img_lab: np.ndarray, valid: np.ndarray, sigma_smooth: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """Compute central-difference gradients strictly inside `valid` and smooth normalized."""
    gx = np.zeros_like(img_lab)
    gy = np.zeros_like(img_lab)
    vx = valid[:, 2:] & valid[:, :-2]
    gx[:, 1:-1][vx] = 0.5 * (img_lab[:, 2:][vx] - img_lab[:, :-2][vx])
    vy = valid[2:, :] & valid[:-2, :]
    gy[1:-1, :][vy] = 0.5 * (img_lab[2:, :][vy] - img_lab[:-2, :][vy])

    g_ok_x = np.zeros(valid.shape, dtype=bool)
    g_ok_x[:, 1:-1] = vx
    g_ok_y = np.zeros(valid.shape, dtype=bool)
    g_ok_y[1:-1, :] = vy
    if np.any(g_ok_x):
        gx = _masked_gaussian_blur(gx, g_ok_x, sigma=sigma_smooth)
    if np.any(g_ok_y):
        gy = _masked_gaussian_blur(gy, g_ok_y, sigma=sigma_smooth)
    return gx, gy


def calibrate_delta_lab(
    original_rgba: np.ndarray,
    generated_rgba: np.ndarray,
    mask_alpha: np.ndarray,
    ring_px: int = 12,
    strength: float = 1.0,
    orig_mask: np.ndarray | None = None,
    skip_inverted_bg: bool = True,
) -> np.ndarray:
    """Correct global and boundary-seam L/a/b color drift in full float32 CIE LAB.

    Pass 1 subtracts the median exterior-ring drift measured strictly on opaque pixels
    where `mask_alpha == 0`, `orig_alpha > 200`, and `gen_alpha > 200`.

    Pass 2 avoids diagonal-edge offset artifacts via two paths:
    - When an outward transition halo exists (`(mask_alpha > 0) & (orig_mask == 0)`),
      samples exact same-pixel (`delta_x = 0, delta_y = 0`) residuals directly inside
      the halo ring.
    - When no outward halo exists (`expand == 0`), uses 2nd-order Hermite/Trapezoidal
      gradient continuation (`orig(n) + 0.5 * (grad_ext(n) + grad_int(b)) . (b - n)`)
      with adaptive sampling depth (deeper on flat areas, tight on steep edges) to
      cancel both diagonal slopes and curved highlight peaks.
    Residuals are CIE76-weighted (`deltaE > 35` zeroed) and diffused via a 5-scale
    normalized Gaussian pyramid. Fully transparent pixels remain untouched.
    """
    orig = load_rgba(original_rgba)
    gen = load_rgba(generated_rgba)
    if gen.shape[:2] != orig.shape[:2]:
        gen = exact_fit_rgba(gen, orig.shape[1], orig.shape[0])
    mask = load_mask(mask_alpha, target_size=(orig.shape[1], orig.shape[0]))

    if strength <= 0.0:
        return gen.copy()

    if skip_inverted_bg and _is_inverted_background_mask(mask):
        return gen.copy()

    visible = gen[:, :, 3] > 0
    if not np.any(visible):
        return gen.copy()

    outside = mask == 0
    inside = ~outside
    if not np.any(inside) or not np.any(outside):
        return gen.copy()

    h, w = orig.shape[:2]
    orig_f = orig[:, :, :3].astype(np.float32) / 255.0
    gen_f = gen[:, :, :3].astype(np.float32) / 255.0
    orig_lab = cv2.cvtColor(orig_f, cv2.COLOR_RGB2LAB)
    gen_lab = cv2.cvtColor(gen_f, cv2.COLOR_RGB2LAB)

    opaque_orig = orig[:, :, 3] > 200
    opaque_gen = gen[:, :, 3] > 200

    # Pass 1: Global exterior-ring median delta (handles non-RePaint global shift).
    work_lab = gen_lab.copy()
    ext_ring = _exterior_ring_mask(mask, orig[:, :, 3], gen[:, :, 3], ring_px=ring_px)
    has_ext_ring = int(np.count_nonzero(ext_ring)) >= 16
    if has_ext_ring:
        delta = np.median(gen_lab[ext_ring] - orig_lab[ext_ring], axis=0)
        work_lab[visible] = work_lab[visible] - (delta * float(strength))

    # Pass 2: Zero-bias boundary residual field.
    valid_ext = outside & opaque_orig
    valid_int = inside & opaque_gen
    has_boundary_sides = (
        int(np.count_nonzero(valid_ext)) >= 16
        and int(np.count_nonzero(valid_int)) >= 16
    )
    if not has_ext_ring and not has_boundary_sides:
        return gen.copy()

    if has_boundary_sides:
        res_map = np.zeros((h, w, 3), dtype=np.float32)
        w_map = np.zeros((h, w), dtype=np.float32)

        halo_ring = np.zeros((h, w), dtype=bool)
        if orig_mask is not None:
            orig_m = load_mask(orig_mask, target_size=(w, h))
            halo_ring = (mask > 0) & (orig_m == 0) & opaque_orig & opaque_gen

        if int(np.count_nonzero(halo_ring)) >= 32:
            # Path A: Exact same-pixel residual inside outward halo (zero diagonal-edge bias).
            orig_s = cv2.GaussianBlur(orig_lab, (0, 0), sigmaX=2.0)
            work_s = cv2.GaussianBlur(work_lab, (0, 0), sigmaX=2.0)
            ys, xs = np.where(halo_ring)
            res_h = orig_s[ys, xs] - work_s[ys, xs]
            delta_e = np.linalg.norm(res_h, axis=1)
            weights = np.exp(-0.5 * (delta_e / 16.0) ** 2).astype(np.float32)
            weights[delta_e > 35.0] = 0.0
            res_clamped = np.clip(
                res_h,
                np.array([-18.0, -12.0, -12.0], dtype=np.float32),
                np.array([18.0, 12.0, 12.0], dtype=np.float32),
            )
            res_map[ys, xs] = res_clamped * weights[:, None]
            w_map[ys, xs] = weights
        else:
            # Path B: 2nd-order Hermite/Trapezoidal gradient continuation for exact 0-px masks.
            dist_out = cv2.distanceTransform(
                valid_ext.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
            )
            dist_in = cv2.distanceTransform(
                inside.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
            )
            ext_core = valid_ext & (dist_out >= 2.0)
            if int(np.count_nonzero(ext_core)) < 16:
                ext_core = valid_ext

            orig_out_s = _masked_gaussian_blur(orig_lab, valid_ext, sigma=1.0)
            work_in_s = _masked_gaussian_blur(work_lab, valid_int, sigma=1.0)

            gx_ext, gy_ext = _compute_masked_grad(orig_out_s, valid_ext, sigma_smooth=1.5)
            gx_int, gy_int = _compute_masked_grad(work_in_s, valid_int, sigma_smooth=1.5)

            grad_mag_int = np.sqrt(np.sum(gx_int * gx_int + gy_int * gy_int, axis=2))
            border_band = (
                valid_int & (dist_in >= 2.0) & (dist_in <= 14.0) & (grad_mag_int < 0.7)
            ) | (
                valid_int & (dist_in >= 2.0) & (dist_in <= 4.0) & (grad_mag_int >= 0.7)
            )
            if int(np.count_nonzero(border_band)) < 16:
                border_band = valid_int & (dist_in >= 1.0) & (dist_in <= 5.0)

            ext_ys, ext_xs = np.where(ext_core)
            _, labels = cv2.distanceTransformWithLabels(
                (~ext_core).astype(np.uint8),
                distanceType=cv2.DIST_L2,
                maskSize=5,
                labelType=cv2.DIST_LABEL_PIXEL,
            )

            b_ys, b_xs = np.where(border_band)
            if len(b_ys) >= 16:
                nearest_idx = labels[b_ys, b_xs] - 1
                n_ys = ext_ys[nearest_idx]
                n_xs = ext_xs[nearest_idx]
                dx = (b_xs - n_xs).astype(np.float32)
                dy = (b_ys - n_ys).astype(np.float32)

                pred_orig = (
                    orig_out_s[n_ys, n_xs]
                    + 0.5 * (gx_ext[n_ys, n_xs] + gx_int[b_ys, b_xs]) * dx[:, None]
                    + 0.5 * (gy_ext[n_ys, n_xs] + gy_int[b_ys, b_xs]) * dy[:, None]
                )
                res_b = pred_orig - work_in_s[b_ys, b_xs]
                delta_e = np.linalg.norm(res_b, axis=1)
                g_diff = (
                    np.linalg.norm(gx_ext[n_ys, n_xs] - gx_int[b_ys, b_xs], axis=1)
                    + np.linalg.norm(gy_ext[n_ys, n_xs] - gy_int[b_ys, b_xs], axis=1)
                )
                weights = (
                    np.exp(-0.5 * (delta_e / 16.0) ** 2)
                    * np.exp(-0.5 * (g_diff / 4.0) ** 2)
                ).astype(np.float32)
                weights[delta_e > 35.0] = 0.0

                res_clamped = np.clip(
                    res_b,
                    np.array([-18.0, -12.0, -12.0], dtype=np.float32),
                    np.array([18.0, 12.0, 12.0], dtype=np.float32),
                )
                res_map[b_ys, b_xs] = res_clamped * weights[:, None]
                w_map[b_ys, b_xs] = weights

        if float(w_map.max()) > 0.0:
            field = _solve_harmonic_field(res_map, w_map)
            work_lab[visible] = work_lab[visible] + field[visible] * float(strength)

    work_lab[:, :, 0] = np.clip(work_lab[:, :, 0], 0.0, 100.0)
    work_lab[:, :, 1] = np.clip(work_lab[:, :, 1], -127.0, 127.0)
    work_lab[:, :, 2] = np.clip(work_lab[:, :, 2], -127.0, 127.0)
    out_rgb = np.clip(cv2.cvtColor(work_lab, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)

    out = gen.copy()
    out[visible, :3] = np.round(out_rgb[visible]).astype(np.uint8)
    return out


def match_luminance_grain(
    original_rgba: np.ndarray,
    generated_rgba: np.ndarray,
    mask_alpha: np.ndarray,
    ring_px: int = 24,
    strength: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize quadrature-matched, spatially correlated L+chroma grain on visible pixels."""
    orig = load_rgba(original_rgba)
    gen = load_rgba(generated_rgba)
    if gen.shape[:2] != orig.shape[:2]:
        gen = exact_fit_rgba(gen, orig.shape[1], orig.shape[0])
    mask = load_mask(mask_alpha, target_size=(orig.shape[1], orig.shape[0]))

    if strength <= 0.0:
        return gen.copy()

    ring_ext = _exterior_ring_mask(mask, orig[:, :, 3], gen[:, :, 3], ring_px=ring_px)
    if int(np.count_nonzero(ring_ext)) < 16:
        return gen.copy()

    visible = gen[:, :, 3] > 0
    if not np.any(visible):
        return gen.copy()

    orig_f = orig[:, :, :3].astype(np.float32) / 255.0
    gen_f = gen[:, :, :3].astype(np.float32) / 255.0
    orig_lab = cv2.cvtColor(orig_f, cv2.COLOR_RGB2LAB)
    gen_lab = cv2.cvtColor(gen_f, cv2.COLOR_RGB2LAB)

    orig_hp = orig_lab - cv2.GaussianBlur(orig_lab, (0, 0), sigmaX=1.2)
    gen_hp = gen_lab - cv2.GaussianBlur(gen_lab, (0, 0), sigmaX=1.2)

    inside = mask > 0
    dist_in = cv2.distanceTransform(
        inside.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
    )
    ring_int = (
        inside
        & (dist_in >= 4.0)
        & (dist_in <= float(max(32, ring_px * 2)))
        & (gen[:, :, 3] > 200)
    )
    if int(np.count_nonzero(ring_int)) < 32:
        ring_int = inside & (gen[:, :, 3] > 200)

    # Measure lag-1 horizontal autocorrelation on exterior L noise to match demosaic texture.
    ol_hp = orig_hp[:, :, 0]
    pair_mask = ring_ext[:, 1:] & ring_ext[:, :-1]
    r1 = 0.0
    if int(np.count_nonzero(pair_mask)) >= 32:
        a = ol_hp[:, :-1][pair_mask]
        b = ol_hp[:, 1:][pair_mask]
        denom = float(np.std(a) * np.std(b))
        if denom > 1e-5:
            r1 = max(0.0, min(0.50, float(np.mean((a - a.mean()) * (b - b.mean())) / denom)))

    rng = np.random.default_rng(seed)
    out_lab = gen_lab.copy()
    caps = (5.5, 2.2, 2.2)

    for ch in range(3):
        o_vals = orig_hp[:, :, ch][ring_ext]
        orig_std = 1.4826 * float(np.median(np.abs(o_vals - np.median(o_vals))))
        if int(np.count_nonzero(ring_int)) >= 32:
            g_vals = gen_hp[:, :, ch][ring_int]
        else:
            g_vals = gen_hp[:, :, ch][ring_ext]
        gen_std = 1.4826 * float(np.median(np.abs(g_vals - np.median(g_vals))))

        var_diff = max(0.0, orig_std * orig_std - gen_std * gen_std)
        target_hp_std = min(float(np.sqrt(var_diff)) * float(strength), caps[ch])
        if target_hp_std < 0.03:
            continue

        # Band 1: fine sensor grain (sigma=1.2) matching lag-1 demosaic correlation.
        noise = rng.normal(loc=0.0, scale=1.0, size=gen_lab.shape[:2]).astype(np.float32)
        if r1 > 0.05:
            sig_c = 0.30 + 0.55 * (r1 / 0.50)
            noise = cv2.GaussianBlur(noise, (3, 3), sigmaX=sig_c)
        noise_hp = noise - cv2.GaussianBlur(noise, (0, 0), sigmaX=1.2)
        cur_hp_std = 1.4826 * float(np.median(np.abs(noise_hp - np.median(noise_hp))))
        if cur_hp_std > 1e-6:
            noise = noise * (target_hp_std / cur_hp_std)
        out_lab[visible, ch] = out_lab[visible, ch] + noise[visible]

    # Band 2: medium-fine photographic micro-texture (L channel only, 0 on clean CG/3D).
    orig_mid = cv2.GaussianBlur(orig_lab[:, :, 0], (0, 0), sigmaX=1.2) - cv2.GaussianBlur(
        orig_lab[:, :, 0], (0, 0), sigmaX=2.8
    )
    gen_mid = cv2.GaussianBlur(gen_lab[:, :, 0], (0, 0), sigmaX=1.2) - cv2.GaussianBlur(
        gen_lab[:, :, 0], (0, 0), sigmaX=2.8
    )
    o_mid_vals = orig_mid[ring_ext]
    orig_mid_std = 1.4826 * float(np.median(np.abs(o_mid_vals - np.median(o_mid_vals))))
    if int(np.count_nonzero(ring_int)) >= 32:
        g_mid_vals = gen_mid[ring_int]
    else:
        g_mid_vals = gen_mid[ring_ext]
    gen_mid_std = 1.4826 * float(np.median(np.abs(g_mid_vals - np.median(g_mid_vals))))
    mid_var_diff = max(0.0, orig_mid_std * orig_mid_std - gen_mid_std * gen_mid_std)
    target_mid_std = min(float(np.sqrt(mid_var_diff)) * float(strength), 2.8)
    if target_mid_std >= 0.05:
        mid_noise = rng.normal(loc=0.0, scale=1.0, size=gen_lab.shape[:2]).astype(np.float32)
        mid_bp = cv2.GaussianBlur(mid_noise, (0, 0), sigmaX=1.2) - cv2.GaussianBlur(
            mid_noise, (0, 0), sigmaX=2.8
        )
        cur_mid_std = 1.4826 * float(np.median(np.abs(mid_bp - np.median(mid_bp))))
        if cur_mid_std > 1e-6:
            mid_bp = mid_bp * (target_mid_std / cur_mid_std)
            out_lab[visible, 0] = out_lab[visible, 0] + mid_bp[visible]

    out_lab[:, :, 0] = np.clip(out_lab[:, :, 0], 0.0, 100.0)
    out_lab[:, :, 1] = np.clip(out_lab[:, :, 1], -127.0, 127.0)
    out_lab[:, :, 2] = np.clip(out_lab[:, :, 2], -127.0, 127.0)
    out_rgb = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)

    out = gen.copy()
    out[:, :, :3] = gen[:, :, :3]
    out[visible, :3] = np.round(out_rgb[visible]).astype(np.uint8)
    return out


def transfer_highfreq_micro_detail(
    original_rgba: ImageInput,
    generated_rgba: ImageInput,
    mask_alpha: ImageInput | None = None,
    sigma: float = 1.8,
    strength: float = 0.65,
    change_gate_delta_e: float = 22.0,
) -> np.ndarray:
    """Restore camera high-frequency L micro-texture (weave/pores) without pulling back folds.

    Transfers high-pass luminance detail strictly where low-frequency color/structure matches
    the original image and where the generated/upscaled image exhibits a local RMS detail deficit.
    """
    orig = load_rgba(original_rgba)
    gen = load_rgba(generated_rgba)
    if gen.shape[:2] != orig.shape[:2]:
        orig = exact_fit_rgba(orig, gen.shape[1], gen.shape[0])

    if strength <= 0.0:
        return gen.copy()

    apply_mask = (gen[:, :, 3] > 0) & (orig[:, :, 3] > 200)
    if mask_alpha is not None:
        m = load_mask(mask_alpha, target_size=(gen.shape[1], gen.shape[0]))
        apply_mask = apply_mask & (m > 0)
    if not np.any(apply_mask):
        return gen.copy()

    orig_lab = cv2.cvtColor(orig[:, :, :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    gen_lab = cv2.cvtColor(gen[:, :, :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

    orig_l = orig_lab[:, :, 0]
    gen_l = gen_lab[:, :, 0]
    hp_orig = orig_l - cv2.GaussianBlur(orig_l, (0, 0), sigmaX=float(sigma))
    hp_gen = gen_l - cv2.GaussianBlur(gen_l, (0, 0), sigmaX=float(sigma))

    # Gate out regions whose macro color/structure changed strongly (e.g., new ribbons/objects).
    orig_low = cv2.GaussianBlur(orig_lab, (0, 0), sigmaX=4.0)
    gen_low = cv2.GaussianBlur(gen_lab, (0, 0), sigmaX=4.0)
    delta_e = np.linalg.norm(orig_low - gen_low, axis=2)
    gate = np.exp(-0.5 * (delta_e / max(1.0, float(change_gate_delta_e))) ** 2).astype(np.float32)

    # Transfer only the local sharpness/texture deficit so already-sharp areas stay crisp.
    rms_orig = np.sqrt(
        np.maximum(0.0, cv2.GaussianBlur(hp_orig * hp_orig, (0, 0), sigmaX=4.0))
    )
    rms_gen = np.sqrt(
        np.maximum(0.0, cv2.GaussianBlur(hp_gen * hp_gen, (0, 0), sigmaX=4.0))
    )
    deficit = np.clip((rms_orig - rms_gen) / (rms_orig + 0.35), 0.0, 1.0)

    delta_l = np.clip(hp_orig * gate * deficit * float(strength), -4.0, 4.0)
    out_lab = gen_lab.copy()
    out_lab[apply_mask, 0] = np.clip(gen_l[apply_mask] + delta_l[apply_mask], 0.0, 100.0)

    out_rgb = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)
    out = gen.copy()
    out[apply_mask, :3] = np.round(out_rgb[apply_mask]).astype(np.uint8)
    return out


def enhance_upscaled_micro_acutance(
    img_rgba: ImageInput,
    mask_alpha: ImageInput | None = None,
    amount: float = 0.28,
    sigma: float = 1.1,
) -> np.ndarray:
    """Apply gentle halo-free L-channel micro-acutance to counteract upscale smoothing."""
    rgba = load_rgba(img_rgba)
    if amount <= 0.0:
        return rgba.copy()

    apply_mask = rgba[:, :, 3] > 0
    if mask_alpha is not None:
        m = load_mask(mask_alpha, target_size=(rgba.shape[1], rgba.shape[0]))
        apply_mask = apply_mask & (m > 0)
    if not np.any(apply_mask):
        return rgba.copy()

    lab = cv2.cvtColor(rgba[:, :, :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    detail = l_ch - cv2.GaussianBlur(l_ch, (0, 0), sigmaX=float(sigma))
    # Suppress strong contrast edges AND their blur tails so outlines stay halo-free.
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    local_edge = cv2.dilate(grad_mag, np.ones((5, 5), dtype=np.uint8))
    edge_suppress = np.exp(-0.5 * (local_edge / 22.0) ** 2).astype(np.float32)
    boost = np.clip(detail * float(amount) * edge_suppress, -3.0, 3.0)

    lab[apply_mask, 0] = np.clip(l_ch[apply_mask] + boost[apply_mask], 0.0, 100.0)
    out_rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)
    out = rgba.copy()
    out[apply_mask, :3] = np.round(out_rgb[apply_mask]).astype(np.uint8)
    return out


def multiband_laplacian_blend(
    orig_rgb: np.ndarray,
    gen_rgb: np.ndarray,
    mask_f32: np.ndarray,
    levels: int = 5,
) -> np.ndarray:
    """Burt & Adelson multi-band Laplacian pyramid blend in float32 RGB."""
    h, w = orig_rgb.shape[:2]
    max_levels = int(np.floor(np.log2(max(4, min(h, w))))) - 2
    n_levels = max(2, min(levels, max_levels))

    g_orig = [orig_rgb.astype(np.float32)]
    g_gen = [gen_rgb.astype(np.float32)]
    g_mask = [np.clip(mask_f32.astype(np.float32), 0.0, 1.0)]
    for _ in range(n_levels):
        g_orig.append(cv2.pyrDown(g_orig[-1]))
        g_gen.append(cv2.pyrDown(g_gen[-1]))
        g_mask.append(cv2.pyrDown(g_mask[-1]))

    l_orig: list[np.ndarray] = []
    l_gen: list[np.ndarray] = []
    for i in range(n_levels):
        th, tw = g_orig[i].shape[:2]
        l_orig.append(g_orig[i] - cv2.pyrUp(g_orig[i + 1], dstsize=(tw, th)))
        l_gen.append(g_gen[i] - cv2.pyrUp(g_gen[i + 1], dstsize=(tw, th)))
    l_orig.append(g_orig[-1])
    l_gen.append(g_gen[-1])

    l_blend = [
        l_gen[i] * g_mask[i][:, :, None] + l_orig[i] * (1.0 - g_mask[i][:, :, None])
        for i in range(n_levels + 1)
    ]
    cur = l_blend[-1]
    for i in range(n_levels - 1, -1, -1):
        th, tw = l_blend[i].shape[:2]
        cur = cv2.pyrUp(cur, dstsize=(tw, th)) + l_blend[i]
    return np.clip(np.round(cur), 0, 255).astype(np.uint8)


_NO_EXPAND_MODES = frozenset(
    {
        "create_asset",
        "text_to_image",
        "global_edit",
        "generative_expand",
    }
)


_LARGE_MASK_COVERAGE_THRESHOLD = 0.45


def compute_mask_coverage(mask_alpha: ImageInput) -> float:
    """Return fraction of non-zero mask pixels in `[0.0, 1.0]`."""
    mask = load_mask(mask_alpha)
    return float(np.count_nonzero(mask > 0)) / float(max(1, mask.size))


_INPLACE_RETOUCH_RE = re.compile(
    r"\b(?:"
    r"smooth|iron|steam|wrinkle\w*|crease\w*|crumpled|"
    r"flyaway\w*|frizzy|groom|tidy|stray\s+hair\w*|"
    r"highlight\w*|gloss\w*|sheen|"
    r"ribbon\w*|bow\w*|"
    r"guide\s+line\w*|sketch\s+stroke\w*|painted\s+line\w*|along\s+the\s+[\w\s]{0,20}line\w*|"
    r"recolor|change\s+color|brighten|darken|enhance|upgrade"
    r")\b|làm\s*mịn|tóc\s*con|ruy\s*băng|đường\s*line",
    re.IGNORECASE,
)

_OBJECT_REMOVAL_LEAD_RE = re.compile(
    r"^(?:completely\s+|cleanly\s+|seamlessly\s+)?(?:remove|erase|delete|clear|eliminate|xóa|xoa)\b",
    re.IGNORECASE,
)

_OBJECT_REMOVAL_PHRASE_RE = re.compile(
    r"\b(?:remove|erase|delete)\s+(?:the\s+|all\s+|this\s+|any\s+|unwanted\s+)?"
    r"(?:object|person|people|pole|post|lamp|sign|wire|cable|trash|clutter|background|bystander|text|watermark)\b",
    re.IGNORECASE,
)


_EXPAND_INTENT_RE = re.compile(
    r"\b(?:"
    r"outpaint\w*|"
    r"(?:extend|expand)(?:\s+and\s+(?:outpaint|expand|extend))?\s+(?:the\s+|this\s+)?"
    r"(?:scene|image|photo\w*|picture|canvas|frame|background|border\w*|edges?)|"
    r"beyond\s+the\s+(?:original\s+)?(?:image|photo\w*|canvas|frame)\s+border\w*"
    r")\b|mở\s*rộng\s*(?:bức\s*hình|hình|ảnh|khung\s*hình|nền)",
    re.IGNORECASE,
)


def is_expand_intent(prompt: str) -> bool:
    """Return True when the prompt asks to outpaint/extend the image beyond its borders."""
    if not prompt or not prompt.strip():
        return False
    return bool(_EXPAND_INTENT_RE.search(prompt))


_BACKGROUND_CLEANUP_RE = re.compile(
    r"\b(?:"
    r"background\s+clutter|"
    r"clean(?:\s+up)?\s+(?:the\s+|all\s+)?background|"
    r"authentic\s+background|"
    r"continuous\s+(?:authentic\s+)?background|"
    r"light\s+stands?|"
    r"softbox(?:es)?|"
    r"studio\s+gear|"
    r"unrelated\s+bystanders?"
    r")\b|dọn\s+(?:sạch\s+)?(?:lại\s+)?(?:background|nền)",
    re.IGNORECASE,
)


def is_background_cleanup_intent(prompt: str) -> bool:
    """Return True when the prompt cleans clutter from the existing background in place."""
    if not prompt or not prompt.strip():
        return False
    return bool(_BACKGROUND_CLEANUP_RE.search(prompt))


def is_inplace_retouch_intent(prompt: str) -> bool:
    """Return True when the prompt modifies visible subject/clothing/hair/line details in place."""
    if not prompt or not prompt.strip():
        return False
    return bool(_INPLACE_RETOUCH_RE.search(prompt))


def is_object_removal_prompt(prompt: str) -> bool:
    """Return True when the prompt requests deleting/removing an object rather than retouching."""
    if is_remove_intent(prompt):
        return True
    if is_inplace_retouch_intent(prompt):
        return False
    text = prompt.strip()
    return bool(_OBJECT_REMOVAL_LEAD_RE.search(text) or _OBJECT_REMOVAL_PHRASE_RE.search(text))


def resolve_mask_context_mode(
    requested_mode: str | None,
    mask_coverage: float,
    prompt: str,
    mode: str = "generative_fill",
    is_inverted_bg: bool = False,
) -> Literal["preserve_scene", "gray_hole"]:
    """Resolve whether `<image1>` should keep the original scene or mask with a gray hole."""
    norm = (requested_mode or "auto").strip().lower()
    if norm == "preserve_scene":
        return "preserve_scene"
    if norm == "gray_hole":
        return "gray_hole"
    if is_expand_intent(prompt):
        return "gray_hole"
    if is_inplace_retouch_intent(prompt) or is_background_cleanup_intent(prompt):
        return "preserve_scene"
    if mode == "generative_expand":
        return "gray_hole"
    if is_inverted_bg:
        return "preserve_scene"
    if is_object_removal_prompt(prompt):
        if is_remove_intent(prompt) or float(mask_coverage) < 0.70:
            return "gray_hole"
        return "preserve_scene"
    if float(mask_coverage) >= _LARGE_MASK_COVERAGE_THRESHOLD:
        return "preserve_scene"
    return "gray_hole"


def resolve_mask_expand_px(
    mask_alpha: ImageInput,
    requested_expand_px: int | None = None,
    *,
    mode: str = "generative_fill",
    lock_original_alpha: bool = False,
) -> int:
    """Resolve safe outward mask expansion radius in pixels.

    - Returns `0` for non-inpaint/expand/asset modes or when `lock_original_alpha=True`.
    - Returns `0` on Auto when mask covers `>= 45%` of crop (protects unmasked regions).
    - `requested_expand_px == 0` forces exact original mask (`0 px`).
    - `None` or `< 0` computes `clamp(round(0.01 * min(sel_w, sel_h)), 2, 6)`.
    - Always caps to `max(0, max_ext - 12)` so Delta-LAB color calibration retains
      at least 12 px of untouched exterior pixels inside the crop.
    """
    if lock_original_alpha or mode in _NO_EXPAND_MODES:
        return 0
    if requested_expand_px is not None and int(requested_expand_px) == 0:
        return 0

    mask = load_mask(mask_alpha)
    inside = mask > 0
    outside = ~inside
    if not np.any(inside) or not np.any(outside):
        return 0

    coverage = float(np.count_nonzero(inside)) / float(max(1, mask.size))
    if (
        (requested_expand_px is None or int(requested_expand_px) < 0)
        and coverage >= _LARGE_MASK_COVERAGE_THRESHOLD
    ):
        return 0

    dist_outside = cv2.distanceTransform(
        outside.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
    )
    max_ext = int(np.floor(float(dist_outside.max())))
    safe_cap = max(0, max_ext - 12)
    if safe_cap <= 0:
        return 0

    if requested_expand_px is None or int(requested_expand_px) < 0:
        ys, xs = np.where(inside)
        sel_w = int(xs.max() - xs.min() + 1)
        sel_h = int(ys.max() - ys.min() + 1)
        raw_px = max(2, min(6, int(round(0.01 * float(min(sel_w, sel_h))))))
    else:
        raw_px = max(0, min(64, int(requested_expand_px)))

    return int(min(raw_px, safe_cap))


def resolve_inference_expand_px(
    mask_alpha: ImageInput,
    composite_expand_px: int,
    target_w: int,
    target_h: int,
    *,
    mode: str = "generative_fill",
    lock_original_alpha: bool = False,
    requested_expand_px: int | None = None,
) -> int:
    """Compute zipper-guard outward expansion for model inference conditioning.

    Pushes the diffusion RePaint / ViT patch boundary at least one full 16 px
    patch outside the user's selection in render space so any latent boundary
    zipper falls outside the final compositing mask and is cleanly discarded.
    Guards large masks (`>= 45%` coverage) on Auto and caps expansion at `48 px`.
    """
    if lock_original_alpha or mode in _NO_EXPAND_MODES:
        return 0
    if requested_expand_px is not None and int(requested_expand_px) == 0:
        return 0

    mask = load_mask(mask_alpha)
    inside = mask > 0
    outside = ~inside
    if not np.any(inside) or not np.any(outside):
        return 0

    coverage = float(np.count_nonzero(inside)) / float(max(1, mask.size))
    if (
        (requested_expand_px is None or int(requested_expand_px) < 0)
        and coverage >= _LARGE_MASK_COVERAGE_THRESHOLD
    ):
        return 0

    dist_outside = cv2.distanceTransform(
        outside.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
    )
    safe_cap = max(0, int(np.floor(float(dist_outside.max()))) - 16)
    if safe_cap <= 0:
        return 0

    scale = max(
        mask.shape[1] / float(max(1, int(target_w))),
        mask.shape[0] / float(max(1, int(target_h))),
    )
    desired = min(48, max(int(composite_expand_px) + 12, int(round(16.0 * scale))))
    return int(min(desired, safe_cap))


def detect_disjoint_mask_islands(
    mask_alpha: ImageInput,
    padding_ratio: float = 0.35,
    max_render_dim: int = 2048,
    min_component_pixels: int = 64,
    max_combined_area_ratio: float = 0.45,
) -> list[tuple[int, int, int, int]] | None:
    """Detect disjoint mask islands that can each render natively without upscaling.

    Returns a sorted list of `(x1, y1, x2, y2)` padded crop boxes when `>= 2` merged
    islands cover less than `max_combined_area_ratio` of the crop and each fits within
    `max_render_dim`; otherwise returns `None`.
    """
    mask = load_mask(mask_alpha)
    h, w = mask.shape[:2]
    full_area = float(max(1, w * h))
    binary = (mask > 0).astype(np.uint8)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    raw_boxes: list[tuple[int, int, int, int]] = []
    min_crop_w = min(512, w)
    min_crop_h = min(512, h)

    for label in range(1, int(num_labels)):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < int(min_component_pixels):
            continue
        lx = int(stats[label, cv2.CC_STAT_LEFT])
        ly = int(stats[label, cv2.CC_STAT_TOP])
        lw = int(stats[label, cv2.CC_STAT_WIDTH])
        lh = int(stats[label, cv2.CC_STAT_HEIGHT])
        pad_x = int(round(lw * float(padding_ratio)))
        pad_y = int(round(lh * float(padding_ratio)))
        x1 = max(0, lx - pad_x)
        y1 = max(0, ly - pad_y)
        x2 = min(w, lx + lw + pad_x)
        y2 = min(h, ly + lh + pad_y)

        if (x2 - x1) < min_crop_w:
            cx = (x1 + x2) // 2
            x1 = max(0, min(w - min_crop_w, cx - min_crop_w // 2))
            x2 = x1 + min_crop_w
        if (y2 - y1) < min_crop_h:
            cy = (y1 + y2) // 2
            y1 = max(0, min(h - min_crop_h, cy - min_crop_h // 2))
            y2 = y1 + min_crop_h
        raw_boxes.append((x1, y1, x2, y2))

    if len(raw_boxes) < 2:
        return None

    # Iteratively merge overlapping or touching padded bounding boxes.
    boxes = list(raw_boxes)
    merged_any = True
    while merged_any:
        merged_any = False
        next_boxes: list[tuple[int, int, int, int]] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            ax1, ay1, ax2, ay2 = boxes[i]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = boxes[j]
                if ax1 <= bx2 and bx1 <= ax2 and ay1 <= by2 and by1 <= ay2:
                    ax1 = min(ax1, bx1)
                    ay1 = min(ay1, by1)
                    ax2 = max(ax2, bx2)
                    ay2 = max(ay2, by2)
                    used[j] = True
                    merged_any = True
            next_boxes.append((ax1, ay1, ax2, ay2))
        boxes = next_boxes

    if len(boxes) < 2:
        return None

    combined_area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes)
    if float(combined_area) >= float(max_combined_area_ratio) * full_area:
        return None
    if any(max(x2 - x1, y2 - y1) > int(max_render_dim) for x1, y1, x2, y2 in boxes):
        return None

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def _axis_spans(length: int, tile_len: int, overlap: int) -> list[tuple[int, int]]:
    """Compute evenly stepped 1D tile spans anchored cleanly at both edges."""
    if length <= tile_len:
        return [(0, length)]
    stride = max(64, int(tile_len) - int(overlap))
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos + tile_len < length:
        spans.append((pos, pos + tile_len))
        pos += stride
    last = (length - tile_len, length)
    if not spans or spans[-1] != last:
        spans.append(last)
    return spans


def compute_tile_grid(
    width: int,
    height: int,
    mask_alpha: ImageInput | None = None,
    tile_size: int = 1024,
    overlap: int = 192,
) -> list[tuple[int, int, int, int]]:
    """Generate overlapping tile rectangles, skipping tiles with no mask pixels."""
    w = max(1, int(width))
    h = max(1, int(height))
    ts = max(128, int(tile_size))
    ov = max(0, min(ts // 2, int(overlap)))

    xs = _axis_spans(w, ts, ov)
    ys = _axis_spans(h, ts, ov)

    mask = None
    if mask_alpha is not None:
        mask = load_mask(mask_alpha, target_size=(w, h))

    tiles: list[tuple[int, int, int, int]] = []
    for y1, y2 in ys:
        for x1, x2 in xs:
            if mask is not None and not np.any(mask[y1:y2, x1:x2] > 0):
                continue
            tiles.append((x1, y1, x2, y2))
    return tiles


def anchor_tile_lowfreq_lab(
    tile_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    sigma: float = 40.0,
) -> np.ndarray:
    """Subtract low-frequency CIE LAB drift of `tile_rgb` relative to `ref_rgb`."""
    t_lab = cv2.cvtColor(tile_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    r_lab = cv2.cvtColor(ref_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    diff_low = cv2.GaussianBlur(t_lab - r_lab, (0, 0), sigmaX=float(sigma))
    out_lab = t_lab - diff_low
    out_lab[:, :, 0] = np.clip(out_lab[:, :, 0], 0.0, 100.0)
    out_lab[:, :, 1] = np.clip(out_lab[:, :, 1], -127.0, 127.0)
    out_lab[:, :, 2] = np.clip(out_lab[:, :, 2], -127.0, 127.0)
    out_rgb = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)
    return np.round(out_rgb).astype(np.uint8)


def _cosine_ramp_1d(length: int, fade_start: bool, fade_end: bool, overlap: int) -> np.ndarray:
    """Build a 1D cosine-tapered blend window keeping outer canvas borders at 1.0."""
    w = np.ones(length, dtype=np.float64)
    n = min(max(0, int(overlap)), max(0, length // 2))
    if n <= 0:
        return w
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n, dtype=np.float64) + 0.5) / float(n))
    if fade_start:
        w[:n] *= ramp
    if fade_end:
        w[-n:] *= ramp[::-1]
    return np.clip(w, 1e-4, 1.0)


def stitch_refined_tiles(
    base_rgba: ImageInput,
    tiles_and_boxes: list[tuple[tuple[int, int, int, int], ImageInput]],
    overlap: int = 192,
    lab_anchor_sigma: float = 40.0,
) -> np.ndarray:
    """Stitch refined tiles seamlessly onto `base_rgba` using LAB anchoring + cosine blending."""
    base = load_rgba(base_rgba)
    if not tiles_and_boxes:
        return base.copy()

    h, w = base.shape[:2]
    acc_rgb = np.zeros((h, w, 3), dtype=np.float32)
    acc_w = np.zeros((h, w), dtype=np.float32)

    for box, tile_src in tiles_and_boxes:
        x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        tw = x2 - x1
        th = y2 - y1
        if tw <= 0 or th <= 0:
            continue
        tile_rgba = exact_fit_rgba(load_rgba(tile_src), tw, th)
        if float(lab_anchor_sigma) > 0.0:
            tile_rgb = anchor_tile_lowfreq_lab(
                tile_rgba[:, :, :3], base[y1:y2, x1:x2, :3], sigma=float(lab_anchor_sigma)
            )
        else:
            tile_rgb = tile_rgba[:, :, :3]

        wx = _cosine_ramp_1d(tw, x1 > 0, x2 < w, overlap)
        wy = _cosine_ramp_1d(th, y1 > 0, y2 < h, overlap)
        w2d = (wy[:, None] * wx[None, :]).astype(np.float32, copy=False)
        acc_rgb[y1:y2, x1:x2] += tile_rgb.astype(np.float32, copy=False) * w2d[:, :, None]
        acc_w[y1:y2, x1:x2] += w2d

    out = base.copy()
    valid = acc_w > 0.0
    out[valid, :3] = np.clip(
        np.round(acc_rgb[valid] / acc_w[valid, None]), 0.0, 255.0
    ).astype(np.uint8)
    return out


def dilate_mask_outward(mask_alpha: ImageInput, expand_px: int) -> np.ndarray:
    """Dilate a mask outward by `expand_px` using an elliptical structuring element."""
    mask = load_mask(mask_alpha)
    radius = int(expand_px)
    if radius <= 0:
        return mask.copy()
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return np.ascontiguousarray(cv2.dilate(mask, kernel, iterations=1))


def compute_inward_feather_mask(mask_alpha: np.ndarray, feather_px: int = 4) -> np.ndarray:
    """Compute a strict inward-only float32 feather mask in `[0.0, 1.0]`.

    Mathematically guarantees `0.0` everywhere `mask_alpha == 0` (0-pixel exterior bleed).
    Soft alpha values in the input mask are preserved multiplicatively inside the selection.
    """
    mask = load_mask(mask_alpha)
    inside = mask > 0
    if not np.any(inside):
        return np.zeros(mask.shape, dtype=np.float32)

    base = mask.astype(np.float32) / 255.0
    if feather_px <= 0:
        return np.where(inside, base, 0.0).astype(np.float32)

    dist = cv2.distanceTransform(
        inside.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
    )
    ramp = np.clip(dist / float(feather_px), 0.0, 1.0)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    inward = np.where(inside, base * ramp, 0.0).astype(np.float32)
    return inward


def compute_outward_transition_mask(
    original_mask: ImageInput,
    expand_px: int,
    feather_px: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(effective_mask_u8, transition_alpha_f32)` for seamless edge blending.

    When `expand_px <= 0`, delegates strictly to `compute_inward_feather_mask` (0-px
    exterior bleed). When `expand_px > 0`, dilates the mask outward by an elliptical
    radius and applies a C1 smoothstep ramp across the outward halo while keeping the
    original user selection solid.
    """
    orig = load_mask(original_mask)
    radius = int(expand_px)
    if radius <= 0:
        return orig.copy(), compute_inward_feather_mask(orig, feather_px=feather_px)

    eff = dilate_mask_outward(orig, radius)
    orig_inside = orig > 0
    exp_inside = eff > 0
    if not np.any(exp_inside):
        return eff, np.zeros(orig.shape, dtype=np.float32)

    dist_in = cv2.distanceTransform(
        exp_inside.astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5
    )
    t = np.clip(dist_in / float(radius), 0.0, 1.0)
    halo = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    orig_f = orig.astype(np.float32) / 255.0

    transition = np.where(
        orig_inside,
        np.maximum(orig_f, halo),
        np.where(exp_inside, halo, 0.0),
    ).astype(np.float32)
    return eff, transition


def composite_zero_bleed(
    original_rgba: ImageInput,
    generated_rgba: ImageInput,
    mask_alpha: ImageInput,
    crop_w: int | None = None,
    crop_h: int | None = None,
    feather_px: int = 4,
    edge_blend: bool = True,
    ring_px: int = 12,
    color_match_strength: float = 1.0,
    grain_match: bool = False,
    grain_strength: float = 1.0,
    lock_original_alpha: bool = False,
    seed: int = 0,
    mask_expand_px: int = 0,
    smooth_edge: bool = True,
    skip_inverted_bg: bool = True,
) -> np.ndarray:
    """Run the 5-layer RGBA composite pipeline returning exact `(crop_h, crop_w, 4)`.

    Layers:
    1. Exact integer size fit to `(crop_w, crop_h)` (defaults to original crop dimensions).
    2. Exterior-ring / Hermite / same-pixel halo Delta-LAB color calibration.
    3. Optional quadrature-matched spatially correlated L+chroma grain matching.
    4. Detail-preserving C1 smoothstep transition (`smooth_edge=True`) or crisp 1 px
       anti-aliased exact mask edge (`smooth_edge=False`).
    5. Alpha-safe combination strictly zeroed outside `effective_mask`.
    """
    orig = load_rgba(original_rgba)
    target_w = orig.shape[1] if crop_w is None else int(crop_w)
    target_h = orig.shape[0] if crop_h is None else int(crop_h)

    orig_fit = exact_fit_rgba(orig, target_w, target_h)
    gen_fit = exact_fit_rgba(load_rgba(generated_rgba), target_w, target_h)
    mask_fit = load_mask(mask_alpha, target_size=(target_w, target_h))

    if smooth_edge:
        eff_expand_px = int(mask_expand_px)
        eff_feather_px = int(feather_px)
    else:
        eff_expand_px = 0
        eff_feather_px = min(1, int(feather_px))

    eff_mask, transition_mask = compute_outward_transition_mask(
        mask_fit, expand_px=eff_expand_px, feather_px=eff_feather_px
    )

    working = gen_fit
    if edge_blend and color_match_strength > 0.0:
        working = calibrate_delta_lab(
            orig_fit,
            working,
            eff_mask,
            ring_px=ring_px,
            strength=color_match_strength,
            orig_mask=mask_fit,
            skip_inverted_bg=skip_inverted_bg,
        )

    if grain_match and grain_strength > 0.0:
        working = match_luminance_grain(
            orig_fit,
            working,
            eff_mask,
            ring_px=ring_px,
            strength=grain_strength,
            seed=seed,
        )

    ai_alpha = working[:, :, 3].astype(np.float32) / 255.0
    combined_alpha = ai_alpha * transition_mask

    if lock_original_alpha:
        orig_alpha = orig_fit[:, :, 3].astype(np.float32) / 255.0
        combined_alpha = combined_alpha * orig_alpha

    # Guarantee strictly zero alpha (and zero residual RGB bleed) outside effective mask.
    final_alpha_u8 = np.clip(np.round(combined_alpha * 255.0), 0, 255).astype(np.uint8)
    final_alpha_u8[eff_mask == 0] = 0

    out = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    visible = final_alpha_u8 > 0
    out[visible, :3] = working[visible, :3]
    out[:, :, 3] = final_alpha_u8
    return out


_REMOVE_COMMANDS = frozenset(
    {
        "remove",
        "delete",
        "erase",
        "clean",
        "clear",
        "remove object",
        "erase object",
        "delete object",
        "xoa",
        "xóa",
        "xoa vat the",
        "xóa vật thể",
        "xoa bo",
        "xóa bỏ",
    }
)


def is_remove_intent(prompt: str) -> bool:
    """Return True when the prompt is empty or asks purely to remove/erase the masked object."""
    normalized = " ".join(prompt.strip().lower().strip(".,!?;:").split())
    return (not normalized) or (normalized in _REMOVE_COMMANDS)


def prepare_inpaint_mask_and_init(
    local_crop_path: Path | str,
    local_mask_path: Path | str,
    target_w: int,
    target_h: int,
    out_dir: Path | str,
    prefix: str = "render",
    mask_expand_px: int = 0,
    soft_ref_edge_sigma: float = 0.0,
) -> tuple[Path, Path, Path]:
    """Prepare size-matched RGBA init, 8-bit `L` mask, and gray-hole reference image.

    Returns `(init_path, mask_path, masked_ref_path)`:
    - `init_path`: exact-fit 32-bit RGBA crop for latent RePaint (`-i`).
    - `mask_path`: exact-fit 8-bit grayscale mask (`255` = edit, `0` = keep) (`--mask`).
    - `masked_ref_path`: exact-fit 32-bit RGBA crop with the masked region smoothly
      replaced by solid neutral gray `(128, 128, 128, 255)` for `-r <image1>` so
      Qwen-Image-2.1 cannot self-attention copy the original unwanted object.

    When `mask_expand_px > 0`, the mask is dilated outward at native crop resolution
    before resizing. When `soft_ref_edge_sigma > 0`, the gray-hole reference edge is
    softened gently (while `--mask` remains crisp) to suppress ViT Gibbs ringing.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    init_src = load_rgba(local_crop_path)
    init_rgba = exact_fit_rgba(init_src, target_w, target_h)
    init_path = out / f"{prefix}_init.png"
    save_rgba(init_rgba, init_path)

    if int(mask_expand_px) > 0:
        mask_native = load_mask(
            local_mask_path, target_size=(init_src.shape[1], init_src.shape[0])
        )
        mask_native = dilate_mask_outward(mask_native, int(mask_expand_px))
        mask_l = load_mask(mask_native, target_size=(target_w, target_h))
    else:
        mask_l = load_mask(local_mask_path, target_size=(target_w, target_h))
    mask_path = out / f"{prefix}_mask_l.png"
    Image.fromarray(mask_l, mode="L").save(mask_path, format="PNG")

    if float(soft_ref_edge_sigma) > 0.0:
        blend_2d = np.clip(
            cv2.GaussianBlur(
                mask_l.astype(np.float32) / 255.0,
                (0, 0),
                sigmaX=float(soft_ref_edge_sigma),
            ),
            0.0,
            1.0,
        )
    else:
        blend_2d = mask_l.astype(np.float32) / 255.0
    blend = blend_2d[:, :, None]
    gray_rgb = np.full((target_h, target_w, 3), 128.0, dtype=np.float32)
    orig_rgb = init_rgba[:, :, :3].astype(np.float32)
    orig_alpha = init_rgba[:, :, 3].astype(np.float32)

    masked_ref_rgba = init_rgba.copy()
    masked_ref_rgba[:, :, :3] = np.clip(
        np.round(orig_rgb * (1.0 - blend) + gray_rgb * blend), 0, 255
    ).astype(np.uint8)
    masked_ref_rgba[:, :, 3] = np.clip(
        np.round(orig_alpha * (1.0 - blend_2d) + 255.0 * blend_2d), 0, 255
    ).astype(np.uint8)
    if float(soft_ref_edge_sigma) <= 0.0:
        # Guarantee completely unchanged pixels outside mask_l == 0 when crisp ref edge requested.
        untouched = mask_l == 0
        masked_ref_rgba[untouched] = init_rgba[untouched]

    masked_ref_path = out / f"{prefix}_ref_masked.png"
    save_rgba(masked_ref_rgba, masked_ref_path)
    return init_path, mask_path, masked_ref_path


def prepare_inpaint_mask_and_init_1to1(
    local_crop_path: Path | str,
    local_mask_path: Path | str,
    target_w: int,
    target_h: int,
    out_dir: Path | str,
    prefix: str = "render",
    mask_expand_px: int = 0,
    soft_ref_edge_sigma: float = 0.0,
) -> tuple[Path, Path, Path, tuple[int, int, int, int]]:
    """Prepare 1:1 zero-resample init, `L` mask (0 in border), and gray-hole ref padded to target."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    init_src = load_rgba(local_crop_path)
    src_h, src_w = init_src.shape[:2]
    init_rgba, pad_box = pad_native_1to1_rgba(init_src, target_w, target_h)
    pad_left, pad_top, _, _ = pad_box
    pad_right = target_w - src_w - pad_left
    pad_bottom = target_h - src_h - pad_top

    init_path = out / f"{prefix}_init.png"
    save_rgba(init_rgba, init_path)

    mask_native = load_mask(local_mask_path, target_size=(src_w, src_h))
    if int(mask_expand_px) > 0:
        mask_native = dilate_mask_outward(mask_native, int(mask_expand_px))
    if pad_left == 0 and pad_right == 0 and pad_top == 0 and pad_bottom == 0:
        mask_l = mask_native
    else:
        mask_l = cv2.copyMakeBorder(
            mask_native,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=0,
        )
    mask_path = out / f"{prefix}_mask_l.png"
    Image.fromarray(mask_l, mode="L").save(mask_path, format="PNG")

    if float(soft_ref_edge_sigma) > 0.0:
        blend_2d = np.clip(
            cv2.GaussianBlur(
                mask_l.astype(np.float32) / 255.0,
                (0, 0),
                sigmaX=float(soft_ref_edge_sigma),
            ),
            0.0,
            1.0,
        )
    else:
        blend_2d = mask_l.astype(np.float32) / 255.0
    blend = blend_2d[:, :, None]
    gray_rgb = np.full((target_h, target_w, 3), 128.0, dtype=np.float32)
    orig_rgb = init_rgba[:, :, :3].astype(np.float32)
    orig_alpha = init_rgba[:, :, 3].astype(np.float32)

    masked_ref_rgba = init_rgba.copy()
    masked_ref_rgba[:, :, :3] = np.clip(
        np.round(orig_rgb * (1.0 - blend) + gray_rgb * blend), 0, 255
    ).astype(np.uint8)
    masked_ref_rgba[:, :, 3] = np.clip(
        np.round(orig_alpha * (1.0 - blend_2d) + 255.0 * blend_2d), 0, 255
    ).astype(np.uint8)
    if float(soft_ref_edge_sigma) <= 0.0:
        untouched = mask_l == 0
        masked_ref_rgba[untouched] = init_rgba[untouched]

    masked_ref_path = out / f"{prefix}_ref_masked.png"
    save_rgba(masked_ref_rgba, masked_ref_path)
    return init_path, mask_path, masked_ref_path, pad_box


_NEGATIVE_BLOCK_RE = re.compile(
    r"(?:\r?\n|\s|^)(?:负面要求|负面提示词|反向提示词|negative\s*prompts?|negative\s*requirements?)\s*[:：].*$",
    re.IGNORECASE | re.DOTALL,
)

_REF_ALIAS_RE = re.compile(
    r"(?<!\w)(?:@ref(\d+)\b|\[ref(\d+)\])",
    re.IGNORECASE,
)

_REF_ROLE_TEMPLATES: dict[str, str] = {
    "object": "Place or match the exact object, shape, and surface details from user reference <image{idx}> inside {target}.",
    "outfit": "Transfer the clothing design, silhouette, fabric pattern, and colors from user reference <image{idx}> onto the subject inside {target}.",
    "face": "Preserve the exact facial features, expression proportions, and identity from user reference <image{idx}> inside {target}.",
    "hair": "Match the hairstyle, flow, length, and color from user reference <image{idx}> inside {target}.",
    "style": "Match the color palette, lighting mood, and rendering style of user reference <image{idx}>.",
    "texture": "Apply the surface material, weave, and micro-texture from user reference <image{idx}> inside {target}.",
    "background": "Draw the background environment, perspective, and mood from user reference <image{idx}> inside {target}.",
}


def prepare_reference_image(
    src_path: Path | str,
    out_path: Path | str,
    max_side: int = 1024,
) -> Path:
    """Normalize EXIF orientation, preserve meaningful alpha, and downscale a reference PNG."""
    src = Path(src_path)
    out = Path(out_path)
    limit = max(64, int(max_side))

    with Image.open(src) as opened:
        img = ImageOps.exif_transpose(opened)
        has_alpha_channel = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
        keep_rgba = False
        if has_alpha_channel:
            rgba = img.convert("RGBA")
            alpha_extrema = rgba.getchannel("A").getextrema()
            if alpha_extrema[0] < 255:
                keep_rgba = True
                img = rgba
            else:
                img = rgba.convert("RGB")
        else:
            img = img.convert("RGB")

        w, h = img.size
        longest = max(w, h)
        if longest > limit:
            scale = float(limit) / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)

        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="PNG")
    return out


def resolve_ref_aliases(prompt: str, first_ref_index: int, ref_count: int) -> str:
    """Replace `@refN` / `[refN]` tokens with 1-based `<imageK>` slots when in range."""
    if not prompt or ref_count <= 0:
        return prompt

    def _replace(match: re.Match[str]) -> str:
        raw_num = match.group(1) or match.group(2)
        if raw_num is None:
            return match.group(0)
        idx = int(raw_num)
        if 1 <= idx <= ref_count:
            return f"<image{first_ref_index + idx - 1}>"
        return match.group(0)

    return _REF_ALIAS_RE.sub(_replace, prompt)


def _format_extra_ref_instructions(
    first_idx: int,
    extra_ref_count: int,
    extra_ref_roles: Sequence[str] | None,
    base_prompt: str,
    target_phrase: str,
) -> str:
    """Build concise, role-aware instructions for user-supplied reference images."""
    if extra_ref_count <= 0:
        return ""

    roles: list[str] = []
    for i in range(extra_ref_count):
        raw_role = (
            str(extra_ref_roles[i]).strip().lower()
            if extra_ref_roles is not None and i < len(extra_ref_roles)
            else "auto"
        )
        roles.append(raw_role if raw_role in _REF_ROLE_TEMPLATES else "auto")

    last_idx = first_idx + extra_ref_count - 1
    all_auto = all(role == "auto" for role in roles)
    any_mentioned = any(
        f"<image{first_idx + i}>" in base_prompt for i in range(extra_ref_count)
    )

    if all_auto and not any_mentioned:
        if extra_ref_count == 1:
            return f"Incorporate visual details from <image{first_idx}> naturally inside {target_phrase}."
        return (
            f"Incorporate visual details from <image{first_idx}> through "
            f"<image{last_idx}> naturally inside {target_phrase}."
        )

    clauses: list[str] = []
    for i, role in enumerate(roles):
        img_idx = first_idx + i
        tag = f"<image{img_idx}>"
        if role == "auto":
            if tag in base_prompt:
                continue
            clauses.append(
                f"Incorporate visual details from user reference {tag} naturally inside {target_phrase}."
            )
        else:
            template = _REF_ROLE_TEMPLATES[role]
            clauses.append(template.format(idx=img_idx, target=target_phrase))
    return " ".join(clauses)


def strip_negative_prompt_block(prompt: str) -> str:
    """Strip trailing negative-prompt blocks that backfire at `cfg=1.0` Turbo sampling."""
    raw = prompt.strip()
    if not raw:
        return raw
    cleaned = _NEGATIVE_BLOCK_RE.sub("", raw).strip()
    return cleaned if cleaned else raw


def wrap_prompt_with_context(
    prompt: str,
    spatial_hint: str = "",
    preserve_rgba: bool = False,
    rgba_prefix: str = "",
    rgba_suffix: str = "",
    mode: str = "generative_fill",
    has_mask_ref: bool = False,
    has_masked_hole_ref: bool = False,
    has_scene_preserve_mask: bool = False,
    has_overview_ref: bool = False,
    extra_ref_count: int = 0,
    extra_ref_roles: Sequence[str] | None = None,
    native_prompt_boost: bool = True,
) -> str:
    """Build a Qwen-Image-2.1-Turbo Work-Order prompt with `<image1>`/`<image2>` roles and RGBA framing."""
    base = prompt.strip()
    if native_prompt_boost and base:
        base = strip_negative_prompt_block(base)
    first_ref_idx = (
        1
        if mode in ("create_asset", "text_to_image")
        else (3 if has_overview_ref else 2)
    )
    if extra_ref_count > 0 and base:
        base = resolve_ref_aliases(base, first_ref_idx, extra_ref_count)

    def _overview_clause() -> str:
        hint_clause = f" (target region is {spatial_hint})" if spatial_hint else ""
        if extra_ref_count > 0:
            return (
                "Use <image2> strictly as global scene lighting, palette, and "
                f"environment context of the original photo{hint_clause}; <image2> is "
                "NOT a user reference input, so do not copy subjects or objects from <image2>."
            )
        return (
            "Use <image2> strictly to understand overall scene lighting, palette, and "
            f"environment context{hint_clause}; do not copy unrelated people or foreground "
            "subjects from <image2>."
        )

    has_explicit_roles = bool(
        extra_ref_roles
        and any(str(r).strip().lower() in _REF_ROLE_TEMPLATES for r in extra_ref_roles[:extra_ref_count])
    )
    use_hole_ref = bool(has_masked_hole_ref or has_mask_ref)
    parts: list[str] = []

    if mode == "create_asset":
        any_ref_tag_in_base = any(
            f"<image{first_ref_idx + i}>" in base for i in range(extra_ref_count)
        )
        if extra_ref_count == 1 and not has_explicit_roles and not any_ref_tag_in_base:
            if native_prompt_boost:
                parts.append(
                    f"Using <image1> as reference, {base}. Preserve key subject identity and "
                    "visual fidelity, centered cleanly with crisp edges and balanced studio lighting."
                    if base
                    else "Using <image1> as reference, extract the main subject cleanly with crisp edges and balanced studio lighting."
                )
            else:
                parts.append(
                    f"Using <image1> as reference, {base}"
                    if base
                    else "Using <image1> as reference."
                )
        elif extra_ref_count > 1 and not has_explicit_roles and not any_ref_tag_in_base:
            if native_prompt_boost:
                parts.append(
                    f"Using reference images <image1> through <image{extra_ref_count}>, {base}. "
                    "Cohesively combine key details with crisp edges and balanced studio lighting."
                    if base
                    else f"Combine reference images <image1> through <image{extra_ref_count}> cleanly with crisp edges and balanced studio lighting."
                )
            else:
                parts.append(
                    f"Using reference images <image1> through <image{extra_ref_count}>, {base}"
                    if base
                    else f"Combine reference images <image1> through <image{extra_ref_count}>."
                )
        else:
            if base:
                if native_prompt_boost:
                    sep = "" if base[-1] in ".!?" else "."
                    parts.append(
                        f"{base}{sep} Centered clean subject, crisp silhouette edges, balanced studio "
                        "lighting, cohesive fine detail."
                    )
                else:
                    parts.append(base)
            ref_clause = _format_extra_ref_instructions(
                first_ref_idx,
                extra_ref_count,
                extra_ref_roles,
                base,
                target_phrase="the generated subject",
            )
            if ref_clause:
                parts.append(ref_clause)
    elif use_hole_ref:
        if mode == "generative_expand":
            if not base or is_remove_intent(base):
                if native_prompt_boost:
                    parts.append(
                        "Edit <image1> only: seamlessly extend the scene into the solid gray masked "
                        "region, continuing the existing perspective, geometry, ambient lighting, "
                        "palette, and lens bokeh naturally. Keep all original areas outside the gray "
                        "region completely identical."
                    )
                else:
                    parts.append(
                        "Edit <image1> only: extend the scene into the solid gray masked region. "
                        "Keep everything outside the gray region unchanged."
                    )
            elif is_expand_intent(base):
                sep = "" if base[-1] in ".!?" else "."
                if native_prompt_boost:
                    parts.append(
                        f"Edit <image1> only: fill the solid gray masked region seamlessly. "
                        f"{base}{sep} Keep all original areas outside the gray region completely identical."
                    )
                else:
                    parts.append(
                        f"Edit <image1> only: fill the solid gray masked region. "
                        f"{base}{sep} Keep everything outside the gray region unchanged."
                    )
            else:
                if native_prompt_boost:
                    parts.append(
                        f"Edit <image1> only: seamlessly extend the scene into the solid gray masked "
                        f"region with {base}, continuing the existing perspective, geometry, ambient "
                        "lighting, palette, and lens bokeh naturally. Keep all original areas outside "
                        "the gray region completely identical."
                    )
                else:
                    parts.append(
                        f"Edit <image1> only: extend the scene into the solid gray masked region "
                        f"with {base}. Keep everything outside the gray region unchanged."
                    )
        elif is_expand_intent(base):
            sep = "" if base[-1] in ".!?" else "."
            if native_prompt_boost:
                parts.append(
                    f"Edit <image1> only: fill the solid gray masked region seamlessly. "
                    f"{base}{sep} Keep all original areas outside the gray region completely identical."
                )
            else:
                parts.append(
                    f"Edit <image1> only: fill the solid gray masked region. "
                    f"{base}{sep} Keep everything outside the gray region unchanged."
                )
        elif not base or is_remove_intent(base):
            if native_prompt_boost:
                parts.append(
                    "Edit <image1> only: remove any unwanted objects completely inside the solid "
                    "gray masked region and seamlessly reconstruct the natural background behind it. "
                    "Match the surrounding lighting direction, color temperature, perspective lines, "
                    "surface texture, and camera depth-of-field bokeh cleanly with zero artifacts. "
                    "Keep everything outside the gray region completely identical."
                )
            else:
                parts.append(
                    "Edit <image1> only: fill the solid gray masked region cleanly with the "
                    "surrounding background. Remove any unwanted objects completely and keep "
                    "everything outside the gray region unchanged."
                )
        else:
            if native_prompt_boost:
                parts.append(
                    f"Edit <image1> only: inside the solid gray masked region, {base}. Match the "
                    "surrounding lighting direction, shadows, color grading, perspective, surface "
                    "texture, and camera depth of field so it blends seamlessly with zero visible "
                    "seams. Keep everything outside the gray region completely identical."
                )
            else:
                parts.append(
                    f"Edit <image1> only: inside the solid gray masked region, {base}. Keep "
                    "everything outside the gray region unchanged."
                )

        if has_overview_ref:
            parts.append(_overview_clause())

        ref_clause = _format_extra_ref_instructions(
            first_ref_idx,
            extra_ref_count,
            extra_ref_roles,
            base,
            target_phrase="the edited region",
        )
        if ref_clause:
            parts.append(ref_clause)
    elif has_scene_preserve_mask:
        if native_prompt_boost:
            if base:
                sep = "" if base[-1] in ".!?" else "."
                parts.append(
                    f"Edit <image1>: {base}{sep} Keep surrounding framing, subject identity, "
                    "and scene lighting natural and consistent."
                )
            else:
                parts.append(
                    "Edit <image1>: cleanly reconstruct the masked regions while keeping "
                    "surrounding framing, geometry, and lighting consistent."
                )
        else:
            parts.append(
                f"Edit <image1>: {base}"
                if base
                else "Edit <image1>: modify only the masked regions while keeping all unmasked "
                "regions unchanged."
            )

        if has_overview_ref:
            parts.append(_overview_clause())

        ref_clause = _format_extra_ref_instructions(
            first_ref_idx,
            extra_ref_count,
            extra_ref_roles,
            base,
            target_phrase="the edited region",
        )
        if ref_clause:
            parts.append(ref_clause)
    else:
        if mode == "global_edit":
            if base:
                if native_prompt_boost:
                    sep = "" if base[-1] in ".!?" else "."
                    parts.append(
                        f"Edit <image1>: {base}{sep} Preserve coherent geometry, natural lighting, "
                        "realistic textures, and keep unrequested elements unchanged."
                    )
                else:
                    parts.append(base)
            if has_overview_ref:
                parts.append(_overview_clause())
            ref_clause = _format_extra_ref_instructions(
                first_ref_idx,
                extra_ref_count,
                extra_ref_roles,
                base,
                target_phrase="the image",
            )
            if ref_clause:
                parts.append(ref_clause)
        elif mode == "text_to_image":
            if base:
                if native_prompt_boost:
                    sep = "" if base[-1] in ".!?" else "."
                    parts.append(
                        f"{base}{sep} Coherent composition, natural lighting, crisp fine textures, "
                        "and balanced color grading."
                    )
                else:
                    parts.append(base)
            ref_clause = _format_extra_ref_instructions(
                first_ref_idx,
                extra_ref_count,
                extra_ref_roles,
                base,
                target_phrase="the generated image",
            )
            if ref_clause:
                parts.append(ref_clause)
        else:
            if mode == "generative_fill" and spatial_hint:
                parts.append(
                    f"Edit only the masked region located in the {spatial_hint} of the full canvas; "
                    "match global lighting, perspective, and palette."
                )
            elif mode == "generative_expand" and spatial_hint:
                parts.append(
                    f"Seamlessly extend the canvas beyond the existing image around {spatial_hint}; "
                    "preserve coherent geometry and lighting."
                )
            elif mode == "multi_reference" and spatial_hint:
                parts.append(f"Use the reference images coherently around the {spatial_hint}.")
            elif spatial_hint:
                parts.append(f"Target region: {spatial_hint}.")
            if base:
                parts.append(base)
            if has_overview_ref:
                parts.append(_overview_clause())
            ref_clause = _format_extra_ref_instructions(
                first_ref_idx,
                extra_ref_count,
                extra_ref_roles,
                base,
                target_phrase="the edited region",
            )
            if ref_clause:
                parts.append(ref_clause)

    wrapped = " ".join(p for p in parts if p).strip()

    if preserve_rgba:
        prefix = rgba_prefix.strip()
        suffix = rgba_suffix.strip()
        if prefix and not wrapped.startswith(prefix):
            wrapped = f"{prefix} {wrapped}"
        if suffix and not wrapped.endswith(suffix):
            wrapped = f"{wrapped} {suffix}"

    return wrapped.strip()


def build_draft_context_preview(
    context_rgba: ImageInput,
    context_bbox: list[int] | tuple[int, int, int, int] | Any,
    local_crop_rgba: ImageInput,
    local_mask: ImageInput,
    anchor_bbox: list[int] | tuple[int, int, int, int] | Any,
    draft_rgba: ImageInput,
    feather_px: int = 4,
    edge_blend: bool = True,
    mask_expand_px: int = 0,
    smooth_edge: bool = True,
    skip_inverted_bg: bool = True,
) -> np.ndarray:
    """Composite a draft candidate seamlessly onto a wider surrounding context slice.

    Returns a contiguous uint8 RGBA array matching `context_rgba`'s dimensions so the
    preview UI can display surrounding lighting, geometry, and blending fit accurately.
    """
    ctx = load_rgba(context_rgba).copy()
    ctx_h, ctx_w = ctx.shape[:2]
    cx1, cy1, cx2, cy2 = normalize_bbox(context_bbox)
    ax1, ay1, ax2, ay2 = normalize_bbox(anchor_bbox)

    orig_crop = load_rgba(local_crop_rgba)
    orig_h, orig_w = orig_crop.shape[:2]

    patch_rgba = composite_zero_bleed(
        original_rgba=orig_crop,
        generated_rgba=draft_rgba,
        mask_alpha=local_mask,
        crop_w=orig_w,
        crop_h=orig_h,
        feather_px=feather_px,
        edge_blend=edge_blend,
        grain_match=True,
        grain_strength=1.0,
        seed=0,
        mask_expand_px=mask_expand_px,
        smooth_edge=smooth_edge,
        skip_inverted_bg=skip_inverted_bg,
    )

    sx = float(ctx_w) / float(cx2 - cx1)
    sy = float(ctx_h) / float(cy2 - cy1)
    tx1 = int(round((ax1 - cx1) * sx))
    ty1 = int(round((ay1 - cy1) * sy))
    tx2 = int(round((ax2 - cx1) * sx))
    ty2 = int(round((ay2 - cy1) * sy))

    target_w = tx2 - tx1
    target_h = ty2 - ty1
    if target_w <= 0 or target_h <= 0:
        return ctx

    fitted_patch = exact_fit_rgba(patch_rgba, target_w, target_h)

    # Clip destination rectangle cleanly inside context bounds.
    dx1 = max(0, tx1)
    dy1 = max(0, ty1)
    dx2 = min(ctx_w, tx2)
    dy2 = min(ctx_h, ty2)
    if dx2 <= dx1 or dy2 <= dy1:
        return ctx

    src_x1 = dx1 - tx1
    src_y1 = dy1 - ty1
    src_x2 = src_x1 + (dx2 - dx1)
    src_y2 = src_y1 + (dy2 - dy1)

    fg = fitted_patch[src_y1:src_y2, src_x1:src_x2].astype(np.float32)
    bg = ctx[dy1:dy2, dx1:dx2].astype(np.float32)

    fg_a = fg[:, :, 3:4] / 255.0
    bg_a = bg[:, :, 3:4] / 255.0
    out_a = fg_a + bg_a * (1.0 - fg_a)
    safe_out_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (fg[:, :, :3] * fg_a + bg[:, :, :3] * bg_a * (1.0 - fg_a)) / safe_out_a
    out_rgb = np.where(out_a > 1e-6, out_rgb, 0.0)

    ctx[dy1:dy2, dx1:dx2, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    ctx[dy1:dy2, dx1:dx2, 3] = np.clip(np.round(out_a[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(ctx)
