"""Mask-driven 4-tier dynamic resolution planner for Qwen-Image 2.1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from .hardware import HardwareProfile


TierName = Literal["0.5K", "1K", "1.5K", "2K"]

_MIN_RENDER_DIM = 512
_MULTIPLE = 32
_CUSTOM_MIN_SIDE = 256
_ASPECT_MATCH_TOLERANCE = 0.03
_GLOBAL_OVERVIEW_SKIP_RATIO = 0.70

_ASPECT_RATIO_VALUES: dict[str, float] = {
    "1:1": 1.0,
    "4:3": 4.0 / 3.0,
    "3:4": 3.0 / 4.0,
    "3:2": 3.0 / 2.0,
    "2:3": 2.0 / 3.0,
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
}


@dataclass(frozen=True)
class RenderTier:
    """Native Qwen-Image 2.1 quality tier with official aspect-ratio buckets."""

    name: TierName
    base_dim: int
    max_side: int
    buckets: dict[str, tuple[int, int]]


MODEL_RENDER_TIERS: tuple[RenderTier, ...] = (
    RenderTier(
        name="0.5K",
        base_dim=512,
        max_side=640,
        buckets={
            "1:1": (512, 512),
            "4:3": (576, 448),
            "3:4": (448, 576),
            "3:2": (608, 416),
            "2:3": (416, 608),
            "16:9": (640, 384),
            "9:16": (384, 640),
        },
    ),
    RenderTier(
        name="1K",
        base_dim=1024,
        max_side=1376,
        buckets={
            "1:1": (1024, 1024),
            "4:3": (1184, 896),
            "3:4": (896, 1184),
            "3:2": (1248, 832),
            "2:3": (832, 1248),
            "16:9": (1376, 768),
            "9:16": (768, 1376),
        },
    ),
    RenderTier(
        name="1.5K",
        base_dim=1536,
        max_side=2048,
        buckets={
            "1:1": (1536, 1536),
            "4:3": (1792, 1344),
            "3:4": (1344, 1792),
            "3:2": (1888, 1248),
            "2:3": (1248, 1888),
            "16:9": (2048, 1152),
            "9:16": (1152, 2048),
        },
    ),
    RenderTier(
        name="2K",
        base_dim=2048,
        max_side=2752,
        buckets={
            "1:1": (2048, 2048),
            "4:3": (2400, 1792),
            "3:4": (1792, 2400),
            "3:2": (2528, 1696),
            "2:3": (1696, 2528),
            "16:9": (2752, 1536),
            "9:16": (1536, 2752),
        },
    ),
)


def get_supported_render_tiers() -> list[dict[str, Any]]:
    """Return all supported model-native render tiers and their official aspect buckets."""
    return [
        {
            "name": tier.name,
            "base_dim": tier.base_dim,
            "max_side": tier.max_side,
            "buckets": {ratio: [w, h] for ratio, (w, h) in tier.buckets.items()},
        }
        for tier in MODEL_RENDER_TIERS
    ]


class ResolutionPlan(BaseModel):
    """Planned crop, draft, and final render dimensions plus tier and upscale guidance."""

    zone: Literal["zone1_pad_to_floor", "zone2_native", "zone3_cap_and_upscale"]
    tier: TierName
    crop_w: int
    crop_h: int
    draft_w: int
    draft_h: int
    draft_steps: int
    final_w: int
    final_h: int
    final_steps: int
    downscale_fit: bool = False
    needs_upscale: bool
    upscale_factor: float
    pad_ratio_adjusted: float
    skip_global_overview: bool
    vram_safety_cap_applied: bool = False
    vram_warning: str | None = None


def snap_multiple(value: int, mult: int = 32, minimum: int = 512) -> int:
    """Snap a pixel dimension to the nearest multiple of `mult`, floored at `minimum`."""
    if mult <= 0:
        raise ValueError(f"mult must be positive, got {mult}")
    if minimum < 0:
        raise ValueError(f"minimum must be non-negative, got {minimum}")

    snapped = int(round(value / mult)) * mult
    if minimum > 0:
        min_aligned = math.ceil(minimum / mult) * mult
        return max(min_aligned, snapped)
    return max(mult, snapped)


def _snap_ceil(value: float, mult: int = 32, minimum: int = _CUSTOM_MIN_SIDE) -> int:
    snapped = int(math.ceil(value / mult)) * mult
    if minimum > 0:
        return max(int(math.ceil(minimum / mult)) * mult, snapped)
    return max(mult, snapped)


def _resolve_tier_dims(tier: RenderTier, crop_w: int, crop_h: int) -> tuple[int, int]:
    """Resolve optimal multiple-of-32 dimensions for `tier` matching `(crop_w, crop_h)`."""
    aspect = crop_w / float(crop_h)

    best_ratio: str | None = None
    best_rel_err = _ASPECT_MATCH_TOLERANCE + 1e-9
    for ratio_name, ratio_val in _ASPECT_RATIO_VALUES.items():
        rel_err = abs(aspect - ratio_val) / ratio_val
        if rel_err <= _ASPECT_MATCH_TOLERANCE and rel_err < best_rel_err:
            best_rel_err = rel_err
            best_ratio = ratio_name

    if best_ratio is not None:
        return tier.buckets[best_ratio]

    # Non-standard aspect ratio: scale around tier area budget, align to 32, respect max_side.
    target_area = float(tier.base_dim * tier.base_dim)
    raw_w = math.sqrt(target_area * aspect)
    raw_h = math.sqrt(target_area / aspect)

    max_raw = max(raw_w, raw_h)
    if max_raw > tier.max_side:
        shrink = tier.max_side / max_raw
        raw_w *= shrink
        raw_h *= shrink

    w = min(tier.max_side, snap_multiple(int(round(raw_w)), _MULTIPLE, _CUSTOM_MIN_SIDE))
    h = min(tier.max_side, snap_multiple(int(round(raw_h)), _MULTIPLE, _CUSTOM_MIN_SIDE))

    # Ensure ceiling comparison covers crop slightly over snapped rounded boundary
    # when the crop still fits strictly within the tier's max_side and area budget.
    if (w < crop_w or h < crop_h) and max(crop_w, crop_h) <= tier.max_side:
        cand_w = _snap_ceil(crop_w, _MULTIPLE, _CUSTOM_MIN_SIDE)
        cand_h = _snap_ceil(crop_h, _MULTIPLE, _CUSTOM_MIN_SIDE)
        if max(cand_w, cand_h) <= tier.max_side and (cand_w * cand_h) <= int(target_area * 1.15):
            return cand_w, cand_h

    return w, h


def plan_resolution(
    mask_w: int,
    mask_h: int,
    doc_w: int,
    doc_h: int,
    profile: HardwareProfile,
    base_padding_ratio: float = 0.35,
    final_steps: int = 8,
    draft_steps: int = 4,
    vram_safety_cap: bool = False,
    draft_tier: Literal["auto", "0.5K", "1K"] = "auto",
    allow_area_relaxation: bool = True,
) -> ResolutionPlan:
    """Compute a mask-driven 4-tier resolution plan (`0.5K` -> `1K` -> `1.5K` -> `2K`).

    By default (`vram_safety_cap=False`), resolution selection depends ONLY on the mask
    crop size and Qwen-Image 2.1's native 2K ceiling:
    - Fits within a tier (`<= 0.5K`, `<= 1K`, `<= 1.5K`, or `<= 2K`): selects the smallest
      tier that contains the crop, then Lanczos-downscales to exact crop pixels when the
      tier is larger (`downscale_fit=True`, `needs_upscale=False`).
    - Exceeds the model's native `2K` tier (or the opt-in VRAM safety tier when
      `vram_safety_cap=True`): renders at the highest active tier and flags tiled ESRGAN
      upscaling (`zone="zone3_cap_and_upscale"`, `needs_upscale=True`).
    """
    if mask_w <= 0 or mask_h <= 0:
        raise ValueError("mask_w and mask_h must be positive integers.")
    if doc_w <= 0 or doc_h <= 0:
        raise ValueError("doc_w and doc_h must be positive integers.")
    if base_padding_ratio < 0:
        raise ValueError("base_padding_ratio must be non-negative.")

    clamped_mask_w = min(mask_w, doc_w)
    clamped_mask_h = min(mask_h, doc_h)

    crop_w = min(
        doc_w,
        max(clamped_mask_w, int(round(clamped_mask_w * (1.0 + 2.0 * base_padding_ratio)))),
    )
    crop_h = min(
        doc_h,
        max(clamped_mask_h, int(round(clamped_mask_h * (1.0 + 2.0 * base_padding_ratio)))),
    )

    was_below_floor = crop_w < _MIN_RENDER_DIM or crop_h < _MIN_RENDER_DIM
    pad_ratio_adjusted = base_padding_ratio

    if was_below_floor:
        crop_w = min(doc_w, max(crop_w, _MIN_RENDER_DIM))
        crop_h = min(doc_h, max(crop_h, _MIN_RENDER_DIM))
        ratio_x = (crop_w - clamped_mask_w) / (2.0 * clamped_mask_w)
        ratio_y = (crop_h - clamped_mask_h) / (2.0 * clamped_mask_h)
        pad_ratio_adjusted = max(base_padding_ratio, ratio_x, ratio_y)

    if vram_safety_cap:
        active_tiers = tuple(
            t for t in MODEL_RENDER_TIERS if t.base_dim <= profile.vram_safety_max_dim
        )
        if not active_tiers:
            active_tiers = (MODEL_RENDER_TIERS[0],)
    else:
        active_tiers = MODEL_RENDER_TIERS

    chosen_tier: RenderTier | None = None
    final_w = 0
    final_h = 0

    for tier in active_tiers:
        cand_w, cand_h = _resolve_tier_dims(tier, crop_w, crop_h)
        if cand_w >= crop_w and cand_h >= crop_h:
            chosen_tier = tier
            final_w = cand_w
            final_h = cand_h
            break

    if chosen_tier is None and vram_safety_cap and allow_area_relaxation:
        safe_area_budget = int(profile.vram_safety_max_dim * profile.vram_safety_max_dim * 1.65)
        if (crop_w * crop_h) <= safe_area_budget:
            for tier in MODEL_RENDER_TIERS:
                if tier.base_dim <= profile.vram_safety_max_dim or tier.base_dim > 1536:
                    continue
                cand_w = snap_multiple(crop_w, _MULTIPLE, _CUSTOM_MIN_SIDE)
                cand_h = snap_multiple(crop_h, _MULTIPLE, _CUSTOM_MIN_SIDE)
                if max(cand_w, cand_h) <= tier.max_side and (cand_w * cand_h) <= safe_area_budget:
                    chosen_tier = tier
                    final_w = cand_w
                    final_h = cand_h
                    break

    if chosen_tier is not None:
        zone: Literal["zone1_pad_to_floor", "zone2_native", "zone3_cap_and_upscale"] = (
            "zone1_pad_to_floor"
            if (chosen_tier.name == "0.5K" and was_below_floor)
            else "zone2_native"
        )
        needs_upscale = False
        upscale_factor = 1.0
        downscale_fit = final_w > crop_w or final_h > crop_h
    else:
        chosen_tier = active_tiers[-1]
        final_w, final_h = _resolve_tier_dims(chosen_tier, crop_w, crop_h)
        zone = "zone3_cap_and_upscale"
        needs_upscale = True
        downscale_fit = False
        upscale_factor = round(max(crop_w / final_w, crop_h / final_h), 4)

    # Draft previews run at 0.5K by default, or 1K when requested for large canvases.
    draft_tier_obj = MODEL_RENDER_TIERS[1] if draft_tier == "1K" else MODEL_RENDER_TIERS[0]
    draft_w, draft_h = _resolve_tier_dims(draft_tier_obj, crop_w, crop_h)
    draft_w = min(draft_w, final_w)
    draft_h = min(draft_h, final_h)

    vram_warning: str | None = None
    if not vram_safety_cap and chosen_tier.base_dim > profile.vram_safety_max_dim:
        vram_warning = (
            f"Tier {chosen_tier.name} ({final_w}x{final_h}) exceeds recommended "
            f"{profile.vram_safety_max_dim}px tier for '{profile.name}' profile; may be slow or OOM. "
            "Enable VRAM Safety Cap in Advanced if needed."
        )

    doc_area = doc_w * doc_h
    mask_area_ratio = (clamped_mask_w * clamped_mask_h) / doc_area
    crop_area_ratio = (crop_w * crop_h) / doc_area
    skip_global_overview = (
        mask_area_ratio >= _GLOBAL_OVERVIEW_SKIP_RATIO
        or crop_area_ratio >= _GLOBAL_OVERVIEW_SKIP_RATIO
    )

    return ResolutionPlan(
        zone=zone,
        tier=chosen_tier.name,
        crop_w=crop_w,
        crop_h=crop_h,
        draft_w=draft_w,
        draft_h=draft_h,
        draft_steps=draft_steps,
        final_w=final_w,
        final_h=final_h,
        final_steps=final_steps,
        downscale_fit=downscale_fit,
        needs_upscale=needs_upscale,
        upscale_factor=upscale_factor,
        pad_ratio_adjusted=round(pad_ratio_adjusted, 4),
        skip_global_overview=skip_global_overview,
        vram_safety_cap_applied=bool(vram_safety_cap),
        vram_warning=vram_warning,
    )
