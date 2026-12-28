"""Tests for the mask-driven 4-tier dynamic resolution planner."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.app.hardware import resolve_profile
from backend.app.planner import get_supported_render_tiers, plan_resolution, snap_multiple


def test_snap_multiple_aligns_and_enforces_minimum() -> None:
    assert snap_multiple(100) == 512
    assert snap_multiple(512) == 512
    assert snap_multiple(520) == 512
    assert snap_multiple(530) == 544
    assert snap_multiple(1000) == 992
    assert snap_multiple(1024) == 1024
    assert snap_multiple(260, mult=32, minimum=256) == 256
    assert snap_multiple(280, mult=32, minimum=256) == 288

    with pytest.raises(ValueError):
        snap_multiple(512, mult=0)


def test_supported_render_tiers_expose_all_official_buckets() -> None:
    tiers = get_supported_render_tiers()
    assert [t["name"] for t in tiers] == ["0.5K", "1K", "1.5K", "2K"]
    tier_2k = tiers[-1]
    assert tier_2k["buckets"]["1:1"] == [2048, 2048]
    assert tier_2k["buckets"]["4:3"] == [2400, 1792]
    assert tier_2k["buckets"]["3:2"] == [2528, 1696]
    assert tier_2k["buckets"]["16:9"] == [2752, 1536]


def test_zone1_small_mask_pads_to_05k_floor_without_upscale() -> None:
    profile = resolve_profile("ultra_low")
    plan = plan_resolution(mask_w=120, mask_h=150, doc_w=2000, doc_h=2000, profile=profile)

    assert plan.zone == "zone1_pad_to_floor"
    assert plan.tier == "0.5K"
    assert plan.final_w == 512
    assert plan.final_h == 512
    assert plan.draft_w == 512
    assert plan.draft_h == 512
    assert plan.needs_upscale is False
    assert plan.upscale_factor == 1.0
    assert plan.pad_ratio_adjusted > 0.35
    assert plan.vram_warning is None


def test_zone1_small_document_downscales_from_05k_tier() -> None:
    profile = resolve_profile("ultra_low")
    plan = plan_resolution(mask_w=300, mask_h=300, doc_w=300, doc_h=300, profile=profile)

    assert plan.zone == "zone1_pad_to_floor"
    assert plan.tier == "0.5K"
    assert plan.crop_w == 300
    assert plan.crop_h == 300
    assert plan.final_w == 512
    assert plan.final_h == 512
    assert plan.downscale_fit is True
    assert plan.needs_upscale is False
    assert plan.skip_global_overview is True


def test_intermediate_masks_step_up_to_next_tier_and_downscale() -> None:
    profile = resolve_profile("ultra_low")

    p_1k = plan_resolution(
        mask_w=750, mask_h=750, doc_w=4000, doc_h=4000, profile=profile, base_padding_ratio=0.0
    )
    assert p_1k.tier == "1K"
    assert (p_1k.final_w, p_1k.final_h) == (1024, 1024)
    assert p_1k.downscale_fit is True
    assert p_1k.needs_upscale is False
    assert p_1k.vram_warning is None

    p_15k = plan_resolution(
        mask_w=1200, mask_h=1200, doc_w=4000, doc_h=4000, profile=profile, base_padding_ratio=0.0
    )
    assert p_15k.tier == "1.5K"
    assert (p_15k.final_w, p_15k.final_h) == (1536, 1536)
    assert p_15k.downscale_fit is True
    assert p_15k.needs_upscale is False
    assert p_15k.vram_warning is not None

    p_2k = plan_resolution(
        mask_w=1600, mask_h=1600, doc_w=4000, doc_h=4000, profile=profile, base_padding_ratio=0.0
    )
    assert p_2k.tier == "2K"
    assert (p_2k.final_w, p_2k.final_h) == (2048, 2048)
    assert p_2k.downscale_fit is True
    assert p_2k.needs_upscale is False
    assert p_2k.vram_warning is not None
    assert p_2k.vram_safety_cap_applied is False


def test_exact_model_max_renders_1to1_without_upscale() -> None:
    profile = resolve_profile("ultra_low")

    sq = plan_resolution(
        mask_w=2048, mask_h=2048, doc_w=4000, doc_h=4000, profile=profile, base_padding_ratio=0.0
    )
    assert sq.tier == "2K"
    assert sq.zone == "zone2_native"
    assert (sq.final_w, sq.final_h) == (2048, 2048)
    assert sq.downscale_fit is False
    assert sq.needs_upscale is False

    r43 = plan_resolution(
        mask_w=2400, mask_h=1792, doc_w=5000, doc_h=4000, profile=profile, base_padding_ratio=0.0
    )
    assert r43.tier == "2K"
    assert (r43.final_w, r43.final_h) == (2400, 1792)
    assert r43.downscale_fit is False
    assert r43.needs_upscale is False


def test_only_masks_exceeding_model_2k_trigger_upscale_by_default() -> None:
    low_plan = plan_resolution(
        mask_w=3200,
        mask_h=2400,
        doc_w=6000,
        doc_h=4000,
        profile=resolve_profile("ultra_low"),
        base_padding_ratio=0.0,
    )
    high_plan = plan_resolution(
        mask_w=3200,
        mask_h=2400,
        doc_w=6000,
        doc_h=4000,
        profile=resolve_profile("high"),
        base_padding_ratio=0.0,
    )

    assert low_plan.tier == "2K"
    assert low_plan.zone == "zone3_cap_and_upscale"
    assert low_plan.needs_upscale is True
    assert low_plan.downscale_fit is False
    assert (low_plan.final_w, low_plan.final_h) == (2400, 1792)
    assert low_plan.upscale_factor > 1.0
    assert low_plan.vram_warning is not None

    # Default mode is 100% mask-driven: ultra_low and high pick identical 2K dimensions!
    assert (low_plan.final_w, low_plan.final_h) == (high_plan.final_w, high_plan.final_h)
    assert low_plan.upscale_factor == high_plan.upscale_factor
    assert high_plan.vram_warning is None


def test_opt_in_vram_safety_cap_restricts_low_vram_tier() -> None:
    capped = plan_resolution(
        mask_w=1600,
        mask_h=1600,
        doc_w=4000,
        doc_h=4000,
        profile=resolve_profile("ultra_low"),
        base_padding_ratio=0.0,
        vram_safety_cap=True,
    )
    assert capped.tier == "1K"
    assert (capped.final_w, capped.final_h) == (1024, 1024)
    assert capped.zone == "zone3_cap_and_upscale"
    assert capped.needs_upscale is True
    assert capped.vram_safety_cap_applied is True
    assert capped.vram_warning is None


def test_vram_safety_cap_allows_ultrawide_15mp_native_without_upscale() -> None:
    relaxed = plan_resolution(
        mask_w=1920,
        mask_h=804,
        doc_w=1920,
        doc_h=804,
        profile=resolve_profile("ultra_low"),
        base_padding_ratio=0.0,
        vram_safety_cap=True,
    )
    assert relaxed.tier == "1.5K"
    assert (relaxed.final_w, relaxed.final_h) == (1920, 800)
    assert relaxed.zone == "zone2_native"
    assert relaxed.needs_upscale is False
    assert relaxed.vram_safety_cap_applied is True

    strict = plan_resolution(
        mask_w=1920,
        mask_h=804,
        doc_w=1920,
        doc_h=804,
        profile=resolve_profile("ultra_low"),
        base_padding_ratio=0.0,
        vram_safety_cap=True,
        allow_area_relaxation=False,
    )
    assert strict.tier == "1K"
    assert (strict.final_w, strict.final_h) == (1376, 576)
    assert strict.zone == "zone3_cap_and_upscale"
    assert strict.needs_upscale is True


def test_skip_global_overview_when_mask_covers_70_percent() -> None:
    profile = resolve_profile("high")
    large = plan_resolution(mask_w=900, mask_h=800, doc_w=1000, doc_h=1000, profile=profile)
    small = plan_resolution(
        mask_w=300,
        mask_h=300,
        doc_w=2000,
        doc_h=2000,
        profile=profile,
        base_padding_ratio=0.35,
    )

    assert large.skip_global_overview is True
    assert small.skip_global_overview is False


def test_plan_resolution_rejects_non_positive_dims() -> None:
    profile = resolve_profile("ultra_low")
    with pytest.raises(ValueError):
        plan_resolution(0, 100, 1000, 1000, profile)
    with pytest.raises(ValueError):
        plan_resolution(100, 100, 0, 1000, profile)
