"""Unit tests verifying Dual-View RGBA handling and 5-layer zero-bleed guarantees."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
from PIL import Image

from backend.app.image_pipeline import (
    _exterior_ring_mask,
    _solve_harmonic_field,
    alpha_safe_upscale,
    build_draft_context_preview,
    calibrate_delta_lab,
    composite_zero_bleed,
    compute_inward_feather_mask,
    compute_mask_coverage,
    compute_outward_transition_mask,
    compute_spatial_hint,
    compute_tile_grid,
    detect_disjoint_mask_islands,
    dilate_mask_outward,
    dilate_rgb_into_transparent,
    exact_fit_rgba,
    has_transparency,
    is_remove_intent,
    match_luminance_grain,
    normalize_bbox,
    prepare_global_overview,
    prepare_inpaint_mask_and_init,
    resolve_inference_expand_px,
    resolve_mask_context_mode,
    resolve_mask_expand_px,
    stitch_refined_tiles,
    strip_negative_prompt_block,
    wrap_prompt_with_context,
)


def _make_irregular_mask(height: int, width: int, seed: int) -> np.ndarray:
    """Create a synthetic irregular selection mask with strictly zeroed border margin."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((height, width), dtype=np.uint8)
    for _ in range(4):
        cx = int(rng.integers(width // 4, (3 * width) // 4))
        cy = int(rng.integers(height // 4, (3 * height) // 4))
        ax = int(rng.integers(max(8, width // 10), max(12, width // 4)))
        ay = int(rng.integers(max(8, height // 10), max(12, height // 4)))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, thickness=-1)
    # Keep a guaranteed exterior margin.
    mask[:6, :] = 0
    mask[-6:, :] = 0
    mask[:, :6] = 0
    mask[:, -6:] = 0
    return mask


def test_zero_exterior_bleed_across_random_masks() -> None:
    """Prove mathematically that 0 pixels bleed outside `mask_alpha == 0`."""
    h, w = 160, 192
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        orig = rng.integers(20, 230, size=(h, w, 4), dtype=np.uint8)
        orig[:, :, 3] = 255
        gen = rng.integers(0, 255, size=(h, w, 4), dtype=np.uint8)
        gen[:, :, 3] = rng.integers(50, 255, size=(h, w), dtype=np.uint8)
        mask = _make_irregular_mask(h, w, seed=seed)

        for feather_px in (0, 2, 6, 12):
            inward = compute_inward_feather_mask(mask, feather_px=feather_px)
            assert np.all(inward[mask == 0] == 0.0)
            assert float(inward.min()) >= 0.0
            assert float(inward.max()) <= 1.0

            composited = composite_zero_bleed(
                original_rgba=orig,
                generated_rgba=gen,
                mask_alpha=mask,
                crop_w=w,
                crop_h=h,
                feather_px=feather_px,
                edge_blend=True,
                grain_match=True,
                seed=seed,
            )
            assert composited.shape == (h, w, 4)
            assert composited.dtype == np.uint8
            outside = mask == 0
            assert int(np.count_nonzero(composited[outside, 3])) == 0
            assert int(np.count_nonzero(composited[outside, :3])) == 0


def test_rgba_transparency_preserved_end_to_end() -> None:
    """Ensure transparent and semi-transparent pixels survive overview, fit, and composite."""
    h, w = 128, 128
    orig = np.zeros((h, w, 4), dtype=np.uint8)
    orig[:, :, :3] = [100, 150, 200]
    orig[20:108, 20:108, 3] = 255
    orig[20:108, 20:30, 3] = 128

    assert has_transparency(orig) is True
    opaque = orig.copy()
    opaque[:, :, 3] = 255
    assert has_transparency(opaque) is False

    overview = prepare_global_overview(orig, max_dim=64)
    assert max(overview.shape[:2]) == 64
    assert overview.shape[2] == 4
    assert has_transparency(overview) is True

    gen = np.zeros((h, w, 4), dtype=np.uint8)
    gen[32:96, 32:96, :3] = [220, 80, 60]
    gen[32:96, 32:96, 3] = 200  # semi-transparent generated asset
    gen[48:80, 48:80, 3] = 255

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[16:112, 16:112] = 255

    out = composite_zero_bleed(
        original_rgba=orig,
        generated_rgba=gen,
        mask_alpha=mask,
        feather_px=4,
        edge_blend=False,
        lock_original_alpha=False,
    )
    assert out[5, 5, 3] == 0  # transparent background preserved
    assert 0 < out[40, 40, 3] <= 200  # semi-transparent AI pixel preserved
    assert out[64, 64, 3] == 255  # opaque interior preserved

    locked = composite_zero_bleed(
        original_rgba=orig,
        generated_rgba=gen,
        mask_alpha=mask,
        feather_px=0,
        edge_blend=False,
        lock_original_alpha=True,
    )
    assert locked[18, 18, 3] == 0  # outside original alpha becomes 0
    assert locked[64, 64, 3] == 255


def test_dilate_rgb_and_alpha_safe_upscale_prevent_dark_halos(tmp_path: Path) -> None:
    """Confirm edge-color dilation fills transparent neighbors with subject RGB, not black."""
    src = np.zeros((64, 64, 4), dtype=np.uint8)
    src[16:48, 16:48, :3] = [240, 200, 60]  # bright warm subject
    src[16:48, 16:48, 3] = 255
    # Transparent background has pure black RGB before dilation.
    assert np.all(src[15, 32, :3] == 0)

    dilated = dilate_rgb_into_transparent(src, iterations=6)
    # Immediate transparent ring should inherit warm RGB without changing alpha.
    assert dilated[15, 32, 3] == 0
    assert dilated[15, 32, 0] >= 230
    assert dilated[15, 32, 1] >= 190
    assert dilated[15, 32, 2] <= 70
    # Deeper dilated band (up to 6 px out) is also populated.
    assert dilated[11, 32, 0] >= 230

    def fake_2x_upscaler(in_path: Path, out_path: Path) -> Path:
        with Image.open(in_path) as im:
            up = im.resize((im.width * 2, im.height * 2), resample=Image.Resampling.BILINEAR)
            up.save(out_path, format="PNG")
        return out_path

    upscaled = alpha_safe_upscale(
        img_rgba=src,
        target_w=125,
        target_h=123,
        upscale_rgb_fn=fake_2x_upscaler,
        temp_dir=tmp_path / "up",
        dilation_iterations=6,
    )
    assert upscaled.shape == (123, 125, 4)
    assert upscaled.dtype == np.uint8
    assert has_transparency(upscaled) is True
    # Check visible border pixel near top edge of subject has no dark black halo.
    alpha = upscaled[:, :, 3]
    row_indices = np.where(alpha[:, 62] > 128)[0]
    top_edge_y = int(row_indices[0])
    edge_rgb = upscaled[top_edge_y, 62, :3].astype(np.float32)
    assert edge_rgb[0] > 210.0
    assert edge_rgb[1] > 170.0


def test_delta_lab_reduces_synthetic_color_and_luminance_drift() -> None:
    """Verify Delta-LAB calibration measurably reduces exterior-ring drift while ignoring alpha=0."""
    h, w = 128, 128
    orig = np.zeros((h, w, 4), dtype=np.uint8)
    orig[:, :, :3] = [130, 125, 115]
    orig[:, :, 3] = 255
    # Add a transparent corner with extreme bogus RGB to confirm opaque-only sampling.
    orig[:32, :32, :3] = [255, 0, 255]
    orig[:32, :32, 3] = 0

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:88, 40:88] = 255

    # Simulate warm/bright AI drift on generated output.
    gen = orig.copy()
    gen[:, :, 0] = np.clip(gen[:, :, 0].astype(np.int16) + 32, 0, 255).astype(np.uint8)
    gen[:, :, 1] = np.clip(gen[:, :, 1].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    gen[:, :, 2] = np.clip(gen[:, :, 2].astype(np.int16) - 24, 0, 255).astype(np.uint8)
    # Keep transparent corner transparent with sentinel RGB to ensure untouched.
    gen[:32, :32, :3] = [10, 20, 30]
    gen[:32, :32, 3] = 0

    orig_lab = cv2.cvtColor(orig[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    before_lab = cv2.cvtColor(gen[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    corrected = calibrate_delta_lab(orig, gen, mask, ring_px=12, strength=1.0)
    after_lab = cv2.cvtColor(corrected[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)

    interior = mask == 255
    err_before = float(np.mean(np.abs(before_lab[interior] - orig_lab[interior])))
    err_after = float(np.mean(np.abs(after_lab[interior] - orig_lab[interior])))

    assert err_after < err_before * 0.25
    # Transparent sentinel pixels must stay untouched.
    assert np.array_equal(corrected[:32, :32, :3], gen[:32, :32, :3])
    assert np.all(corrected[:32, :32, 3] == 0)


def test_spatial_hints_across_quadrants() -> None:
    """Ensure spatial hints describe corners, edges, and center accurately."""
    doc_w, doc_h = 1000, 1000
    assert "upper-left" in compute_spatial_hint([50, 50, 200, 200], doc_w, doc_h)
    assert "upper-right" in compute_spatial_hint([780, 40, 950, 220], doc_w, doc_h)
    assert "lower-left" in compute_spatial_hint([100, 700, 350, 900], doc_w, doc_h)
    assert "lower-right" in compute_spatial_hint([700, 720, 960, 940], doc_w, doc_h)
    assert compute_spatial_hint([400, 400, 600, 600], doc_w, doc_h).startswith("center ")
    hint = compute_spatial_hint([150, 600, 420, 880], doc_w, doc_h)
    assert "[x: 15%-42%, y: 60%-88%]" in hint

    wrapped = wrap_prompt_with_context(
        prompt="a ceramic vase",
        spatial_hint=hint,
        preserve_rgba=True,
        rgba_prefix="This is an RGBA image with transparency.",
        rgba_suffix="The image has alpha channel and the background is transparent.",
        mode="generative_fill",
    )
    assert wrapped.startswith("This is an RGBA image with transparency.")
    assert wrapped.endswith("The image has alpha channel and the background is transparent.")
    assert hint in wrapped
    assert "a ceramic vase" in wrapped


def test_grain_matching_adds_bounded_noise_and_respects_alpha() -> None:
    """Grain matching adds subtle noise on visible pixels without altering alpha=0 regions."""
    rng = np.random.default_rng(7)
    h, w = 128, 128
    orig = np.full((h, w, 4), [128, 128, 128, 255], dtype=np.uint8)
    noise = rng.normal(0.0, 5.0, size=(h, w))
    orig[:, :, 0] = np.clip(orig[:, :, 0] + noise, 0, 255).astype(np.uint8)
    orig[:, :, 1] = np.clip(orig[:, :, 1] + noise, 0, 255).astype(np.uint8)
    orig[:, :, 2] = np.clip(orig[:, :, 2] + noise, 0, 255).astype(np.uint8)

    gen = np.full((h, w, 4), [128, 128, 128, 255], dtype=np.uint8)
    gen[:20, :20, :3] = [40, 80, 120]
    gen[:20, :20, 3] = 0

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:96, 40:96] = 255

    matched = match_luminance_grain(orig, gen, mask, ring_px=12, strength=0.6, seed=42)
    interior_std = float(np.std(matched[45:90, 45:90, 0].astype(np.float32)))
    assert 0.5 < interior_std < 10.0
    assert np.array_equal(matched[:20, :20, :3], gen[:20, :20, :3])
    assert np.all(matched[:20, :20, 3] == 0)


def test_exact_pixel_dimensions_and_integer_anchor() -> None:
    """Verify exact odd-dimension fit and strict integer bbox normalization."""
    bbox = normalize_bbox([10, 25, 317, 214])
    assert bbox == (10, 25, 317, 214)
    assert all(isinstance(v, int) for v in bbox)
    crop_w = bbox[2] - bbox[0]
    crop_h = bbox[3] - bbox[1]

    rng = np.random.default_rng(99)
    orig = rng.integers(0, 255, size=(crop_h, crop_w, 4), dtype=np.uint8)
    orig[:, :, 3] = 255
    # Model output is snapped to multiples of 32 (different size from crop).
    gen = rng.integers(0, 255, size=(256, 320, 4), dtype=np.uint8)
    gen[:, :, 3] = 255
    mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    mask[10:crop_h - 10, 10:crop_w - 10] = 255

    fitted = exact_fit_rgba(gen, crop_w, crop_h)
    assert fitted.shape == (crop_h, crop_w, 4)

    out = composite_zero_bleed(orig, gen, mask, crop_w=crop_w, crop_h=crop_h, feather_px=3)
    assert out.shape == (crop_h, crop_w, 4)
    assert np.all(out[0, :, 3] == 0)
    assert np.all(out[:, 0, 3] == 0)


def test_global_overview_has_no_red_annotation_box() -> None:
    """Ensure `prepare_global_overview` never paints red guide boxes onto the canvas."""
    clean = np.full((512, 768, 4), [80, 120, 160, 255], dtype=np.uint8)
    overview = prepare_global_overview(clean, max_dim=512)
    assert overview.shape == (341, 512, 4)
    # Channel statistics should match original neutral cool blue tone (R < G < B).
    mean_rgb = overview[:, :, :3].mean(axis=(0, 1))
    assert mean_rgb[0] < mean_rgb[1] < mean_rgb[2]
    assert np.all(overview[:, :, 0] < 100)


def _make_star_mask(h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    pts = []
    for i in range(10):
        angle = np.pi / 2.0 + i * (np.pi / 5.0)
        radius = min(w, h) * (0.42 if i % 2 == 0 else 0.18)
        pts.append([int(round(cx + np.cos(angle) * radius)), int(round(cy - np.sin(angle) * radius))])
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    return mask


def _make_donut_mask(h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), min(w, h) // 2 - 16, 255, thickness=-1)
    cv2.circle(mask, (w // 2, h // 2), min(w, h) // 5, 0, thickness=-1)
    return mask


def _make_two_islands_mask(h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 4, h // 3), (38, 28), 25, 0, 360, 255, thickness=-1)
    cv2.rectangle(mask, (w // 2 + 24, h // 2), (w - 24, h - 28), 255, thickness=-1)
    return mask


def _make_feathered_ribbon_mask(h: int, w: int) -> np.ndarray:
    raw = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([[20, h - 40], [w // 3, 40], [2 * w // 3, h - 50], [w - 24, 55]], dtype=np.int32)
    cv2.polylines(raw, [pts], isClosed=False, color=255, thickness=28)
    blurred = cv2.GaussianBlur(raw, (11, 11), sigmaX=3.0)
    # Clip outer fringe so test verifies soft interior transition with strict zero exterior.
    return np.where(raw > 0, blurred, 0).astype(np.uint8)


def test_arbitrary_weird_mask_shapes_zero_bleed_and_holes() -> None:
    """Concave star, donut hole, disjoint islands, and feathered curve all preserve 0px bleed."""
    h, w = 224, 224
    orig = np.full((h, w, 4), [95, 110, 125, 255], dtype=np.uint8)
    gen = np.full((h, w, 4), [220, 80, 60, 255], dtype=np.uint8)

    shapes = {
        "star": _make_star_mask(h, w),
        "donut": _make_donut_mask(h, w),
        "islands": _make_two_islands_mask(h, w),
        "ribbon": _make_feathered_ribbon_mask(h, w),
    }

    for name, mask in shapes.items():
        out = composite_zero_bleed(orig, gen, mask, crop_w=w, crop_h=h, feather_px=4, edge_blend=True)
        assert out.shape == (h, w, 4), f"{name}: wrong shape"
        assert int(out[:, :, 3][mask == 0].max()) == 0, f"{name}: exterior bleed detected"
        assert int(out[:, :, 3][mask > 180].max()) > 120, f"{name}: interior wiped out"

        if name == "donut":
            # Center hole MUST stay strictly transparent AND contribute to exterior-ring sampling.
            assert int(out[h // 2, w // 2, 3]) == 0
            ring = _exterior_ring_mask(mask, orig[:, :, 3], gen[:, :, 3], ring_px=12)
            assert np.any(ring[h // 2 - 45 : h // 2 + 45, w // 2 - 45 : w // 2 + 45])

        if name == "islands":
            # Gap between the two islands remains strictly zero alpha.
            assert int(out[h // 2 - 5, w // 2, 3]) == 0
            assert int(out[h // 3, w // 4, 3]) > 200
            assert int(out[h // 2 + 30, w // 2 + 50, 3]) > 200


def test_prepare_inpaint_mask_and_init_preserves_shape_and_format(tmp_path: Path) -> None:
    """Verify init image is RGBA, mask is grayscale, and masked ref paints solid gray hole."""
    crop = np.full((240, 240, 4), [100, 120, 140, 255], dtype=np.uint8)
    mask = _make_donut_mask(240, 240)
    crop_path = tmp_path / "crop.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(crop, mode="RGBA").save(crop_path)
    Image.fromarray(mask, mode="L").save(mask_path)

    init_out, mask_out, ref_masked_out = prepare_inpaint_mask_and_init(
        crop_path, mask_path, 512, 512, tmp_path / "cond", prefix="donut"
    )
    with (
        Image.open(init_out) as init_img,
        Image.open(mask_out) as mask_img,
        Image.open(ref_masked_out) as ref_img,
    ):
        assert init_img.mode == "RGBA"
        assert init_img.size == (512, 512)
        assert mask_img.mode == "L"
        assert mask_img.size == (512, 512)
        assert ref_img.mode == "RGBA"
        assert ref_img.size == (512, 512)
        m = np.array(mask_img)
        ref = np.array(ref_img)
        assert int(m[256, 256]) == 0
        assert int(m[256, 120]) == 255
        # Masked ring MUST be neutral solid gray (128,128,128,255); center hole MUST stay original.
        assert tuple(int(v) for v in ref[256, 120]) == (128, 128, 128, 255)
        assert tuple(int(v) for v in ref[256, 256]) == (100, 120, 140, 255)


def test_is_remove_intent_and_wrap_prompt_explicit_image_roles() -> None:
    assert is_remove_intent("") is True
    assert is_remove_intent("   ") is True
    assert is_remove_intent("remove") is True
    assert is_remove_intent("Remove object!") is True
    assert is_remove_intent("xóa vật thể") is True
    assert is_remove_intent("add a glowing lantern") is False

    remove_wrapped = wrap_prompt_with_context(
        "",
        spatial_hint="upper-left",
        has_masked_hole_ref=True,
        has_overview_ref=True,
        mode="generative_fill",
    )
    assert "Edit <image1> only" in remove_wrapped
    assert "solid gray masked region" in remove_wrapped
    assert "Use <image2> strictly" in remove_wrapped
    assert "do not copy unrelated" in remove_wrapped

    fill_wrapped = wrap_prompt_with_context(
        "glowing red lantern",
        spatial_hint="center",
        has_masked_hole_ref=True,
        has_overview_ref=True,
        extra_ref_count=2,
        mode="generative_fill",
    )
    assert "inside the solid gray masked region, glowing red lantern" in fill_wrapped
    assert "<image2>" in fill_wrapped
    assert "<image3> through <image4>" in fill_wrapped


def test_wrap_prompt_create_asset_mode() -> None:
    prefix = "This is an RGBA image with transparency."
    suffix = "The image has alpha channel and the background is transparent."

    t2i_rgba = wrap_prompt_with_context(
        "cute chibi sword icon",
        preserve_rgba=True,
        rgba_prefix=prefix,
        rgba_suffix=suffix,
        mode="create_asset",
        extra_ref_count=0,
        native_prompt_boost=False,
    )
    assert t2i_rgba == f"{prefix} cute chibi sword icon {suffix}"

    one_ref = wrap_prompt_with_context(
        "turn into a 3D glossy icon",
        preserve_rgba=True,
        rgba_prefix=prefix,
        rgba_suffix=suffix,
        mode="create_asset",
        extra_ref_count=1,
    )
    assert "Using <image1> as reference, turn into a 3D glossy icon" in one_ref
    assert one_ref.startswith(prefix) and one_ref.endswith(suffix)

    multi_ref = wrap_prompt_with_context(
        "combine as a sticker badge",
        preserve_rgba=False,
        mode="create_asset",
        extra_ref_count=3,
    )
    assert multi_ref.startswith("Using reference images <image1> through <image3>,")
    assert "solid gray" not in multi_ref


def test_wrap_prompt_native_prompt_boost_toggle() -> None:
    boosted_remove = wrap_prompt_with_context(
        "",
        has_masked_hole_ref=True,
        mode="generative_fill",
        native_prompt_boost=True,
    )
    minimal_remove = wrap_prompt_with_context(
        "",
        has_masked_hole_ref=True,
        mode="generative_fill",
        native_prompt_boost=False,
    )
    assert "depth-of-field bokeh" in boosted_remove
    assert "depth-of-field bokeh" not in minimal_remove
    assert "Edit <image1> only" in minimal_remove

    boosted_asset = wrap_prompt_with_context(
        "sapphire crest icon",
        mode="create_asset",
        native_prompt_boost=True,
    )
    plain_asset = wrap_prompt_with_context(
        "sapphire crest icon",
        mode="create_asset",
        native_prompt_boost=False,
    )
    assert "crisp silhouette edges" in boosted_asset
    assert plain_asset == "sapphire crest icon"


def test_delta_lab_eliminates_repaint_interior_boundary_seam() -> None:
    """Fix spatially-varying interior shift even when RePaint keeps exterior delta at zero."""
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = np.zeros((h, w, 3), dtype=np.float32)
    grad[:, :, 0] = 110.0 + 0.12 * xx + 0.08 * yy
    grad[:, :, 1] = 116.0 + 0.10 * xx + 0.08 * yy
    grad[:, :, 2] = 138.0 + 0.08 * xx + 0.06 * yy
    orig = np.zeros((h, w, 4), dtype=np.uint8)
    orig[:, :, :3] = np.clip(np.round(grad), 0, 255).astype(np.uint8)
    orig[:, :, 3] = 255

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[48:208, 64:224] = 255

    # Exterior is identical to orig (median ext_ring delta == 0).
    # Interior has a spatially varying cooler/darker shift.
    gen = orig.copy()
    t = np.clip((yy - 48.0) / 160.0, 0.0, 1.0)
    shift_r = -5.0 * (1.0 - t) - 3.0 * t
    shift_g = -4.0 * (1.0 - t) - 2.0 * t
    shift_b = -1.0 * (1.0 - t) - 3.0 * t
    inside = mask == 255
    gen_f = gen[:, :, :3].astype(np.float32)
    gen_f[:, :, 0] = np.where(inside, gen_f[:, :, 0] + shift_r, gen_f[:, :, 0])
    gen_f[:, :, 1] = np.where(inside, gen_f[:, :, 1] + shift_g, gen_f[:, :, 1])
    gen_f[:, :, 2] = np.where(inside, gen_f[:, :, 2] + shift_b, gen_f[:, :, 2])
    gen[:, :, :3] = np.clip(np.round(gen_f), 0, 255).astype(np.uint8)

    corrected = calibrate_delta_lab(orig, gen, mask, ring_px=12, strength=1.0)

    # Measure interior recovery against the true natural gradient inside the mask (x=65..69).
    orig_in = orig[60:196, 65:69, :3].astype(np.float32).mean(axis=(0, 1))
    in_before = gen[60:196, 65:69, :3].astype(np.float32).mean(axis=(0, 1))
    in_after = corrected[60:196, 65:69, :3].astype(np.float32).mean(axis=(0, 1))

    err_before = float(np.linalg.norm(in_before - orig_in))
    err_after = float(np.linalg.norm(in_after - orig_in))
    assert err_after < err_before * 0.25
    assert err_after < 0.6


def test_delta_lab_preserves_distinct_foreground_object_color() -> None:
    """Distinct foreground objects touching the border (deltaE > 35) must not shift color."""
    h, w = 160, 160
    orig = np.full((h, w, 4), [25, 45, 110, 255], dtype=np.uint8)  # dark blue background
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[32:128, 32:128] = 255

    gen = orig.copy()
    gen[32:128, 32:128, :3] = [220, 40, 35]  # bright red object (deltaE >> 35)

    corrected = calibrate_delta_lab(orig, gen, mask, ring_px=12, strength=1.0)
    mean_before = gen[40:120, 40:120, :3].astype(np.float32).mean(axis=(0, 1))
    mean_after = corrected[40:120, 40:120, :3].astype(np.float32).mean(axis=(0, 1))
    assert float(np.linalg.norm(mean_after - mean_before)) < 2.0


def test_build_draft_context_preview_places_masked_patch_and_preserves_surroundings() -> None:
    """Wide-context preview places color-matched masked patch cleanly without touching exterior."""
    context_rgba = np.full((300, 400, 4), [40, 80, 120, 255], dtype=np.uint8)
    context_bbox = [100, 100, 500, 400]

    local_crop = np.full((120, 120, 4), [40, 80, 120, 255], dtype=np.uint8)
    anchor_bbox = [240, 190, 360, 310]

    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[30:90, 30:90] = 255

    draft = local_crop.copy()
    draft[30:90, 30:90, :3] = [200, 90, 60]

    out = build_draft_context_preview(
        context_rgba=context_rgba,
        context_bbox=context_bbox,
        local_crop_rgba=local_crop,
        local_mask=mask,
        anchor_bbox=anchor_bbox,
        draft_rgba=draft,
        feather_px=2,
        edge_blend=False,
    )
    assert out.shape == (300, 400, 4)
    # Surrounding context far outside anchor_bbox stays untouched.
    assert tuple(out[10, 10, :3]) == (40, 80, 120)
    # Exterior inside anchor_bbox outside mask stays untouched.
    assert tuple(out[100, 150, :3]) == (40, 80, 120)
    # Interior of mask reflects generated draft patch (mapped to [140+30..140+90, 90+30..90+90]).
    center_rgb = out[150, 200, :3]
    assert center_rgb[0] > 180 and center_rgb[1] < 110 and center_rgb[2] < 80


def test_mask_expand_outward_smooth_transition_and_safety_cap(tmp_path: Path) -> None:
    """Verify auto expand formula, safety cap, mode guards, halo ramp, and native dilation."""
    h, w = 240, 240
    mask = np.zeros((h, w), dtype=np.uint8)
    # 100x100 selection centered -> 1% * 100 = 1 -> clamped to 2 px; 70 px exterior margin.
    mask[70:170, 70:170] = 255

    assert resolve_mask_expand_px(mask, None, mode="generative_fill") == 2
    assert resolve_mask_expand_px(mask, -1, mode="generative_fill") == 2
    assert resolve_mask_expand_px(mask, 0, mode="generative_fill") == 0
    assert resolve_mask_expand_px(mask, 20, mode="generative_fill") == 20
    assert resolve_mask_expand_px(mask, -1, mode="generative_expand") == 0
    assert resolve_mask_expand_px(mask, -1, mode="global_edit") == 0
    assert resolve_mask_expand_px(mask, -1, mode="text_to_image") == 0
    assert resolve_mask_expand_px(mask, -1, mode="create_asset") == 0
    assert resolve_mask_expand_px(mask, 16, mode="generative_fill", lock_original_alpha=True) == 0

    # Zipper-guard inference expansion pushes draft-scale conditioning >= 16 * scale px outward.
    infer_draft = resolve_inference_expand_px(
        mask, composite_expand_px=2, target_w=120, target_h=120, mode="generative_fill"
    )
    assert infer_draft == 32
    assert resolve_inference_expand_px(
        mask, 2, 120, 120, mode="generative_fill", requested_expand_px=0
    ) == 0
    assert resolve_inference_expand_px(
        mask, 2, 120, 120, mode="generative_fill", lock_original_alpha=True
    ) == 0
    assert resolve_inference_expand_px(
        mask, 2, 120, 120, mode="generative_expand"
    ) == 0

    # Large mask in tight crop must cap expansion to preserve >= 12 px untouched exterior.
    tight_mask = np.zeros((200, 200), dtype=np.uint8)
    tight_mask[18:182, 18:182] = 255  # max exterior distance ~25 px -> safe_cap ~13 px
    capped = resolve_mask_expand_px(tight_mask, 40, mode="generative_fill")
    assert 0 < capped <= 14

    # Ultra-tight mask (margin < 12 px) caps to 0.
    full_tight = np.zeros((100, 100), dtype=np.uint8)
    full_tight[6:94, 6:94] = 255
    assert resolve_mask_expand_px(full_tight, -1, mode="generative_fill") == 0

    # Outward transition halo: solid inside original, monotonic ramp in ring, 0 outside dilated.
    expand_px = 12
    eff_mask, trans = compute_outward_transition_mask(mask, expand_px=expand_px, feather_px=4)
    assert np.array_equal(eff_mask, dilate_mask_outward(mask, expand_px))
    assert np.all(trans[mask == 255] == 1.0)
    assert np.all(trans[eff_mask == 0] == 0.0)
    # Walk from left outer dilated edge (x=58) inward to original border (x=70) at y=120.
    ramp = trans[120, 58:71]
    assert ramp[0] == 0.0 or ramp[0] < 0.05
    assert ramp[-1] == 1.0
    assert np.all(np.diff(ramp) >= -1e-6)
    assert 0.25 < float(ramp[len(ramp) // 2]) < 0.75

    # Composite with expansion paints halo smoothly and keeps 0 alpha outside eff_mask.
    orig = np.full((h, w, 4), [80, 90, 100, 255], dtype=np.uint8)
    gen = np.full((h, w, 4), [200, 120, 90, 255], dtype=np.uint8)
    out = composite_zero_bleed(
        orig, gen, mask, crop_w=w, crop_h=h, feather_px=4, edge_blend=False, mask_expand_px=expand_px
    )
    assert int(out[120, 120, 3]) == 255
    assert 0 < int(out[120, 64, 3]) < 255
    assert int(np.count_nonzero(out[eff_mask == 0, 3])) == 0
    assert int(np.count_nonzero(out[eff_mask == 0, :3])) == 0

    # Conditioning helper dilates both --mask and gray-hole ref consistently.
    crop_path = tmp_path / "crop.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(orig, mode="RGBA").save(crop_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    _, out_mask_path, out_ref_path = prepare_inpaint_mask_and_init(
        crop_path, mask_path, w, h, tmp_path / "cond", prefix="exp", mask_expand_px=expand_px
    )
    out_m = np.array(Image.open(out_mask_path).convert("L"))
    out_r = np.array(Image.open(out_ref_path).convert("RGBA"))
    assert int(out_m[120, 64]) == 255
    assert int(out_m[120, 40]) == 0
    assert tuple(int(v) for v in out_r[120, 64]) == (128, 128, 128, 255)
    assert tuple(int(v) for v in out_r[120, 40]) == (80, 90, 100, 255)


def test_diagonal_railing_zero_error_invariance_and_multiband_seam() -> None:
    """Verify Hermite/halo invariance on curved diagonal edges, FG protection, and MAD grain."""
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d_line = yy - 0.7 * xx - 60.0
    stripe = 40.0 + 180.0 * np.exp(-0.5 * (d_line / 14.0) ** 2)
    diag = np.zeros((h, w, 4), dtype=np.uint8)
    diag[:, :, 0] = np.clip(stripe * 0.9, 0, 255)
    diag[:, :, 1] = np.clip(stripe * 0.95, 0, 255)
    diag[:, :, 2] = np.clip(stripe * 1.0, 0, 255)
    diag[:, :, 3] = 255
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:216, 128:220] = 255

    # Path A (outward halo): exact 0.000 error when gen == orig.
    out_exp = composite_zero_bleed(
        diag, diag, mask, feather_px=4, edge_blend=True, grain_match=False, mask_expand_px=12
    )
    a_exp = out_exp[:, :, 3:4].astype(np.float32) / 255.0
    flat_exp = np.round(
        out_exp[:, :, :3].astype(np.float32) * a_exp
        + diag[:, :, :3].astype(np.float32) * (1.0 - a_exp)
    )
    assert float(np.abs(flat_exp - diag[:, :, :3]).max()) == 0.0

    # Path B (0-px mask Hermite continuation): < 1.0 mean seam error on curved diagonal stripe.
    out_0 = composite_zero_bleed(
        diag, diag, mask, feather_px=4, edge_blend=True, grain_match=False, mask_expand_px=0
    )
    a_0 = out_0[:, :, 3:4].astype(np.float32) / 255.0
    flat_0 = out_0[:, :, :3].astype(np.float32) * a_0 + diag[:, :, :3].astype(np.float32) * (1.0 - a_0)
    mean_seam_err = float(np.abs(flat_0[40:216, 124:140] - diag[40:216, 124:140, :3]).mean())
    assert mean_seam_err < 1.0

    # Distinct bright-red foreground object on dark-blue sky stays unshifted through full composite.
    bg = np.full((160, 160, 4), [25, 45, 110, 255], dtype=np.uint8)
    fg = bg.copy()
    fg[32:128, 32:128, :3] = [220, 40, 35]
    fmask = np.zeros((160, 160), dtype=np.uint8)
    fmask[32:128, 32:128] = 255
    out_fg = composite_zero_bleed(bg, fg, fmask, feather_px=4, edge_blend=True, grain_match=False)
    afg = out_fg[:, :, 3:4].astype(np.float32) / 255.0
    flat_fg = out_fg[:, :, :3].astype(np.float32) * afg + bg[:, :, :3].astype(np.float32) * (1.0 - afg)
    shift_fg = float(np.linalg.norm(flat_fg[40:120, 40:120].mean(axis=(0, 1)) - np.array([220.0, 40.0, 35.0])))
    assert shift_fg < 2.0

    # Test smooth_edge=False produces crisp 1px edge strictly on orig_mask (0 px outward bleed).
    out_crisp = composite_zero_bleed(
        diag, diag, mask, feather_px=4, edge_blend=True, grain_match=False, mask_expand_px=12, smooth_edge=False
    )
    assert int(np.count_nonzero(out_crisp[mask == 0, 3])) == 0
    assert int(np.count_nonzero(out_crisp[mask == 0, :3])) == 0
    ac = out_crisp[:, :, 3:4].astype(np.float32) / 255.0
    flat_crisp = out_crisp[:, :, :3].astype(np.float32) * ac + diag[:, :, :3].astype(np.float32) * (1.0 - ac)
    assert float(np.abs(flat_crisp[40:216, 124:140] - diag[40:216, 124:140, :3]).mean()) < 1.0

    # Quadrature MAD grain brings interior noise ratio close to exterior noise.
    rng = np.random.default_rng(123)
    noisy_orig = np.full((200, 200, 4), [120, 124, 130, 255], dtype=np.uint8)
    noise = rng.normal(0.0, 4.0, size=(200, 200))
    for ch in range(3):
        noisy_orig[:, :, ch] = np.clip(noisy_orig[:, :, ch] + noise, 0, 255).astype(np.uint8)
    smooth_gen = np.full((200, 200, 4), [120, 124, 130, 255], dtype=np.uint8)
    gmask = np.zeros((200, 200), dtype=np.uint8)
    gmask[48:152, 48:152] = 255
    matched = match_luminance_grain(noisy_orig, smooth_gen, gmask, ring_px=24, strength=1.0, seed=7)
    lab_o = cv2.cvtColor(noisy_orig[:, :, :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab_m = cv2.cvtColor(matched[:, :, :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    hp_o = lab_o[:, :, 0] - cv2.GaussianBlur(lab_o[:, :, 0], (0, 0), 1.2)
    hp_m = lab_m[:, :, 0] - cv2.GaussianBlur(lab_m[:, :, 0], (0, 0), 1.2)
    mad_ext = 1.4826 * float(np.median(np.abs(hp_o[gmask == 0] - np.median(hp_o[gmask == 0]))))
    mad_int = 1.4826 * float(np.median(np.abs(hp_m[gmask == 255] - np.median(hp_m[gmask == 255]))))
    ratio = mad_int / max(1e-5, mad_ext)
    assert 0.80 <= ratio <= 1.20


def test_large_mask_guards_and_context_mode_resolution() -> None:
    """Verify >=45% coverage auto-guards expansion, 48px cap, and context-mode selection."""
    # Large mask covering 64% of crop (80x80 inside 100x100).
    large = np.zeros((100, 100), dtype=np.uint8)
    large[10:90, 10:90] = 255
    assert 0.63 <= compute_mask_coverage(large) <= 0.65
    assert resolve_mask_expand_px(large, None, mode="generative_fill") == 0
    assert resolve_mask_expand_px(large, -1, mode="generative_fill") == 0
    assert resolve_inference_expand_px(large, 0, 50, 50, mode="generative_fill") == 0
    assert resolve_inference_expand_px(large, 0, 50, 50, mode="generative_fill", requested_expand_px=-1) == 0

    # Context mode resolution: auto large + non-remove prompt -> preserve_scene.
    assert resolve_mask_context_mode("auto", 0.60, "clean up background architecture") == "preserve_scene"
    assert resolve_mask_context_mode("auto", 0.60, "") == "gray_hole"
    assert resolve_mask_context_mode("auto", 0.60, "remove") == "gray_hole"
    assert resolve_mask_context_mode("auto", 0.25, "replace sky") == "gray_hole"
    assert resolve_mask_context_mode("preserve_scene", 0.10, "remove") == "preserve_scene"
    assert resolve_mask_context_mode("gray_hole", 0.80, "clean up background") == "gray_hole"

    # Small mask on huge document caps inference expansion at <= 48 px.
    huge = np.zeros((1000, 1000), dtype=np.uint8)
    huge[450:550, 450:550] = 255  # 1% coverage, huge margin, huge downscale factor (10x).
    inf_cap = resolve_inference_expand_px(huge, 4, 100, 100, mode="generative_fill")
    assert inf_cap == 48


def test_strip_negative_prompt_block_and_scene_preserving_wrap() -> None:
    """Verify negative clauses are stripped at cfg=1.0 and scene-preserving wrapper avoids gray-hole text."""
    zh = "Clean the indoor venue background thoroughly.\n负面要求：不要改变人物，不要保留灯架。"
    assert strip_negative_prompt_block(zh) == "Clean the indoor venue background thoroughly."

    en = "Keep architecture crisp and clean. Negative prompt: blurry, distorted wall, extra people"
    assert strip_negative_prompt_block(en) == "Keep architecture crisp and clean."

    only_neg = "Negative prompt: blurry, bad hands"
    assert strip_negative_prompt_block(only_neg) == only_neg

    wrapped = wrap_prompt_with_context(
        prompt=zh,
        spatial_hint="center [x: 10%-90%, y: 10%-90%]",
        mode="generative_fill",
        has_scene_preserve_mask=True,
        has_overview_ref=True,
        native_prompt_boost=True,
    )
    assert "Edit <image1>:" in wrapped
    assert "solid gray" not in wrapped.lower()
    assert "负面要求" not in wrapped
    assert "不要保留灯架" not in wrapped
    assert "<image2>" in wrapped

    wrapped_raw = wrap_prompt_with_context(
        prompt=en,
        mode="generative_fill",
        has_scene_preserve_mask=True,
        native_prompt_boost=False,
    )
    assert "Negative prompt" in wrapped_raw
    assert "solid gray" not in wrapped_raw.lower()


def test_detect_disjoint_mask_islands() -> None:
    """Verify disjoint islands decompose while contiguous or overlapping masks return None."""
    mask_two = np.zeros((3000, 3000), dtype=np.uint8)
    mask_two[150:400, 150:400] = 255
    mask_two[2400:2650, 2400:2650] = 255
    islands = detect_disjoint_mask_islands(mask_two, padding_ratio=0.35, max_render_dim=2048)
    assert islands is not None
    assert len(islands) == 2
    assert islands[0][1] < islands[1][1]
    for x1, y1, x2, y2 in islands:
        assert max(x2 - x1, y2 - y1) <= 2048

    # Single contiguous huge mask must return None.
    mask_one = np.zeros((3000, 3000), dtype=np.uint8)
    mask_one[200:2800, 200:2800] = 255
    assert detect_disjoint_mask_islands(mask_one, padding_ratio=0.35, max_render_dim=2048) is None

    # Close islands whose padded boxes overlap merge into 1 -> returns None.
    mask_close = np.zeros((2000, 2000), dtype=np.uint8)
    mask_close[500:700, 500:700] = 255
    mask_close[500:700, 720:920] = 255
    assert detect_disjoint_mask_islands(mask_close, padding_ratio=0.35, max_render_dim=2048) is None


def test_compute_tile_grid_and_stitch_refined_tiles_seamless() -> None:
    """Verify tile masking skips empty tiles and LAB-anchored cosine stitching eliminates seams."""
    mask = np.zeros((2200, 2200), dtype=np.uint8)
    mask[100:400, 100:400] = 255
    tiles_sparse = compute_tile_grid(2200, 2200, mask_alpha=mask, tile_size=1024, overlap=192)
    assert len(tiles_sparse) == 1
    assert tiles_sparse[0] == (0, 0, 1024, 1024)

    tiles_full = compute_tile_grid(2200, 2200, mask_alpha=None, tile_size=1024, overlap=192)
    assert len(tiles_full) >= 4

    # Synthetic base RGBA with custom alpha to verify alpha preservation.
    base = np.full((640, 1024, 4), [110, 118, 126, 200], dtype=np.uint8)
    t0_box = (0, 0, 640, 640)
    t1_box = (384, 0, 1024, 640)  # 256 px overlap [384..640]
    t0 = np.full((640, 640, 4), [110, 118, 126, 255], dtype=np.uint8)
    # Inject a strong +12 L exposure shift into Tile 1.
    lab1 = cv2.cvtColor(np.full((640, 640, 3), [110, 118, 126], dtype=np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab1[:, :, 0] = np.clip(lab1[:, :, 0] + 12.0, 0.0, 100.0)
    rgb1 = np.round(np.clip(cv2.cvtColor(lab1, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)).astype(np.uint8)
    t1 = np.dstack([rgb1, np.full((640, 640), 255, dtype=np.uint8)])

    stitched = stitch_refined_tiles(base, [(t0_box, t0), (t1_box, t1)], overlap=192, lab_anchor_sigma=40.0)
    assert stitched.shape == base.shape
    assert np.all(stitched[:, :, 3] == 200)

    lab_out = cv2.cvtColor(stitched[:, :, :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    left_l = float(lab_out[:, 380:384, 0].mean())
    right_l = float(lab_out[:, 640:644, 0].mean())
    assert abs(left_l - right_l) < 1.5
    max_col_step = float(np.abs(np.diff(lab_out[:, 360:660, 0].mean(axis=0))).max())
    assert max_col_step < 0.8


def test_delta_lab_no_stain_on_inverted_bg_mask_and_no_harmonic_cliff() -> None:
    """Verify inverted background masks do not bleed subject color and harmonic field has no cliff."""
    # Part A: dark background with isolated bright red foreground subject; inverted mask covers 80%+ & perimeter.
    h, w = 400, 600
    orig = np.full((h, w, 4), [35, 32, 30, 255], dtype=np.uint8)
    orig[100:340, 220:380, :3] = [210, 40, 50]  # bright red subject
    gen = np.full((h, w, 4), [35, 32, 30, 255], dtype=np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[100:340, 220:380] = 0  # subject unmasked, entire surrounding bg masked

    out_skipped = calibrate_delta_lab(orig, gen, mask, strength=1.0, skip_inverted_bg=True)
    assert np.array_equal(out_skipped, gen)

    # When explicitly disabled (e.g. generative_expand outpainting), calibration still runs.
    out_forced = calibrate_delta_lab(orig, gen, mask, strength=1.0, skip_inverted_bg=False)
    assert float(np.abs(out_forced.astype(np.float32) - gen.astype(np.float32)).max()) > 0.0

    # Part B: harmonic field on wide 100x2400 strip must taper smoothly with zero cutoff cliff.
    sh, sw = 100, 2400
    seed_map = np.zeros((sh, sw, 3), dtype=np.float32)
    weight_map = np.zeros((sh, sw), dtype=np.float32)
    seed_map[:, :10, :] = 15.0
    weight_map[:, :10] = 1.0
    field = _solve_harmonic_field(seed_map, weight_map, decay_sigma=180.0)
    profile = field[sh // 2, :, 0]
    assert float(profile[5]) > 10.0
    assert float(profile[1200]) < 0.05
    assert float(np.abs(np.diff(profile)).max()) < 0.3


def test_pad_and_unpad_aspect_rgba_preserves_exact_geometry() -> None:
    """Reflect-padding and unpadding preserve exact aspect ratio without stretching."""
    from backend.app.image_pipeline import pad_to_aspect_rgba, unpad_aspect_rgba

    src = np.zeros((804, 1920, 4), dtype=np.uint8)
    src[:, :, 3] = 255
    # High-contrast centered box at exact known pixel coordinates.
    src[200:604, 760:1160, :3] = 255

    for tw, th in ((1920, 800), (1920, 832)):
        padded, pad_box = pad_to_aspect_rgba(src, tw, th)
        assert padded.shape == (th, tw, 4)
        restored = unpad_aspect_rgba(padded, pad_box, 1920, 804)
        assert restored.shape == (804, 1920, 4)
        ys, xs = np.where(restored[:, :, 0] > 128)
        assert abs(float(ys.min()) - 200.0) <= 1.0
        assert abs(float(ys.max()) - 603.0) <= 1.0
        assert abs(float(xs.min()) - 760.0) <= 1.0
        assert abs(float(xs.max()) - 1159.0) <= 1.0
