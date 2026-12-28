# Project Decisions Log

> Concise log of confirmed architectural, workflow, and tooling decisions.
> Read on demand. Append new entries as `DEC-XXX`.

## DEC-001: Agent Rules & Shared Memory Structure
- **Status**: Accepted
- **Decision**: Use `AGENTS.md` at repository root for core universal rules, `.agents/rules/` for future modular rules, and `.agents/memory/` (`project-overview.md`, `decisions.md`, `progress.md`) committed to Git for shared project memory.
- **Rationale**: `AGENTS.md` is portable across Antigravity and other AI coding tools. Splitting memory into static overview vs. on-demand decisions/progress keeps always-on token usage low.

## DEC-002: Strict Portability & Zero-Hardcode Policy
- **Status**: Accepted
- **Decision**: Prohibit hardcoded absolute paths, OS-specific separators, hardcoded IPs/hosts/ports/URLs, usernames, and secrets across the entire repository; require externalized config (`.env` + `.env.example`) and cross-platform compatibility.
- **Rationale**: Anyone cloning the repository must be able to run it on any machine (Windows/macOS/Linux) without modifying source files.

## DEC-003: Language & Context Discipline
- **Status**: Accepted
- **Decision**: Author all rules, memory files, and repository artifacts in concise English while communicating with the user in Vietnamese. Auto-load `project-overview.md` and auto-update memory on significant milestones with a brief summary.
- **Rationale**: Concise English improves LLM instruction adherence and token efficiency while keeping the repository accessible for open/shared development.

## DEC-004: Photoshop Extension Platform — Thin ES5 CEP Panel
- **Status**: Accepted
- **Decision**: Target Windows Photoshop CC 2015–2025+ using a sideloaded CEP Panel (CSXS 6.0+ with `PlayerDebugMode=1`) authored in ES5-compatible JavaScript plus ExtendScript (`.jsx`), rather than UXP.
- **Rationale**: Guarantees 100% offline installation without Adobe Marketplace review or Creative Cloud, and avoids Chromium/Node runtime breakage across legacy CEP 6–8 (CC 2015–2019) through modern CEP 11–12.

## DEC-005: Local Backend Stack & Dual IPC Transport
- **Status**: Accepted
- **Decision**: Implement a standalone Python Local Backend (FastAPI + Pillow/OpenCV/NumPy) with 1-click local venv setup, communicating with the CEP Panel via configurable localhost HTTP plus an automatic File-Queue IPC fallback.
- **Rationale**: Offloads heavy image processing (adaptive cropping, feathering, color/edge blending) and `stable-diffusion.cpp` lifecycle management out of legacy CEP runtimes, while File-Queue IPC guarantees operation even when firewall rules block Photoshop loopback networking.

## DEC-006: Adaptive Hardware Profiles (4 GB VRAM Minimum Baseline)
- **Status**: Accepted
- **Decision**: Support automatic GPU/VRAM/RAM profiling with configurable tiers starting from a 4 GB VRAM / 16 GB RAM baseline (Low-VRAM On-Demand `sd-cli` with CUDA + `--diffusion-fa` + `--offload-to-cpu` + `--clip-on-cpu` + `--vae-tiling`, auto-releasing VRAM/RAM after each run) up to 16–24 GB+ VRAM (persistent `sd-server` Warm mode).
- **Rationale**: Prevents OOM crashes while running alongside Photoshop on 4 GB VRAM machines without sacrificing maximum speed on high-VRAM GPUs.

## DEC-007: Unified 5-Mode AI Pipeline & Non-Destructive Layer UX
- **Status**: Accepted
- **Decision**: Support all 5 Photoshop-equivalent & model-native modes on one unified pipeline (Generative Fill, Generative Expand, Global Image Edit, Multi-Reference Editing, Text-to-Image) with Variations. Output results as a standard non-destructive Photoshop Layer Group carrying a feathered selection Layer Mask and switchable Variation sub-layers, controlled via a 2-tier Simple + Advanced Drawer UI.
- **Rationale**: Unlocks Qwen-Image-2.1-Turbo's full multimodal editing capabilities, preserves native `.PSD` portability across any Photoshop version, and keeps the default UI clean while exposing pro controls when needed.

## DEC-008: Open Model Preset Architecture
- **Status**: Accepted
- **Decision**: Make `Qwen-Image-2.1-Turbo` (DiT GGUF + Qwen3-VL-8B LLM + mmproj + VAE + 8-step Turbo sigmas, `cfg=1.0`, `euler`) the flagship default preset, while designing an open preset registry for other quantizations (e.g., `Q3_K_XL`) and `stable-diffusion.cpp`-compatible GGUF models. Provide optional CLI download helper scripts while keeping runtime 100% offline.
- **Rationale**: Enables tuning quality vs. speed on low-VRAM hardware and future-proofs the extension beyond a single checkpoint.

## DEC-009: 3-Zone Hardware-Aware Adaptive Resolution & Built-in Tiled AI Upscaling
- **Status**: Accepted
- **Decision**: Enforce Qwen-Image-2.1's multiple-of-32 dimension rule with a 3-zone planner driven by a Hardware-Aware Max Cap (`768–1024px` on 4–6 GB VRAM, `1024–1536px` on 8–12 GB, up to native `2048×2048` / `2752px` on 16–24 GB+):
  1. Below `512px` floor: expand context padding to reach `512px` minimum without distorting small masks.
  2. Between `512px` and `Hardware_Max`: render at exact snapped crop dimensions (zero wasted compute, no upscaling needed).
  3. Above `Hardware_Max`: downscale crop to `Hardware_Max` for optimal model inference, then automatically run `stable-diffusion.cpp`'s native tiled ESRGAN upscaler (`--upscale-model`, `--upscale-tile-size 128`, defaulting to `4x_NMKD-Siax_200k` / `RealESRGAN_x4plus`, with `4x-UltraSharp` and `RealESRGAN_x2plus` presets) + Lanczos fit to exact Photoshop mask pixels.
- **Rationale**: Guarantees OOM-free execution on 4 GB VRAM while preserving 1:1 native sharpness on oversized masks without adding heavy PyTorch dependencies.

## DEC-010: 2-Stage Workflow — 3-Candidate Draft Preview → Seed-Locked Final HQ Re-render
- **Status**: Accepted
- **Decision**: Default panel workflow runs in two stages: (1) generate 3 fast, lowest-safe-quality draft previews (`512px` class, reduced steps) displayed in the panel with their saved seeds without touching Photoshop layers; (2) when the user picks a candidate, re-render from scratch inside the diffusion model using that locked seed at full target resolution and full 8 Turbo steps (triggering automatic AI upscale only if the mask exceeds `Hardware_Max`), then insert into a non-destructive Photoshop Layer Group + Layer Mask. Offer optional `Strict Layout Lock` (low-strength refine) in Advanced settings.
- **Rationale**: Maximizes iteration speed and user control on constrained VRAM while ensuring final output is true full-quality model synthesis rather than an upscaled blurry draft.

## DEC-011: Dual-View Context Input & 5-Layer Zero-Bleed Compositing
- **Status**: Accepted
- **Decision**: For localized masked edits, export two images from Photoshop simultaneously: (1) a clean, lightweight full-canvas overview (`global_overview.png`, ~512px, skipped if selection ≥ 70% of canvas) and (2) the padded local crop + exact selection alpha mask (`local_crop.png`, `local_mask.png`) anchored by integer bounding-box coordinates `[x1, y1, x2, y2]`. Feed both via Qwen-Image-2.1 multi-reference (`-r local_crop -r global_overview` + `--model-args qwen_image_2_1_prefix_cache_type=f16`) with relative spatial location hints in the prompt wrapper. Enforce zero-bleed alignment in post-processing via: integer coordinate placement, strict exterior zero-alpha clipping with inward-only feathering, Delta-LAB exterior-ring color/luminance drift calibration, optional grain/sharpness matching, and editable Photoshop Layer Mask output.
- **Rationale**: Solves local context blindness (global lighting, environment, perspective) while preventing AI drift outside the user's selection, color cast seams, and pixel misalignment.

## DEC-012: Packaging & Runtime — Native Windows Portable Primary + Optional Docker
- **Status**: Accepted
- **Decision**: Ship a self-contained **Native Windows Portable** setup (local portable Python/`uv` runtime + prebuilt `stable-diffusion.cpp` CUDA/Vulkan binaries inside one directory, requiring no system Python, CUDA Toolkit, or Docker Desktop) with **automatic background launch from the CEP Panel** (plus manual `start_backend.bat` for debugging). Provide an **optional** `docker/` (`Dockerfile` + `docker-compose.yml`) strictly for the Backend service on 32 GB+ RAM workstations, Linux hosts, or dedicated LAN GPU servers (CEP always remains natively installed in Photoshop; panel skips auto-launch when connected to an already-running/remote backend).
- **Rationale**: Eliminates Docker Desktop/WSL2's 2–4 GB RAM overhead and 5–10x NTFS `mmap` slowdown on the 16 GB RAM / 4 GB VRAM baseline while preserving easy zero-friction installation and future server-offload flexibility.

## DEC-013: End-to-End 32-bit RGBA Transparency Preservation
- **Status**: Accepted
- **Decision**: Preserve transparent backgrounds across the entire pipeline by exporting 32-bit RGBA PNGs from Photoshop, auto-detecting transparency (with a manual panel override, auto-disabled in Generative Expand), and triggering Qwen-Image-2.1's native RGBA prompt directive (`"This is an RGBA image with transparency... The image has alpha channel and the background is transparent."`). Make all downstream operations alpha-safe: edge-dilated RGB + separate Alpha channel tiled ESRGAN upscaling to eliminate fringe halos, opaque-only (`alpha > 200`) Delta-LAB/grain sampling, combined `ai_alpha * selection_inward_mask` compositing (plus optional `Lock Original Alpha`), and 32-bit RGBA import back into Photoshop.
- **Rationale**: Ensures cutouts, stickers, transparent layers, and isolated assets retain clean native transparency (including semi-transparent edges/hair/glass) without black/white matte corruption.

## DEC-014: Mask-Driven 4-Tier Model-Native Dynamic Resolution (Supersedes Default VRAM Capping in DEC-009)
- **Status**: Accepted
- **Decision**: Decouple resolution selection from VRAM hardware profiles. By default (`ENABLE_VRAM_SAFETY_CAP=false`), `HardwareProfile` tunes only engine mode and memory/offload flags (`sd-cli`/`sd-server`, `--diffusion-fa`, `--offload-to-cpu`, `--clip-on-cpu`, `--vae-tiling`), while `planner.py` selects dynamically from Qwen-Image 2.1's 4 native quality tiers (`0.5K`, `1K`, `1.5K`, `2K Max` up to `2048x2048` / `2752x1536` across all 7 official aspect ratios, all multiples of 32) based purely on the padded mask crop size:
  - Intermediate mask sizes round **up** to the next higher native tier and **Lanczos-downscale** to exact mask pixels (`downscale_fit=True`, `needs_upscale=False`).
  - Only crops exceeding the model's native `2K` tier trigger tiled ESRGAN upscaling (`needs_upscale=True`).
  - Emit a non-blocking `vram_warning` on the CEP panel whenever the chosen tier exceeds the profile's `vram_safety_max_dim`, and offer an opt-in `VRAM Safety Cap` toggle in Advanced settings.
- **Rationale**: Preserves full model-native fidelity without silently throttling resolution on low-VRAM GPUs, while giving users explicit safety control against OOM errors when needed.

## DEC-015: Dual Mask Conditioning for Arbitrary Photoshop Mask Shapes
- **Status**: Accepted
- **Decision**: For all masked editing modes (`generative_fill`, `generative_expand`, `multi_reference`) across both Stage 1 Draft and Stage 2 Final runs, generate exact-resolution `init_image` (32-bit RGBA) and `mask_image` (8-bit grayscale `L`, `255` = regenerate, `0` = keep untouched) via `prepare_inpaint_mask_and_init`. Pass them to `stable-diffusion.cpp` both as latent inpaint conditioning (`-i`, `--mask`, `--strength 1.0`, or `layout_lock_strength` when `strict_layout_lock=true`) and as a visual mask reference (`-r`) paired with explicit white/black prompt guidance.
- **Rationale**: Ensures the model directly sees and composes inside arbitrary shapes (concave stars, interior donut holes, disjoint islands, feathered curves) instead of only relying on post-hoc zero-bleed alpha clipping.

## DEC-016: Auto Selection/Layer-Mask Capture, Cosplay Style Presets, and Rounded Studio UI
- **Status**: Accepted
- **Decision**: Redesign the strict ES5 CEP panel around a rounded dark cosplay/photo/anime studio layout (cards, pill chips, violet-indigo primary CTA, collapsed Extra References and Advanced accordions). On clicking the primary action (`Generative Fill`), automatically refresh live document context and capture either active **Selection** or active **Layer Mask** plus the **Full-Canvas Overview** without requiring manual reference uploads. Add one-tap cosplay/photo style chips (`Match Original`, `Cosplay Photo`, `Anime / 2.5D`, `Cinematic`, `Magic VFX`).
- **Rationale**: Eliminates manual layer-adding friction, aligns the panel aesthetics with cosplay/anime retouching workflows, and keeps full multi-reference and advanced pro controls cleanly accessible on demand.

## DEC-017: Gray-Hole `<image1>`/`<image2>` Inpaint Conditioning, Full 8-Step Turbo Drafts, Smart VAE Tiling, and Empty-Prompt Auto-Remove (Refines DEC-015)
- **Status**: Accepted
- **Decision**:
  1. Replace raw `local_crop.png` and `mask_l.png` in `-r` with a single **solid neutral gray `(128,128,128,255)` hole-masked reference** (`*_ref_masked.png`) as `<image1>`, keep `-i *_init.png --mask *_mask_l.png --strength 1.0` for latent RePaint, pass `global_overview.png` as `<image2>` strictly for ambient lighting/palette context ("do not copy unrelated subjects"), and never append `mask_l.png` to `-r`.
  2. Use the full 8-step `qwen-image-2.1-turbo` sigma schedule (`draft_steps=8`) for both Draft and Final passes (4-step truncation caused distillation artifacts).
  3. Send unpadded `selection_bbox` alongside `bbox` from CEP so the backend plans once without double-padding into false Zone 3 upscaling.
  4. Gate `--vae-tiling` (with `--vae-tile-size 512`) strictly to renders where `max(width, height) > 640` to eliminate horizontal tile seams at draft size.
  5. Treat empty prompt (or pure remove keywords) in masked editing modes as automatic object removal; add Quick Prompts and a calm matte charcoal CEP layout with Click-to-Zoom Lightbox modal for draft candidates and input previews.
- **Rationale**: Empirically verified via real local `Qwen-Image-2.1-Turbo` inference across 4 scenarios (3-draft auto-remove, generative fill object addition, irregular polygon mask remove, and 32-bit RGBA asset), achieving `0 px` exterior bleed, elimination of self-attention object copying/overview leakage, and zero visible VAE seams.

## DEC-018: Dedicated Mask-Free `create_asset` Mode (Text & Text+Image Transparent RGBA)
- **Status**: Accepted
- **Decision**:
  1. Add a dedicated `create_asset` mode to the backend (`schemas.py`, `image_pipeline.py`, `main.py`) that strictly bypasses mask/crop/overview conditioning (`init_image=None`, `mask_image=None`, `composite_applied=False`), accepts either Text-only or Text + 1..10 explicit reference images (`-r`), defaults `preserve_rgba=True`, and supports selectable native output buckets (`0.5K`/`1K`/`1.5K`/`2K` × `1:1`/`3:4`/`4:3`/`16:9`/`9:16`).
  2. Add a clean 2-tab switcher (**`Edit / Fill`** | **`Create Asset`**) in the CEP panel with 6 asset presets (`3D Icon`, `Flat Icon`, `Sticker`, `Cosplay Prop`, `VFX Overlay`, `Extract Subject`), explicit inline Input Images tray (`+ File`, `+ Layer`, `Clear`), checkerboard previews in the 3-draft grid and Lightbox modal (`object-fit: contain` when RGBA), and kept the 2-stage 3-Draft -> Final HQ workflow.
  3. Add `QwenHost.importTransparentAsset(...)` in ExtendScript to insert mask-free 32-bit RGBA assets centered onto the active Photoshop document (inside a maskless `[Qwen Asset]` variation group) or open them directly as a new document when no document is open.
- **Rationale**: Enables seamless icon, sticker, prop, VFX overlay, and subject-extraction workflows using Qwen-Image-2.1's native RGBA transparency without manual masking or separate background-removal models. Verified live on both Text-only (`74.6%` transparent) and Text+Image sticker extraction (`90.9%` transparent).

## DEC-019: Segmented GPU Disk Streaming, On-Demand Backend Launch, Native Prompt Composer, and Docker Path Mapping
- **Status**: Accepted
- **Decision**:
  1. Remove `--clip-on-cpu` on `ultra_low` and run `--mmap --params-backend disk --segmented-compute on` with `prefix_cache_type="q8_0"` so `Qwen3-VL` streams layer-by-layer on GPU instead of forcing an unsegmented CPU graph (`segment 1/1`) that exhausts host RAM alongside Photoshop.
  2. Switch CEP panel startup to passive health-check only (`checkBackendPassive()`). Never auto-spawn the backend on panel open; launch strictly on user click (`Connect` or primary action button inside Photoshop) or manual external startup (`scripts/start_backend.bat` / Docker).
  3. Add a zero-VRAM `native_prompt_boost` toggle (default ON) composing Qwen-Image-2.1-Turbo Work-Order prompts (positive constraints tuned for `cfg=1.0`, explicit `<image1>`/`<image2>` roles, official RGBA framing).
  4. Fix Docker runtime packaging (`LD_LIBRARY_PATH=/app/bin/stable-diffusion.cpp`, `ENABLE_VRAM_SAFETY_CAP=false`) and add bidirectional Windows host ↔ Linux container path remapping for `runtime/jobs/`, `runtime/ipc/`, and `models/`.
- **Rationale**: Prevents `qwen3vl segment 1/1 failed during workspace allocation` OOM errors on 16 GB RAM hosts running Photoshop, respects user control over backend lifecycle, maximizes Turbo prompt fidelity with zero VRAM tax, and makes the optional Docker backend interoperable with Windows Photoshop.

## DEC-020: Timeout Non-Fallback, Single-GPU Lock, `--attn-type flash`, and Stage-Accurate Progress
- **Status**: Accepted
- **Decision**:
  1. Never treat HTTP `xhr.ontimeout` as `isNetworkError=true` in the CEP IPC client (prevents duplicate File-IPC resubmission of long-running jobs while the original `sd-cli` process is still occupying the GPU), and raise generation request timeouts to configurable `GENERATION_TIMEOUT_MS=1800000` (30 min).
  2. Enforce a single-GPU serialization lock (`SDRunner._gpu_lock`) around every `sd-cli` subprocess invocation so concurrent requests cannot thrash VRAM.
  3. Replace deprecated `--diffusion-fa` with `--attn-type flash` across all hardware profiles (empirically 2.54x faster `encode_prompt` on `Qwen3-VL` with zero deprecation warnings), keeping `--offload-to-cpu --mmap --params-backend disk --segmented-compute on` and `prefix_cache_type=q8_0` on `ultra_low`.
  4. Track `sd-cli` stage transitions (`vae_encode` -> `prompt_encode` -> `sampling` -> `vae_decode`) and ignore VAE spatial tile counters (`1/14..14/14`) so the CEP progress bar never jumps to 99% and stalls.
  5. Use canvas-clipped `req.bbox` with `padding=0` for resolution planning when Photoshop provides both `bbox` and `selection_bbox` (still deriving `spatial_hint` from `selection_bbox`), and surface `vramWarningBanner` in the main hero card.
- **Rationale**: Directly resolves `File-IPC request timed out` and double-process VRAM thrashing observed on `1.5K` (`992x2048`) edits on 4 GB VRAM GPUs while eliminating misleading progress freezes and cutting prompt-encoding overhead.

## DEC-021: 1024px VAE Tiling Gate and Adaptive `f16` Prefix Cache for `<= 1K`
- **Status**: Accepted
- **Decision**:
  1. Raise the smart `--vae-tiling` threshold from `> 640px` to `> 1024px` and increase `--vae-tile-size` from `512` to `1024` in `SDRunner.build_cli_command`.
  2. Automatically use `qwen_image_2_1_prefix_cache_type=f16` for renders within Tier `0.5K`/`1K` (`max(width, height) <= 1376` and `width * height <= 1_150_000`), falling back to `profile.prefix_cache_type` (`q8_0` on `ultra_low`) above `1K`.
- **Rationale**: Eliminates the vertical VAE tile seam observed at `x=497` on `992x2048` (`1.5K`) renders caused by splitting the width into two `512px` tiles, while maximizing reference-conditioning precision on `<= 1K` renders without overflowing 4 GB VRAM.

## DEC-022: One-Sided Harmonic Boundary Color Matching in Float32 CIE LAB & C1 Smoothstep Feather
- **Status**: Accepted
- **Decision**:
  1. Upgrade `calibrate_delta_lab` in `backend/app/image_pipeline.py` to operate in full `float32` CIE LAB (`L in [0, 100]`, `a, b in [-127, 127]`) eliminating `uint8` quantization steps.
  2. Keep Pass 1 (global exterior-ring median subtraction) and add Pass 2 (one-sided masked Gaussian smoothing on each side of the border, nearest-exterior pixel pairing via `cv2.distanceTransformWithLabels`, edge-aware CIE76 weighting `exp(-0.5 * (deltaE / 16)^2)` hard-zeroed above `deltaE > 35`, softly clamped residuals, and a 5-scale normalized Gaussian diffusion pyramid `(4, 14, 48, 140, 320)`).
  3. Upgrade `match_luminance_grain` to full `float32` CIE LAB with `np.round` (eliminating `uint8` truncation darkening of `~0.5` RGB across the entire interior).
  4. Upgrade `compute_inward_feather_mask` ramp to C1 smoothstep (`t^2 * (3 - 2t)`) while retaining strict `0.0` exterior clipping.
- **Rationale**: RePaint preserves exterior pixels (`ext_ring delta ≈ 0`), leaving spatially-varying interior luminance/tint shifts uncorrected under global-only Delta-LAB; Pass 2 + float32 grain eliminate the visible rectangular seam (verified on real production `composite_zero_bleed`: boundary RGB L2 dropped `4.17 -> 0.83` vs natural gradient `0.37`, `0 px` bleed) while leaving distinct foreground objects (`deltaE > 35`) untouched.

## DEC-023: Deterministic Windows `/shutdown`, `waitForOffline` Restart, and ICC Profile Pass-Through
- **Status**: Accepted
- **Decision**:
  1. In `_schedule_process_shutdown`, run `on_before_exit` (`ipc_watcher.stop`) and call `os._exit(0)` on Windows (`os.name == "nt"`), keeping `SIGTERM` on POSIX so detached `uvicorn` backends always release their port immediately.
  2. Add `BackendLauncher.prototype.waitForOffline(...)` and gate `restartLocalBackend` on confirming the old backend stopped before calling `ensureRunning`; otherwise surface an explicit error rather than silently staying attached to stale code.
  3. Add `alignImportedColorProfile(srcDoc, targetDoc)` in `cep-extension/host/main.jsx` to assign matching color profile names (without converting RGB values) before `duplicate(targetDoc)` in both Edit/Fill and Create Asset imports.
- **Rationale**: Prevents stale background backends from surviving **Restart** and serving old pipeline code, and guarantees zero ICC color-space conversion mismatch on AdobeRGB/Display P3/16-bit Photoshop documents.

## DEC-024: DPI-Safe ActionManager `#Pxl` Anchoring and Per-Session Layer Groups
- **Status**: Accepted
- **Decision**:
  1. Align opened result PNG DPI metadata to `targetDoc.resolution` using `ResampleMethod.NONE` before measuring `padLeft`/`padTop` and duplicating into `targetDoc` (`alignImportedResolution`).
  2. Replace `layer.translate(new UnitValue(..., "px"))` with Photoshop ActionManager `move` using explicit `#Pxl` unit doubles (`moveActiveLayerByPx`) plus a post-move bounds verification pass (`anchorLayerExactPx`), executed **before** placing the layer inside the masked Layer Group.
  3. Scope `state.activeGroupName` with a 4-char session suffix (`[xxxx]`) and reset variation counters on each new draft session so new selections never inherit an older Layer Group mask.
- **Rationale**: Fixes Photoshop import drift on high-DPI documents (e.g. 300 PPI vs 72 PPI `UnitValue("px")` scaling) and prevents new Edit/Fill results from being clipped by a previous session's group mask.

## DEC-025: Wide-Context Draft Previews and Standalone CEP Modeless Preview Window
- **Status**: Accepted
- **Decision**:
  1. Export an expanded surrounding slice (`context_preview.png`, padded ~95% / min `260px` around selection, capped at `1440px`) from Photoshop in `exportDualViewAssets`.
  2. Composite each Stage 1 draft seamlessly onto that surrounding context slice on the backend (`build_draft_context_preview` using `composite_zero_bleed` with `grain_match=False`), returning `context_preview_path` per candidate, `context_before_path`, and normalized `context_mask_rect`.
  3. Register a standalone `<Type>Modeless</Type>` CEP extension (`com.qwen.image.photoshop.preview`, default `1180x780`, resizable up to `3840x2160` with **Fullscreen** toggle) that renders outside the narrow docked panel with **Wide Context / Mask Crop**, **Before / After** (hold Space), **Mask Box** overlay, zoom/pan, candidate switcher, and direct **Apply Final HQ** back to the main panel via `CSEvent` + atomic `preview_state.json`.
- **Rationale**: Lets users judge color, lighting, and geometry blending against the real surrounding photo at full screen size instead of a cramped cropped thumbnail inside the docked panel.

## DEC-026: Adaptive Outward Mask Expansion and C1 Smoothstep Transition Halo
- **Status**: Accepted
- **Decision**:
  1. Add `resolve_mask_expand_px`, `dilate_mask_outward` (elliptical structuring element), and `compute_outward_transition_mask` (C1 smoothstep ramp `t^2 * (3 - 2t)` across the outward halo while keeping the original user mask solid) to `backend/app/image_pipeline.py`.
  2. Default CEP UI `Mask Expand px` (`maskExpandInput`) to **`-1` (Auto)**: `clamp(round(0.025 * min(sel_w, sel_h)), 8, 24)` px for `generative_fill`/`multi_reference` when `lock_original_alpha=False` (and `0` on Auto when `preserve_rgba=True`, or for `create_asset`/`text_to_image`/`global_edit`/`generative_expand`). Always cap expansion to `max(0, max_ext - 12)` so Delta-LAB exterior-ring calibration retains >= 12 px of untouched exterior pixels. `0` preserves exact original 0-px exterior clipping.
  3. Dilate at native mask resolution in `prepare_inpaint_mask_and_init` (matching both `--mask` and gray-hole `*_ref_masked.png`), calibrate color/grain against `eff_mask` in `composite_zero_bleed`, and forward `mask_expand_px` to `build_draft_context_preview`, `DraftResponse`/`FinalResponse`, and Photoshop ExtendScript (`selection.expand(expandPx + 2)` before `addLayerMaskFromSelection()` with no double feather).
- **Rationale**: Produces Photoshop Generative Fill-style seamless outward transition halos without clipping soft edges or sacrificing Delta-LAB exterior sampling, while preserving full backwards compatibility (`mask_expand_px=0`).

## DEC-027: Zero-Bias Hermite/Halo Delta-LAB, Multi-Band Laplacian Blending, and Quadrature MAD Grain
- **Status**: Accepted
- **Decision**:
  1. Replace one-sided `sigma=2.5` boundary differencing in `calibrate_delta_lab` with two zero-bias paths:
     - **Path A (outward halo present)**: exact same-pixel (`delta_x = 0, delta_y = 0`) residual `GaussianBlur(orig_lab, 2.0) - GaussianBlur(work_lab, 2.0)` on `(eff_mask > 0) & (orig_mask == 0)` (`0.000` error on diagonal stripes when `gen == orig`).
     - **Path B (`expand == 0`)**: 2nd-order Hermite/Trapezoidal gradient continuation `orig(n) + 0.5 * (grad_ext(n) + grad_int(b)) . (b - n)` with adaptive interior sampling depth (2..14 px on flat areas, 2..4 px on steep edges) and CIE76 + gradient-agreement weighting.
  2. Add float32 Burt & Adelson `multiband_laplacian_blend` inside `composite_zero_bleed` for opaque RGB scenes (`edge_blend=True`, `lock_original_alpha=False`), replacing removed-object pixels inside `mask_fit` (and `deltaE > 35` halo pixels) with `working` so deleted objects never leak into coarse bands, and gating distinct foreground objects back to crisp `working` colors & alpha.
  3. Upgrade `match_luminance_grain` to robust MAD-to-MAD quadrature L+chroma grain calibrated against the identical `sigma=1.2` high-pass filter with lag-1 horizontal autocorrelation matching (default `grain_strength=1.0` in `FinalRequest`, enabled in `build_draft_context_preview`).
- **Rationale**: Eliminates the ±15 RGB artificial vertical notch across diagonal railings/edges caused by the ~7 px one-sided blur offset, eliminates Mach-band contrast kinks from single-band alpha feathering, and eliminates the smooth-vs-grainy sensor-noise cliff across real photos (`dE_step 0.46 -> 0.37`, `grain_ratio 0.44..0.82 -> 0.88..1.02`, `rail_notch` cut 2.4–3×, `0 px` bleed).

## DEC-028: Decoupled Zipper-Guard Inference Expansion, Crisp Edge Compositing, and `Smooth Edge` Toggle
- **Status**: Accepted
- **Decision**:
  1. Tighten `resolve_mask_expand_px` Auto formula from `clamp(round(0.025*min(w,h)), 8, 24)` to `clamp(round(0.01*min(w,h)), 2, 6)` px so outward compositing stays tight and crisp.
  2. Add `resolve_inference_expand_px` pushing model inference conditioning (`--mask` and `*_ref_masked.png`) outward by `max(composite_expand + 12, round(16 * scale))` (capped at `max_ext - 16`) with `soft_ref_edge_sigma=1.5` on the gray-hole reference edge (keeping `--mask` crisp binary), so any 16-px DiT/VAE RePaint boundary zipper falls completely outside the composited mask and is discarded.
  3. Remove the wide 5-level `multiband_laplacian_blend` from the default `composite_zero_bleed` path (retaining the function in the module) in favor of detail-preserving C1 smoothstep transitions + zero-bias Hermite/halo Delta-LAB + quadrature MAD grain matching.
  4. Add a `smooth_edge: bool = True` API field and **`Smooth Edge Transition`** toggle (`smoothEdgeToggle`) in the CEP Advanced Drawer (`ON`: tight smooth C1 transition + `2..6 px` Auto halo; `OFF`: crisp `1 px` exact-mask edge with `mask_expand_px=0`, zero softening).
- **Rationale**: Live A/B `sd-cli` testing on `2b2d21a46e3f` proved the blotchy horizontal smear came from pasting a `4.2 px` (0.5 VAE cell) stitched RePaint zipper into a 5-level pyramid blur; pushing the inference boundary out by 1 full 16-px DiT patch and compositing cleanly discards 100% of the zipper while preserving detail and sharpening diagonal railings (`rail_notch +0.64 -> +0.38`).

## DEC-029: 5-Pillar General Large-Mask Pipeline and Seamless Hi-Res Tiled Refine
- **Status**: Accepted
- **Decision**:
  1. **Scene-Preserving Large-Mask Mode (`mask_context_mode`)**: Auto-switch `<image1>` from gray-hole (`*_ref_masked.png`) to the clean un-grayed crop (`*_init.png`) when `mask_coverage >= 0.45` and `not is_remove_intent(prompt)`, keeping `-i init --mask mask_l --strength 1.0` so unmasked pixels remain locked while Qwen3-VL preserves real scene lighting/architecture. Expose `Auto` / `Preserve Scene` / `Gray Hole` in the CEP panel (`maskContextSelect`).
  2. **Topology-Aware Expansion Guard**: Return `0 px` on Auto expansion in both `resolve_mask_expand_px` and `resolve_inference_expand_px` whenever `mask_coverage >= 0.45` (protecting unmasked foreground islands/subjects), and cap `resolve_inference_expand_px` at `<= 48 px` on high-MP small masks.
  3. **Automatic Multi-Island Decomposition (`detect_disjoint_mask_islands`)**: When a Zone 3 (`> 2K`) mask has `>= 2` disjoint merged islands whose combined padded boxes cover `< 45%` of the crop and each fits within `<= max_render_dim`, render and composite each island independently at native 1:1 resolution (skipping ESRGAN upscale and preserving untouched pixels between islands).
  4. **Adaptive Draft Tier (`draft_tier`) & Auto Hi-Res Tiled Refine (`tiled_refine`)**: Allow `0.5K` (default) or `1K` Draft previews (`draftTierSelect`) with scale badge in the standalone preview window. For contiguous Zone 3 masks (`upscale_factor >= 1.35`), automatically run Pass 2 tiled `sd-cli` refinement by default (`tiled_refine=True`, opt-out via toggle; `tile_size=1024`, `overlap=192`, `strength=0.35`, skipping empty tiles) stitched via Low-Frequency CIE LAB anchoring (`sigma=40`) + 2D separable Cosine/Hann overlap blending (`stitch_refined_tiles`).
  5. **Prompt Hygiene at `cfg=1.0`**: Strip trailing negative-prompt blocks (`负面要求`/`Negative prompt`) via `strip_negative_prompt_block` when `native_prompt_boost=True`, omit "solid gray masked region" phrasing in Scene-Preserving mode, and upgrade the CEP `Clean BG` quick prompt to positive Work-Order phrasing.
- **Rationale**: Verified via live 1K Scene-Preserving proof and live 2-tile seam benchmark (`512x512`, `128 px` overlap, `3/3` Turbo steps, `16.0s/tile`): zero visible tile seam across wood slats, ceiling lights, and fine hair/ribbons, `p50 = 1.41 RGB`, `meanL2 = 2.06 -> 1.82` with Low-Freq LAB anchoring, and Laplacian sharpness nearly doubled (`30.6 -> 57.5`).

## DEC-030: Option D — Ghibli Summer Meadow & Clear Sky Panel Redesign
- **Status**: Accepted
- **Decision**:
  1. Remove the multi-chip `Quick` and `Style` rows from `Edit / Fill`, leaving a single precision **`Clean Background`** pill (`cleanBgBtn`) paired with a live mask/tier badge (`liveMaskPill`). Clicking fills a positive Work-Order background cleanup prompt optimized for `Qwen-Image-2.1-Turbo` (`cfg=1.0`, zero negative clauses); clicking again clears it back to Auto-Remove.
  2. Reorganize settings from a single monolithic drawer into 3 crisp collapsible accordion cards with live summary pills: **`Mask & Quality`** (`maskContextSelect`, `draftTierSelect`, `smoothEdgeToggle`, `tiledRefineToggle`, `grainMatchToggle`, `lockAlphaToggle`, `edgeBlendSelect`, `maskExpandInput`, `maskFeatherInput`, `contextPaddingInput`, `rgbaToggle`), **`Extra References (0/10)`**, and **`Engine & Hardware`** (readouts, `modeSelect`, `hardwareProfileSelect`, presets, `draftFinalModeSelect`, steps, seed + lock, `nativePromptToggle`, `vramSafetyCapToggle`, `Free VRAM`/`Restart`/`Stop`).
  3. Apply the bright anime-nature **Ghibli Summer Meadow & Clear Sky** theme using 100% offline CSXS 6+-safe CSS (sky-blue to mint-meadow gradient, inline SVG data-URI clouds and translucent bottom botanical leaves, frosted cloud-white cards, sky-cerulean to leaf-emerald gradients, pure-CSS pill toggle switches with zero `gap` and zero CSS custom properties).
- **Rationale**: Eliminates visual clutter in the main editing workflow, separates creative mask/quality knobs from infrequent engine controls, and delivers a cheerful, airy anime nature workspace while preserving strict CC 2015–2025+ (CSXS 6+ / ES5) compatibility.

## DEC-031: Inverted-Background Delta-LAB Guard and Smooth Harmonic Distance Envelope
- **Status**: Accepted
- **Decision**:
  1. Add `_is_inverted_background_mask(mask)` (`coverage >= 0.45` and `border_ratio >= 0.35`) and skip `calibrate_delta_lab` when `skip_inverted_bg=True` (forwarded from `composite_zero_bleed` and `build_draft_context_preview`, disabled only for `generative_expand`).
  2. Replace the binary `acc_den > 1e-7` cutoff in `_solve_harmonic_field` with smooth Tikhonov-regularized division (`acc_num / (acc_den + 1e-4)`) multiplied by a smooth C∞ Gaussian distance envelope (`decay_sigma=180.0`) from seeded boundary pixels.
- **Rationale**: On real 21 MP inverted-mask session `d4654e25f43a` (`mask_cov=80.5%`, `border_ratio=91.5%`), the raw model output was spotless, while Pass 2 Delta-LAB extrapolated the isolated red/white foreground subject (`+22..+42 RGB`) out to the `~1440 px` Gaussian support edge and dropped abruptly to `0` at `acc_den <= 1e-7`, causing a curved magenta stain/cliff. The guard and envelope eliminate both root causes mathematically.

## DEC-032: Visible Python Activity Console, Live `sd-cli` Streaming & Elapsed Heartbeat
- **Status**: Accepted
- **Decision**:
  1. Add a **`Show Python Console`** toggle (`showConsoleToggle`, enabled by default, persisted in `localStorage`) in *Engine & Hardware*. `BackendLauncher.ensureRunning` always spawns `entry.pythonBin` directly with `-u` (`PYTHONUNBUFFERED=1`) and `QWEN_SHOW_CONSOLE=1`/`0` (avoiding `cmd.exe /c start` which silently fails inside `CEPHtmlEngine`). On Windows, `backend/app/main.py` calls `_attach_visible_windows_console()` (`AllocConsole` + `ShowWindow(SW_SHOW)` + `CONOUT$` stream & logging handler rebinding). Also add `-u` to `scripts/start_backend.bat`.
  2. Replace newline-only pipe iteration in `SDRunner._run_subprocess` with `_iter_output_lines` splitting on both `\r` and `\n`, stream every `sd-cli` line live to timestamped Python stdout (`_emit_console`), add concise `[QWEN]` pipeline stage logs in `main.py`, and run a 10-second elapsed-time heartbeat thread that updates both stdout and Photoshop's progress text during long Step 1 / prefix-cache builds.
- **Rationale**: Gives users immediate visual confirmation that Python and `sd-cli` are actively progressing instead of appearing frozen during multi-minute Tier 2K renders on 4 GB VRAM GPUs.

## DEC-033: Automatic VRAM OOM Safe-Tier Recovery & `ultra_low` Smart Cap Default
- **Status**: Accepted
- **Decision**:
  1. Add `is_vram_oom_error(exc)` in `backend/app/sd_runner.py` matching CUDA/Vulkan OOM and graph-buffer allocation failure markers.
  2. In `BackendService.run_final`, catch VRAM OOM during Pass 1 when `max(final_w, final_h) > profile.vram_safety_max_dim`, re-plan automatically with `vram_safety_cap=True` (safe `1K` tier + ESRGAN upscale + Hi-Res Tiled Refine), re-prepare conditioning at the safe resolution, and retry once instead of returning HTTP 500. During Pass 2 Hi-Res Tiled Refine, gracefully fall back to the clean ESRGAN-upscaled output (`tiled_refined=False`) on VRAM OOM.
  3. In the CEP panel (`cep-extension/client/js/app.js`), persist `vramSafetyCapToggle` in `localStorage` (`qwen_vram_safety_cap`) and auto-enable it on `ultra_low` profiles when the user has not saved an explicit override.
- **Rationale**: Prevents 8.5–10 GB `transformer_blocks.0` workspace allocation crashes when running Tier 2K edits on <= 6 GB VRAM GPUs while keeping explicit opt-out control and zero regressions on higher-VRAM systems.

## DEC-034: True-Pixel Auto-RGBA, Area-Aware VRAM Cap, Smart 2x Upscale & Gentle Tiled Refine
- **Status**: Accepted
- **Decision**:
  1. **True-Pixel Auto-RGBA**: In `cep-extension/client/js/app.js`, stop auto-checking `rgbaToggle` from `docContext.hasTransparency` (which falsely triggers on unlocked `Layer 0` / PNG documents) and send `preserve_rgba: null` unless the user explicitly toggles it, so backend `_detect_preserve_rgba()` relies solely on real exported pixel alpha.
  2. **Area-Aware `VRAM Safety Cap`**: In `backend/app/planner.py`, allow `vram_safety_cap=True` (`allow_area_relaxation=True`) to render ultrawide/compact crops natively up to `1.5K` when `crop_w * crop_h <= int(vram_safety_max_dim^2 * 1.65)` (~1.73 MP on `ultra_low`), avoiding unnecessary downscale -> ESRGAN 4x -> downscale cycles on `1920x804` scenes. CUDA OOM recovery passes `allow_area_relaxation=False` to guarantee strict step-down to `1K`.
  3. **Smart 2x Upscaler**: For modest Zone 3 enlargements (`upscale_factor <= 1.8`) using the default 4x upscaler preset, automatically select `realesrgan-x2plus` when available (preventing 4x oversharpening/ringing).
  4. **Gentle Tiled Refine**: Raise Pass 2 `Hi-Res Tiled Refine` auto-activation gate to `upscale_factor >= 1.45` and `target_w * target_h > 2_500_000` (~2.5 MP), lower default `tiled_refine_strength` from `0.35` to `0.22`, soften its prompt to preserve smooth surfaces, and forward `preserve_rgba` consistently to refine tiles.
- **Rationale**: Eliminates unintended sky transparency cutouts and foliage alpha-blue fringing on opaque documents (reproduced on `192fa9b36bf5`), and removes mosaic/oversharpened/jagged artifacts caused by chaining downscale -> 4x ESRGAN -> aggressive `0.35` tiled refine on modest Full HD frames.

## DEC-035: Aspect-Preserving Pad/Crop, Nearest-Multiple Relaxation & Locked `global_edit` Strength
- **Status**: Accepted
- **Decision**:
  1. Add `pad_to_aspect_rgba` (uniform scale + `cv2.BORDER_REFLECT_101` centered padding) and `unpad_aspect_rgba` (crop padded region back to exact target pixels) in `backend/app/image_pipeline.py`.
  2. Switch B2 area-aware relaxation in `backend/app/planner.py` from `_snap_ceil` to nearest `snap_multiple` (e.g. `1920x804 -> 1920x800` instead of `1920x832`).
  3. Add `global_edit_strength: float = 0.70` to `DraftRequest`/`FinalRequest` (`backend/app/schemas.py`) and wire `global_edit` in `backend/app/main.py` to pass the reflect-padded `init_image` + `strength` (for both Draft, Final, and OOM fallback), then unpad/crop output back to exact aspect-matched pixels before upscaling/saving.
- **Rationale**: Eliminates the ~3.4% vertical stretch and `+7.58 px` shift measured via ECC on `5f5a7311e43a` (`1920x832 -> 1920x804`), locks pixel-accurate geometry in `global_edit`, and suppresses residual diffusion noise on flat regions (sky/walls).
