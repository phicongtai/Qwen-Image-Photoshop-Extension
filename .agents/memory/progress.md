# Project Progress

> Tracks current project state, recent milestones, and immediate next steps.
> Read on demand. Keep entries brief and prune obsolete items.

## Current State

- End-to-end implementation complete across backend core, Dual-View RGBA zero-bleed pipeline, FastAPI + File-Queue IPC, ES5 CEP extension (CC 2015–2025+), portable Windows scripts, optional Docker stack, and README documentation.
- Cross-layer contract alignment fixes (schemas, REST-style File-IPC routes, CEP `anchor_bbox`, canonical model/upscaler asset filenames, Docker Compose volume resolution, and `.gitignore`) verified via full automated suites.
- Ready for user runtime asset download (`stable-diffusion.cpp` binaries + `Qwen-Image-2.1-Turbo` GGUF + ESRGAN upscalers) and live Photoshop testing.

## Completed Milestones

- [x] Established universal `AGENTS.md` with strict zero-hardcode/portability rules and workflow guardrails.
- [x] Initialized `.agents/memory/` (`project-overview.md`, `decisions.md`, `progress.md`) and baseline `.gitignore`.
- [x] Completed full architectural discovery & design interview (`DEC-004` through `DEC-013`).
- [x] Implemented and merged **PR #1** (`feat/backend-core`): `.env.example`, config, hardware profiler, 3-zone planner, model/upscaler presets, `SDRunner`, and 23 unit tests.
- [x] Implemented and merged **PR #3** (`feat/cep-extension`): strict ES5 CEP panel (CSXS 6.0+), dual HTTP + File-Queue IPC client, silent backend auto-launcher, ExtendScript Dual-View RGBA host, and static validator.
- [x] Implemented and merged **PR #4** (`feat/packaging-and-docs`): Native Windows Portable setup script, offline CEP sideload installer, optional asset downloader, manual launcher, optional Docker stack, README, and packaging validator.
- [x] Implemented and merged **PR #5** (`feat/image-pipeline-and-api`, re-opened from closed stacked PR #2): Dual-View RGBA zero-bleed pipeline, Pydantic v2 schemas, atomic File-Queue IPC watcher, FastAPI service, and pipeline/API/IPC tests.
- [x] Integrated cross-layer contract alignment, canonical asset filename parity, `.gitignore` runtime ignores, and cross-layer integration tests.
- [x] Upgraded resolution planner to mask-driven 4-tier native Qwen-Image 2.1 tiers (`0.5K` / `1K` / `1.5K` / `2K Max`, decoupled from VRAM caps by default) with opt-in `VRAM Safety Cap` and non-blocking CEP panel warnings (`DEC-014`).
- [x] Added dual mask conditioning (`-i`, `--mask`, visual `-r` mask reference, and white/black prompt guidance) across both Draft and Final passes so arbitrary mask shapes (stars, donut holes, disjoint islands, feathered curves) are guided during inference and clipped zero-bleed (`DEC-015`).
- [x] Redesigned CEP panel into rounded dark cosplay/photo/anime studio UI (Nano Banana concept), added Cosplay/Photo/Anime style chips, demoted optional Extra References to a collapsed accordion, and enabled 1-click auto-capture of Selection or Layer Mask + full-canvas overview (`DEC-016`).
- [x] Eliminated CEP 12 ExtendScript error 38 by removing `#include "json2.js"` from `host/main.jsx` (self-contained ES3 JSON polyfill, recursive folder creation, `UnitValue` crop bounds, auto `$.evalFile` bootstrap with real error surfacing) and added the **`Check Input`** visual inspector card (Local Crop, Mask Shape, Full Overview).
- [x] Fixed `storeCurrentSelection` switching Photoshop active channels to `__qwen_ai_last_sel__` (**PR #12**): restored RGB composite channels & cleaned up temporary alpha channel after preview/import.
- [x] Fixed all 4 empirically verified `Qwen-Image-2.1-Turbo` inpaint/draft issues (`DEC-017`): gray-hole `<image1>`/`<image2>` conditioning, full 8-step turbo draft sigmas, `selection_bbox` double-padding fix, smart `--vae-tiling` (`> 640px`), empty-prompt Auto-Remove, calm matte studio UI with Quick Prompts + Click-to-Zoom Lightbox modal, and verified with a 4-scenario real-inference benchmark (`0 px` exterior bleed across all masked edits, `82.5%` transparent RGBA generation).
- [x] Implemented mask-free **`Create Asset`** mode (**PR #14**, `DEC-018`): dedicated `create_asset` backend pipeline (Text-only & Text + 1..10 explicit refs, default native 32-bit RGBA), 2-tab CEP panel (`Edit / Fill` | `Create Asset`) with 6 asset presets, checkerboard draft/lightbox previews, selectable `0.5K`/`1K`/`1.5K`/`2K` + aspect ratio, centered maskless ExtendScript import (or new doc if none open), unit/integration tests (`48/48 pytest`, `validate_cep` 120/133 IDs), and live smoke verification (`74.6%` transparent Text-only icon, `90.9%` transparent Text+Image sticker).
- [x] Fixed `qwen3vl` workspace allocation OOM, added zero-VRAM Native Prompt Composer (`native_prompt_boost`), switched CEP startup to strict on-demand launch (`Connect` / Run only), and fixed Docker env/library path + Windows↔Linux path mapping (**PR #17**, `DEC-019`, `52/52 pytest`, `validate_cep` 125/136 IDs, `8/8 packaging`).
- [x] Fixed `File-IPC request timed out` duplicate GPU job submission (`ontimeout` non-fallback + `GENERATION_TIMEOUT_MS=1800000`), added `SDRunner._gpu_lock`, replaced deprecated `--diffusion-fa` with `--attn-type flash`, fixed stage-aware progress parsing ignoring VAE tile counters, fixed edge-clipped `bbox` planning overshoot, and surfaced `vramWarningBanner` in the main CEP card (**PR #18**, `DEC-020`).
- [x] Raised smart VAE tiling gate to `> 1024px` with `--vae-tile-size 1024` (eliminating vertical seam on `1.5K`/`2K`) and enabled adaptive `prefix_cache_type=f16` for `<= 1K` renders (**PR #19**, `DEC-021`).
- [x] Upgraded `calibrate_delta_lab` and `match_luminance_grain` to float32 CIE LAB with one-sided edge-aware multi-scale harmonic boundary color matching and C1 smoothstep inward feather (**PR #20**, `DEC-022`), cutting real-photo RePaint seam L2 from `4.17` to `0.83` (`0 px` bleed).
- [x] Fixed detached Windows `/shutdown` via `os._exit(0)` after `ipc_watcher.stop`, added `waitForOffline` verification to `restartLocalBackend`, and added Photoshop `alignImportedColorProfile` pass-through on import (**PR #21**, `DEC-023`).
- [x] Fixed Photoshop import drift on high-DPI documents (`alignImportedResolution` with `ResampleMethod.NONE`, ActionManager `#Pxl` `moveActiveLayerByPx` + post-move verification pass, pre-group anchoring) and scoped Layer Group names per session (**PR #22**, `DEC-024`).
- [x] Rewrote `README.md` into a concise, scannable guide matching the current architecture, modes, 4-tier resolution, hardware flags, project tree, and setup flow (**PR #23**).
- [x] Added wide-context draft preview compositing (`build_draft_context_preview`) and a standalone floating/maximizable CEP Modeless preview window (`com.qwen.image.photoshop.preview`) with Before/After, Mask Box overlay, zoom/pan, and direct Apply Final HQ (**PR #24**, `DEC-025`).
- [x] Added adaptive outward mask expansion (`-1` = Auto `clamp(round(0.025*min(w,h)), 8, 24)` px, capped to retain >= 12 px exterior margin; `0` = exact) with elliptical dilation, C1 smoothstep outward transition halo, `eff_mask`-aware Delta-LAB/grain calibration, CEP `Mask Expand px` control, and non-destructive Photoshop Group Mask sync (**PR #25**, `DEC-026`).
- [x] Eliminated diagonal-edge seam notch and noise cliff via zero-bias Hermite/same-pixel-halo Delta-LAB calibration, edge-aware Burt & Adelson multi-band Laplacian pyramid blending, and quadrature MAD-matched spatially correlated L+chroma grain (also enabled in wide-context draft previews) (**PR #26**, `DEC-027`).
- [x] Eliminated blotchy horizontal boundary smear by decoupling wide zipper-guard inference expansion (`resolve_inference_expand_px` + `soft_ref_edge_sigma=1.5`) from tight crisp compositing (removed wide 5-level pyramid blur from default path, tightened Auto expand to `2..6 px`), and added **`Smooth Edge Transition`** ON/OFF toggle in CEP Advanced Settings (**PR #27**, `DEC-028`).
- [x] Implemented 5-pillar general large-mask architecture (**PR #28**, `DEC-029`): Scene-Preserving conditioning (`>= 45%` coverage), topology-aware expansion guard + `48 px` cap, automatic disjoint multi-island native 1:1 decomposition, adaptive `0.5K`/`1K` Draft tier + opt-in Pass 2 Hi-Res Tiled Refine with Low-Freq LAB anchoring + 2D Cosine stitching, and `cfg=1.0` negative-prompt stripping.
- [x] Redesigned CEP panel in Option D **Ghibli Summer Meadow & Clear Sky** theme (**PR #29**, `DEC-030`): removed `Quick`/`Style` chip rows in favor of a single precision **`Clean Background`** pill + live mask pill, reorganized controls into 3 collapsible sections (`Mask & Quality`, `Extra References`, `Engine & Hardware`) with live summary pills and pure-CSS CSXS 6+-safe pill toggle switches.
- [x] Enabled **Hi-Res Tiled Refine (>2K)** by default (**PR #30**): auto-activates Pass 2 tiled refinement when a contiguous Zone 3 mask exceeds `2K` (`upscale_factor >= 1.35`), with explicit opt-out toggle in `Mask & Quality`.

## Next Steps

- [ ] User-driven live test in Photoshop: open panel (remains Offline until clicking **Connect** / **Remove Object** / **Generate Asset**), verify segmented `Qwen3-VL` streaming without workspace OOM, and compare `Native Prompt Boost` ON vs OFF.
- [ ] Optional: test Docker Compose build/run on a 32 GB+ RAM Linux/GPU workstation.
