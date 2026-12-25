# Qwen-Image-Photoshop-Extension

A 100% local, offline Adobe Photoshop extension powered by [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) and [`unsloth/Qwen-Image-2.1-Turbo-GGUF`](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF). Brings Generative Fill, Auto-Remove, Generative Expand, Global Image Edit, Multi-Reference Editing, Text-to-Image, and mask-free transparent asset creation directly into **Adobe Photoshop CC 2015–2025+ (Windows)** via a sideloaded ES5 CEP panel—with no cloud services, no Marketplace review, and full offline support.

---

## Highlights

- **Universal Offline CEP Panel**: Strict ES5 JS + ExtendScript (`.jsx`) targeting CSXS 6.0+, sideloaded per-user via `PlayerDebugMode=1`.
- **2-Tab Studio UI**:
  - **Edit / Fill** — Auto-captures active Selection or Layer Mask + Full-Canvas Overview; empty-prompt **Auto-Remove**, Quick Prompts, Cosplay/Anime/Cinematic styles, **Check Input** preview, and Click-to-Zoom Lightbox.
  - **Create Asset** — Mask-free Text-only or Text+Image generation with native **32-bit RGBA** transparency (icons, stickers, props, VFX overlays, subject extraction).
- **2-Stage Quality Workflow**: Generates **3 fast Draft Previews** (`0.5K`, saved seeds) without touching Photoshop layers, then re-renders the winning seed from scratch at full target quality (8 Turbo steps).
- **Mask-Driven 4-Tier Resolution + AI Upscaling**: Automatically scales to `0.5K` / `1K` / `1.5K` / `2K Max` based on the mask crop, with built-in alpha-safe tiled ESRGAN upscaling only when a crop exceeds the model's `2K` ceiling (plus opt-in **VRAM Safety Cap**).
- **Seamless Zero-Bleed Compositing**: Dual-View gray-hole `<image1>` + ambient `<image2>` conditioning, full `float32` CIE LAB one-sided harmonic boundary color matching, `float32` grain matching, C1 smoothstep inward feather (`0 px` exterior bleed), DPI-safe ActionManager `#Pxl` anchoring, ICC profile pass-through, and per-session editable Layer Groups.
- **Resilient Local Backend**: FastAPI + `stable-diffusion.cpp` with HTTP primary transport (30-min generation timeout), atomic File-Queue IPC fallback for firewall-blocked setups, single-GPU serialization lock, and on-demand startup (**Connect** / Run).

---

## Architecture

```mermaid
flowchart LR
    PS["Adobe Photoshop (CC 2015-2025+)"] <--> JSX["ExtendScript Host (cep-extension/host/main.jsx)"]
    JSX <--> CEP["ES5 CEP Panel (cep-extension/client)"]
    CEP -- "HTTP (BACKEND_HOST:BACKEND_PORT)" --> API["FastAPI Backend (backend/app/main.py)"]
    CEP -- "Fallback: Atomic File-Queue" --> IPC["File-Queue IPC Watcher (IPC_DIR)"]
    IPC --> API
    API --> PLAN["Hardware Profiler & 4-Tier Planner"]
    API --> PIPE["Dual-View RGBA & Seamless Compositor"]
    API --> SD["SDRunner (Single-GPU Lock)"]
    SD --> BIN["stable-diffusion.cpp + GGUF + ESRGAN"]
    PIPE -- "32-bit RGBA PNG + Exact BBox" --> JSX
```

---

## Project Structure

```text
Qwen-Image-Photoshop-Extension/
├── cep-extension/                  # Photoshop CEP panel (CSXS 6.0+, ES5/ES3 strict)
│   ├── CSXS/manifest.xml           # Extension manifest (PHXS/PHSP [16.0,99.9])
│   ├── client/                     # Studio UI (index.html, styles.css, js/)
│   │   └── js/                     # app.js, ipc_client.js, backend_launcher.js, config_loader.js
│   ├── host/main.jsx               # Self-contained ExtendScript host (export, #Pxl anchor, ICC, masks)
│   └── tests/validate_cep.py       # ES5, XML, DOM ID & zero-hardcode validator
├── backend/                        # Local Python backend (FastAPI + OpenCV/Pillow/NumPy)
│   ├── app/
│   │   ├── main.py                 # FastAPI routes, shared IPC dispatcher & Windows shutdown
│   │   ├── sd_runner.py            # stable-diffusion.cpp CLI builder, GPU lock & stage progress
│   │   ├── image_pipeline.py       # Dual-View prep, float32 LAB seam matching, RGBA upscaling
│   │   ├── planner.py              # Mask-driven 4-tier native resolution planner
│   │   ├── hardware.py             # GPU/VRAM/RAM detection & profile flags
│   │   ├── ipc_watcher.py          # Atomic File-Queue IPC watcher
│   │   ├── presets.py / schemas.py # Preset registry & Pydantic v2 contracts
│   │   └── config.py               # .env-backed portable runtime configuration
│   ├── presets/                    # Model (qwen-image-2.1-turbo.json) & upscaler manifests
│   └── tests/                      # Unit & cross-layer integration tests
├── scripts/                        # Portable Windows setup & helper scripts
│   ├── setup_portable.ps1          # Creates .venv, runtime dirs, .env & cep-config.json
│   ├── install_cep_windows.ps1     # Offline per-user CEP sideload installer (Junction/Copy)
│   ├── download_assets.py          # Optional CLI downloader for models, upscalers & binaries
│   ├── start_backend.bat           # Manual backend launcher (for debugging)
│   └── tests/validate_packaging.py # PowerShell AST, script, Docker & README validator
├── docker/                         # Optional backend-only Docker deployment
│   ├── Dockerfile
│   └── docker-compose.yml
├── .env.example                    # Portable configuration template (copy to .env)
├── models/                         # (Untracked) GGUF models, LLM, mmproj, VAE & upscalers/
├── bin/stable-diffusion.cpp/       # (Untracked) Prebuilt sd-cli / sd-server binaries
└── runtime/                        # (Untracked) IPC queues (ipc/) & session artifacts (jobs/)
```

---

## Quick Start (Windows Native Portable)

No system CUDA Toolkit, Docker Desktop, or admin rights required. Uses `uv` if installed, otherwise falls back to `python -m venv .venv`.

### 1. Clone & Set Up Runtime

```powershell
git clone https://github.com/phicongtai/Qwen-Image-Photoshop-Extension.git
cd Qwen-Image-Photoshop-Extension
powershell -ExecutionPolicy Bypass -File scripts\setup_portable.ps1
```

This creates `.env` (from `.env.example`), runtime folders, `.venv` with `backend/requirements.txt`, detects your GPU/VRAM tier, and writes untracked `cep-extension/cep-config.json`.

### 2. Download or Place Assets

```powershell
# Preview asset URLs and destinations without downloading
.venv\Scripts\python.exe scripts\download_assets.py --dry-run --component all --backend cuda

# Download starter bundle (swap --backend cuda for vulkan or cpu if needed)
.venv\Scripts\python.exe scripts\download_assets.py --component sd-cpp,model-q4km,llm,mmproj,vae,upscalers --backend cuda
```

<details>
<summary><strong>Manual / Offline Asset Placement Table</strong></summary>

Override any URL via `ASSET_URL_<KEY_UPPER>` in `.env` or `--url-override KEY=URL`. Run `python scripts\download_assets.py --list` to print all keys offline.

| Component Flag | Target Folder (`.env` key) | Filename | Purpose |
| :--- | :--- | :--- | :--- |
| `model-q4km` | `models/` (`MODELS_DIR`) | `qwen-image-2.1-turbo-Q4_K_M.gguf` | Default DiT denoiser (balanced quality/VRAM) |
| `model-q3kxl` | `models/` (`MODELS_DIR`) | `qwen-image-2.1-turbo-Q3_K_XL.gguf` | Compact DiT denoiser for ultra-low VRAM |
| `llm` | `models/` (`MODELS_DIR`) | `Qwen3-VL-8B-Instruct-Q4_K_M.gguf` | Multimodal text encoder |
| `mmproj` | `models/` (`MODELS_DIR`) | `mmproj-Qwen3-VL-8B-Instruct-F16.gguf` | Vision projector for editing & multi-reference |
| `vae` | `models/` (`MODELS_DIR`) | `qwen_image_2.1_vae_bf16.safetensors` | Qwen-Image-2.1 VAE |
| `upscalers` | `models/upscalers/` (`UPSCALERS_DIR`) | `4x_NMKD-Siax_200k.pth` | Default photo-balanced 4x ESRGAN upscaler |
| `upscalers` | `models/upscalers/` (`UPSCALERS_DIR`) | `RealESRGAN_x4plus.pth` | General photographic 4x ESRGAN upscaler |
| `upscalers` | `models/upscalers/` (`UPSCALERS_DIR`) | `4x-UltraSharp.pth` | Crisp detail / anime 4x ESRGAN upscaler |
| `upscalers` | `models/upscalers/` (`UPSCALERS_DIR`) | `RealESRGAN_x2plus.pth` | Lightweight 2x ESRGAN upscaler |
| `sd-cpp` | `bin/stable-diffusion.cpp/` (`SD_BIN_DIR`) | `sd-cli(.exe)`, `sd-server(.exe)` | `stable-diffusion.cpp` inference & upscale binaries |

</details>

### 3. Install the CEP Panel into Photoshop

```powershell
# Default: Junction mode (updates apply immediately after git pull)
powershell -ExecutionPolicy Bypass -File scripts\install_cep_windows.ps1

# Optional: Copy mode or uninstall
powershell -ExecutionPolicy Bypass -File scripts\install_cep_windows.ps1 -Mode Copy -Force
powershell -ExecutionPolicy Bypass -File scripts\install_cep_windows.ps1 -Uninstall
```

Restart Photoshop and open **Window → Extensions → Qwen Image**. The panel opens cleanly in passive mode and starts the local backend **on demand** when you click **Connect** or run a generation (to run it manually for debugging, launch `scripts\start_backend.bat`).

---

## Modes & 2-Stage Workflow

| Mode | Input | Behavior |
| :--- | :--- | :--- |
| **Generative Fill** | Active selection / Layer Mask + prompt (or empty) | Gray-hole `<image1>` + overview `<image2>` (unless mask ≥ 70% of canvas). Empty prompt triggers **Auto-Remove**. |
| **Generative Expand** | Selection extending onto empty canvas | Outpaints seamlessly into empty space (auto-disables RGBA transparency). |
| **Global Image Edit** | No selection + existing layer + prompt | Full-image instruction edit with optional **32-bit RGBA** preservation. |
| **Multi-Reference** | Selection/canvas + **Extra References** tray (up to 10) | Combines reference images via Qwen-Image-2.1 multi-reference conditioning. |
| **Text-to-Image** | Empty canvas or explicit mode + prompt | Generates new images directly into a per-session variation Layer Group. |
| **Create Asset** | Prompt + optional 1–10 images (no mask) | Dedicated tab outputting centered **32-bit RGBA** PNGs (icons, stickers, props, VFX, cutouts). |

**Standard 2-Stage Flow**:
1. Click **Remove Object** / **Generate** → renders **3 Draft candidates** (`0.5K`, saved seeds) inside the panel without modifying your document.
2. Click any draft (or input tile) to inspect in the **Click-to-Zoom Lightbox**, pick the winner, and click **Apply Final HQ** → re-renders that locked seed at full target tier, upscales if `> 2K`, runs seamless color/grain matching, and inserts into a dedicated session Layer Group with an editable mask and Variation switcher.

---

## Resolution Tiers & Hardware Profiles

By default (`ENABLE_VRAM_SAFETY_CAP=false`), resolution is **100% mask-driven** using Qwen-Image 2.1's native multiple-of-32 buckets:

| Aspect | `0.5K` (Draft / Floor) | `1K` | `1.5K` | `2K` (**Native Max**) |
| :--- | :---: | :---: | :---: | :---: |
| **1:1** | `512 × 512` | `1024 × 1024` | `1536 × 1536` | **`2048 × 2048`** |
| **4:3** / **3:4** | `576 × 448` / `448 × 576` | `1184 × 896` / `896 × 1184` | `1792 × 1344` / `1344 × 1792` | **`2400 × 1792`** / **`1792 × 2400`** |
| **3:2** / **2:3** | `608 × 416` / `416 × 608` | `1248 × 832` / `832 × 1248` | `1888 × 1248` / `1248 × 1888` | **`2528 × 1696`** / **`1696 × 2528`** |
| **16:9** / **9:16** | `640 × 384` / `384 × 640` | `1376 × 768` / `768 × 1376` | `2048 × 1152` / `1152 × 2048` | **`2752 × 1536`** / **`1536 × 2752`** |

- **Below `0.5K`**: Expands context padding toward `512px` floor and renders at `0.5K`.
- **Between tiers**: Steps **up** to the next native tier and **Lanczos-downscales** cleanly to exact crop pixels.
- **Above `2K`**: Renders at `2K` native, then runs alpha-safe tiled ESRGAN upscaling back to exact Photoshop mask pixels.

Hardware profiles (`HARDWARE_PROFILE=auto` in `.env`) tune **engine mode and memory flags only**:

| Profile | VRAM Tier | Engine | Safe Cap (Opt-in) | Key Flags |
| :--- | :--- | :--- | :---: | :--- |
| `ultra_low` | `<= 6 GB` / CPU | `sd-cli` (on-demand) | `1024px` | `--attn-type flash --offload-to-cpu --mmap --params-backend disk --segmented-compute on` |
| `mid` | `> 6 GB` to `14 GB` | `sd-cli` (on-demand) | `1536px` | `--attn-type flash --offload-to-cpu --mmap` |
| `high` | `> 14 GB` | `sd-server` (warm) | `2048px` | `--attn-type flash` |

- **Smart VAE tiling & prefix cache**: `--vae-tiling --vae-tile-size 1024` activates only when `max(W, H) > 1024px` (preventing vertical tile seams); `qwen_image_2_1_prefix_cache_type` uses `f16` up to `1K` and falls back to profile default (`q8_0` on `ultra_low`) above `1K`.
- On 4–6 GB VRAM GPUs, enable **VRAM Safety Cap (Opt-in)** in *Settings & Hardware* (or `ENABLE_VRAM_SAFETY_CAP=true`) to cap large masks at `1K` (~1.5 min) + AI Upscale instead of spilling over VRAM on `1.5K`/`2K`.

---

## Optional Docker Deployment

> **When to use Docker**: On Windows laptops with 16 GB RAM / 4–6 GB VRAM, always prefer **Native Windows Portable**—Docker Desktop + WSL2 consumes 2–4 GB extra RAM and slows NTFS `mmap`/disk streaming. Use Docker strictly for **32 GB+ RAM workstations, Linux hosts, reproducible CI builds, or dedicated LAN GPU servers** (CEP stays native inside Photoshop and connects via `BACKEND_HOST=<server-ip>`).

```bash
cp .env.example .env
docker compose --env-file .env -f docker/docker-compose.yml up --build
```

---

## Key Configuration (`.env`)

All runtime paths, ports, and flags live in `.env` (committed template: [`.env.example`](.env.example); zero hardcoded paths or secrets in source code):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BACKEND_HOST` / `BACKEND_PORT` | `127.0.0.1` / `8765` | Local or LAN backend bind address |
| `MODELS_DIR` / `UPSCALERS_DIR` | `models` / `models/upscalers` | Model & ESRGAN upscaler directories |
| `SD_BIN_DIR` | `bin/stable-diffusion.cpp` | `sd-cli` / `sd-server` binaries folder |
| `IPC_DIR` / `WORK_DIR` | `runtime/ipc` / `runtime/jobs` | File-Queue IPC & per-session job directories |
| `HARDWARE_PROFILE` | `auto` | `auto` \| `ultra_low` \| `mid` \| `high` |
| `ENABLE_VRAM_SAFETY_CAP` | `false` | Opt-in cap to profile's recommended max tier |
| `AUTO_LAUNCH_BACKEND` | `true` | Allow CEP **Connect**/Run to spawn local backend |
| `GENERATION_TIMEOUT_MS` | `1800000` | Max wait (ms) for draft/final jobs (default 30 min) |
| `SD_SERVER_IDLE_UNLOAD_SEC` | `60` | Idle timeout before unloading `sd-server` VRAM |

---

## Verification & Testing

```powershell
# Backend unit & cross-layer integration tests
.venv\Scripts\pytest -v backend/tests/

# CEP extension validator (strict ES5, XML, DOM IDs, zero-hardcode)
python cep-extension\tests\validate_cep.py

# Packaging, PowerShell AST, Dockerfile/Compose, README & zero-hardcode validator
python scripts\tests\validate_packaging.py
```
