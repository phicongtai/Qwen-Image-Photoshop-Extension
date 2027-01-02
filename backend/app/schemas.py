"""Pydantic v2 request and response schemas for the local backend API and File-Queue IPC."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

AIMode = Literal[
    "generative_fill",
    "generative_expand",
    "global_edit",
    "multi_reference",
    "text_to_image",
    "create_asset",
]

JobState = Literal["queued", "running", "completed", "failed", "cancelled"]

ResolutionZone = Literal[
    "zone1_pad_to_floor",
    "zone2_native",
    "zone3_cap_and_upscale",
]

MaskContextMode = Literal["auto", "preserve_scene", "gray_hole"]

DraftTierOption = Literal["auto", "0.5K", "1K"]

RefRole = Literal[
    "auto",
    "object",
    "outfit",
    "face",
    "hair",
    "style",
    "texture",
    "background",
]


class RefImageSpec(BaseModel):
    """User-supplied reference image with an optional semantic role and note."""

    path: str
    role: RefRole = "auto"
    note: str = ""


class BBox(BaseModel):
    """Integer canvas bounding box `[x1, y1, x2, y2]` with exclusive bottom-right."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequence(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return {
                "x1": int(value[0]),
                "y1": int(value[1]),
                "x2": int(value[2]),
                "y2": int(value[3]),
            }
        return value

    @field_validator("x2")
    @classmethod
    def _validate_x2(cls, value: int, info: Any) -> int:
        x1 = info.data.get("x1")
        if x1 is not None and value <= x1:
            raise ValueError("x2 must be greater than x1")
        return value

    @field_validator("y2")
    @classmethod
    def _validate_y2(cls, value: int, info: Any) -> int:
        y1 = info.data.get("y1")
        if y1 is not None and value <= y1:
            raise ValueError("y2 must be greater than y1")
        return value

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


class HealthResponse(BaseModel):
    """Response for `GET /health`."""

    status: Literal["ok"] = "ok"
    version: str = "0.1.0"
    ipc_enabled: bool = False


class StatusResponse(BaseModel):
    """Response for `GET /status` with hardware, profile, engine, and active jobs."""

    status: Literal["ready", "busy"] = "ready"
    hardware: dict[str, Any]
    profile: dict[str, Any]
    engine_mode: Literal["sd_cli", "sd_server"]
    active_jobs: list[str] = Field(default_factory=list)
    default_model_preset: str
    default_upscaler_preset: str
    ipc_enabled: bool = False
    ipc_dir: str = ""


class PresetsResponse(BaseModel):
    """Response for `GET /presets` listing model, upscaler presets, and native render tiers."""

    models: list[dict[str, Any]]
    upscalers: list[dict[str, Any]]
    render_tiers: list[dict[str, Any]] = Field(default_factory=list)
    default_model_preset: str
    default_upscaler_preset: str


class PlanRequest(BaseModel):
    """Request for `POST /plan` computing the 3-zone resolution plan and context hints."""

    model_config = ConfigDict(populate_by_name=True)

    mode: AIMode = "generative_fill"
    doc_w: int = Field(gt=0)
    doc_h: int = Field(gt=0)
    mask_w: int = Field(gt=0)
    mask_h: int = Field(gt=0)
    bbox: BBox | None = None
    local_crop_path: str | None = None
    base_padding_ratio: float = Field(
        default=0.35,
        ge=0.0,
        le=2.0,
        validation_alias=AliasChoices("base_padding_ratio", "padding_ratio"),
    )
    hardware_profile: str | None = None
    vram_safety_cap: bool | None = None
    model_preset_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("model_preset_id", "model_preset"),
    )
    final_steps: int | None = Field(default=None, ge=1, le=100)
    draft_steps: int | None = Field(default=None, ge=1, le=50)
    draft_tier: DraftTierOption = "auto"
    render_tier: Literal["auto", "0.5K", "1K", "1.5K", "2K"] = "auto"
    preserve_rgba: bool | None = None


class PlanResponse(BaseModel):
    """Response for `POST /plan`."""

    plan: dict[str, Any]
    spatial_hint: str
    has_transparency: bool
    preserve_rgba: bool
    profile_name: str
    max_render_dim: int
    snap_bbox: list[int] | None = None


class DraftRequest(BaseModel):
    """Request for `POST /jobs/draft` generating fast preview candidates with saved seeds."""

    model_config = ConfigDict(populate_by_name=True)

    job_id: str | None = None
    mode: AIMode = "generative_fill"
    prompt: str = Field(default="")
    doc_w: int = Field(gt=0)
    doc_h: int = Field(gt=0)
    bbox: BBox | None = None
    selection_bbox: BBox | None = Field(
        default=None,
        validation_alias=AliasChoices("selection_bbox", "selectionBounds"),
    )
    local_crop_path: str | None = None
    local_mask_path: str | None = None
    global_overview_path: str | None = None
    context_preview_path: str | None = None
    context_bbox: BBox | None = None
    ref_image_paths: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("ref_image_paths", "ref_images"),
    )
    ref_specs: list[RefImageSpec] = Field(default_factory=list)
    num_candidates: int = Field(default=3, ge=1, le=6)
    seed: int | None = None
    seeds: list[int] | None = None
    base_padding_ratio: float = Field(
        default=0.35,
        ge=0.0,
        le=2.0,
        validation_alias=AliasChoices("base_padding_ratio", "padding_ratio"),
    )
    hardware_profile: str | None = None
    vram_safety_cap: bool | None = None
    model_preset_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("model_preset_id", "model_preset"),
    )
    upscaler_preset_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("upscaler_preset_id", "upscaler_preset"),
    )
    preserve_rgba: bool | None = None
    draft_steps: int | None = Field(default=None, ge=1, le=50)
    final_steps: int | None = Field(default=None, ge=1, le=100)
    native_prompt_boost: bool = True
    mask_context_mode: MaskContextMode = "auto"
    draft_tier: DraftTierOption = "auto"
    render_tier: Literal["auto", "0.5K", "1K", "1.5K", "2K"] = "auto"
    mask_expand_px: int | None = Field(default=None, ge=-1, le=64)
    smooth_edge: bool = True
    global_edit_strength: float = Field(default=1.0, ge=0.15, le=1.0)
    inpaint_strength: float = Field(default=1.0, ge=0.1, le=1.0)
    cfg_scale: float | None = Field(default=None, ge=0.5, le=10.0)
    sampler: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _derive_seeds_from_base(self) -> "DraftRequest":
        if self.mode in ("text_to_image", "create_asset") and not self.prompt.strip():
            raise ValueError(f"prompt is required for {self.mode} mode")
        if self.seeds is None and self.seed is not None and self.seed >= 0:
            self.seeds = [self.seed + i for i in range(self.num_candidates)]
        return self


class DraftCandidate(BaseModel):
    """Single fast draft candidate metadata returned from stage 1."""

    index: int = Field(ge=0)
    seed: int
    preview_path: str
    context_preview_path: str | None = None
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class DraftResponse(BaseModel):
    """Response for `POST /jobs/draft`."""

    job_id: str
    session_id: str
    status: JobState = "completed"
    mode: AIMode
    candidates: list[DraftCandidate]
    plan: dict[str, Any]
    spatial_hint: str
    preserve_rgba: bool
    mask_context_mode: Literal["preserve_scene", "gray_hole"] | None = None
    mask_expand_px: int = 0
    smooth_edge: bool = True
    anchor_bbox: list[int] | None = None
    context_before_path: str | None = None
    context_mask_rect: list[float] | None = None
    session_path: str


class FinalRequest(BaseModel):
    """Request for `POST /jobs/final` performing seed-locked full-quality synthesis."""

    model_config = ConfigDict(populate_by_name=True)

    job_id: str | None = None
    session_id: str = Field(min_length=1)
    seed: int
    strict_layout_lock: bool = False
    layout_lock_strength: float = Field(default=0.55, ge=0.05, le=1.0)
    lock_original_alpha: bool = False
    edge_blend: bool | Literal["delta_lab", "color_match", "feather", "none"] = True
    feather_px: int = Field(default=4, ge=0, le=128)
    mask_expand_px: int | None = Field(default=None, ge=-1, le=64)
    smooth_edge: bool = True
    grain_match: bool = False
    grain_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    color_match_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    ring_px: int = Field(default=12, ge=1, le=128)
    hardware_profile: str | None = None
    upscaler_preset_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("upscaler_preset_id", "upscaler_preset"),
    )
    vram_safety_cap: bool | None = None
    render_tier: Literal["auto", "0.5K", "1K", "1.5K", "2K"] = "auto"
    final_steps: int | None = Field(default=None, ge=1, le=100)
    prompt_override: str | None = None
    preserve_rgba_override: bool | None = None
    native_prompt_boost: bool | None = None
    mask_context_mode: MaskContextMode | None = None
    tiled_refine: bool = False
    tiled_refine_strength: float = Field(default=0.22, ge=0.1, le=0.65)
    global_edit_strength: float = Field(default=1.0, ge=0.15, le=1.0)
    inpaint_strength: float = Field(default=1.0, ge=0.1, le=1.0)
    cfg_scale: float | None = Field(default=None, ge=0.5, le=10.0)
    sampler: str | None = None

    @property
    def effective_edge_blend(self) -> bool:
        if isinstance(self.edge_blend, bool):
            return self.edge_blend
        return self.edge_blend != "none"

    @property
    def effective_color_match_strength(self) -> float:
        if self.edge_blend in (False, "none", "feather"):
            return 0.0
        return float(self.color_match_strength)


class FinalResponse(BaseModel):
    """Response for `POST /jobs/final`."""

    job_id: str
    session_id: str
    status: JobState = "completed"
    seed: int
    output_path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    anchor_bbox: list[int] | None = None
    upscaled: bool = False
    tiled_refined: bool = False
    islands_processed: int = 1
    preserve_rgba: bool = False
    mask_expand_px: int = 0
    smooth_edge: bool = True
    plan: dict[str, Any]
    composite_applied: bool = False


class JobStatusResponse(BaseModel):
    """Response for `GET /jobs/{job_id}`."""

    job_id: str
    session_id: str | None = None
    kind: Literal["draft", "final"] = "draft"
    status: JobState
    stage: str = "Queued"
    progress: int = Field(default=0, ge=0, le=100)
    step: int = 0
    total_steps: int = 0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float
    updated_at: float


class CancelJobResponse(BaseModel):
    """Response for `POST /jobs/{job_id}/cancel`."""

    job_id: str
    cancelled: bool
    status: JobState


class FreeVramResponse(BaseModel):
    """Response for `POST /vram/free`."""

    freed: bool
    message: str = ""


class ErrorResponse(BaseModel):
    """Structured error payload for HTTP responses and File-Queue IPC failures."""

    error: str
    detail: str | None = None
    code: str | None = None
    status_code: int = 500
