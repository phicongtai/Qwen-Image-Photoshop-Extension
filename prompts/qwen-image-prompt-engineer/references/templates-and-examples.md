# Qwen-Image-2.1-Turbo Prompt Templates & Before/After Examples

Use these verified templates and rewrites when applying `qwen-image-prompt-engineer`.

---

## 1. Global Realism / Detail Upgrade (`global_edit` — 3D/CG → Photorealism)

### Bad Draft (Causes Grainy Sky, Over-Baked Mosaic & Accidental Alpha Holes)
> Upgrade `<image1>` to 8K photorealistic ultra-detailed quality, add micro-cracks and sharp weathered textures everywhere, natural camera grain, noise-free sky, keep opaque background not transparent.

**Why it fails**:
- `"natural camera grain"` + `"noise-free"` actively inject film noise into smooth skies at `cfg=1.0`.
- `"not transparent"` contains `"transparent"`, which can trigger Qwen-Image-2.1's RGBA VAE to punch holes in the sky.
- `"8K, photorealistic, ultra-detailed"` is tag soup; piling sharp textures everywhere bakes flat stone into crunchy mosaic grids.

### Rewritten Production Prompt (High Accuracy, Clean & Natural)
```text
Upgrade the surface realism and photographic clarity across <image1> while strictly locking the exact architecture, symmetrical framing, geometry, lighting direction, and color palette of <image1>. Enrich the foreground arches, columns, walkways, and arched bridge with weathered stone texture, subtle mortar seams, damp moss, warm hanging lanterns, and delicate ivy leaves. Refine the pagoda with glazed teal roof tiles, crisp red timber joinery, and softly glowing shoji screens. Render the wooden boat, calm jade canal reflections, delicate pink blossoms, misty rocky peaks, and a smooth, clear, pristine sky with lifelike depth and clean polished surfaces.
```
- **Recommended Panel Settings**: `Model: Qwen-Image 2.1 Turbo (Q6_K)` (or `Q4_K_M`), `Mode: Global Edit`, `Preserve RGBA: Auto (OFF)`, `Grain Match: OFF`, `Native Prompt Boost: ON`, `global_edit_strength: 0.70` (pixel-locked geometry & clean sky; raise toward `0.85–1.0` for stronger re-interpretation).

---

## 2. Cosplay / Indoor Event Background Cleanup (Large Mask `>= 45%`)

### Bad Draft (Fails at `cfg=1.0`)
> Clean the background of this cosplay photo. Keep the person identical.
> Negative prompt: don't change face, no softboxes, no light stands, no tripods, no cables, no people, no blur, no distorted steel trusses, no AI artifacts, 8k, masterpiece.

**Why it fails**:
- `Negative prompt:` + `"no softboxes / no people / no tripods"` pulls those exact clutter nouns into positive attention at `cfg=1.0`.
- `8k, masterpiece` is tag-soup noise; bloated lists dilute attention and cause blurry patches.

### Rewritten Production Prompt (High Accuracy)
```text
Remove all background clutter, photography light stands, softboxes, tripods, cables, studio gear, props, bottles, and unrelated bystanders or people inside the masked area. Reconstruct a clean, continuous, authentic indoor venue background that strictly matches the original architecture, walls, ceiling steel trusses, floor perspective, natural depth of field, ambient lighting direction, shadows, cool color grading, and real camera grain while keeping all unmasked regions completely identical.
```
- **Recommended Panel Settings**: `Mask Context: Auto (Smart)` (auto-activates `Preserve Scene`), `Smooth Edge: OFF` (Auto `0 px` on large mask), `Hi-Res Tiled: ON` (auto-activates only when `> 2.5 MP` & `>= 1.45x`), `Grain Match: ON`, `Preserve RGBA: Auto (OFF)`, `Native Prompt Boost: ON`.

---

## 3. Small Object Removal (`mask < 45%`)

### Rewritten Production Prompt
```text
Remove the standing sign and trash bin inside the masked area and seamlessly reconstruct the continuous tiled mall floor, storefront glass reflection, and softly blurred background behind them, matching the surrounding lighting direction, shadows, color temperature, depth of field, and natural sensor grain.
```
- **Tip**: In the Qwen Studio Photoshop panel, leaving the prompt **completely empty** automatically triggers optimized `Remove Object` with `Gray Hole` conditioning.

---

## 4. Local Appearance / Outfit / Prop Edit on `<image1>`

### Rewritten Production Prompt
```text
Replace the beige knit sweater in <image1> with a tailored deep emerald-green velvet jacket with subtle gold buttons. Keep the subject's face, expression, hair, pose, hand position, ambient lighting direction, shadows, and entire background completely identical to <image1>.
```
- **Recommended Panel Settings**: `Mask Context: Auto`, `Smooth Edge: ON`, `Grain Match: ON`, `Preserve RGBA: Auto`.

---

## 5. Multi-Reference Transfer (3-Tier Layout: `<image1>` + `<image2>` Overview + `@ref1` / `<image3>..`)

In **masked edits with `mask < 70%`**, Qwen Studio keeps `global_overview.png` as **`<image2>`** (global lighting, palette, and environment context ONLY — **not** a user reference input). Always map user references using **`@ref1`, `@ref2`, ...** (or **`[ref1]`, `[ref2]`, ...**) so the backend auto-resolves the exact slot:

| Active Mode | `<image1>` | `<image2>` | User References (`@ref1`, `@ref2`, ...) |
| :--- | :--- | :--- | :--- |
| **Masked Edit (`mask < 70%`)** | Target masked crop + ~35% local context | Global scene overview *(harmony only)* | **`<image3>`, `<image4>`, ...** |
| **Large Mask (`mask >= 70%`) / `global_edit`** | Target image *(no overview)* | **`@ref1`** *(user ref 1)* | **`<image2>`, `<image3>`, ...** |
| **`Create Asset` (`create_asset`)** | **`@ref1`** *(user ref 1)* | **`@ref2`** *(user ref 2)* | **`<image1>`, `<image2>`, ...** |

> **Qwen Studio UI Role Selection**: Assign each uploaded reference card an explicit role — **`Auto`**, **`Object`**, **`Outfit`**, **`Face`**, **`Hair`**, **`Style`**, **`Texture`**, or **`BG`** — so the prompt boost and model attention lock strictly onto the intended attribute from that slot.

---

### 5A. Outfit / Clothing Transfer (`Role: Outfit`)

#### Bad Draft (Miscounts `<image2>` & Uses Vague Reference)
> Put the coat from the second image onto the woman in the first image. Keep her face the same, no weird creases, don't change the background.

**Why it fails**:
- `"the second image"` points to `<image2>` (`global_overview.png`) instead of the user's outfit reference in `<image3>`.
- `"no weird creases"` and `"don't change"` are negative phrases at `cfg=1.0`.

#### Rewritten Production Prompt (Qwen Studio `@ref1` Shorthand)
```text
Dress the subject inside the masked region of <image1> in the exact tailored burgundy wool trench coat, black turtleneck, and brass belt buckle shown in @ref1, draping the lapels, shoulders, and creases naturally around the subject's torso and arms. Match the ambient lighting direction, shadow softness, color temperature, and natural fabric weave to the surrounding scene and global palette of <image2>, keeping the subject's face, expression, hair, pose, hands, and entire background of <image1> completely identical.
```
- **Resolved Slot (with `<image2>` overview)**: `@ref1` → `<image3>`. *(Standalone without backend translation: replace `@ref1` with `<image3>`.)*
- **Recommended Panel Settings**: `Ref 1 Role: Outfit`, `Mask Context: Auto (Smart)`, `Smooth Edge: ON`, `Grain Match: ON`, `Preserve RGBA: Auto (OFF)`.

---

### 5B. Object / Accessory Insertion (`Role: Object`)

#### Bad Draft (Confuses Overview Slot & Misses Photometric Grounding)
> Add the lantern from `<image2>` into her hand in `<image1>`, 4K, photorealistic, without changing the courtyard.

**Why it fails**:
- When the masked area is `< 70%`, `<image2>` is the full original photo overview — referencing `<image2>` ignores the uploaded lantern in `<image3>` and can hallucinate duplicate background elements.
- Contains `"4K, photorealistic"` tag soup and `"without"` negative framing.

#### Rewritten Production Prompt (Qwen Studio `@ref1` Shorthand)
```text
Place the ornate silver lantern from @ref1 into the character's right hand inside the masked area of <image1>, wrapping the fingers naturally around the handle and casting a soft warm amber glow onto the knuckles and sleeve folds. Preserve the exact lantern silhouette, glass panels, and engraved metalwork from @ref1. Harmonize the rim lighting, shadows, depth of field, and nighttime color grading with the global scene context of <image2>, keeping the character's face, pose, costume, and courtyard background of <image1> completely identical.
```
- **Resolved Slot (with `<image2>` overview)**: `@ref1` → `<image3>`. *(No overview / `mask >= 70%`: `@ref1` → `<image2>`.)*
- **Recommended Panel Settings**: `Ref 1 Role: Object`, `Mask Context: Auto (Smart)`, `Smooth Edge: ON`, `Grain Match: ON`, `Preserve RGBA: Auto (OFF)`.

---

### 5C. Face / Hair Identity Transfer (`Role: Face` or `Hair`)

#### Bad Draft (Over-Constrains Negatives & Missing Lighting Integration)
> Face swap from uploaded photo onto `<image1>`. No blurry face, no plastic skin, don't copy the background from the reference photo.

**Why it fails**:
- `"No blurry face / no plastic skin / don't copy"` pulls blur, plastic, and background leakage into attention at `cfg=1.0`.
- Omits explicit angle, skin shading, and `<image2>` lighting match.

#### Rewritten Production Prompt (Qwen Studio `@ref1` Shorthand)
```text
Transfer the facial identity, bone structure, eye shape, nose, lips, and natural skin tone from @ref1 onto the subject's head inside the masked area of <image1>, keeping the exact head angle, gaze direction, and subtle smile of <image1>. Also adapt the layered shoulder-length chestnut hair texture and soft side-parted bangs from @ref1 cleanly along the jawline and collar. Match the key light direction, subsurface skin shading, focus sharpness, and overall color grading to the global scene context of <image2>, preserving the outfit, posture, and background of <image1> completely identical.
```
- **Resolved Slot (with `<image2>` overview)**: `@ref1` → `<image3>`.
- **Recommended Panel Settings**: `Ref 1 Role: Face` *(or `Hair` when transferring hairstyle only)*, `Mask Context: Auto (Smart)`, `Smooth Edge: ON`, `Grain Match: ON`, `Preserve RGBA: Auto (OFF)`.

---

### 5D. Multi-Reference Combo (`@ref1` Outfit + `@ref2` Style/Lighting, Separated from `<image2>` Overview)

#### Bad Draft (Blends All References Together & Collides With `<image2>`)
> Use the blazer from `<image2>` and the color style from `<image3>` on `<image1>`, cinematic look, ultra-detailed, keep background unchanged, no color bleed.

**Why it fails**:
- Off-by-one slot numbering collides with `<image2>` (`global_overview.png`), shifting every user reference back by one slot.
- Omits explicit role separation between outfit geometry (`@ref1`) and lighting/color palette (`@ref2`), and includes `"no color bleed"` + `"ultra-detailed"`.

#### Rewritten Production Prompt (Qwen Studio `@ref1` + `@ref2` Shorthand)
```text
Replace the subject's casual jacket inside the masked area of <image1> with the structured slate-blue linen blazer and crisp ivory shirt from @ref1, fitting the collar and shoulder seams naturally to the existing posture. Apply the warm golden-hour rim light, soft editorial film contrast, and muted amber-teal color grade inspired by @ref2 strictly to the rendered subject surfaces while preserving the authentic scene layout, architectural perspective, and environmental continuity anchored by <image2>. Keep the subject's face, hair, hands, pose, and all unmasked background regions of <image1> completely identical.
```
- **Resolved Slots (with `<image2>` overview)**: `<image2>` = global scene overview *(lighting/environment harmony only)*, `@ref1` → `<image3>` *(Outfit)*, `@ref2` → `<image4>` *(Style)*.
- **Recommended Panel Settings**: `Ref 1 Role: Outfit`, `Ref 2 Role: Style`, `Mask Context: Auto (Smart)`, `Smooth Edge: ON`, `Grain Match: ON`, `Preserve RGBA: Auto (OFF)`.

---

## 6. Outpainting / Generative Expand

### Rewritten Production Prompt
```text
Seamlessly extend the scene of <image1> into the expanded border region, continuing the wooden corridor ceiling, recessed spotlights, dark wall paneling, and polished floor perspective naturally with matching ambient lighting, lens bokeh, color grading, and subtle photographic grain.
```
- **Recommended Panel Settings**: `Mode: Generative Expand` (`Preserve RGBA` auto-disabled), `Grain Match: ON`.

---

## 7. Native 32-bit RGBA Transparent Asset (`Create Asset` Mode)

### 3D Game Icon (Text-to-Image RGBA)
```text
A polished 3D rendered fantasy potion bottle icon with faceted crystal glass, glowing cyan liquid inside, a cork stopper, and delicate gold filigree trim. Centered single isolated object on a transparent background with crisp silhouette edges, soft rim highlights, and balanced studio lighting.
```

### Die-Cut Sticker from Reference Image (`<image1>` RGBA)
```text
Using <image1> as reference, transform the main character into a vibrant glossy anime die-cut sticker with a clean uniform white outline border, preserving the exact hair color, outfit details, and expression from <image1>. Centered single isolated sticker on a transparent background with crisp edges and clean studio lighting.
```
- **Recommended Panel Settings**: Tab `Create Asset`, `Transparent PNG (RGBA): ON`, `cfg=1.0, steps=8`.

---

## 8. Text-to-Image with Exact Typography

### Rewritten Production Prompt
```text
A candid twilight street photograph of a cozy Tokyo ramen shop facade after light rain. A warm glowing wooden signboard mounted above the sliding door displays the text "MIDNIGHT RAMEN" in bold cream serif lettering, with smaller vertical text "OPEN" on a red paper lantern hanging on the left. Wet asphalt reflects warm amber storefront light and cool blue dusk sky, shot on a 35mm lens with shallow depth of field and natural film grain.
```

---

## 9. Portability: Using This Skill in Other AI Models

This skill is self-contained and machine-agnostic:
- **AI Coding Assistants (Antigravity / Cursor / Claude Code / Codex)**: Reference or copy the `prompts/qwen-image-prompt-engineer/` folder into your local tool's skills directory.
- **Gemini Gems / ChatGPT Custom GPTs / Claude Projects**: Paste the contents of `SKILL.md` (and optionally `templates-and-examples.md`) directly into the Gem / GPT / Project **System Instructions**, then send any rough Vietnamese/English/Chinese idea to get an audited, ready-to-paste `Qwen-Image-2.1-Turbo` prompt.
