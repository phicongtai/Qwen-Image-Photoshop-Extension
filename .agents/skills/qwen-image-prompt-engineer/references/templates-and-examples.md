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

## 5. Multi-Reference Transfer (`<image1>` + `<image2>`)

### Rewritten Production Prompt
```text
Place the ornate silver lantern from <image2> into the character's right hand in <image1>, casting a soft warm golden glow onto the fingers and sleeve fabric. Preserve the exact lantern silhouette and engravings from <image2> while keeping the character's face, pose, costume, and nighttime courtyard background from <image1> completely identical.
```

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
- **Antigravity / Cursor / Claude Code / Codex**: Auto-discovered from `.agents/skills/qwen-image-prompt-engineer/SKILL.md` (or copy the `qwen-image-prompt-engineer/` folder into another workspace's `.agents/skills/` or global skills directory).
- **Gemini Gems / ChatGPT Custom GPTs / Claude Projects**: Paste the contents of `SKILL.md` (and optionally `templates-and-examples.md`) directly into the Gem / GPT / Project **System Instructions**, then send any rough Vietnamese/English/Chinese idea to get an audited, ready-to-paste `Qwen-Image-2.1-Turbo` prompt.
