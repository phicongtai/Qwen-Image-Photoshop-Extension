# Qwen-Image-2.1-Turbo Prompt Templates & Before/After Examples

Use these verified templates and rewrites when applying `qwen-image-prompt-engineer`.

---

## 1. Cosplay / Indoor Event Background Cleanup (Large Mask `>= 45%`)

### Bad Draft (Fails at `cfg=1.0`)
> Clean the background of this cosplay photo. Keep the person identical.
> Negative prompt: don't change face, no softboxes, no light stands, no tripods, no cables, no people, no blur, no distorted steel trusses, no AI artifacts, 8k, masterpiece.

**Why it fails**:
- `Negative prompt:` + `"no softboxes / no people / no tripods"` pulls those exact clutter nouns into positive attention at `cfg=1.0`.
- `8k, masterpiece` is tag-soup noise.
- Overly long negative lists dilute attention and cause soft/blurry patches.

### Rewritten Production Prompt (High Accuracy)
```text
Remove all background clutter, photography light stands, softboxes, tripods, cables, studio gear, props, bottles, and unrelated bystanders or people inside the masked area. Reconstruct a clean, continuous, authentic indoor venue background that strictly matches the original architecture, walls, ceiling steel trusses, floor perspective, natural depth of field, ambient lighting direction, shadows, cool color grading, and real camera grain while keeping all unmasked regions completely identical.
```
- **Recommended Panel Settings**: `Mask Context: Auto (Smart)` (auto-activates `Preserve Scene`), `Smooth Edge: OFF` (or Auto `0 px` for large mask), `Hi-Res Tiled: ON` (if `> 2K`), `Grain Match: ON`, `Native Prompt Boost: ON`.

---

## 2. Small Object Removal (`mask < 45%`)

### Rewritten Production Prompt
```text
Remove the standing sign and trash bin inside the masked area and seamlessly reconstruct the continuous tiled mall floor, storefront glass reflection, and softly blurred background behind them, matching the surrounding lighting direction, shadows, color temperature, depth of field, and natural sensor grain.
```
- **Tip**: In the Qwen Studio Photoshop panel, leaving the prompt **completely empty** automatically triggers optimized `Remove Object` with `Gray Hole` conditioning.

---

## 3. Local Appearance / Outfit / Prop Edit on `<image1>`

### Rewritten Production Prompt
```text
Edit <image1>: replace the beige knit sweater with a tailored deep emerald-green velvet jacket with subtle gold buttons. Keep the subject's face, expression, hair, pose, hand position, ambient lighting direction, shadows, and entire background completely identical to <image1>.
```

---

## 4. Multi-Reference Transfer (`<image1>` + `<image2>`)

### Rewritten Production Prompt
```text
Edit <image1>: place the ornate silver lantern from <image2> into the character's right hand, casting a soft warm golden glow onto the fingers and sleeve fabric. Preserve the exact lantern silhouette and engravings from <image2> while keeping the character's face, pose, costume, and nighttime courtyard background from <image1> completely identical.
```

---

## 5. Outpainting / Generative Expand

### Rewritten Production Prompt
```text
Seamlessly extend the scene of <image1> into the expanded border region, continuing the wooden corridor ceiling, recessed spotlights, dark wall paneling, and polished floor perspective naturally with matching ambient lighting, lens bokeh, color grading, and subtle photographic grain.
```

---

## 6. Native 32-bit RGBA Transparent Asset (`Create Asset` Mode)

### 3D Game Icon (Text-to-Image RGBA)
```text
A polished 3D rendered fantasy potion bottle icon with faceted crystal glass, glowing cyan liquid inside, a cork stopper, and delicate gold filigree trim. Centered single isolated object on a transparent background with crisp silhouette edges, soft rim highlights, and balanced studio lighting.
```

### Die-Cut Sticker from Reference Image (`<image1>` RGBA)
```text
Using <image1> as reference, transform the main character into a vibrant glossy anime die-cut sticker with a clean uniform white outline border, preserving the exact hair color, outfit details, and expression from <image1>. Centered single isolated sticker on a transparent background with crisp edges and clean studio lighting.
```

---

## 7. Text-to-Image with Exact Typography

### Rewritten Production Prompt
```text
A candid twilight street photograph of a cozy Tokyo ramen shop facade after light rain. A warm glowing wooden signboard mounted above the sliding door displays the text "MIDNIGHT RAMEN" in bold cream serif lettering, with smaller vertical text "OPEN" on a red paper lantern hanging on the left. Wet asphalt reflects warm amber storefront light and cool blue dusk sky, shot on a 35mm lens with shallow depth of field and natural film grain.
```

---

## 8. Portability: Using This Skill in Other AI Models

This skill is self-contained and machine-agnostic:
- **Antigravity / Cursor / Claude Code / Codex**: Auto-discovered from `.agents/skills/qwen-image-prompt-engineer/SKILL.md` (or copy the `qwen-image-prompt-engineer/` folder into another workspace's `.agents/skills/` or global skills directory).
- **Gemini Gems / ChatGPT Custom GPTs / Claude Projects**: Paste the contents of `SKILL.md` (and optionally `templates-and-examples.md`) directly into the Gem / GPT / Project **System Instructions**, then send any rough Vietnamese/English/Chinese idea to get an audited, ready-to-paste `Qwen-Image-2.1-Turbo` prompt.
