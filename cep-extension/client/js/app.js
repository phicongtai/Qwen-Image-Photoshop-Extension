/* Main ES5 CEP Panel controller for Qwen Image AI (CC 2015 - 2025+). */
(function (global) {
    "use strict";

    var MAX_REFS = 10;
    var STAGES = ["Export", "Encode", "Diffusion", "Decode", "Blend", "Import"];
    var MODE_LABELS = {
        generative_fill: "Generative Fill",
        generative_expand: "Generative Expand",
        global_edit: "Global Edit",
        multi_reference: "Multi-Ref Fill",
        text_to_image: "Generate Image"
    };
    var CLEAN_BG_PROMPT = "Remove all background clutter, light stands, softboxes, tripods, cables, studio gear, props, and unrelated bystanders. Reconstruct a clean, continuous authentic background matching the surrounding architecture, perspective, depth of field, lighting, and natural camera texture.";
    var QUICK_PROMPTS = {
        clean_bg: CLEAN_BG_PROMPT,
        remove_obj: "Completely remove the unwanted object and seamlessly fill the area by continuing the natural sky, walls, ground, structural lines, shadows, lighting direction, depth of field, and texture from the surrounding scene.",
        expand_image: "Seamlessly extend and outpaint the scene beyond the original image borders, continuing the surrounding environment, architecture, horizon lines, ground, sky, lighting direction, shadows, perspective, depth of field, color grading, and natural texture cohesively and naturally.",
        flyaway_hair: "Neatly groom and tidy the hair by removing all stray flyaway hairs, wispy loose strands sticking up, and messy frizz around the outer edges so the hair silhouette is sleek, smooth, and clean. Keep the exact face, expression, clothing, and background.",
        smooth_clothes: "Freshly steam and iron the clothing fabric so it is completely smooth, crisp, flat, and neatly pressed with soft broad drape folds instead of crumpled creases and messy wrinkles. Keep the exact garment shape, printed patterns, trim, lighting, and surrounding scene.",
        hair_lines: "Transform the painted guide lines and sketch strokes into realistic flowing hair strands that strictly follow the exact curve, direction, thickness, and flow of the drawn lines. Match the subject's hair color, natural sheen, strand density, soft edges, and scene lighting.",
        hair_highlight: "Add luminous, glossy sunlit hair highlights and dimensional specular sheen along the hair strands. Keep the exact hairstyle shape, strand direction, base hair color, face, and background.",
        hair_ribbon: "Add delicate satin hair ribbons gracefully woven and tied into the hair with realistic silk sheen, natural fabric folds, soft trailing ends following gravity, and accurate contact shadows. Keep the exact face, hairstyle, pose, and background."
    };
    var QUICK_PROMPT_BTNS = {
        clean_bg: "cleanBgBtn",
        remove_obj: "qpRemoveObjBtn",
        expand_image: "qpExpandImgBtn",
        flyaway_hair: "qpFlyawayBtn",
        smooth_clothes: "qpSmoothClothesBtn",
        hair_lines: "qpHairLinesBtn",
        hair_highlight: "qpHairHighlightBtn",
        hair_ribbon: "qpHairRibbonBtn"
    };
    var DEFAULT_TUNING = {
        enabled: false,
        cfgScale: 1.0,
        globalEditStrength: 1.00,
        inpaintStrength: 1.00,
        layoutLockStrength: 0.55,
        tiledRefineStrength: 0.22,
        colorMatchStrength: 1.0,
        grainStrength: 1.0,
        sampler: "euler"
    };
    var ASSET_STYLE_PROMPTS = {
        icon_3d: "clean 3D rendered game icon, centered single subject, smooth studio lighting, crisp silhouette, isolated object",
        icon_flat: "clean modern flat vector UI icon, crisp bold shapes, minimal balanced palette, centered isolated object",
        sticker: "die-cut glossy sticker illustration with clean smooth white outline border, centered isolated subject",
        cosplay_prop: "detailed photorealistic cosplay prop item, crisp metallic and craft textures, studio lighting, centered isolated object",
        vfx_overlay: "isolated glowing magic VFX energy overlay element, luminous particles and light trails, centered",
        extract: "extract and isolate the main subject cleanly with crisp edges"
    };
    var ASSET_CHIP_IDS = {
        icon_3d: "assetChipIcon",
        icon_flat: "assetChipFlat",
        sticker: "assetChipSticker",
        cosplay_prop: "assetChipProp",
        vfx_overlay: "assetChipVfx",
        extract: "assetChipExtract"
    };
    var ASSET_BUCKETS = {
        "0.5K": { "1:1": [512, 512], "3:4": [448, 576], "4:3": [576, 448], "16:9": [640, 384], "9:16": [384, 640] },
        "1K": { "1:1": [1024, 1024], "3:4": [896, 1184], "4:3": [1184, 896], "16:9": [1376, 768], "9:16": [768, 1376] },
        "1.5K": { "1:1": [1536, 1536], "3:4": [1344, 1792], "4:3": [1792, 1344], "16:9": [2048, 1152], "9:16": [1152, 2048] },
        "2K": { "1:1": [2048, 2048], "3:4": [1792, 2400], "4:3": [2400, 1792], "16:9": [2752, 1536], "9:16": [1536, 2752] }
    };
    var REF_ROLE_OPTIONS = [
        { value: "auto", label: "Auto" },
        { value: "object", label: "Object" },
        { value: "outfit", label: "Outfit" },
        { value: "face", label: "Face" },
        { value: "hair", label: "Hair" },
        { value: "style", label: "Style" },
        { value: "texture", label: "Texture" },
        { value: "background", label: "BG" }
    ];
    var SUPPORTED_IMAGE_EXT_RE = /\.(png|jpg|jpeg|webp|bmp|tif|tiff)$/i;

    var state = {
        cs: null,
        config: null,
        ipc: null,
        launcher: null,
        online: false,
        running: false,
        activeTab: "edit",
        activeJobId: "",
        activeSessionId: "",
        docContext: null,
        lastExport: null,
        rgbaUserOverride: null,
        assetStyle: "none",
        refs: [],
        assetRefs: [],
        hardwareProfile: "",
        lastEditFirstRefSlot: -1,
        lastDraftWasAsset: false,
        lastDraftPreserveRgba: false,
        draftCandidates: [],
        lastDraftPlan: null,
        contextBeforePath: "",
        contextMaskRect: null,
        selectedDraftIndex: -1,
        activeGroupName: "",
        variationCount: 0,
        variationIndex: 0,
        statusData: null,
        pollTimer: null,
        lightboxItems: [],
        lightboxIndex: 0,
        lightboxIsDraft: false,
        lightboxZoomed: false,
        docIdentity: null,
        activeProjectId: "",
        historyEntries: [],
        historyFilter: "all",
        selectedHistoryId: "",
        historyClearArmed: false,
        historyClearTimer: null,
        historyPollTimer: null,
        historyXmpStamped: {}
    };

    function el(id) {
        return document.getElementById(id);
    }

    function addClass(node, cls) {
        if (!node) {
            return;
        }
        var cur = " " + node.className + " ";
        if (cur.indexOf(" " + cls + " ") === -1) {
            node.className = (node.className ? node.className + " " : "") + cls;
        }
    }

    function removeClass(node, cls) {
        if (!node) {
            return;
        }
        var parts = node.className.split(/\s+/);
        var kept = [];
        var i;
        for (i = 0; i < parts.length; i++) {
            if (parts[i] && parts[i] !== cls) {
                kept.push(parts[i]);
            }
        }
        node.className = kept.join(" ");
    }

    function hasClass(node, cls) {
        if (!node) {
            return false;
        }
        return (" " + node.className + " ").indexOf(" " + cls + " ") !== -1;
    }

    function setText(id, text) {
        var node = el(id);
        if (node) {
            node.textContent = String(text);
        }
    }

    function showError(msg) {
        var banner = el("errorBanner");
        if (!banner) {
            return;
        }
        if (!msg) {
            banner.textContent = "";
            addClass(banner, "hidden");
            return;
        }
        banner.textContent = String(msg);
        removeClass(banner, "hidden");
    }

    function setConnectionStatus(statusKey, labelText) {
        var btn = el("connectBtn");
        var dot = el("statusDot");
        var textEl = el("statusText");
        removeClass(dot, "status-online");
        removeClass(dot, "status-starting");
        removeClass(dot, "status-offline");
        removeClass(btn, "is-online");
        removeClass(btn, "is-offline");
        removeClass(textEl, "hidden");

        var displayLabel = labelText;
        if (statusKey === "online") {
            addClass(dot, "status-online");
            addClass(btn, "is-online");
            state.online = true;
            displayLabel = "Online";
        } else if (statusKey === "starting") {
            addClass(dot, "status-starting");
            state.online = false;
            displayLabel = labelText || "Connecting...";
        } else {
            addClass(dot, "status-offline");
            addClass(btn, "is-offline");
            state.online = false;
            displayLabel = "Connect";
        }
        if (btn) {
            btn.title = String(labelText || displayLabel) + " — Click to connect / reconnect";
        }
        setText("statusText", displayLabel);
    }

    function connectToBackend(clearErr, onReady) {
        if (clearErr) {
            showError("");
        }
        setConnectionStatus("starting", "Connecting...");
        state.launcher.ensureRunning(function (msg) {
            setConnectionStatus("starting", msg);
        }, function (err, info) {
            if (err) {
                setConnectionStatus("offline", "Connect");
                setText("statusMessageFooter", err.message);
                if (typeof onReady === "function") {
                    onReady(false);
                }
                return;
            }
            var mode = (info && info.transport) ? info.transport : state.ipc.getTransport();
            updateTransportBadge(mode);
            setConnectionStatus("online", info && info.launched ? "Online (Local)" : "Online");
            var ver = (info && info.health && info.health.version) ? String(info.health.version) : "";
            if (ver && ver < "0.2.0") {
                setText("statusMessageFooter", "Old backend v" + ver + " — click Restart");
            } else {
                setText("statusMessageFooter", mode + (ver ? (" v" + ver) : ""));
            }
            fetchBackendMetadata();
            if (typeof onReady === "function") {
                onReady(true);
            }
        });
    }

    function checkBackendPassive() {
        state.ipc.checkHealth(function (err, data, transport) {
            if (err) {
                setConnectionStatus("offline", "Connect");
                setText("statusMessageFooter", "Offline — click Connect or Run");
                return;
            }
            var mode = transport || state.ipc.getTransport();
            updateTransportBadge(mode);
            setConnectionStatus("online", "Online");
            var ver = (data && data.version) ? String(data.version) : "";
            if (ver && ver < "0.2.0") {
                setText("statusMessageFooter", "Old backend v" + ver + " — click Restart");
            } else {
                setText("statusMessageFooter", mode + (ver ? (" v" + ver) : ""));
            }
            fetchBackendMetadata();
        });
    }

    function handleConnectClick() {
        connectToBackend(true);
    }

    function handleRestartBackend() {
        showError("");
        setConnectionStatus("starting", "Restarting...");
        state.launcher.restartLocalBackend(function (msg) {
            setConnectionStatus("starting", msg);
        }, function (err, info) {
            if (err) {
                setConnectionStatus("offline", "Connect");
                showError("Restart failed: " + err.message);
                return;
            }
            var mode = (info && info.transport) ? info.transport : state.ipc.getTransport();
            updateTransportBadge(mode);
            setConnectionStatus("online", "Online");
            setText("statusMessageFooter", "Backend restarted");
            fetchBackendMetadata();
        });
    }

    function updateTransportBadge(mode) {
        var badge = el("transportBadge");
        if (!badge) {
            return;
        }
        badge.textContent = mode;
    }

    function setProgressStage(stageName, pct, message) {
        var wrap = el("progressWrap");
        removeClass(wrap, "hidden");
        var clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
        el("progressBarFill").style.width = String(clamped) + "%";
        setText("progressMessage", message || stageName || "Working...");
    }

    function hideProgress() {
        addClass(el("progressWrap"), "hidden");
    }

    function getPrimaryActionLabel() {
        if (state.activeTab === "asset") {
            var rgbaOn = el("assetRgbaToggle") ? !!el("assetRgbaToggle").checked : true;
            return rgbaOn ? "Generate Asset (RGBA)" : "Generate Asset";
        }
        var mode = getActiveMode();
        var promptNode = el("promptInput");
        var trimmed = promptNode ? promptNode.value.replace(/^\s+|\s+$/g, "") : "";
        if (!trimmed && (mode === "generative_fill" || mode === "multi_reference")) {
            return "Remove Object";
        }
        return MODE_LABELS[mode] || "Generative Fill";
    }

    function selectAssetStyleChip(styleKey) {
        if (state.assetStyle === styleKey) {
            state.assetStyle = "none";
        } else {
            state.assetStyle = styleKey;
        }
        var key;
        for (key in ASSET_CHIP_IDS) {
            if (ASSET_CHIP_IDS.hasOwnProperty(key)) {
                var btn = el(ASSET_CHIP_IDS[key]);
                if (btn) {
                    if (key === state.assetStyle) {
                        addClass(btn, "active");
                    } else {
                        removeClass(btn, "active");
                    }
                }
            }
        }
        if (state.assetStyle === "extract") {
            var pNode = el("promptInput");
            if (pNode && !pNode.value.replace(/^\s+|\s+$/g, "")) {
                pNode.value = "extract the main subject cleanly";
            }
        }
    }

    function switchTab(tabName) {
        state.activeTab = (tabName === "asset") ? "asset" : "edit";
        var isAsset = (state.activeTab === "asset");
        var editTabBtn = el("tabEditBtn");
        var assetTabBtn = el("tabAssetBtn");
        if (editTabBtn) {
            if (isAsset) {
                removeClass(editTabBtn, "active");
                editTabBtn.setAttribute("aria-selected", "false");
            } else {
                addClass(editTabBtn, "active");
                editTabBtn.setAttribute("aria-selected", "true");
            }
        }
        if (assetTabBtn) {
            if (isAsset) {
                addClass(assetTabBtn, "active");
                assetTabBtn.setAttribute("aria-selected", "true");
            } else {
                removeClass(assetTabBtn, "active");
                assetTabBtn.setAttribute("aria-selected", "false");
            }
        }

        if (isAsset) {
            addClass(el("editControlsWrap"), "hidden");
            removeClass(el("assetControlsWrap"), "hidden");
            addClass(el("previewInputBtn"), "hidden");
            addClass(el("inputPreviewSection"), "hidden");
            el("promptInput").placeholder = "Describe icon, sticker, prop, or edit instruction for input image(s)...";
        } else {
            removeClass(el("editControlsWrap"), "hidden");
            addClass(el("assetControlsWrap"), "hidden");
            removeClass(el("previewInputBtn"), "hidden");
            el("promptInput").placeholder = "Leave empty to remove selected object, or describe what to fill...";
        }

        updateRefSlotHints();
        if (!state.running) {
            setText("primaryActionBtn", getPrimaryActionLabel());
        }
    }

    function setRunning(isRunning) {
        state.running = isRunning;
        var primaryBtn = el("primaryActionBtn");
        var renderFinalBtn = el("renderFinalBtn");
        if (isRunning) {
            primaryBtn.textContent = "Cancel";
            addClass(primaryBtn, "btn-cancel-mode");
            renderFinalBtn.disabled = true;
        } else {
            removeClass(primaryBtn, "btn-cancel-mode");
            primaryBtn.textContent = getPrimaryActionLabel();
            renderFinalBtn.disabled = (state.selectedDraftIndex < 0 || !state.activeSessionId);
        }
    }

    function resolveHostFilePath(filePath) {
        if (!filePath) {
            return "";
        }
        var s = String(filePath);
        var normalized = s.replace(/\\/g, "/");
        var marker = "/runtime/jobs/";
        var idx = normalized.toLowerCase().indexOf(marker);
        if (idx >= 0 && state.config && state.config.workDir) {
            var isWinHost = normalized.indexOf("/app/") === 0 && String(state.config.workDir).indexOf(":") > 0;
            if (isWinHost) {
                var tail = normalized.slice(idx + marker.length);
                var base = String(state.config.workDir).replace(/\\/g, "/").replace(/\/+$/, "");
                return base + "/" + tail;
            }
        }
        return s;
    }

    function toFileUrl(filePath) {
        if (!filePath) {
            return "";
        }
        var s = resolveHostFilePath(filePath);
        if (s.indexOf("file://") === 0 || s.indexOf("data:") === 0 || s.indexOf("http://") === 0 || s.indexOf("https://") === 0) {
            return s;
        }
        var normalized = s.replace(/\\/g, "/");
        if (normalized.charAt(0) !== "/") {
            normalized = "/" + normalized;
        }
        return "file://" + encodeURI(normalized) + "?t=" + String((new Date()).getTime());
    }

    function getHostScriptPath() {
        var root = (state.config && state.config.extensionRoot) ? String(state.config.extensionRoot) : "";
        if (!root) {
            return "";
        }
        return root.replace(/\\/g, "/").replace(/\/+$/, "") + "/host/main.jsx";
    }

    function evalHostJson(scriptCall, callback) {
        var hostPath = getHostScriptPath();
        var loaderSnippet = hostPath
            ? ("if(typeof $.global.QwenHost==='undefined'){$.evalFile(new File(" + JSON.stringify(hostPath) + "));}")
            : "";
        var wrappedScript = "(function(){try{" + loaderSnippet +
            "return " + scriptCall +
            ";}catch(e){return '{\"ok\":false,\"error\":\"ExtendScript: '+" +
            "String(e).replace(/\\\\/g,'/').replace(/\"/g,'\\\\\"').replace(/[\\r\\n]+/g,' ')+" +
            "' (line '+(e.line||'?')+')\"}';}})();";

        state.cs.evalScript(wrappedScript, function (raw) {
            if (!raw || raw.indexOf("EvalScript error") === 0) {
                callback(new Error(raw || "ExtendScript call failed (no response from Photoshop)"), null);
                return;
            }
            var parsed = null;
            try {
                parsed = JSON.parse(raw);
            } catch (err) {
                callback(new Error("Invalid JSON from host: " + raw), null);
                return;
            }
            if (parsed && parsed.ok === false) {
                callback(new Error(parsed.error || "Host operation failed"), parsed);
                return;
            }
            callback(null, parsed);
        });
    }

    function getActiveMode() {
        var manual = el("modeSelect").value;
        if (manual && manual !== "auto") {
            return manual;
        }
        if (state.refs.length > 0) {
            return "multi_reference";
        }
        if (state.docContext && state.docContext.detectedMode) {
            return state.docContext.detectedMode;
        }
        return "generative_fill";
    }

    function syncCleanBgButton() {
        var promptNode = el("promptInput");
        if (!promptNode) {
            return;
        }
        var trimmed = promptNode.value.replace(/^\s+|\s+$/g, "");
        var key;
        for (key in QUICK_PROMPT_BTNS) {
            if (QUICK_PROMPT_BTNS.hasOwnProperty(key)) {
                var btn = el(QUICK_PROMPT_BTNS[key]);
                if (btn) {
                    if (trimmed === QUICK_PROMPTS[key]) {
                        addClass(btn, "active");
                    } else {
                        removeClass(btn, "active");
                    }
                }
            }
        }
    }

    function handleQuickPromptClick(key) {
        var promptNode = el("promptInput");
        if (!promptNode || !QUICK_PROMPTS.hasOwnProperty(key)) {
            return;
        }
        var targetPrompt = QUICK_PROMPTS[key];
        var trimmed = promptNode.value.replace(/^\s+|\s+$/g, "");
        if (trimmed === targetPrompt) {
            promptNode.value = "";
        } else {
            promptNode.value = targetPrompt;
        }
        syncCleanBgButton();
        syncModeAndRgbaUi();
        promptNode.focus();
    }

    function handleCleanBgClick() {
        handleQuickPromptClick("clean_bg");
    }

    function getTuningControlIds() {
        return [
            "cfgScaleRange",
            "globalStrengthRange",
            "inpaintStrengthRange",
            "layoutLockStrengthRange",
            "tiledRefineStrengthRange",
            "colorMatchStrengthRange",
            "grainStrengthRange",
            "samplerSelect"
        ];
    }

    function readLiveTuningState() {
        var toggle = el("customTuningToggle");
        var cfgEl = el("cfgScaleRange");
        var globalEl = el("globalStrengthRange");
        var inpaintEl = el("inpaintStrengthRange");
        var lockEl = el("layoutLockStrengthRange");
        var tileEl = el("tiledRefineStrengthRange");
        var colorEl = el("colorMatchStrengthRange");
        var grainEl = el("grainStrengthRange");
        var samplerEl = el("samplerSelect");
        return {
            enabled: !!(toggle && toggle.checked),
            cfgScale: cfgEl ? (parseFloat(cfgEl.value) || DEFAULT_TUNING.cfgScale) : DEFAULT_TUNING.cfgScale,
            globalEditStrength: globalEl ? (parseFloat(globalEl.value) || DEFAULT_TUNING.globalEditStrength) : DEFAULT_TUNING.globalEditStrength,
            inpaintStrength: inpaintEl ? (parseFloat(inpaintEl.value) || DEFAULT_TUNING.inpaintStrength) : DEFAULT_TUNING.inpaintStrength,
            layoutLockStrength: lockEl ? (parseFloat(lockEl.value) || DEFAULT_TUNING.layoutLockStrength) : DEFAULT_TUNING.layoutLockStrength,
            tiledRefineStrength: tileEl ? (parseFloat(tileEl.value) || DEFAULT_TUNING.tiledRefineStrength) : DEFAULT_TUNING.tiledRefineStrength,
            colorMatchStrength: colorEl ? parseFloat(colorEl.value) : DEFAULT_TUNING.colorMatchStrength,
            grainStrength: grainEl ? parseFloat(grainEl.value) : DEFAULT_TUNING.grainStrength,
            sampler: (samplerEl && samplerEl.value) ? samplerEl.value : DEFAULT_TUNING.sampler
        };
    }

    function applyTuningState(st) {
        if (!st) {
            st = DEFAULT_TUNING;
        }
        if (el("customTuningToggle")) {
            el("customTuningToggle").checked = !!st.enabled;
        }
        if (el("cfgScaleRange")) {
            el("cfgScaleRange").value = String(st.cfgScale);
        }
        if (el("globalStrengthRange")) {
            el("globalStrengthRange").value = String(st.globalEditStrength);
        }
        if (el("inpaintStrengthRange")) {
            el("inpaintStrengthRange").value = String(st.inpaintStrength);
        }
        if (el("layoutLockStrengthRange")) {
            el("layoutLockStrengthRange").value = String(st.layoutLockStrength);
        }
        if (el("tiledRefineStrengthRange")) {
            el("tiledRefineStrengthRange").value = String(st.tiledRefineStrength);
        }
        if (el("colorMatchStrengthRange")) {
            el("colorMatchStrengthRange").value = String(isNaN(st.colorMatchStrength) ? DEFAULT_TUNING.colorMatchStrength : st.colorMatchStrength);
        }
        if (el("grainStrengthRange")) {
            el("grainStrengthRange").value = String(isNaN(st.grainStrength) ? DEFAULT_TUNING.grainStrength : st.grainStrength);
        }
        if (el("samplerSelect")) {
            el("samplerSelect").value = st.sampler || DEFAULT_TUNING.sampler;
        }
        syncTuningUi();
    }

    function syncTuningUi() {
        var st = readLiveTuningState();
        var ids = getTuningControlIds();
        var i;
        for (i = 0; i < ids.length; i++) {
            var node = el(ids[i]);
            if (node) {
                node.disabled = !st.enabled;
            }
        }
        var wrap = el("tuningControlsWrap");
        if (wrap) {
            if (st.enabled) {
                removeClass(wrap, "tuning-locked");
            } else {
                addClass(wrap, "tuning-locked");
            }
        }
        setText("cfgScaleVal", Number(st.cfgScale).toFixed(1));
        setText("globalStrengthVal", Number(st.globalEditStrength).toFixed(2));
        setText("inpaintStrengthVal", Number(st.inpaintStrength).toFixed(2));
        setText("layoutLockStrengthVal", Number(st.layoutLockStrength).toFixed(2));
        setText("tiledRefineStrengthVal", Number(st.tiledRefineStrength).toFixed(2));
        setText("colorMatchStrengthVal", Number(isNaN(st.colorMatchStrength) ? 1.0 : st.colorMatchStrength).toFixed(1));
        setText("grainStrengthVal", Number(isNaN(st.grainStrength) ? 1.0 : st.grainStrength).toFixed(1));

        if (!st.enabled) {
            setText("tuningSummaryPill", "Default (Locked)");
        } else {
            setText("tuningSummaryPill", "CFG " + Number(st.cfgScale).toFixed(1) + " \u2022 Str " + Number(st.globalEditStrength).toFixed(2) + " \u2022 " + String(st.sampler));
        }
    }

    function persistTuningState() {
        try {
            if (typeof global.localStorage !== "undefined") {
                global.localStorage.setItem("qwen_custom_tuning", JSON.stringify(readLiveTuningState()));
            }
        } catch (_e) {
            /* Ignore storage errors. */
        }
    }

    function restoreTuningState() {
        var loaded = DEFAULT_TUNING;
        try {
            if (typeof global.localStorage !== "undefined") {
                var raw = global.localStorage.getItem("qwen_custom_tuning");
                if (raw) {
                    var parsed = JSON.parse(raw);
                    if (parsed && typeof parsed === "object") {
                        loaded = {
                            enabled: !!parsed.enabled,
                            cfgScale: (parsed.cfgScale !== undefined) ? Number(parsed.cfgScale) : DEFAULT_TUNING.cfgScale,
                            globalEditStrength: (parsed.globalEditStrength !== undefined) ? Number(parsed.globalEditStrength) : DEFAULT_TUNING.globalEditStrength,
                            inpaintStrength: (parsed.inpaintStrength !== undefined) ? Number(parsed.inpaintStrength) : DEFAULT_TUNING.inpaintStrength,
                            layoutLockStrength: (parsed.layoutLockStrength !== undefined) ? Number(parsed.layoutLockStrength) : DEFAULT_TUNING.layoutLockStrength,
                            tiledRefineStrength: (parsed.tiledRefineStrength !== undefined) ? Number(parsed.tiledRefineStrength) : DEFAULT_TUNING.tiledRefineStrength,
                            colorMatchStrength: (parsed.colorMatchStrength !== undefined) ? Number(parsed.colorMatchStrength) : DEFAULT_TUNING.colorMatchStrength,
                            grainStrength: (parsed.grainStrength !== undefined) ? Number(parsed.grainStrength) : DEFAULT_TUNING.grainStrength,
                            sampler: parsed.sampler || DEFAULT_TUNING.sampler
                        };
                    }
                }
            }
        } catch (_e) {
            loaded = DEFAULT_TUNING;
        }
        applyTuningState(loaded);
    }

    function resetTuningDefaults() {
        applyTuningState(DEFAULT_TUNING);
        persistTuningState();
    }

    function updateSectionSummaries() {
        var ctxSel = el("maskContextSelect");
        var tierSel = el("draftTierSelect");
        var tiledChk = el("tiledRefineToggle");
        var ctxLabel = "Auto";
        if (ctxSel) {
            if (ctxSel.value === "preserve_scene") {
                ctxLabel = "Scene";
            } else if (ctxSel.value === "gray_hole") {
                ctxLabel = "Hole";
            }
        }
        var renderTierLabel = getSelectedRenderTier();
        if (renderTierLabel === "auto") {
            renderTierLabel = "Auto";
        }
        var tierLabel = (tierSel && tierSel.value === "1K") ? "1K" : "0.5K";
        var qText = renderTierLabel + " \u2022 " + ctxLabel + " \u2022 " + tierLabel;
        if (tiledChk && tiledChk.checked) {
            qText += " \u2022 Tiled";
        }
        setText("qualitySummaryPill", qText);

        var gpuText = el("gpuProfileBadge") ? el("gpuProfileBadge").textContent : "Auto";
        var maxText = el("maxResBadge") ? el("maxResBadge").textContent : "Quality: Auto (2K)";
        var shortMax = maxText.replace("Quality: ", "");
        setText("engineSummaryPill", (gpuText || "Auto") + " \u2022 " + (shortMax || "Auto (2K)"));

        var liveMask = el("liveMaskPill");
        if (liveMask) {
            var srcShort = "Auto";
            if (state.docContext && state.docContext.hasDocument) {
                if (state.docContext.maskSource === "selection") {
                    srcShort = "Selection";
                } else if (state.docContext.maskSource === "layer_mask") {
                    srcShort = "Layer Mask";
                } else if (state.docContext.hasEmptyCanvas) {
                    srcShort = "Empty";
                } else {
                    srcShort = "Full Canvas";
                }
            }
            var planTier = (state.lastDraftPlan && state.lastDraftPlan.tier)
                ? state.lastDraftPlan.tier
                : (shortMax || "2K");
            liveMask.textContent = srcShort + " \u2022 " + String(planTier);
        }
    }

    function syncModeAndRgbaUi() {
        var mode = getActiveMode();
        var label = MODE_LABELS[mode] || mode;
        setText("modeBadge", label);

        if (!state.running) {
            setText("primaryActionBtn", getPrimaryActionLabel());
        }

        var autoBadge = el("autoContextBadge");
        if (autoBadge) {
            if (state.docContext && state.docContext.hasDocument) {
                if (state.docContext.maskSource === "selection") {
                    autoBadge.textContent = "Auto: Selection + Full Canvas";
                } else if (state.docContext.maskSource === "layer_mask") {
                    autoBadge.textContent = "Auto: Layer Mask + Full Canvas";
                } else if (state.docContext.hasEmptyCanvas) {
                    autoBadge.textContent = "Auto: Empty Canvas";
                } else {
                    autoBadge.textContent = "Auto: Full Canvas";
                }
            } else {
                autoBadge.textContent = "Auto: Mask + Full Canvas";
            }
        }

        var rgbaCheck = el("rgbaToggle");
        var rgbaWrap = el("rgbaToggleLabel");
        if (mode === "generative_expand") {
            rgbaCheck.checked = false;
            rgbaCheck.disabled = true;
            addClass(rgbaWrap, "toggle-disabled");
        } else {
            rgbaCheck.disabled = false;
            removeClass(rgbaWrap, "toggle-disabled");
            if (state.rgbaUserOverride !== null) {
                rgbaCheck.checked = !!state.rgbaUserOverride;
            } else {
                rgbaCheck.checked = false;
            }
        }
        syncCleanBgButton();
        updateSectionSummaries();
        updateRefSlotHints();
        if (getEditFirstRefSlot() !== state.lastEditFirstRefSlot) {
            renderRefTray();
        }
    }

    function makeJobWorkDir(tag) {
        var base = (state.config && state.config.workDir) ? state.config.workDir : "runtime/jobs";
        var id = global.QwenGenerateId ? global.QwenGenerateId(tag || "job") : ("job_" + String((new Date()).getTime()));
        if (state.config && state.config.hasNode && global.QwenConfigLoader) {
            var req = global.QwenConfigLoader.getNodeRequire();
            if (req) {
                try {
                    var pathMod = req("path");
                    return pathMod.join(base, id);
                } catch (err) {
                    /* Fallback to slash join. */
                }
            }
        }
        return base + "/" + id;
    }

    function sanitizeGroupName(prompt) {
        var clean = String(prompt || "Generation").replace(/[\r\n\t]+/g, " ").replace(/^\s+|\s+$/g, "");
        if (clean.length > 26) {
            clean = clean.slice(0, 26) + "...";
        }
        return "[Qwen AI] " + (clean || "Result");
    }

    function getStoredRenderTier() {
        try {
            if (typeof global.localStorage !== "undefined") {
                var val = global.localStorage.getItem("qwen_render_tier");
                if (val === "auto" || val === "0.5K" || val === "1K" || val === "1.5K" || val === "2K") {
                    return val;
                }
            }
        } catch (_e) {
            /* Ignore storage errors. */
        }
        return null;
    }

    function getSelectedRenderTier() {
        var sel = el("renderTierSelect");
        if (sel && sel.value) {
            return sel.value;
        }
        return "auto";
    }

    function updateStatusHeader(status) {
        state.statusData = status;
        var hw = (status && (status.hardware || status.hw)) || {};
        var prof = (status && status.profile) || {};
        var profName = prof.name || (typeof status.hardware_profile === "string" ? status.hardware_profile : "auto");
        state.hardwareProfile = String(profName || "");
        var vramMb = Number(hw.vram_mb || 0);
        var vramLabel = vramMb > 0 ? (" " + (vramMb / 1024).toFixed(1) + "G") : "";
        setText("gpuProfileBadge", String(profName) + vramLabel);

        var tier = getSelectedRenderTier();
        if (tier === "auto") {
            setText("maxResBadge", "Quality: Auto (2K)");
        } else {
            setText("maxResBadge", "Quality: " + String(tier));
        }
        updateSectionSummaries();
        updateRefSlotHints();
    }

    function populatePresets(presets) {
        var modelSel = el("modelPresetSelect");
        var upscalerSel = el("upscalerPresetSelect");
        if (!modelSel || !upscalerSel || !presets) {
            return;
        }

        var models = presets.models || presets.model_presets || [];
        var upscalers = presets.upscalers || presets.upscaler_presets || [];
        var i;

        modelSel.innerHTML = "";
        for (i = 0; i < models.length; i++) {
            var optM = document.createElement("option");
            optM.value = models[i].id;
            optM.textContent = models[i].name || models[i].id;
            if (state.config && models[i].id === state.config.defaultModelPreset) {
                optM.selected = true;
            }
            modelSel.appendChild(optM);
        }

        upscalerSel.innerHTML = "";
        for (i = 0; i < upscalers.length; i++) {
            var optU = document.createElement("option");
            optU.value = upscalers[i].id;
            optU.textContent = upscalers[i].name || upscalers[i].id;
            if (state.config && upscalers[i].id === state.config.defaultUpscalerPreset) {
                optU.selected = true;
            }
            upscalerSel.appendChild(optU);
        }
    }

    function renderResolutionPlanText(plan, maskW, maskH) {
        if (!plan) {
            if (maskW && maskH) {
                setText("resolutionPlanBadge", "Selection: " + String(maskW) + "x" + String(maskH));
            } else {
                setText("resolutionPlanBadge", "No selection (full canvas)");
            }
            return;
        }
        var finalW = plan.final_w || maskW;
        var finalH = plan.final_h || maskH;
        var tierLabel = plan.tier ? ("Tier " + String(plan.tier) + " ") : "";
        var summary = "Mask: " + String(maskW) + "x" + String(maskH) + " -> " + tierLabel + "(" + String(finalW) + "x" + String(finalH);
        if (plan.needs_upscale) {
            summary += " + Auto Upscale)";
        } else if (plan.downscale_fit) {
            summary += ", Downscale)";
        } else {
            summary += ", 1:1)";
        }
        setText("resolutionPlanBadge", summary);
        if (el("liveMaskPill")) {
            var srcP = "Auto";
            if (state.docContext && state.docContext.hasDocument) {
                if (state.docContext.maskSource === "selection") {
                    srcP = "Selection";
                } else if (state.docContext.maskSource === "layer_mask") {
                    srcP = "Layer Mask";
                } else if (state.docContext.hasEmptyCanvas) {
                    srcP = "Empty";
                } else {
                    srcP = "Full Canvas";
                }
            }
            var tName = plan.tier ? String(plan.tier) : "2K";
            el("liveMaskPill").textContent = srcP + " \u2022 " + tName + (plan.needs_upscale ? " +" : "");
        }
    }

    function requestPlanPreview(onDone) {
        if (!state.docContext || !state.docContext.hasDocument) {
            setText("resolutionPlanBadge", "Open a Photoshop document");
            if (onDone) {
                onDone();
            }
            return;
        }
        var ctx = state.docContext;
        var bounds = ctx.selectionBounds || [0, 0, ctx.docWidth, ctx.docHeight];
        var maskW = Math.max(1, bounds[2] - bounds[0]);
        var maskH = Math.max(1, bounds[3] - bounds[1]);

        if (!state.online) {
            renderResolutionPlanText(null, maskW, maskH);
            if (onDone) {
                onDone();
            }
            return;
        }

        var padPct = parseFloat(el("contextPaddingInput").value);
        if (isNaN(padPct) || padPct < 0) {
            padPct = 35;
        }

        var payload = {
            mask_w: maskW,
            mask_h: maskH,
            doc_w: ctx.docWidth,
            doc_h: ctx.docHeight,
            bbox: bounds,
            hardware_profile: el("hardwareProfileSelect").value || "auto",
            render_tier: getSelectedRenderTier(),
            padding_ratio: padPct / 100.0,
            draft_tier: el("draftTierSelect") ? (el("draftTierSelect").value || "auto") : "auto",
            draft_steps: parseInt(el("draftStepsInput").value, 10) || 8,
            final_steps: parseInt(el("finalStepsInput").value, 10) || 8
        };

        state.ipc.planResolution(payload, function (err, planData) {
            if (err || !planData) {
                state.lastPlanResp = null;
                state.lastPlanKey = null;
                renderResolutionPlanText(null, maskW, maskH);
                updateRefSlotHints();
                if (getEditFirstRefSlot() !== state.lastEditFirstRefSlot) {
                    renderRefTray();
                }
                if (onDone) {
                    onDone();
                }
                return;
            }
            state.lastPlanResp = planData;
            state.lastPlanKey = String(ctx.docWidth) + "x" + String(ctx.docHeight) + ":" + String(bounds ? bounds.join(",") : "full");
            var plan = planData.plan || planData;
            renderResolutionPlanText(plan, maskW, maskH);
            updateRefSlotHints();
            if (getEditFirstRefSlot() !== state.lastEditFirstRefSlot) {
                renderRefTray();
            }
            if (onDone) {
                onDone();
            }
        });
    }

    function refreshDocumentContext(callback) {
        evalHostJson("$.global.QwenHost.getDocumentContext()", function (err, ctx) {
            if (err || !ctx) {
                state.docContext = null;
                setText("resolutionPlanBadge", "No active document");
                if (callback) {
                    callback(err, null);
                }
                return;
            }
            state.docContext = ctx;
            syncModeAndRgbaUi();
            if (callback && state.online && ctx.hasDocument) {
                requestPlanPreview(function () {
                    callback(null, ctx);
                });
            } else {
                requestPlanPreview();
                if (callback) {
                    callback(null, ctx);
                }
            }
        });
    }

    function normalizeRefRole(role) {
        var r = String(role || "auto").toLowerCase();
        var i;
        for (i = 0; i < REF_ROLE_OPTIONS.length; i++) {
            if (REF_ROLE_OPTIONS[i].value === r) {
                return r;
            }
        }
        return "auto";
    }

    function normalizeRefItem(raw, fallbackName) {
        var item = raw || {};
        var name = item.name ? String(item.name) : "";
        if (!name && item.path) {
            var parts = String(item.path).replace(/\\/g, "/").split("/");
            name = parts[parts.length - 1] || "";
        }
        return {
            name: name || fallbackName || "Ref",
            path: item.path ? String(item.path) : "",
            role: normalizeRefRole(item.role),
            width: Number(item.width || 0) || 0,
            height: Number(item.height || 0) || 0
        };
    }

    function buildRefSpecsPayload(list) {
        var out = [];
        var i;
        for (i = 0; i < list.length; i++) {
            if (list[i] && list[i].path) {
                out.push({
                    path: list[i].path,
                    role: normalizeRefRole(list[i].role)
                });
            }
        }
        return out;
    }

    function isSupportedImagePath(filePath) {
        return !!(filePath && SUPPORTED_IMAGE_EXT_RE.test(String(filePath)));
    }

    function getNodeFsAndPath() {
        var req = (global.QwenConfigLoader && global.QwenConfigLoader.getNodeRequire)
            ? global.QwenConfigLoader.getNodeRequire()
            : null;
        if (!req) {
            return null;
        }
        try {
            return { fs: req("fs"), path: req("path") };
        } catch (_err) {
            return null;
        }
    }

    function ensureDirRecursiveNode(fs, pathMod, dirPath) {
        if (!dirPath) {
            return false;
        }
        var norm = pathMod.normalize(dirPath);
        if (fs.existsSync(norm)) {
            return true;
        }
        var parent = pathMod.dirname(norm);
        if (parent && parent !== norm && !fs.existsSync(parent)) {
            ensureDirRecursiveNode(fs, pathMod, parent);
        }
        try {
            fs.mkdirSync(norm);
        } catch (_err) {
            return fs.existsSync(norm);
        }
        return true;
    }

    function getEditFirstRefSlot() {
        var mode = getActiveMode();
        if (mode === "global_edit") {
            return 2;
        }
        if (state.lastPlanResp && state.lastPlanResp.plan && state.lastPlanResp.plan.skip_global_overview) {
            return 2;
        }
        if (!state.docContext || !state.docContext.hasSelection) {
            return 2;
        }
        return 3;
    }

    function isUltraLowHardwareProfile() {
        var sel = el("hardwareProfileSelect");
        if (sel && sel.value === "ultra_low") {
            return true;
        }
        if (state.hardwareProfile === "ultra_low") {
            return true;
        }
        if (state.statusData) {
            if (typeof state.statusData.hardware_profile === "string" && state.statusData.hardware_profile === "ultra_low") {
                return true;
            }
            if (state.statusData.profile && state.statusData.profile.name === "ultra_low") {
                return true;
            }
            var hw = state.statusData.hardware || state.statusData.hw || {};
            var vramMb = Number(hw.vram_mb || 0);
            if (vramMb > 0 && vramMb <= 6500 && (!sel || sel.value === "auto")) {
                return true;
            }
        }
        return false;
    }

    function updateRefSlotHints() {
        var firstEditSlot = getEditFirstRefSlot();
        setText("refSlotHint", "@ref1 \u2192 <image" + String(firstEditSlot) + ">");
        setText("assetRefSlotHint", "@ref1 \u2192 <image1>");

        var warn = el("refVramWarn");
        if (warn) {
            if (state.refs.length > 3 && isUltraLowHardwareProfile()) {
                removeClass(warn, "hidden");
            } else {
                addClass(warn, "hidden");
            }
        }
    }

    function insertTextAtCursor(textarea, text) {
        if (!textarea) {
            return;
        }
        var val = textarea.value || "";
        var start = (typeof textarea.selectionStart === "number") ? textarea.selectionStart : val.length;
        var end = (typeof textarea.selectionEnd === "number") ? textarea.selectionEnd : val.length;
        textarea.value = val.slice(0, start) + text + val.slice(end);
        var nextPos = start + text.length;
        try {
            textarea.focus();
            if (typeof textarea.setSelectionRange === "function") {
                textarea.setSelectionRange(nextPos, nextPos);
            }
        } catch (_err) {
            /* Ignore selection errors on older hosts. */
        }
        syncCleanBgButton();
        if (!state.running) {
            setText("primaryActionBtn", getPrimaryActionLabel());
        }
    }

    function openRefLightbox(list, startIndex) {
        if (!list || list.length === 0) {
            return;
        }
        var richItems = [];
        var fallbackItems = [];
        var i;
        for (i = 0; i < list.length; i++) {
            var item = list[i];
            if (!item || !item.path) {
                continue;
            }
            var dimTxt = (item.width && item.height)
                ? (" (" + String(item.width) + "x" + String(item.height) + ")")
                : "";
            var titleStr = "@ref" + String(i + 1) + " \u2014 " + (item.name || "Reference") + dimTxt;
            richItems.push({
                title: titleStr,
                shortLabel: "@ref" + String(i + 1),
                cropPath: item.path
            });
            fallbackItems.push({
                title: titleStr,
                path: item.path
            });
        }
        if (richItems.length === 0) {
            return;
        }
        var idx = Math.max(0, Math.min(richItems.length - 1, startIndex || 0));
        openFloatingOrLightbox({
            items: richItems,
            activeIndex: idx,
            isDraft: false,
            isRgba: true,
            sessionId: "",
            canApply: false
        }, fallbackItems, idx, false);
    }

    function renderRefCards(trayEl, list, firstSlot, isAsset, onChange) {
        if (!trayEl) {
            return;
        }
        trayEl.innerHTML = "";

        if (!list || list.length === 0) {
            var empty = document.createElement("span");
            empty.className = "ref-empty";
            empty.textContent = isAsset
                ? "Optional \u2014 Drag & drop, Paste (Ctrl+V), or leave empty for Txt2Img"
                : "Optional \u2014 Drag & drop, Paste (Ctrl+V), or add";
            trayEl.appendChild(empty);
            return;
        }

        var i;
        for (i = 0; i < list.length; i++) {
            (function (idx) {
                var item = list[idx];
                var card = document.createElement("div");
                card.className = "ref-card";

                var thumbWrap = document.createElement("div");
                thumbWrap.className = "ref-card-thumb-wrap";
                var dimInfo = (item.width && item.height)
                    ? ("\n" + String(item.width) + "x" + String(item.height))
                    : "";
                thumbWrap.title = (item.name || ("Ref " + String(idx + 1))) + dimInfo + "\n" + String(item.path || "") + "\nClick to inspect";
                thumbWrap.onclick = function () {
                    openRefLightbox(list, idx);
                };

                var thumbImg = document.createElement("img");
                thumbImg.className = "ref-card-thumb";
                thumbImg.alt = "@ref" + String(idx + 1);
                thumbImg.src = toFileUrl(item.path);
                thumbWrap.appendChild(thumbImg);

                var metaRow = document.createElement("div");
                metaRow.className = "ref-card-meta";

                var tagBtn = document.createElement("button");
                tagBtn.type = "button";
                tagBtn.className = "ref-card-tag";
                tagBtn.textContent = "@ref" + String(idx + 1);
                tagBtn.title = "Insert @ref" + String(idx + 1) + " into prompt";
                tagBtn.onclick = function () {
                    insertTextAtCursor(el("promptInput"), "@ref" + String(idx + 1) + " ");
                };

                var slotBadge = document.createElement("span");
                slotBadge.className = "ref-card-slot";
                slotBadge.textContent = "<image" + String(firstSlot + idx) + ">";
                slotBadge.title = "Assigned model slot <image" + String(firstSlot + idx) + ">";

                metaRow.appendChild(tagBtn);
                metaRow.appendChild(slotBadge);

                var roleSel = document.createElement("select");
                roleSel.className = "ref-card-role";
                roleSel.title = "Reference role";
                var rIdx;
                for (rIdx = 0; rIdx < REF_ROLE_OPTIONS.length; rIdx++) {
                    var opt = document.createElement("option");
                    opt.value = REF_ROLE_OPTIONS[rIdx].value;
                    opt.textContent = REF_ROLE_OPTIONS[rIdx].label;
                    if (normalizeRefRole(item.role) === REF_ROLE_OPTIONS[rIdx].value) {
                        opt.selected = true;
                    }
                    roleSel.appendChild(opt);
                }
                roleSel.onchange = function () {
                    list[idx].role = normalizeRefRole(roleSel.value);
                };

                var actionsRow = document.createElement("div");
                actionsRow.className = "ref-card-actions";

                var leftBtn = document.createElement("button");
                leftBtn.type = "button";
                leftBtn.className = "ref-act-btn";
                leftBtn.textContent = "<";
                leftBtn.title = "Move left";
                leftBtn.disabled = (idx === 0);
                leftBtn.onclick = function () {
                    if (idx <= 0) {
                        return;
                    }
                    var tmp = list[idx - 1];
                    list[idx - 1] = list[idx];
                    list[idx] = tmp;
                    if (typeof onChange === "function") {
                        onChange();
                    }
                };

                var rightBtn = document.createElement("button");
                rightBtn.type = "button";
                rightBtn.className = "ref-act-btn";
                rightBtn.textContent = ">";
                rightBtn.title = "Move right";
                rightBtn.disabled = (idx >= list.length - 1);
                rightBtn.onclick = function () {
                    if (idx >= list.length - 1) {
                        return;
                    }
                    var tmp = list[idx + 1];
                    list[idx + 1] = list[idx];
                    list[idx] = tmp;
                    if (typeof onChange === "function") {
                        onChange();
                    }
                };

                var rmBtn = document.createElement("button");
                rmBtn.type = "button";
                rmBtn.className = "ref-act-btn ref-act-remove";
                rmBtn.textContent = "\u00d7";
                rmBtn.title = isAsset ? "Remove input image" : "Remove reference";
                rmBtn.onclick = function () {
                    list.splice(idx, 1);
                    if (typeof onChange === "function") {
                        onChange();
                    }
                };

                actionsRow.appendChild(leftBtn);
                actionsRow.appendChild(rightBtn);
                actionsRow.appendChild(rmBtn);

                card.appendChild(thumbWrap);
                card.appendChild(metaRow);
                card.appendChild(roleSel);
                card.appendChild(actionsRow);
                trayEl.appendChild(card);
            })(i);
        }
    }

    function renderRefTray() {
        var tray = el("refTray");
        setText("refCountLabel", String(state.refs.length));
        setText("refMaxLabel", String(MAX_REFS));
        var firstSlot = getEditFirstRefSlot();
        state.lastEditFirstRefSlot = firstSlot;
        renderRefCards(tray, state.refs, firstSlot, false, function () {
            renderRefTray();
            syncModeAndRgbaUi();
        });
        updateRefSlotHints();
    }

    function renderAssetRefTray() {
        var tray = el("assetRefTray");
        setText("assetRefCount", String(state.assetRefs.length));
        renderRefCards(tray, state.assetRefs, 1, true, function () {
            renderAssetRefTray();
        });
        updateRefSlotHints();
    }

    function appendRefsToList(targetList, newItems, isAsset) {
        if (!newItems || newItems.length === 0) {
            return 0;
        }
        var added = 0;
        var hitLimit = false;
        var i;
        for (i = 0; i < newItems.length; i++) {
            if (targetList.length >= MAX_REFS) {
                hitLimit = true;
                break;
            }
            var raw = newItems[i];
            if (!raw || !raw.path) {
                continue;
            }
            targetList.push(normalizeRefItem(raw, isAsset ? ("Img " + String(targetList.length + 1)) : ("Ref " + String(targetList.length + 1))));
            added += 1;
        }
        if (added > 0) {
            if (isAsset) {
                renderAssetRefTray();
            } else {
                renderRefTray();
                syncModeAndRgbaUi();
            }
        }
        if (hitLimit) {
            showError("Maximum " + String(MAX_REFS) + (isAsset ? " input images allowed." : " reference images allowed."));
        }
        return added;
    }

    function extractBrowseFiles(res) {
        var out = [];
        if (!res || res.cancelled) {
            return out;
        }
        if (res.files && Object.prototype.toString.call(res.files) === "[object Array]" && res.files.length > 0) {
            var i;
            for (i = 0; i < res.files.length; i++) {
                if (res.files[i] && res.files[i].path) {
                    out.push({
                        name: res.files[i].name || "File",
                        path: res.files[i].path,
                        role: "auto"
                    });
                }
            }
            return out;
        }
        if (res.path) {
            out.push({ name: res.name || "File", path: res.path, role: "auto" });
        }
        return out;
    }

    function addActiveLayerRef() {
        if (state.refs.length >= MAX_REFS) {
            showError("Maximum " + String(MAX_REFS) + " reference images allowed.");
            return;
        }
        showError("");
        var outPath = makeJobWorkDir("refs") + "/layer_ref_" + String((new Date()).getTime()) + ".png";
        var call = "$.global.QwenHost.exportActiveLayerAsRef(" + JSON.stringify(outPath) + ")";
        evalHostJson(call, function (err, res) {
            if (err || !res) {
                showError(err ? err.message : "Failed to export active layer.");
                return;
            }
            appendRefsToList(state.refs, [{
                name: res.name || "Layer",
                path: res.path,
                role: "auto",
                width: res.width || 0,
                height: res.height || 0
            }], false);
        });
    }

    function addSelectionRef() {
        if (state.refs.length >= MAX_REFS) {
            showError("Maximum " + String(MAX_REFS) + " reference images allowed.");
            return;
        }
        showError("");
        var outPath = makeJobWorkDir("refs") + "/sel_ref_" + String((new Date()).getTime()) + ".png";
        var call = "$.global.QwenHost.exportSelectionAsRef(" + JSON.stringify(outPath) + ")";
        evalHostJson(call, function (err, res) {
            if (err || !res) {
                showError(err ? err.message : "No active selection to capture.");
                return;
            }
            appendRefsToList(state.refs, [{
                name: res.name || "Selection",
                path: res.path,
                role: "auto",
                width: res.width || 0,
                height: res.height || 0
            }], false);
        });
    }

    function addFileRef() {
        if (state.refs.length >= MAX_REFS) {
            showError("Maximum " + String(MAX_REFS) + " reference images allowed.");
            return;
        }
        showError("");
        evalHostJson("$.global.QwenHost.browseImageFile()", function (err, res) {
            if (err || !res || res.cancelled) {
                return;
            }
            var items = extractBrowseFiles(res);
            appendRefsToList(state.refs, items, false);
        });
    }

    function clearRefs() {
        state.refs = [];
        renderRefTray();
        syncModeAndRgbaUi();
    }

    function addAssetLayerRef() {
        if (state.assetRefs.length >= MAX_REFS) {
            showError("Maximum " + String(MAX_REFS) + " input images allowed.");
            return;
        }
        showError("");
        var outPath = makeJobWorkDir("asset_refs") + "/layer_ref_" + String((new Date()).getTime()) + ".png";
        var call = "$.global.QwenHost.exportActiveLayerAsRef(" + JSON.stringify(outPath) + ")";
        evalHostJson(call, function (err, res) {
            if (err || !res) {
                showError(err ? err.message : "Failed to export active layer.");
                return;
            }
            appendRefsToList(state.assetRefs, [{
                name: res.name || "Layer",
                path: res.path,
                role: "auto",
                width: res.width || 0,
                height: res.height || 0
            }], true);
        });
    }

    function addAssetFileRef() {
        if (state.assetRefs.length >= MAX_REFS) {
            showError("Maximum " + String(MAX_REFS) + " input images allowed.");
            return;
        }
        showError("");
        evalHostJson("$.global.QwenHost.browseImageFile()", function (err, res) {
            if (err || !res || res.cancelled) {
                return;
            }
            var items = extractBrowseFiles(res);
            appendRefsToList(state.assetRefs, items, true);
        });
    }

    function clearAssetRefs() {
        state.assetRefs = [];
        renderAssetRefTray();
    }

    function bindRefDropZone(zoneEl, isAsset) {
        if (!zoneEl || typeof zoneEl.addEventListener !== "function") {
            return;
        }
        var dragDepth = 0;

        zoneEl.addEventListener("dragenter", function (ev) {
            ev.preventDefault();
            ev.stopPropagation();
            dragDepth += 1;
            addClass(zoneEl, "is-dragover");
        }, false);

        zoneEl.addEventListener("dragover", function (ev) {
            ev.preventDefault();
            ev.stopPropagation();
            if (ev.dataTransfer) {
                ev.dataTransfer.dropEffect = "copy";
            }
            addClass(zoneEl, "is-dragover");
        }, false);

        zoneEl.addEventListener("dragleave", function (ev) {
            ev.preventDefault();
            ev.stopPropagation();
            dragDepth = Math.max(0, dragDepth - 1);
            if (dragDepth === 0) {
                removeClass(zoneEl, "is-dragover");
            }
        }, false);

        zoneEl.addEventListener("drop", function (ev) {
            ev.preventDefault();
            ev.stopPropagation();
            dragDepth = 0;
            removeClass(zoneEl, "is-dragover");

            var files = (ev.dataTransfer && ev.dataTransfer.files) ? ev.dataTransfer.files : null;
            if (!files || files.length === 0) {
                return;
            }
            var accepted = [];
            var i;
            for (i = 0; i < files.length; i++) {
                var f = files[i];
                var fp = f && f.path ? String(f.path) : "";
                if (!fp || !isSupportedImagePath(fp)) {
                    continue;
                }
                accepted.push({
                    name: f.name || "",
                    path: fp,
                    role: "auto"
                });
            }
            if (accepted.length === 0) {
                showError("Drop image files (.png, .jpg, .jpeg, .webp, .bmp, .tif, .tiff).");
                return;
            }
            showError("");
            appendRefsToList(isAsset ? state.assetRefs : state.refs, accepted, isAsset);
        }, false);
    }

    function writePastedImageBuffer(b64, isAsset, mimeType) {
        var nodeMods = getNodeFsAndPath();
        if (!nodeMods) {
            return;
        }
        var workDir = makeJobWorkDir(isAsset ? "asset_refs" : "refs");
        if (!ensureDirRecursiveNode(nodeMods.fs, nodeMods.path, workDir)) {
            showError("Failed to create folder for pasted reference image.");
            return;
        }
        var ext = ".png";
        if (mimeType === "image/jpeg" || mimeType === "image/jpg") {
            ext = ".jpg";
        } else if (mimeType === "image/webp") {
            ext = ".webp";
        } else if (mimeType === "image/bmp") {
            ext = ".bmp";
        }
        var ts = String((new Date()).getTime());
        var outPath = nodeMods.path.join(workDir, "paste_" + ts + ext);
        var buf;
        try {
            buf = (typeof Buffer !== "undefined" && typeof Buffer.from === "function")
                ? Buffer.from(b64, "base64")
                : new Buffer(b64, "base64");
            nodeMods.fs.writeFileSync(outPath, buf);
        } catch (err) {
            showError("Failed to save pasted image: " + String(err));
            return;
        }
        showError("");
        appendRefsToList(isAsset ? state.assetRefs : state.refs, [{
            name: "Pasted",
            path: outPath,
            role: "auto"
        }], isAsset);
        setText("statusMessageFooter", "Pasted reference image");
    }

    function handleDocumentPaste(ev) {
        if (!ev || !ev.clipboardData || !ev.clipboardData.items) {
            return;
        }
        var items = ev.clipboardData.items;
        var imgItem = null;
        var i;
        for (i = 0; i < items.length; i++) {
            var cand = items[i];
            if (cand && cand.type && cand.type.indexOf("image/") === 0) {
                imgItem = cand;
                break;
            }
        }
        if (!imgItem) {
            return;
        }
        var nodeMods = getNodeFsAndPath();
        if (!nodeMods) {
            return;
        }
        var blob = imgItem.getAsFile ? imgItem.getAsFile() : null;
        if (!blob || typeof FileReader === "undefined") {
            return;
        }
        var isAsset = (state.activeTab === "asset");
        var targetList = isAsset ? state.assetRefs : state.refs;
        if (targetList.length >= MAX_REFS) {
            ev.preventDefault();
            showError("Maximum " + String(MAX_REFS) + (isAsset ? " input images allowed." : " reference images allowed."));
            return;
        }

        ev.preventDefault();
        var reader = new FileReader();
        var mimeType = blob.type || "image/png";
        reader.onload = function (loadEv) {
            var dataUrl = (loadEv && loadEv.target && typeof loadEv.target.result === "string")
                ? loadEv.target.result
                : "";
            var commaIdx = dataUrl.indexOf(",");
            if (commaIdx < 0) {
                return;
            }
            var b64 = dataUrl.slice(commaIdx + 1);
            if (!b64) {
                return;
            }
            if (mimeType === "image/png" || typeof document.createElement !== "function" || typeof global.Image === "undefined") {
                writePastedImageBuffer(b64, isAsset, mimeType);
                return;
            }
            /* Convert non-PNG clipboard bitmaps to PNG bytes when canvas is available. */
            var img = new global.Image();
            img.onload = function () {
                try {
                    var canvas = document.createElement("canvas");
                    canvas.width = img.naturalWidth || img.width || 1;
                    canvas.height = img.naturalHeight || img.height || 1;
                    var ctx = canvas.getContext("2d");
                    ctx.drawImage(img, 0, 0);
                    var pngUrl = canvas.toDataURL("image/png");
                    var cIdx = pngUrl.indexOf(",");
                    if (cIdx >= 0) {
                        writePastedImageBuffer(pngUrl.slice(cIdx + 1), isAsset, "image/png");
                        return;
                    }
                } catch (_convErr) {
                    /* Fall back to raw bytes with matching extension below. */
                }
                writePastedImageBuffer(b64, isAsset, mimeType);
            };
            img.onerror = function () {
                writePastedImageBuffer(b64, isAsset, mimeType);
            };
            img.src = dataUrl;
        };
        reader.readAsDataURL(blob);
    }

    function selectDraftCard(idx) {
        state.selectedDraftIndex = idx;
        var i;
        for (i = 0; i < 3; i++) {
            var card = el("draftCard" + String(i));
            if (i === idx) {
                addClass(card, "selected");
            } else {
                removeClass(card, "selected");
            }
        }
        el("renderFinalBtn").disabled = (state.running || idx < 0 || !state.activeSessionId);
    }

    function showDraftCandidates(sessionId, candidates) {
        state.activeSessionId = sessionId || "";
        state.draftCandidates = candidates || [];
        removeClass(el("draftSection"), "hidden");
        setText("draftSessionBadge", sessionId ? sessionId.slice(0, 8) : "--");

        var i;
        for (i = 0; i < 3; i++) {
            var card = el("draftCard" + String(i));
            var wrap = el("draftThumbWrap" + String(i));
            var img = el("draftImg" + String(i));
            var seedEl = el("draftSeed" + String(i));
            removeClass(card, "selected");
            if (wrap) {
                if (state.lastDraftPreserveRgba) {
                    addClass(wrap, "is-rgba");
                } else {
                    removeClass(wrap, "is-rgba");
                }
            }
            if (i < state.draftCandidates.length) {
                var c = state.draftCandidates[i];
                var previewSrc = c.context_preview_path || c.preview_path || c.image_path || c.path || c.url || "";
                img.src = toFileUrl(previewSrc);
                seedEl.textContent = "Seed " + String(c.seed);
                removeClass(card, "hidden");
            } else {
                img.src = "";
                seedEl.textContent = "Seed --";
                addClass(card, "hidden");
            }
        }
        selectDraftCard(state.draftCandidates.length > 0 ? 0 : -1);
    }

    function updateVariationsUi() {
        var sec = el("variationsSection");
        if (!state.activeGroupName || state.variationCount <= 0) {
            addClass(sec, "hidden");
            return;
        }
        removeClass(sec, "hidden");
        setText("varCounterLabel", String(state.variationIndex + 1) + " / " + String(state.variationCount));
        setText("activeGroupLabel", state.activeGroupName);
    }

    function stopProgressPolling() {
        if (state.pollTimer) {
            clearInterval(state.pollTimer);
            state.pollTimer = null;
        }
    }

    function startJobProgressPolling(jobId) {
        stopProgressPolling();
        if (!jobId) {
            return;
        }
        state.pollTimer = setInterval(function () {
            if (!state.running) {
                stopProgressPolling();
                return;
            }
            state.ipc.getJobStatus(jobId, function (err, job) {
                if (err || !job) {
                    return;
                }
                var stage = job.stage || "Diffusion";
                var pct = job.progress !== undefined ? job.progress : (job.percent || 50);
                setProgressStage(stage, pct, job.message || stage);
            });
        }, 800);
    }

    function collectAdvancedOptions() {
        var padPct = parseFloat(el("contextPaddingInput").value);
        if (isNaN(padPct) || padPct < 0) {
            padPct = 35;
        }
        var featherPx = parseInt(el("maskFeatherInput").value, 10);
        if (isNaN(featherPx) || featherPx < 0) {
            featherPx = 4;
        }
        var expandNode = el("maskExpandInput");
        var maskExpandPx = expandNode ? parseInt(expandNode.value, 10) : -1;
        if (isNaN(maskExpandPx) || maskExpandPx < -1) {
            maskExpandPx = -1;
        } else if (maskExpandPx > 64) {
            maskExpandPx = 64;
        }
        var seedVal = parseInt(el("seedInput").value, 10);
        if (isNaN(seedVal)) {
            seedVal = -1;
        }
        return {
            modelPreset: el("modelPresetSelect").value || state.config.defaultModelPreset,
            upscalerPreset: el("upscalerPresetSelect").value || state.config.defaultUpscalerPreset,
            hardwareProfile: el("hardwareProfileSelect").value || "auto",
            strictLayoutLock: (el("draftFinalModeSelect").value === "strict_layout_lock"),
            draftSteps: parseInt(el("draftStepsInput").value, 10) || 8,
            finalSteps: parseInt(el("finalStepsInput").value, 10) || 8,
            seed: seedVal,
            seedLocked: !!el("seedLockToggle").checked,
            paddingRatio: padPct / 100.0,
            featherPx: featherPx,
            maskExpandPx: maskExpandPx,
            smoothEdge: el("smoothEdgeToggle") ? !!el("smoothEdgeToggle").checked : true,
            maskContextMode: el("maskContextSelect") ? (el("maskContextSelect").value || "auto") : "auto",
            renderTier: getSelectedRenderTier(),
            draftTier: el("draftTierSelect") ? (el("draftTierSelect").value || "auto") : "auto",
            tiledRefine: el("tiledRefineToggle") ? !!el("tiledRefineToggle").checked : false,
            edgeBlend: el("edgeBlendSelect").value || "delta_lab",
            grainMatch: !!el("grainMatchToggle").checked,
            lockOriginalAlpha: !!el("lockAlphaToggle").checked,
            nativePromptBoost: el("nativePromptToggle") ? !!el("nativePromptToggle").checked : true,
            tuning: (function () {
                var live = readLiveTuningState();
                if (!live.enabled) {
                    return {
                        enabled: false,
                        cfgScale: null,
                        sampler: null,
                        globalEditStrength: DEFAULT_TUNING.globalEditStrength,
                        inpaintStrength: DEFAULT_TUNING.inpaintStrength,
                        layoutLockStrength: DEFAULT_TUNING.layoutLockStrength,
                        tiledRefineStrength: DEFAULT_TUNING.tiledRefineStrength,
                        colorMatchStrength: DEFAULT_TUNING.colorMatchStrength,
                        grainStrength: DEFAULT_TUNING.grainStrength
                    };
                }
                return {
                    enabled: true,
                    cfgScale: live.cfgScale,
                    sampler: live.sampler,
                    globalEditStrength: live.globalEditStrength,
                    inpaintStrength: live.inpaintStrength,
                    layoutLockStrength: live.layoutLockStrength,
                    tiledRefineStrength: live.tiledRefineStrength,
                    colorMatchStrength: isNaN(live.colorMatchStrength) ? DEFAULT_TUNING.colorMatchStrength : live.colorMatchStrength,
                    grainStrength: isNaN(live.grainStrength) ? DEFAULT_TUNING.grainStrength : live.grainStrength
                };
            }())
        };
    }

    function renderInputPreview(expRes) {
        var section = el("inputPreviewSection");
        if (!section || !expRes) {
            return;
        }
        var cropImg = el("previewCropImg");
        var maskImg = el("previewMaskImg");
        var ovImg = el("previewOverviewImg");
        var ovEmpty = el("previewOverviewEmpty");
        var meta = el("inputPreviewMeta");

        cropImg.src = toFileUrl(expRes.localCropPath || "");
        maskImg.src = toFileUrl(expRes.localMaskPath || "");

        if (expRes.globalOverviewPath && !expRes.skipGlobalOverview) {
            ovImg.src = toFileUrl(expRes.globalOverviewPath);
            removeClass(ovImg, "hidden");
            addClass(ovEmpty, "hidden");
        } else {
            ovImg.src = "";
            addClass(ovImg, "hidden");
            removeClass(ovEmpty, "hidden");
        }

        var srcLabel = "Full";
        if (expRes.maskSource === "selection") {
            srcLabel = "Selection";
        } else if (expRes.maskSource === "layer_mask") {
            srcLabel = "Layer Mask";
        }
        var bboxText = (expRes.bbox && expRes.bbox.length === 4)
            ? ("[" + expRes.bbox.join(",") + "]")
            : "";
        if (meta) {
            meta.textContent = srcLabel + " " + String(expRes.cropWidth) + "x" + String(expRes.cropHeight) + (bboxText ? (" " + bboxText) : "");
        }
        setText("previewCropLabel", "Crop " + String(expRes.cropWidth) + "x" + String(expRes.cropHeight));
        setText("previewMaskLabel", srcLabel + " Mask");
        setText("previewOverviewLabel", expRes.skipGlobalOverview ? "Overview (Skip)" : "Full Overview");
        removeClass(section, "hidden");
    }

    function handlePreviewInput() {
        if (state.running) {
            return;
        }
        showError("");
        var adv = collectAdvancedOptions();
        setText("statusMessageFooter", "Capturing input preview...");

        refreshDocumentContext(function () {
            var mode = getActiveMode();
            var workDir = makeJobWorkDir("preview");
            var expandFlag = (mode === "generative_expand") ? "true" : "false";
            var snapArg = "null";
            if (mode !== "global_edit" && state.docContext && state.docContext.hasSelection && state.lastPlanResp && state.lastPlanResp.snap_bbox) {
                var curSel = state.docContext.selectionBounds || null;
                var curKey = String(state.docContext.docWidth) + "x" + String(state.docContext.docHeight) + ":" + String(curSel ? curSel.join(",") : "full");
                if (state.lastPlanKey === curKey) {
                    snapArg = JSON.stringify(state.lastPlanResp.snap_bbox);
                }
            }
            var exportScript = "$.global.QwenHost.exportDualViewAssets(" +
                JSON.stringify(workDir) + "," +
                String(adv.paddingRatio) + "," +
                expandFlag + ",false," + snapArg + ")";

            evalHostJson(exportScript, function (expErr, expRes) {
                if (expErr || !expRes) {
                    setText("statusMessageFooter", "Preview failed");
                    showError(expErr ? expErr.message : "Failed to capture input preview.");
                    return;
                }
                state.lastExport = expRes;
                renderInputPreview(expRes);
                setText("statusMessageFooter", "Input preview captured");
            });
        });
    }

    function renderLightboxFrame() {
        var modal = el("lightboxModal");
        if (!modal || state.lightboxItems.length === 0) {
            return;
        }
        var total = state.lightboxItems.length;
        var idx = Math.max(0, Math.min(total - 1, state.lightboxIndex));
        state.lightboxIndex = idx;
        var item = state.lightboxItems[idx];

        setText("lightboxTitle", item.title || "Preview");
        setText("lightboxCounter", String(idx + 1) + " / " + String(total));
        el("lightboxImg").src = toFileUrl(item.path || "");

        var prevBtn = el("lightboxPrevBtn");
        var nextBtn = el("lightboxNextBtn");
        if (prevBtn) {
            prevBtn.disabled = (total <= 1);
        }
        if (nextBtn) {
            nextBtn.disabled = (total <= 1);
        }

        var applyBtn = el("lightboxApplyBtn");
        if (applyBtn) {
            if (state.lightboxIsDraft && state.activeSessionId) {
                removeClass(applyBtn, "hidden");
                applyBtn.disabled = !!state.running;
            } else {
                addClass(applyBtn, "hidden");
            }
        }

        var viewport = el("lightboxViewport");
        var zoomBtn = el("lightboxZoomBtn");
        if (state.lightboxIsDraft && state.lastDraftPreserveRgba) {
            addClass(viewport, "is-rgba");
        } else {
            removeClass(viewport, "is-rgba");
        }
        if (state.lightboxZoomed) {
            addClass(viewport, "zoomed");
            if (zoomBtn) {
                zoomBtn.textContent = "Fit View";
            }
        } else {
            removeClass(viewport, "zoomed");
            if (zoomBtn) {
                zoomBtn.textContent = "1:1 Zoom";
            }
        }

        if (state.lightboxIsDraft && item.draftIndex !== undefined) {
            selectDraftCard(item.draftIndex);
        }
    }

    function openLightbox(items, startIndex, isDraftMode) {
        if (!items || items.length === 0) {
            return;
        }
        state.lightboxItems = items;
        state.lightboxIndex = startIndex || 0;
        state.lightboxIsDraft = !!isDraftMode;
        state.lightboxZoomed = false;
        removeClass(el("lightboxModal"), "hidden");
        renderLightboxFrame();
    }

    function closeLightbox() {
        var modal = el("lightboxModal");
        if (modal) {
            addClass(modal, "hidden");
        }
        state.lightboxZoomed = false;
    }

    function navigateLightbox(delta) {
        var total = state.lightboxItems.length;
        if (total <= 1) {
            return;
        }
        state.lightboxIndex = (state.lightboxIndex + delta + total) % total;
        renderLightboxFrame();
    }

    function toggleLightboxZoom() {
        state.lightboxZoomed = !state.lightboxZoomed;
        renderLightboxFrame();
    }

    function writePreviewState(payloadObj) {
        var jsonText = "";
        try {
            jsonText = JSON.stringify(payloadObj || {});
        } catch (serErr) {
            return;
        }
        try {
            if (typeof global.localStorage !== "undefined") {
                global.localStorage.setItem("qwen_preview_state", jsonText);
            }
        } catch (lsErr) {
            /* Ignore storage quota errors. */
        }
        var req = (global.QwenConfigLoader && global.QwenConfigLoader.getNodeRequire)
            ? global.QwenConfigLoader.getNodeRequire()
            : null;
        if (req && state.config && state.config.ipcDir) {
            try {
                var fs = req("fs");
                var pathMod = req("path");
                if (!fs.existsSync(state.config.ipcDir)) {
                    fs.mkdirSync(state.config.ipcDir);
                }
                var outPath = pathMod.join(state.config.ipcDir, "preview_state.json");
                var tmpPath = outPath + ".tmp";
                fs.writeFileSync(tmpPath, jsonText, "utf8");
                fs.renameSync(tmpPath, outPath);
            } catch (fsErr) {
                /* Ignore file mirror failure; localStorage still holds state. */
            }
        }
    }

    function openFloatingOrLightbox(payloadObj, fallbackItems, startPos, isDraftMode) {
        writePreviewState(payloadObj);
        if (
            typeof global.__adobe_cep__ !== "undefined" &&
            state.cs &&
            typeof state.cs.requestOpenExtension === "function"
        ) {
            if (typeof global.CSEvent === "function" && typeof state.cs.dispatchEvent === "function") {
                var updEv = new global.CSEvent("com.qwen.image.preview.update", "APPLICATION");
                updEv.data = JSON.stringify({ updatedAt: (new Date()).getTime() });
                state.cs.dispatchEvent(updEv);
            }
            if (state.cs.requestOpenExtension("com.qwen.image.photoshop.preview", "")) {
                return;
            }
        }
        openLightbox(fallbackItems, startPos, isDraftMode);
    }

    function openDraftLightbox(draftIndex) {
        var richItems = [];
        var fallbackItems = [];
        var startPos = 0;
        var i;
        var cropBefore = (state.lastExport && state.lastExport.localCropPath) ? state.lastExport.localCropPath : "";
        var scaleBadge = "";
        if (state.lastDraftPlan && state.lastDraftPlan.crop_w && state.lastDraftPlan.draft_w) {
            var p = state.lastDraftPlan;
            var previewScale = Math.max(p.crop_w / p.draft_w, p.crop_h / p.draft_h);
            if (previewScale >= 1.8) {
                scaleBadge = "Draft " + String(p.draft_w) + "x" + String(p.draft_h) +
                    " (" + previewScale.toFixed(1) + "x preview \u2014 Final " +
                    String(p.final_w) + "x" + String(p.final_h) + ")";
            }
        }
        for (i = 0; i < state.draftCandidates.length; i++) {
            var c = state.draftCandidates[i];
            var cropP = c.preview_path || c.image_path || c.path || c.url || "";
            var ctxP = c.context_preview_path || "";
            if (!cropP && !ctxP) {
                continue;
            }
            if (i === draftIndex) {
                startPos = richItems.length;
            }
            var titleStr = "Result " + String(i + 1) + "  (Seed " + String(c.seed) + ")";
            richItems.push({
                title: titleStr,
                shortLabel: "Result " + String(i + 1),
                contextPath: ctxP,
                cropPath: cropP,
                beforePath: state.contextBeforePath || "",
                cropBeforePath: cropBefore,
                maskRect: state.contextMaskRect || null,
                scaleBadge: scaleBadge,
                draftIndex: i,
                seed: c.seed
            });
            fallbackItems.push({
                title: titleStr,
                path: ctxP || cropP,
                draftIndex: i
            });
        }
        var payloadObj = {
            items: richItems,
            activeIndex: startPos,
            isDraft: true,
            isRgba: !!state.lastDraftPreserveRgba,
            sessionId: state.activeSessionId || "",
            canApply: !!state.activeSessionId
        };
        openFloatingOrLightbox(payloadObj, fallbackItems, startPos, true);
    }

    function openInputPreviewLightbox(whichKey) {
        if (!state.lastExport) {
            return;
        }
        var exp = state.lastExport;
        var richItems = [];
        var fallbackItems = [];
        var startPos = 0;
        if (exp.contextPreviewPath) {
            richItems.push({
                title: "Wide Context Preview",
                shortLabel: "Context",
                contextPath: exp.contextPreviewPath,
                cropPath: exp.contextPreviewPath
            });
            fallbackItems.push({ title: "Wide Context Preview", path: exp.contextPreviewPath });
        }
        if (exp.localCropPath) {
            if (whichKey === "crop") { startPos = richItems.length; }
            var cropTitle = "Local Crop (" + String(exp.cropWidth) + "x" + String(exp.cropHeight) + ")";
            richItems.push({ title: cropTitle, shortLabel: "Crop", cropPath: exp.localCropPath });
            fallbackItems.push({ title: cropTitle, path: exp.localCropPath });
        }
        if (exp.localMaskPath) {
            if (whichKey === "mask") { startPos = richItems.length; }
            richItems.push({ title: "Selection Mask (White = Edit)", shortLabel: "Mask", cropPath: exp.localMaskPath });
            fallbackItems.push({ title: "Selection Mask (White = Edit)", path: exp.localMaskPath });
        }
        if (exp.globalOverviewPath && !exp.skipGlobalOverview) {
            if (whichKey === "overview") { startPos = richItems.length; }
            richItems.push({ title: "Full Canvas Overview", shortLabel: "Overview", cropPath: exp.globalOverviewPath });
            fallbackItems.push({ title: "Full Canvas Overview", path: exp.globalOverviewPath });
        }
        var payloadObj = {
            items: richItems,
            activeIndex: startPos,
            isDraft: false,
            isRgba: false,
            sessionId: "",
            canApply: false
        };
        openFloatingOrLightbox(payloadObj, fallbackItems, startPos, false);
    }

    function handleGenerateDrafts() {
        if (state.running) {
            state.ipc.cancelJob(state.activeJobId, function () {
                stopProgressPolling();
                setRunning(false);
                hideProgress();
                showError("Generation cancelled.");
            });
            return;
        }

        if (!state.online) {
            connectToBackend(true, function (ok) {
                if (ok) {
                    handleGenerateDrafts();
                } else {
                    showError("Backend offline. Click Connect or start scripts/start_backend.bat (or Docker).");
                }
            });
            return;
        }

        var prompt = el("promptInput").value.replace(/^\s+|\s+$/g, "");
        if (state.activeTab === "asset") {
            if (!prompt) {
                showError("Please describe the icon, sticker, or asset to generate.");
                return;
            }
            showError("");
            setRunning(true);
            var assetAdv = collectAdvancedOptions();
            var assetTier = el("assetTierSelect").value || "1K";
            var assetAspect = el("assetAspectSelect").value || "1:1";
            var bucketMap = ASSET_BUCKETS[assetTier] || ASSET_BUCKETS["1K"];
            var dims = bucketMap[assetAspect] || [1024, 1024];
            var assetPreserveRgba = !!el("assetRgbaToggle").checked;
            var assetStyleSuffix = ASSET_STYLE_PROMPTS[state.assetStyle] || "";
            var assetPrompt = assetStyleSuffix ? (prompt + ", " + assetStyleSuffix) : prompt;

            var assetRefPaths = [];
            var ai;
            for (ai = 0; ai < state.assetRefs.length; ai++) {
                assetRefPaths.push(state.assetRefs[ai].path);
            }

            var assetJobId = global.QwenGenerateId ? global.QwenGenerateId("asset") : ("asset_" + String((new Date()).getTime()));
            state.activeJobId = assetJobId;
            state.lastDraftWasAsset = true;
            state.lastDraftPreserveRgba = assetPreserveRgba;
            var assetShort = prompt.length > 24 ? (prompt.slice(0, 24) + "...") : prompt;
            state.activeGroupName = "[Qwen Asset] " + assetShort;

            var assetPayload = {
                job_id: assetJobId,
                mode: "create_asset",
                prompt: assetPrompt,
                doc_w: dims[0],
                doc_h: dims[1],
                width: dims[0],
                height: dims[1],
                padding_ratio: 0.0,
                ref_image_paths: assetRefPaths,
                ref_specs: buildRefSpecsPayload(state.assetRefs),
                preserve_rgba: assetPreserveRgba,
                model_preset: assetAdv.modelPreset,
                upscaler_preset: assetAdv.upscalerPreset,
                hardware_profile: assetAdv.hardwareProfile,
                render_tier: assetAdv.renderTier,
                draft_steps: assetAdv.draftSteps,
                final_steps: assetAdv.finalSteps,
                draft_tier: assetAdv.draftTier,
                native_prompt_boost: assetAdv.nativePromptBoost,
                cfg_scale: assetAdv.tuning.cfgScale,
                sampler: assetAdv.tuning.sampler,
                global_edit_strength: assetAdv.tuning.globalEditStrength,
                inpaint_strength: assetAdv.tuning.inpaintStrength,
                seed: assetAdv.seedLocked ? assetAdv.seed : -1
            };

            setProgressStage("Encode", 20, "Generating 3 asset drafts (" + String(dims[0]) + "x" + String(dims[1]) + " target)...");
            startJobProgressPolling(assetJobId);

            state.ipc.generateDrafts(assetPayload, {
                jobId: assetJobId,
                onProgress: function (prog) {
                    if (prog) {
                        setProgressStage(prog.stage || "Diffusion", prog.progress || 50, prog.message || "Generating asset drafts...");
                    }
                }
            }, function (apiErr, res) {
                stopProgressPolling();
                setRunning(false);
                if (apiErr || !res) {
                    hideProgress();
                    showError(apiErr ? apiErr.message : "Asset draft generation failed.");
                    return;
                }
                setProgressStage("Decode", 100, "3 asset drafts ready");
                state.contextBeforePath = "";
                state.contextMaskRect = null;
                state.lastDraftPlan = res.plan || null;
                var assetSessionId = res.session_id || assetJobId;
                state.activeGroupName = "[Qwen Asset] " + assetShort + " [" + String(assetSessionId).slice(0, 4) + "]";
                state.variationCount = 0;
                state.variationIndex = 0;
                updateVariationsUi();
                var cands = res.candidates || res.drafts || [];
                showDraftCandidates(assetSessionId, cands);
                autoSaveDraftsToHistory(cands, {
                    tab: "asset",
                    mode: "create_asset",
                    prompt: prompt,
                    preserve_rgba: assetPreserveRgba,
                    session_id: assetSessionId,
                    group_name: state.activeGroupName,
                    doc_w: dims[0],
                    doc_h: dims[1],
                    bbox: null,
                    selection_bbox: null,
                    adv: assetAdv
                });
                setTimeout(hideProgress, 900);
            });
            return;
        }

        var currentMode = getActiveMode();
        if (!prompt && currentMode === "text_to_image") {
            showError("Please enter a prompt for Text-to-Image mode.");
            return;
        }

        showError("");
        setRunning(true);
        state.lastDraftWasAsset = false;
        state.lastDraftPreserveRgba = (currentMode === "generative_expand") ? false : !!el("rgbaToggle").checked;
        setProgressStage("Export", 10, "Auto-capturing mask & full canvas...");

        var adv = collectAdvancedOptions();
        var styledPrompt = prompt;

        /* Always refresh live Photoshop context so Selection / Layer Mask is captured automatically. */
        refreshDocumentContext(function () {
            var mode = getActiveMode();
            var workDir = makeJobWorkDir("draft");
            var expandFlag = (mode === "generative_expand") ? "true" : "false";
            var snapArgDraft = "null";
            if (mode !== "global_edit" && state.docContext && state.docContext.hasSelection && state.lastPlanResp && state.lastPlanResp.snap_bbox) {
                var curSelDraft = state.docContext.selectionBounds || null;
                var curKeyDraft = String(state.docContext.docWidth) + "x" + String(state.docContext.docHeight) + ":" + String(curSelDraft ? curSelDraft.join(",") : "full");
                if (state.lastPlanKey === curKeyDraft) {
                    snapArgDraft = JSON.stringify(state.lastPlanResp.snap_bbox);
                }
            }
            var exportScript = "$.global.QwenHost.exportDualViewAssets(" +
                JSON.stringify(workDir) + "," +
                String(adv.paddingRatio) + "," +
                expandFlag + ",true," + snapArgDraft + ")";

            evalHostJson(exportScript, function (expErr, expRes) {
                if (expErr || !expRes) {
                    setRunning(false);
                    hideProgress();
                    showError(expErr ? expErr.message : "Failed to export document assets.");
                    return;
                }
                state.lastExport = expRes;
                state.activeGroupName = sanitizeGroupName(prompt || "Remove");
                if (!hasClass(el("inputPreviewSection"), "hidden")) {
                    renderInputPreview(expRes);
                }

                var refPaths = [];
                var i;
                for (i = 0; i < state.refs.length; i++) {
                    refPaths.push(state.refs[i].path);
                }

                var jobId = global.QwenGenerateId ? global.QwenGenerateId("draft") : ("draft_" + String((new Date()).getTime()));
                state.activeJobId = jobId;

                var preserveRgba = (mode === "generative_expand") ? false : state.rgbaUserOverride;
                var payload = {
                    job_id: jobId,
                    mode: mode,
                    prompt: styledPrompt,
                    local_crop_path: expRes.localCropPath,
                    local_mask_path: expRes.localMaskPath,
                    global_overview_path: expRes.globalOverviewPath || null,
                    context_preview_path: expRes.contextPreviewPath || null,
                    context_bbox: expRes.contextBbox || null,
                    skip_global_overview: !!expRes.skipGlobalOverview,
                    ref_image_paths: refPaths,
                    ref_specs: buildRefSpecsPayload(state.refs),
                    bbox: expRes.bbox,
                    selection_bbox: expRes.selectionBounds || null,
                    doc_w: expRes.docWidth,
                    doc_h: expRes.docHeight,
                    crop_w: expRes.cropWidth,
                    crop_h: expRes.cropHeight,
                    preserve_rgba: preserveRgba,
                    model_preset: adv.modelPreset,
                    upscaler_preset: adv.upscalerPreset,
                    hardware_profile: adv.hardwareProfile,
                    render_tier: adv.renderTier,
                    draft_steps: adv.draftSteps,
                    final_steps: adv.finalSteps,
                    native_prompt_boost: adv.nativePromptBoost,
                    mask_context_mode: adv.maskContextMode,
                    draft_tier: adv.draftTier,
                    mask_expand_px: adv.maskExpandPx,
                    smooth_edge: adv.smoothEdge,
                    padding_ratio: adv.paddingRatio,
                    cfg_scale: adv.tuning.cfgScale,
                    sampler: adv.tuning.sampler,
                    global_edit_strength: adv.tuning.globalEditStrength,
                    inpaint_strength: adv.tuning.inpaintStrength,
                    seed: adv.seedLocked ? adv.seed : -1
                };

                setProgressStage("Encode", 25, "Encoding prompt, mask & overview...");
                startJobProgressPolling(jobId);

                state.ipc.generateDrafts(payload, {
                    jobId: jobId,
                    onProgress: function (prog) {
                        if (prog) {
                            setProgressStage(prog.stage || "Diffusion", prog.progress || 50, prog.message || "Generating drafts...");
                        }
                    }
                }, function (apiErr, res) {
                    stopProgressPolling();
                    setRunning(false);
                    if (apiErr || !res) {
                        hideProgress();
                        showError(apiErr ? apiErr.message : "Draft generation failed.");
                        return;
                    }
                    setProgressStage("Decode", 100, "3 draft candidates ready");
                    state.lastDraftPreserveRgba = !!res.preserve_rgba;
                    state.contextBeforePath = res.context_before_path || "";
                    state.contextMaskRect = res.context_mask_rect || null;
                    var sessionId = res.session_id || jobId;
                    state.activeGroupName = sanitizeGroupName(prompt || "Remove") + " [" + String(sessionId).slice(0, 4) + "]";
                    state.variationCount = 0;
                    state.variationIndex = 0;
                    updateVariationsUi();
                    if (res.plan) {
                        state.lastDraftPlan = res.plan;
                        var b = expRes.selectionBounds || expRes.bbox;
                        renderResolutionPlanText(res.plan, b[2] - b[0], b[3] - b[1]);
                    } else {
                        state.lastDraftPlan = null;
                    }
                    var candidates = res.candidates || res.drafts || [];
                    showDraftCandidates(sessionId, candidates);
                    autoSaveDraftsToHistory(candidates, {
                        tab: "edit",
                        mode: mode,
                        prompt: prompt,
                        preserve_rgba: !!res.preserve_rgba,
                        session_id: sessionId,
                        group_name: state.activeGroupName,
                        doc_w: expRes.docWidth,
                        doc_h: expRes.docHeight,
                        bbox: expRes.bbox || null,
                        selection_bbox: expRes.selectionBounds || null,
                        adv: adv
                    });
                    setTimeout(hideProgress, 900);
                });
            });
        });
    }

    function executeFinalRender(chosenSeed) {
        if (state.running) {
            return;
        }
        if (!state.activeSessionId) {
            showError("Generate drafts first before rendering Final HQ.");
            return;
        }
        if (!state.online) {
            showError("Backend is offline.");
            return;
        }

        showError("");
        setRunning(true);
        setProgressStage("Diffusion", 30, "Rendering Final HQ (seed " + String(chosenSeed) + ")...");

        var adv = collectAdvancedOptions();
        var jobId = global.QwenGenerateId ? global.QwenGenerateId("final") : ("final_" + String((new Date()).getTime()));
        state.activeJobId = jobId;

        var payload = {
            job_id: jobId,
            session_id: state.activeSessionId,
            seed: Number(chosenSeed),
            strict_layout_lock: adv.strictLayoutLock,
            lock_original_alpha: adv.lockOriginalAlpha,
            edge_blend: adv.edgeBlend,
            feather_px: adv.featherPx,
            mask_expand_px: adv.maskExpandPx,
            smooth_edge: adv.smoothEdge,
            mask_context_mode: adv.maskContextMode,
            tiled_refine: adv.tiledRefine,
            grain_match: adv.grainMatch,
            final_steps: adv.finalSteps,
            native_prompt_boost: adv.nativePromptBoost,
            upscaler_preset: adv.upscalerPreset,
            hardware_profile: adv.hardwareProfile,
            render_tier: adv.renderTier,
            cfg_scale: adv.tuning.cfgScale,
            sampler: adv.tuning.sampler,
            global_edit_strength: adv.tuning.globalEditStrength,
            inpaint_strength: adv.tuning.inpaintStrength,
            layout_lock_strength: adv.tuning.layoutLockStrength,
            tiled_refine_strength: adv.tuning.tiledRefineStrength,
            color_match_strength: adv.tuning.colorMatchStrength,
            grain_strength: adv.tuning.grainStrength
        };

        startJobProgressPolling(jobId);

        state.ipc.renderFinal(payload, {
            jobId: jobId,
            onProgress: function (prog) {
                if (prog) {
                    setProgressStage(prog.stage || "Diffusion", prog.progress || 65, prog.message || "Rendering final...");
                }
            }
        }, function (apiErr, res) {
            stopProgressPolling();
            if (apiErr || !res) {
                setRunning(false);
                hideProgress();
                showError(apiErr ? apiErr.message : "Final render failed.");
                return;
            }
            var finalPath = resolveHostFilePath(res.output_path || res.final_path || res.png_path || "");
            var bbox = res.anchor_bbox || res.bbox || (state.lastExport ? state.lastExport.bbox : [0, 0, 0, 0]);
            var nextVarNum = state.variationCount + 1;
            var varLabel = "Var " + String(nextVarNum) + " (s" + String(chosenSeed) + ")";

            setProgressStage("Import", 92, state.lastDraftWasAsset ? "Inserting centered RGBA asset..." : "Inserting RGBA layer into Photoshop...");

            var importCall;
            if (state.lastDraftWasAsset) {
                importCall = "$.global.QwenHost.importTransparentAsset(" +
                    JSON.stringify(finalPath) + "," +
                    JSON.stringify(state.activeGroupName || "[Qwen Asset] Result") + "," +
                    JSON.stringify(varLabel) + ")";
            } else {
                var maskExpandOut = Number(res.mask_expand_px || 0);
                importCall = "$.global.QwenHost.importFinalResult(" +
                    JSON.stringify(finalPath) + "," +
                    JSON.stringify(JSON.stringify(bbox)) + "," +
                    JSON.stringify(state.activeGroupName || "[Qwen AI] Result") + "," +
                    JSON.stringify(varLabel) + "," +
                    String(maskExpandOut) + ")";
            }

            evalHostJson(importCall, function (impErr, impRes) {
                setRunning(false);
                if (impErr || !impRes) {
                    hideProgress();
                    showError(impErr ? impErr.message : "Failed to import result into Photoshop.");
                    return;
                }
                setProgressStage("Import", 100, "Inserted " + varLabel);
                state.activeGroupName = impRes.groupName || state.activeGroupName;
                state.variationCount = impRes.totalVariations || nextVarNum;
                state.variationIndex = impRes.activeIndex !== undefined ? impRes.activeIndex : (state.variationCount - 1);
                updateVariationsUi();
                autoSaveFinalToHistory({
                    tab: state.lastDraftWasAsset ? "asset" : "edit",
                    mode: state.lastDraftWasAsset ? "create_asset" : getActiveMode(),
                    prompt: el("promptInput") ? el("promptInput").value.replace(/^\s+|\s+$/g, "") : "",
                    seed: chosenSeed,
                    preserve_rgba: !!state.lastDraftPreserveRgba,
                    source_path: finalPath,
                    session_id: state.activeSessionId,
                    group_name: state.activeGroupName,
                    var_label: varLabel,
                    bbox: bbox || null,
                    selection_bbox: (state.lastExport && state.lastExport.selectionBounds) ? state.lastExport.selectionBounds : null,
                    doc_w: (state.lastExport && state.lastExport.docWidth) ? state.lastExport.docWidth : 0,
                    doc_h: (state.lastExport && state.lastExport.docHeight) ? state.lastExport.docHeight : 0,
                    adv: adv
                });
                setTimeout(hideProgress, 1000);
            });
        });
    }

    function handleRenderFinalClick() {
        if (state.selectedDraftIndex < 0 || state.selectedDraftIndex >= state.draftCandidates.length) {
            showError("Select one draft candidate first.");
            return;
        }
        var picked = state.draftCandidates[state.selectedDraftIndex];
        executeFinalRender(picked.seed);
    }

    function handleRenderAnotherSeed() {
        var newSeed = Math.floor(Math.random() * 2147483646) + 1;
        executeFinalRender(newSeed);
    }

    function switchVariationByDelta(delta) {
        if (!state.activeGroupName || state.variationCount <= 0) {
            return;
        }
        var target = (state.variationIndex + delta + state.variationCount) % state.variationCount;
        var call = "$.global.QwenHost.switchVariation(" +
            JSON.stringify(state.activeGroupName) + "," +
            String(target) + ")";
        evalHostJson(call, function (err, res) {
            if (err || !res) {
                showError(err ? err.message : "Could not switch variation.");
                return;
            }
            state.variationIndex = res.activeIndex;
            state.variationCount = res.totalVariations;
            updateVariationsUi();
        });
    }

    function toggleAccordion(drawerId, btnId, chevronId) {
        var drawer = el(drawerId);
        var btn = el(btnId);
        var chev = el(chevronId);
        var isHidden = hasClass(drawer, "hidden");
        if (isHidden) {
            removeClass(drawer, "hidden");
            btn.setAttribute("aria-expanded", "true");
            chev.innerHTML = "&#9662;";
        } else {
            addClass(drawer, "hidden");
            btn.setAttribute("aria-expanded", "false");
            chev.innerHTML = "&#9656;";
        }
    }

    function toggleQualityDrawer() {
        toggleAccordion("qualityDrawer", "qualityToggleBtn", "qualityChevron");
    }

    function toggleTuningDrawer() {
        toggleAccordion("tuningDrawer", "tuningToggleBtn", "tuningChevron");
    }

    function toggleAdvancedDrawer() {
        toggleAccordion("advancedDrawer", "advancedToggleBtn", "advancedChevron");
    }

    function toggleHistoryDrawer() {
        toggleAccordion("historyAccordionBody", "historyAccordionBtn", "historyChevron");
    }

    function getHistorySelectedEntry() {
        var i;
        for (i = 0; i < state.historyEntries.length; i++) {
            if (state.historyEntries[i] && state.historyEntries[i].id === state.selectedHistoryId) {
                return state.historyEntries[i];
            }
        }
        return null;
    }

    function getFilteredHistoryEntries() {
        var out = [];
        var i;
        for (i = 0; i < state.historyEntries.length; i++) {
            var item = state.historyEntries[i];
            if (!item) {
                continue;
            }
            if (state.historyFilter === "final" && item.kind !== "final") {
                continue;
            }
            if (state.historyFilter === "draft" && item.kind === "final") {
                continue;
            }
            out.push(item);
        }
        return out;
    }

    function resetHistoryClearConfirm() {
        if (state.historyClearTimer) {
            clearTimeout(state.historyClearTimer);
            state.historyClearTimer = null;
        }
        state.historyClearArmed = false;
        var clearBtn = el("historyClearBtn");
        if (clearBtn) {
            clearBtn.textContent = "Clear";
            removeClass(clearBtn, "btn-danger");
            addClass(clearBtn, "btn-ghost");
        }
    }

    function countPinnedHistory() {
        var count = 0;
        var i;
        for (i = 0; i < state.historyEntries.length; i++) {
            if (state.historyEntries[i] && state.historyEntries[i].pinned) {
                count += 1;
            }
        }
        return count;
    }

    function updateHistoryFilterButtons() {
        var allBtn = el("historyFilterAll");
        var finBtn = el("historyFilterFinals");
        var drfBtn = el("historyFilterDrafts");
        removeClass(allBtn, "active");
        removeClass(finBtn, "active");
        removeClass(drfBtn, "active");
        if (state.historyFilter === "final") {
            addClass(finBtn, "active");
        } else if (state.historyFilter === "draft") {
            addClass(drfBtn, "active");
        } else {
            addClass(allBtn, "active");
        }
    }

    function renderHistoryActionBar() {
        var bar = el("historyActionBar");
        var meta = el("historySelectedMeta");
        var selBtn = el("historyRestoreSelBtn");
        if (!bar || !meta) {
            return;
        }
        var entry = getHistorySelectedEntry();
        if (!entry) {
            addClass(bar, "hidden");
            meta.textContent = "";
            return;
        }
        removeClass(bar, "hidden");
        var kindTxt = (entry.kind === "final") ? "HQ" : "Draft";
        var promptTxt = String(entry.prompt || "").replace(/[\r\n\t]+/g, " ").replace(/^\s+|\s+$/g, "");
        if (promptTxt.length > 36) {
            promptTxt = promptTxt.slice(0, 36) + "\u2026";
        }
        meta.textContent = kindTxt + " \u2022 s" + String(entry.seed) + (promptTxt ? (" \u2022 " + promptTxt) : "");
        meta.title = String(entry.prompt || "");
        if (selBtn) {
            var hasSelBbox = !!(entry.selection_bbox && entry.selection_bbox.length === 4);
            selBtn.disabled = !hasSelBbox;
        }
    }

    function renderHistoryUi() {
        var total = state.historyEntries.length;
        var pinned = countPinnedHistory();
        var pillText = String(total) + " saved" + (pinned > 0 ? (" (" + String(pinned) + "\u2605)") : "");
        setText("historySummaryPill", pillText);
        updateHistoryFilterButtons();

        var clearBtn = el("historyClearBtn");
        if (clearBtn) {
            clearBtn.disabled = (total === 0);
        }

        var empty = el("historyEmptyState");
        var grid = el("historyGrid");
        if (!empty || !grid) {
            return;
        }

        var items = getFilteredHistoryEntries();
        grid.innerHTML = "";

        if (items.length === 0) {
            addClass(grid, "hidden");
            removeClass(empty, "hidden");
            empty.textContent = (total === 0)
                ? "No renders saved for this document yet."
                : "No entries match this filter.";
            renderHistoryActionBar();
            return;
        }

        addClass(empty, "hidden");
        removeClass(grid, "hidden");

        var i;
        for (i = 0; i < items.length; i++) {
            (function (entry) {
                var card = document.createElement("div");
                card.className = "history-card";

                var inner = document.createElement("div");
                inner.className = "history-card-inner" + (entry.id === state.selectedHistoryId ? " selected" : "");
                var tipParts = [(entry.kind === "final" ? "HQ" : "Draft") + " Seed " + String(entry.seed)];
                if (entry.mode) {
                    tipParts.push(String(entry.mode));
                }
                if (entry.prompt) {
                    tipParts.push(String(entry.prompt));
                }
                inner.title = tipParts.join(" — ");

                var thumbWrap = document.createElement("div");
                thumbWrap.className = "history-thumb-wrap" + (entry.preserve_rgba ? " is-rgba" : "");

                var img = document.createElement("img");
                img.className = "history-thumb";
                img.alt = (entry.kind === "final" ? "HQ " : "Draft ") + "Seed " + String(entry.seed);
                if (global.QwenProjectMemory && entry.thumbFile && state.activeProjectId) {
                    var thumbAbs = global.QwenProjectMemory.getThumbAbsPath(state.activeProjectId, entry.thumbFile);
                    img.src = thumbAbs ? toFileUrl(thumbAbs) : "";
                }

                var kindBadge = document.createElement("span");
                kindBadge.className = "history-kind-badge " + (entry.kind === "final" ? "is-final" : "is-draft");
                kindBadge.textContent = (entry.kind === "final") ? "HQ" : "Draft";

                var actWrap = document.createElement("div");
                actWrap.className = "history-card-actions";

                var pinBtn = document.createElement("button");
                pinBtn.type = "button";
                pinBtn.className = "history-icon-btn history-pin-btn" + (entry.pinned ? " is-pinned" : "");
                pinBtn.textContent = "\u2605";
                pinBtn.title = entry.pinned ? "Unpin entry" : "Pin entry (protect from eviction)";
                pinBtn.onclick = function (ev) {
                    if (ev && ev.stopPropagation) {
                        ev.stopPropagation();
                    }
                    handleHistoryTogglePin(entry.id);
                };

                var delBtn = document.createElement("button");
                delBtn.type = "button";
                delBtn.className = "history-icon-btn history-del-btn";
                delBtn.textContent = "\u00d7";
                delBtn.title = "Delete entry";
                delBtn.onclick = function (ev) {
                    if (ev && ev.stopPropagation) {
                        ev.stopPropagation();
                    }
                    handleHistoryDelete(entry.id);
                };

                actWrap.appendChild(pinBtn);
                actWrap.appendChild(delBtn);

                var seedBadge = document.createElement("span");
                seedBadge.className = "history-seed-badge";
                seedBadge.textContent = "s" + String(entry.seed);

                thumbWrap.appendChild(img);
                thumbWrap.appendChild(kindBadge);
                thumbWrap.appendChild(actWrap);
                thumbWrap.appendChild(seedBadge);
                inner.appendChild(thumbWrap);
                card.appendChild(inner);

                inner.onclick = function () {
                    state.selectedHistoryId = entry.id;
                    restoreHistorySettings(entry);
                    renderHistoryUi();
                };

                grid.appendChild(card);
            })(items[i]);
        }

        renderHistoryActionBar();
    }

    function setSelectValueIfExists(selectId, value) {
        var sel = el(selectId);
        if (!sel || value === undefined || value === null || value === "") {
            return;
        }
        var target = String(value);
        var i;
        for (i = 0; i < sel.options.length; i++) {
            if (sel.options[i].value === target) {
                sel.value = target;
                return;
            }
        }
    }

    function restoreHistorySettings(entry) {
        if (!entry) {
            return;
        }
        var targetTab = (entry.tab === "asset" || entry.mode === "create_asset") ? "asset" : "edit";
        switchTab(targetTab);

        if (el("promptInput")) {
            el("promptInput").value = (entry.prompt !== undefined && entry.prompt !== null) ? String(entry.prompt) : "";
        }
        if (entry.mode && entry.mode !== "create_asset") {
            setSelectValueIfExists("modeSelect", entry.mode);
        }
        setSelectValueIfExists("modelPresetSelect", entry.model_preset);
        setSelectValueIfExists("upscalerPresetSelect", entry.upscaler_preset);
        setSelectValueIfExists("hardwareProfileSelect", entry.hardware_profile);
        setSelectValueIfExists("renderTierSelect", entry.render_tier);
        setSelectValueIfExists("draftTierSelect", entry.draft_tier);
        setSelectValueIfExists("maskContextSelect", entry.mask_context_mode);
        setSelectValueIfExists("edgeBlendSelect", entry.edge_blend);
        if (el("draftFinalModeSelect")) {
            el("draftFinalModeSelect").value = entry.strict_layout_lock ? "strict_layout_lock" : "seed_rerender";
        }
        if (el("draftStepsInput") && entry.draft_steps !== undefined) {
            el("draftStepsInput").value = String(entry.draft_steps);
        }
        if (el("finalStepsInput") && entry.final_steps !== undefined) {
            el("finalStepsInput").value = String(entry.final_steps);
        }
        if (el("contextPaddingInput") && entry.padding_ratio !== undefined) {
            el("contextPaddingInput").value = String(Math.round(Number(entry.padding_ratio) * 100));
        }
        if (el("maskFeatherInput") && entry.feather_px !== undefined) {
            el("maskFeatherInput").value = String(entry.feather_px);
        }
        if (el("maskExpandInput") && entry.mask_expand_px !== undefined) {
            el("maskExpandInput").value = String(entry.mask_expand_px);
        }
        if (el("smoothEdgeToggle") && entry.smooth_edge !== undefined) {
            el("smoothEdgeToggle").checked = !!entry.smooth_edge;
        }
        if (el("tiledRefineToggle") && entry.tiled_refine !== undefined) {
            el("tiledRefineToggle").checked = !!entry.tiled_refine;
        }
        if (el("grainMatchToggle") && entry.grain_match !== undefined) {
            el("grainMatchToggle").checked = !!entry.grain_match;
        }
        if (el("lockAlphaToggle") && entry.lock_original_alpha !== undefined) {
            el("lockAlphaToggle").checked = !!entry.lock_original_alpha;
        }
        if (el("nativePromptToggle") && entry.native_prompt_boost !== undefined) {
            el("nativePromptToggle").checked = !!entry.native_prompt_boost;
        }

        if (targetTab === "asset") {
            if (entry.asset_style !== undefined) {
                state.assetStyle = "none";
                if (entry.asset_style && entry.asset_style !== "none") {
                    selectAssetStyleChip(entry.asset_style);
                } else {
                    var ak;
                    for (ak in ASSET_CHIP_IDS) {
                        if (ASSET_CHIP_IDS.hasOwnProperty(ak)) {
                            removeClass(el(ASSET_CHIP_IDS[ak]), "active");
                        }
                    }
                }
            }
            setSelectValueIfExists("assetTierSelect", entry.asset_tier);
            setSelectValueIfExists("assetAspectSelect", entry.asset_aspect);
            if (el("assetRgbaToggle") && entry.preserve_rgba !== undefined) {
                el("assetRgbaToggle").checked = !!entry.preserve_rgba;
            }
        } else {
            if (entry.preserve_rgba !== undefined) {
                state.rgbaUserOverride = !!entry.preserve_rgba;
                if (el("rgbaToggle")) {
                    el("rgbaToggle").checked = !!entry.preserve_rgba;
                }
            }
        }

        if (entry.tuning && typeof entry.tuning === "object") {
            applyTuningState({
                enabled: !!entry.tuning.enabled,
                cfgScale: (entry.tuning.cfgScale !== undefined && entry.tuning.cfgScale !== null) ? Number(entry.tuning.cfgScale) : DEFAULT_TUNING.cfgScale,
                globalEditStrength: (entry.tuning.globalEditStrength !== undefined) ? Number(entry.tuning.globalEditStrength) : DEFAULT_TUNING.globalEditStrength,
                inpaintStrength: (entry.tuning.inpaintStrength !== undefined) ? Number(entry.tuning.inpaintStrength) : DEFAULT_TUNING.inpaintStrength,
                layoutLockStrength: (entry.tuning.layoutLockStrength !== undefined) ? Number(entry.tuning.layoutLockStrength) : DEFAULT_TUNING.layoutLockStrength,
                tiledRefineStrength: (entry.tuning.tiledRefineStrength !== undefined) ? Number(entry.tuning.tiledRefineStrength) : DEFAULT_TUNING.tiledRefineStrength,
                colorMatchStrength: (entry.tuning.colorMatchStrength !== undefined) ? Number(entry.tuning.colorMatchStrength) : DEFAULT_TUNING.colorMatchStrength,
                grainStrength: (entry.tuning.grainStrength !== undefined) ? Number(entry.tuning.grainStrength) : DEFAULT_TUNING.grainStrength,
                sampler: entry.tuning.sampler || DEFAULT_TUNING.sampler
            });
            persistTuningState();
        }

        if (entry.seed !== undefined && entry.seed !== null) {
            if (el("seedInput")) {
                el("seedInput").value = String(entry.seed);
            }
            if (el("seedLockToggle")) {
                el("seedLockToggle").checked = true;
            }
        }

        if (entry.ref_specs && Object.prototype.toString.call(entry.ref_specs) === "[object Array]") {
            var restoredRefs = [];
            var rIdx;
            for (rIdx = 0; rIdx < entry.ref_specs.length && restoredRefs.length < MAX_REFS; rIdx++) {
                var spec = entry.ref_specs[rIdx];
                if (!spec || !spec.path) {
                    continue;
                }
                if (
                    global.QwenProjectMemory &&
                    typeof global.QwenProjectMemory.fileExists === "function" &&
                    !global.QwenProjectMemory.fileExists(spec.path)
                ) {
                    continue;
                }
                restoredRefs.push(normalizeRefItem(spec, "Ref " + String(restoredRefs.length + 1)));
            }
            if (targetTab === "asset") {
                state.assetRefs = restoredRefs;
                renderAssetRefTray();
            } else {
                state.refs = restoredRefs;
                renderRefTray();
            }
        }

        syncCleanBgButton();
        syncModeAndRgbaUi();
        updateSectionSummaries();
        setText("statusMessageFooter", "Restored seed " + String(entry.seed));
    }

    function buildHistoryEntryData(kind, meta) {
        var adv = meta.adv || collectAdvancedOptions();
        var liveTuning = readLiveTuningState();
        var tabName = meta.tab || state.activeTab;
        var activeRefList = (tabName === "asset") ? state.assetRefs : state.refs;
        var savedRefSpecs = [];
        var ri;
        for (ri = 0; ri < activeRefList.length; ri++) {
            if (activeRefList[ri] && activeRefList[ri].path) {
                savedRefSpecs.push({
                    name: activeRefList[ri].name || "",
                    path: activeRefList[ri].path,
                    role: normalizeRefRole(activeRefList[ri].role)
                });
            }
        }
        return {
            kind: (kind === "final") ? "final" : "draft",
            tab: tabName,
            mode: meta.mode || getActiveMode(),
            prompt: String(meta.prompt || ""),
            seed: Number(meta.seed),
            model_preset: adv.modelPreset,
            upscaler_preset: adv.upscalerPreset,
            hardware_profile: adv.hardwareProfile,
            render_tier: adv.renderTier,
            draft_tier: adv.draftTier,
            draft_steps: adv.draftSteps,
            final_steps: adv.finalSteps,
            padding_ratio: adv.paddingRatio,
            feather_px: adv.featherPx,
            mask_expand_px: adv.maskExpandPx,
            smooth_edge: !!adv.smoothEdge,
            mask_context_mode: adv.maskContextMode,
            tiled_refine: !!adv.tiledRefine,
            edge_blend: adv.edgeBlend,
            grain_match: !!adv.grainMatch,
            lock_original_alpha: !!adv.lockOriginalAlpha,
            native_prompt_boost: !!adv.nativePromptBoost,
            strict_layout_lock: !!adv.strictLayoutLock,
            preserve_rgba: !!meta.preserve_rgba,
            asset_style: state.assetStyle || "none",
            asset_tier: el("assetTierSelect") ? el("assetTierSelect").value : "1K",
            asset_aspect: el("assetAspectSelect") ? el("assetAspectSelect").value : "1:1",
            ref_specs: savedRefSpecs,
            tuning: liveTuning,
            bbox: meta.bbox || null,
            selection_bbox: meta.selection_bbox || null,
            doc_w: meta.doc_w || 0,
            doc_h: meta.doc_h || 0,
            source_path: meta.source_path || "",
            context_preview_path: meta.context_preview_path || "",
            session_id: meta.session_id || "",
            group_name: meta.group_name || "",
            var_label: meta.var_label || "",
            pinned: false
        };
    }

    function maybeStampXmpOnce(identity, projectId, shouldStampXmp) {
        if (!shouldStampXmp || !projectId || !identity || !identity.hasDocument) {
            return;
        }
        if (identity.xmpProjectId) {
            return;
        }
        var stampKey = String(identity.docId || 0) + ":" + String(projectId);
        if (state.historyXmpStamped[stampKey]) {
            return;
        }
        state.historyXmpStamped[stampKey] = true;
        evalHostJson("$.global.QwenHost.stampProjectId(" + JSON.stringify(projectId) + ")", function (err) {
            if (!err && state.docIdentity && state.docIdentity.docId === identity.docId) {
                state.docIdentity.xmpProjectId = projectId;
            }
        });
    }

    function loadHistoryForIdentity(identity) {
        if (!global.QwenProjectMemory) {
            return;
        }
        var loaded = global.QwenProjectMemory.loadProject(identity);
        state.activeProjectId = (loaded && loaded.projectId) ? loaded.projectId : "";
        state.historyEntries = (loaded && loaded.entries) ? loaded.entries : [];
        if (state.selectedHistoryId && !getHistorySelectedEntry()) {
            state.selectedHistoryId = "";
        }
        resetHistoryClearConfirm();
        renderHistoryUi();
    }

    function saveHistoryQueue(identity, queue) {
        if (!global.QwenProjectMemory || !identity || !identity.hasDocument || !queue || queue.length === 0) {
            return;
        }
        var idx = 0;
        var savedPid = "";
        var shouldStamp = false;

        function next() {
            if (idx >= queue.length) {
                if (savedPid) {
                    state.activeProjectId = savedPid;
                    loadHistoryForIdentity(savedPid);
                    maybeStampXmpOnce(identity, savedPid, shouldStamp);
                }
                return;
            }
            var item = queue[idx];
            idx += 1;
            global.QwenProjectMemory.saveEntry(identity, item.entryData, item.thumbSourcePath, function (err, res) {
                if (!err && res) {
                    savedPid = res.projectId || savedPid;
                    if (res.shouldStampXmp) {
                        shouldStamp = true;
                    }
                }
                next();
            });
        }
        next();
    }

    function fetchIdentityForSave(callback) {
        evalHostJson("$.global.QwenHost.getActiveDocumentIdentity()", function (err, id) {
            if (!err && id && id.hasDocument) {
                var prevId = state.docIdentity;
                if (
                    prevId && prevId.hasDocument && !prevId.isSaved && id.isSaved &&
                    prevId.docId && id.docId === prevId.docId && !id.xmpProjectId &&
                    state.activeProjectId && state.activeProjectId.indexOf("unsaved_") === 0 &&
                    global.QwenProjectMemory
                ) {
                    global.QwenProjectMemory.promoteUnsaved(state.activeProjectId, id);
                }
                state.docIdentity = id;
                callback(id);
                return;
            }
            if (state.docIdentity && state.docIdentity.hasDocument) {
                callback(state.docIdentity);
                return;
            }
            callback(null);
        });
    }

    function autoSaveDraftsToHistory(candidates, meta) {
        if (!global.QwenProjectMemory || !candidates || candidates.length === 0) {
            return;
        }
        fetchIdentityForSave(function (identity) {
            if (!identity || !identity.hasDocument) {
                return;
            }
            var queue = [];
            var i;
            for (i = candidates.length - 1; i >= 0; i--) {
                var c = candidates[i];
                if (!c) {
                    continue;
                }
                var ctxPrev = resolveHostFilePath(c.context_preview_path || "");
                var rawPrev = resolveHostFilePath(c.preview_path || c.image_path || c.path || "");
                var thumbSrc = ctxPrev || rawPrev;
                if (!thumbSrc) {
                    continue;
                }
                var entryData = buildHistoryEntryData("draft", {
                    tab: meta.tab,
                    mode: meta.mode,
                    prompt: meta.prompt,
                    seed: c.seed,
                    preserve_rgba: meta.preserve_rgba,
                    session_id: meta.session_id,
                    group_name: meta.group_name,
                    doc_w: meta.doc_w,
                    doc_h: meta.doc_h,
                    bbox: meta.bbox,
                    selection_bbox: meta.selection_bbox,
                    source_path: rawPrev || ctxPrev,
                    context_preview_path: ctxPrev,
                    adv: meta.adv
                });
                queue.push({ entryData: entryData, thumbSourcePath: thumbSrc });
            }
            saveHistoryQueue(identity, queue);
        });
    }

    function autoSaveFinalToHistory(meta) {
        if (!global.QwenProjectMemory || !meta || !meta.source_path) {
            return;
        }
        fetchIdentityForSave(function (identity) {
            if (!identity || !identity.hasDocument) {
                return;
            }
            var entryData = buildHistoryEntryData("final", meta);
            saveHistoryQueue(identity, [{ entryData: entryData, thumbSourcePath: meta.source_path }]);
        });
    }

    function syncDocumentIdentity(forceReload) {
        if (!global.QwenProjectMemory || state.running) {
            return;
        }
        evalHostJson("$.global.QwenHost.getActiveDocumentIdentity()", function (err, id) {
            if (err || !id || !id.hasDocument) {
                if (state.activeProjectId || state.historyEntries.length > 0) {
                    state.docIdentity = null;
                    state.activeProjectId = "";
                    state.historyEntries = [];
                    state.selectedHistoryId = "";
                    resetHistoryClearConfirm();
                    renderHistoryUi();
                }
                return;
            }
            var prevId = state.docIdentity;
            if (
                prevId && prevId.hasDocument && !prevId.isSaved && id.isSaved &&
                prevId.docId && id.docId === prevId.docId && !id.xmpProjectId &&
                state.activeProjectId && state.activeProjectId.indexOf("unsaved_") === 0
            ) {
                var promo = global.QwenProjectMemory.promoteUnsaved(state.activeProjectId, id);
                if (promo && promo.ok && promo.projectId) {
                    state.activeProjectId = promo.projectId;
                    state.docIdentity = id;
                    loadHistoryForIdentity(promo.projectId);
                    return;
                }
            }
            var nextPid = global.QwenProjectMemory.resolveProjectId(id);
            state.docIdentity = id;
            if (forceReload || nextPid !== state.activeProjectId) {
                state.activeProjectId = nextPid;
                state.selectedHistoryId = "";
                loadHistoryForIdentity(id);
            }
        });
    }

    function registerPhotoshopHistoryEvents() {
        if (!state.cs || typeof global.CSEvent !== "function" || typeof state.cs.dispatchEvent !== "function") {
            return;
        }
        try {
            var extId = (typeof state.cs.getExtensionID === "function") ? state.cs.getExtensionID() : "";
            /* ActionManager event charIDs: slct, Opn , Cls , Mk  , save */
            var ev = new global.CSEvent("com.adobe.PhotoshopRegisterEvent", "APPLICATION", "", extId);
            ev.data = "1936483188,1332768288,1131180832,1298866208,1935767141";
            state.cs.dispatchEvent(ev);
            var onPsEvent = function () {
                if (!state.running) {
                    syncDocumentIdentity(false);
                }
            };
            if (typeof state.cs.addEventListener === "function") {
                state.cs.addEventListener("com.adobe.PhotoshopJSONCallback" + extId, onPsEvent);
                state.cs.addEventListener("PhotoshopCallbackEvent", onPsEvent);
            }
        } catch (err) {
            /* Fall back silently to idle polling. */
        }
    }

    function handleHistoryTogglePin(entryId) {
        if (!global.QwenProjectMemory || !state.activeProjectId) {
            return;
        }
        var res = global.QwenProjectMemory.togglePin(state.activeProjectId, entryId);
        if (res && res.ok) {
            state.historyEntries = res.entries || state.historyEntries;
            renderHistoryUi();
        }
    }

    function handleHistoryDelete(entryId) {
        if (!global.QwenProjectMemory || !state.activeProjectId) {
            return;
        }
        var res = global.QwenProjectMemory.deleteEntry(state.activeProjectId, entryId);
        if (res && res.ok) {
            state.historyEntries = res.entries || [];
            if (state.selectedHistoryId === entryId) {
                state.selectedHistoryId = "";
            }
            renderHistoryUi();
        }
    }

    function handleHistoryClearClick() {
        if (!global.QwenProjectMemory || !state.activeProjectId || state.historyEntries.length === 0) {
            return;
        }
        var pinnedCount = countPinnedHistory();
        if (!state.historyClearArmed) {
            state.historyClearArmed = true;
            var clearBtn = el("historyClearBtn");
            if (clearBtn) {
                clearBtn.textContent = (pinnedCount > 0) ? "Clear Unpinned?" : "Confirm Clear?";
                removeClass(clearBtn, "btn-ghost");
                addClass(clearBtn, "btn-danger");
            }
            state.historyClearTimer = setTimeout(resetHistoryClearConfirm, 4000);
            return;
        }
        resetHistoryClearConfirm();
        var res = global.QwenProjectMemory.clearProject(state.activeProjectId, pinnedCount > 0);
        state.historyEntries = (res && res.entries) ? res.entries : [];
        if (state.selectedHistoryId && !getHistorySelectedEntry()) {
            state.selectedHistoryId = "";
        }
        renderHistoryUi();
    }

    function handleHistoryRerender() {
        var entry = getHistorySelectedEntry();
        if (!entry) {
            return;
        }
        restoreHistorySettings(entry);
        handleGenerateDrafts();
    }

    function handleHistoryRestoreSelection() {
        var entry = getHistorySelectedEntry();
        if (!entry || !entry.selection_bbox || entry.selection_bbox.length !== 4) {
            showError("This entry has no saved selection box.");
            return;
        }
        showError("");
        var call = "$.global.QwenHost.restoreSelectionRect(" + JSON.stringify(JSON.stringify(entry.selection_bbox)) + ")";
        evalHostJson(call, function (err) {
            if (err) {
                showError(err.message);
                return;
            }
            refreshDocumentContext();
            setText("statusMessageFooter", "Selection restored");
        });
    }

    function handleHistoryInspect() {
        var entry = getHistorySelectedEntry();
        if (!entry) {
            return;
        }
        var srcPath = entry.source_path ? resolveHostFilePath(entry.source_path) : "";
        var thumbPath = (global.QwenProjectMemory && entry.thumbFile && state.activeProjectId)
            ? global.QwenProjectMemory.getThumbAbsPath(state.activeProjectId, entry.thumbFile)
            : "";
        var inspectPath = "";
        if (srcPath && global.QwenProjectMemory && global.QwenProjectMemory.fileExists(srcPath)) {
            inspectPath = srcPath;
        } else if (thumbPath) {
            inspectPath = thumbPath;
        }
        if (!inspectPath) {
            showError("Image file is no longer available on disk.");
            return;
        }
        var titleStr = (entry.kind === "final" ? "HQ" : "Draft") + "  (Seed " + String(entry.seed) + ")";
        var richItems = [{
            title: titleStr,
            shortLabel: (entry.kind === "final" ? "HQ" : "Draft"),
            contextPath: (entry.context_preview_path && global.QwenProjectMemory && global.QwenProjectMemory.fileExists(entry.context_preview_path)) ? entry.context_preview_path : inspectPath,
            cropPath: inspectPath,
            seed: entry.seed
        }];
        var fallbackItems = [{ title: titleStr, path: inspectPath }];
        openFloatingOrLightbox({
            items: richItems,
            activeIndex: 0,
            isDraft: false,
            isRgba: !!entry.preserve_rgba,
            sessionId: "",
            canApply: false
        }, fallbackItems, 0, false);
    }

    function handleFreeVram() {
        if (!state.online) {
            showError("Backend is offline.");
            return;
        }
        showError("");
        state.ipc.freeVram(function (err) {
            if (err) {
                showError("Free VRAM failed: " + err.message);
                return;
            }
            setText("statusMessageFooter", "VRAM freed");
        });
    }

    function handleStopBackend() {
        state.launcher.stopLocalBackend(function (err, info) {
            if (err) {
                showError("Stop backend failed: " + err.message);
                return;
            }
            if (info && info.stopped) {
                setConnectionStatus("offline", "Stopped");
                setText("statusMessageFooter", "Local backend stopped");
            } else {
                setText("statusMessageFooter", (info && info.reason) ? info.reason : "External backend");
            }
        });
    }

    function fetchBackendMetadata() {
        state.ipc.getStatus(function (err, status) {
            if (!err && status) {
                updateStatusHeader(status);
            }
        });
        state.ipc.getPresets(function (err, presets) {
            if (!err && presets) {
                populatePresets(presets);
            }
        });
        requestPlanPreview();
    }

    function bindEvents() {
        el("connectBtn").onclick = handleConnectClick;
        el("tabEditBtn").onclick = function () {
            switchTab("edit");
        };
        el("tabAssetBtn").onclick = function () {
            switchTab("asset");
        };
        el("assetAddFileBtn").onclick = addAssetFileRef;
        el("assetAddLayerBtn").onclick = addAssetLayerRef;
        el("assetClearRefsBtn").onclick = clearAssetRefs;
        el("assetRgbaToggle").onchange = function () {
            if (!state.running) {
                setText("primaryActionBtn", getPrimaryActionLabel());
            }
        };

        el("previewInputBtn").onclick = handlePreviewInput;
        el("closeInputPreviewBtn").onclick = function () {
            addClass(el("inputPreviewSection"), "hidden");
        };
        el("refreshCtxBtn").onclick = function () {
            refreshDocumentContext();
        };
        el("modeSelect").onchange = function () {
            syncModeAndRgbaUi();
        };
        el("rgbaToggle").onchange = function () {
            state.rgbaUserOverride = !!el("rgbaToggle").checked;
        };
        el("addLayerRefBtn").onclick = addActiveLayerRef;
        el("addSelectionRefBtn").onclick = addSelectionRef;
        el("addFileRefBtn").onclick = addFileRef;
        el("clearRefsBtn").onclick = clearRefs;
        bindRefDropZone(el("editRefsBox"), false);
        bindRefDropZone(el("assetRefsWrap"), true);
        el("primaryActionBtn").onclick = handleGenerateDrafts;
        el("renderFinalBtn").onclick = handleRenderFinalClick;
        el("varPrevBtn").onclick = function () {
            switchVariationByDelta(-1);
        };
        el("varNextBtn").onclick = function () {
            switchVariationByDelta(1);
        };
        el("renderAnotherSeedBtn").onclick = handleRenderAnotherSeed;
        el("cleanBgBtn").onclick = handleCleanBgClick;
        el("qpRemoveObjBtn").onclick = function () { handleQuickPromptClick("remove_obj"); };
        el("qpExpandImgBtn").onclick = function () { handleQuickPromptClick("expand_image"); };
        el("qpFlyawayBtn").onclick = function () { handleQuickPromptClick("flyaway_hair"); };
        el("qpSmoothClothesBtn").onclick = function () { handleQuickPromptClick("smooth_clothes"); };
        el("qpHairLinesBtn").onclick = function () { handleQuickPromptClick("hair_lines"); };
        el("qpHairHighlightBtn").onclick = function () { handleQuickPromptClick("hair_highlight"); };
        el("qpHairRibbonBtn").onclick = function () { handleQuickPromptClick("hair_ribbon"); };
        el("qualityToggleBtn").onclick = toggleQualityDrawer;
        el("tuningToggleBtn").onclick = toggleTuningDrawer;
        el("customTuningToggle").onchange = function () {
            syncTuningUi();
            persistTuningState();
        };
        el("resetTuningBtn").onclick = resetTuningDefaults;
        (function () {
            var ids = getTuningControlIds();
            var idx;
            for (idx = 0; idx < ids.length; idx++) {
                var ctrl = el(ids[idx]);
                if (ctrl) {
                    ctrl.oninput = function () {
                        syncTuningUi();
                        persistTuningState();
                    };
                    ctrl.onchange = function () {
                        syncTuningUi();
                        persistTuningState();
                    };
                }
            }
        }());
        el("advancedToggleBtn").onclick = toggleAdvancedDrawer;
        el("historyAccordionBtn").onclick = toggleHistoryDrawer;
        el("historyFilterAll").onclick = function () {
            state.historyFilter = "all";
            renderHistoryUi();
        };
        el("historyFilterFinals").onclick = function () {
            state.historyFilter = "final";
            renderHistoryUi();
        };
        el("historyFilterDrafts").onclick = function () {
            state.historyFilter = "draft";
            renderHistoryUi();
        };
        el("historyClearBtn").onclick = handleHistoryClearClick;
        el("historyRerenderBtn").onclick = handleHistoryRerender;
        el("historyRestoreSelBtn").onclick = handleHistoryRestoreSelection;
        el("historyInspectBtn").onclick = handleHistoryInspect;
        el("hardwareProfileSelect").onchange = function () {
            updateRefSlotHints();
            requestPlanPreview();
        };
        el("contextPaddingInput").onchange = requestPlanPreview;
        if (el("maskContextSelect")) {
            el("maskContextSelect").onchange = updateSectionSummaries;
        }
        if (el("draftTierSelect")) {
            el("draftTierSelect").onchange = function () {
                updateSectionSummaries();
                requestPlanPreview();
            };
        }
        if (el("tiledRefineToggle")) {
            el("tiledRefineToggle").onchange = updateSectionSummaries;
        }
        if (el("smoothEdgeToggle")) {
            el("smoothEdgeToggle").onchange = updateSectionSummaries;
        }
        if (el("renderTierSelect")) {
            el("renderTierSelect").onchange = function () {
                var tierVal = getSelectedRenderTier();
                try {
                    if (typeof global.localStorage !== "undefined") {
                        global.localStorage.setItem("qwen_render_tier", tierVal);
                    }
                } catch (_e) {
                    /* Ignore storage errors. */
                }
                if (state.statusData) {
                    updateStatusHeader(state.statusData);
                } else {
                    setText("maxResBadge", tierVal === "auto" ? "Quality: Auto (2K)" : ("Quality: " + String(tierVal)));
                    updateSectionSummaries();
                }
                refreshDocumentContext();
                requestPlanPreview();
            };
        }
        if (el("showConsoleToggle")) {
            el("showConsoleToggle").onchange = function () {
                var show = !!el("showConsoleToggle").checked;
                if (state.launcher && typeof state.launcher.setShowConsole === "function") {
                    state.launcher.setShowConsole(show);
                }
                try {
                    if (typeof global.localStorage !== "undefined") {
                        global.localStorage.setItem("qwen_show_console", show ? "1" : "0");
                    }
                } catch (lsErr) {
                    /* Ignore storage errors. */
                }
            };
        }
        el("promptInput").oninput = function () {
            syncCleanBgButton();
            if (!state.running) {
                setText("primaryActionBtn", getPrimaryActionLabel());
            }
        };
        el("freeVramBtn").onclick = handleFreeVram;
        el("restartBackendBtn").onclick = handleRestartBackend;
        el("stopBackendBtn").onclick = handleStopBackend;

        el("previewCropTile").onclick = function () {
            openInputPreviewLightbox("crop");
        };
        el("previewMaskTile").onclick = function () {
            openInputPreviewLightbox("mask");
        };
        el("previewOverviewTile").onclick = function () {
            openInputPreviewLightbox("overview");
        };

        el("lightboxBackdrop").onclick = closeLightbox;
        el("lightboxCloseBtn").onclick = closeLightbox;
        el("lightboxPrevBtn").onclick = function () {
            navigateLightbox(-1);
        };
        el("lightboxNextBtn").onclick = function () {
            navigateLightbox(1);
        };
        el("lightboxZoomBtn").onclick = toggleLightboxZoom;
        el("lightboxImg").onclick = toggleLightboxZoom;
        el("lightboxApplyBtn").onclick = function () {
            closeLightbox();
            handleRenderFinalClick();
        };

        var aKey;
        for (aKey in ASSET_CHIP_IDS) {
            if (ASSET_CHIP_IDS.hasOwnProperty(aKey)) {
                (function (key) {
                    var aBtn = el(ASSET_CHIP_IDS[key]);
                    if (aBtn) {
                        aBtn.onclick = function () {
                            selectAssetStyleChip(key);
                        };
                    }
                })(aKey);
            }
        }

        if (global.addEventListener) {
            global.addEventListener("focus", function () {
                if (!state.running) {
                    refreshDocumentContext();
                    syncDocumentIdentity(false);
                }
            });
            document.addEventListener("paste", handleDocumentPaste);
            document.addEventListener("keydown", function (ev) {
                if (hasClass(el("lightboxModal"), "hidden")) {
                    return;
                }
                var key = ev.key || ev.keyCode;
                if (key === "Escape" || key === 27) {
                    closeLightbox();
                } else if (key === "ArrowLeft" || key === 37) {
                    navigateLightbox(-1);
                } else if (key === "ArrowRight" || key === 39) {
                    navigateLightbox(1);
                }
            });
        }

        var i;
        for (i = 0; i < 3; i++) {
            (function (idx) {
                el("draftCard" + String(idx)).onclick = function () {
                    openDraftLightbox(idx);
                };
                var chk = el("draftCheck" + String(idx));
                if (chk) {
                    chk.onclick = function (ev) {
                        if (ev && ev.stopPropagation) {
                            ev.stopPropagation();
                        }
                        selectDraftCard(idx);
                    };
                }
            })(i);
        }
    }

    function init() {
        state.cs = new global.CSInterface();
        state.config = global.QwenConfigLoader.loadConfig(state.cs);
        state.ipc = new global.QwenIPCClient(state.config, updateTransportBadge);
        state.launcher = new global.QwenBackendLauncher(state.config, state.ipc);

        var showConsolePref = true;
        try {
            if (typeof global.localStorage !== "undefined") {
                var storedConsole = global.localStorage.getItem("qwen_show_console");
                if (storedConsole === "0") {
                    showConsolePref = false;
                }
            }
        } catch (lsErr) {
            showConsolePref = true;
        }
        if (el("showConsoleToggle")) {
            el("showConsoleToggle").checked = showConsolePref;
        }
        var storedRenderTier = getStoredRenderTier();
        if (el("renderTierSelect") && storedRenderTier !== null) {
            el("renderTierSelect").value = storedRenderTier;
        }
        if (state.launcher && typeof state.launcher.setShowConsole === "function") {
            state.launcher.setShowConsole(showConsolePref);
        }

        setText("configSourceLabel", "Config: " + state.config.source);
        el("hardwareProfileSelect").value = state.config.hardwareProfile || "auto";

        bindEvents();
        if (state.cs && typeof state.cs.addEventListener === "function") {
            state.cs.addEventListener("com.qwen.image.preview.select", function (ev) {
                try {
                    var parsed = (ev && typeof ev.data === "string") ? JSON.parse(ev.data) : (ev ? ev.data : null);
                    if (parsed && parsed.draftIndex !== undefined) {
                        selectDraftCard(Number(parsed.draftIndex));
                    }
                } catch (err) {
                    /* Ignore malformed preview event. */
                }
            });
            state.cs.addEventListener("com.qwen.image.preview.apply", function (ev) {
                try {
                    var parsed = (ev && typeof ev.data === "string") ? JSON.parse(ev.data) : (ev ? ev.data : null);
                    if (parsed && parsed.draftIndex !== undefined) {
                        selectDraftCard(Number(parsed.draftIndex));
                    }
                } catch (err) {
                    /* Ignore malformed preview event. */
                }
                handleRenderFinalClick();
            });
        }
        renderRefTray();
        renderAssetRefTray();
        restoreTuningState();
        updateSectionSummaries();
        if (global.QwenProjectMemory) {
            global.QwenProjectMemory.init(state.config.memoryDir || "");
        }
        renderHistoryUi();
        registerPhotoshopHistoryEvents();
        if (!state.historyPollTimer) {
            state.historyPollTimer = setInterval(function () {
                if (!state.running && !document.hidden) {
                    syncDocumentIdentity(false);
                }
            }, 2500);
        }
        refreshDocumentContext();
        syncDocumentIdentity(true);

        checkBackendPassive();
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})(window);
