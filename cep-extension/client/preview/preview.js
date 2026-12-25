/* Standalone strict-ES5 floating/maximizable preview window for Qwen Image AI. */
(function (global) {
    "use strict";

    var PREVIEW_EVENT_UPDATE = "com.qwen.image.preview.update";
    var PREVIEW_EVENT_SELECT = "com.qwen.image.preview.select";
    var PREVIEW_EVENT_APPLY = "com.qwen.image.preview.apply";
    var STORAGE_KEY = "qwen_preview_state";

    var state = {
        cs: null,
        config: null,
        fs: null,
        pathMod: null,
        payload: null,
        activeIndex: 0,
        viewMode: "context", /* "context" | "crop" */
        showBefore: false,
        spaceHeld: false,
        showMaskBox: true,
        zoomMode: "fit", /* "fit" | "custom" */
        zoomScale: 1.0,
        fitScale: 1.0,
        panX: 0,
        panY: 0,
        dragging: false,
        dragStartX: 0,
        dragStartY: 0,
        dragPanX: 0,
        dragPanY: 0,
        isFullscreen: false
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

    function setText(id, value) {
        var node = el(id);
        if (node) {
            node.textContent = String(value);
        }
    }

    function toFileUrl(rawPath) {
        if (!rawPath) {
            return "";
        }
        var s = String(rawPath);
        if (s.indexOf("file://") === 0 || s.indexOf("http://") === 0 || s.indexOf("https://") === 0 || s.indexOf("data:") === 0) {
            return s;
        }
        var norm = s.replace(/\\/g, "/");
        if (norm.charAt(0) !== "/") {
            norm = "/" + norm;
        }
        return "file://" + encodeURI(norm).replace(/#/g, "%23").replace(/\?/g, "%3F") + "?t=" + String((new Date()).getTime());
    }

    function readSharedState() {
        var raw = "";
        if (state.fs && state.pathMod && state.config && state.config.ipcDir) {
            try {
                var stateFile = state.pathMod.join(state.config.ipcDir, "preview_state.json");
                if (state.fs.existsSync(stateFile)) {
                    raw = state.fs.readFileSync(stateFile, "utf8");
                }
            } catch (err) {
                raw = "";
            }
        }
        if (!raw && typeof global.localStorage !== "undefined") {
            try {
                raw = global.localStorage.getItem(STORAGE_KEY) || "";
            } catch (lsErr) {
                raw = "";
            }
        }
        if (!raw) {
            return null;
        }
        try {
            return JSON.parse(raw);
        } catch (parseErr) {
            return null;
        }
    }

    function dispatchToPanel(eventType, dataObj) {
        if (!state.cs || typeof global.CSEvent !== "function" || typeof state.cs.dispatchEvent !== "function") {
            return;
        }
        var ev = new global.CSEvent(eventType, "APPLICATION");
        ev.data = JSON.stringify(dataObj || {});
        state.cs.dispatchEvent(ev);
    }

    function getCurrentItem() {
        if (!state.payload || !state.payload.items || state.payload.items.length === 0) {
            return null;
        }
        var total = state.payload.items.length;
        var idx = Math.max(0, Math.min(total - 1, state.activeIndex));
        state.activeIndex = idx;
        return state.payload.items[idx];
    }

    function resolveActiveImagePath(item) {
        if (!item) {
            return "";
        }
        var showingBefore = state.showBefore || state.spaceHeld;
        if (state.viewMode === "context") {
            if (showingBefore && item.beforePath) {
                return item.beforePath;
            }
            if (item.contextPath) {
                return item.contextPath;
            }
            return item.cropPath || "";
        }
        if (showingBefore && item.cropBeforePath) {
            return item.cropBeforePath;
        }
        return item.cropPath || item.contextPath || "";
    }

    function updateMaskOverlay() {
        var box = el("maskOverlayBox");
        var img = el("previewImg");
        var item = getCurrentItem();
        if (!box || !img) {
            return;
        }
        var canShow = !!(
            item &&
            state.viewMode === "context" &&
            state.showMaskBox &&
            item.contextPath &&
            item.maskRect &&
            item.maskRect.length === 4 &&
            img.naturalWidth > 0 &&
            img.naturalHeight > 0
        );
        if (!canShow) {
            addClass(box, "hidden");
            return;
        }
        var dispW = parseFloat(img.style.width) || img.clientWidth || img.naturalWidth;
        var dispH = parseFloat(img.style.height) || img.clientHeight || img.naturalHeight;
        var rx1 = Math.max(0, Math.min(1, Number(item.maskRect[0])));
        var ry1 = Math.max(0, Math.min(1, Number(item.maskRect[1])));
        var rx2 = Math.max(0, Math.min(1, Number(item.maskRect[2])));
        var ry2 = Math.max(0, Math.min(1, Number(item.maskRect[3])));

        box.style.left = String(Math.round(rx1 * dispW)) + "px";
        box.style.top = String(Math.round(ry1 * dispH)) + "px";
        box.style.width = String(Math.max(1, Math.round((rx2 - rx1) * dispW))) + "px";
        box.style.height = String(Math.max(1, Math.round((ry2 - ry1) * dispH))) + "px";
        removeClass(box, "hidden");
    }

    function applyTransform() {
        var viewport = el("previewViewport");
        var imgBox = el("previewImageBox");
        var img = el("previewImg");
        if (!viewport || !imgBox || !img || img.naturalWidth <= 0 || img.naturalHeight <= 0) {
            return;
        }

        var vw = Math.max(100, viewport.clientWidth - 28);
        var vh = Math.max(100, viewport.clientHeight - 28);
        var fit = Math.min(vw / img.naturalWidth, vh / img.naturalHeight);
        if (!isFinite(fit) || fit <= 0) {
            fit = 1.0;
        }
        state.fitScale = fit;

        var activeScale = (state.zoomMode === "fit") ? fit : state.zoomScale;
        var dispW = Math.max(1, Math.round(img.naturalWidth * activeScale));
        var dispH = Math.max(1, Math.round(img.naturalHeight * activeScale));

        img.style.width = String(dispW) + "px";
        img.style.height = String(dispH) + "px";

        if (state.zoomMode === "fit") {
            state.panX = 0;
            state.panY = 0;
        }
        imgBox.style.transform = "translate(" + String(Math.round(state.panX)) + "px, " + String(Math.round(state.panY)) + "px)";
        imgBox.style.webkitTransform = imgBox.style.transform;

        if (state.zoomMode === "fit") {
            setText("zoomReadout", "Fit");
            removeClass(viewport, "can-pan");
            addClass(el("zoomFitBtn"), "active");
            removeClass(el("zoom100Btn"), "active");
        } else {
            setText("zoomReadout", String(Math.round(activeScale * 100)) + "%");
            addClass(viewport, "can-pan");
            removeClass(el("zoomFitBtn"), "active");
            if (Math.abs(activeScale - 1.0) < 0.02) {
                addClass(el("zoom100Btn"), "active");
            } else {
                removeClass(el("zoom100Btn"), "active");
            }
        }
        updateMaskOverlay();
    }

    function renderCandidatePills() {
        var container = el("candidatePills");
        if (!container) {
            return;
        }
        container.innerHTML = "";
        if (!state.payload || !state.payload.items) {
            return;
        }
        var items = state.payload.items;
        var i;
        for (i = 0; i < items.length; i++) {
            (function (idx) {
                var btn = document.createElement("button");
                btn.type = "button";
                btn.className = (idx === state.activeIndex) ? "candidate-pill active" : "candidate-pill";
                var label = items[idx].shortLabel || (state.payload.isDraft ? ("Result " + String(idx + 1)) : (items[idx].title || ("Item " + String(idx + 1))));
                btn.textContent = label;
                btn.onclick = function () {
                    selectCandidate(idx);
                };
                container.appendChild(btn);
            })(i);
        }
    }

    function render() {
        var item = getCurrentItem();
        var emptyEl = el("previewEmptyState");
        var img = el("previewImg");
        var viewport = el("previewViewport");

        if (!item) {
            addClass(img, "hidden");
            removeClass(emptyEl, "hidden");
            setText("previewTitle", "No Preview");
            addClass(el("previewSeedBadge"), "hidden");
            setText("candidateCounter", "0 / 0");
            addClass(el("applyFinalBtn"), "hidden");
            return;
        }

        addClass(emptyEl, "hidden");
        removeClass(img, "hidden");

        var hasContext = !!item.contextPath;
        if (!hasContext && state.viewMode === "context") {
            state.viewMode = "crop";
        }
        var modeLabel = (state.viewMode === "context") ? "Wide Context" : "Mask Crop";
        if (item.scaleBadge) {
            modeLabel += " \u2022 " + String(item.scaleBadge);
        }
        el("viewContextBtn").disabled = !hasContext;
        if (state.viewMode === "context") {
            addClass(el("viewContextBtn"), "active");
            removeClass(el("viewCropBtn"), "active");
            setText("previewModeTag", modeLabel);
        } else {
            removeClass(el("viewContextBtn"), "active");
            addClass(el("viewCropBtn"), "active");
            setText("previewModeTag", modeLabel);
        }

        var hasBefore = !!((state.viewMode === "context" && item.beforePath) || (state.viewMode === "crop" && item.cropBeforePath));
        el("compareBtn").disabled = !hasBefore;
        var showingBefore = hasBefore && (state.showBefore || state.spaceHeld);
        if (showingBefore) {
            addClass(el("compareBtn"), "active");
            removeClass(el("compareBadge"), "hidden");
        } else {
            removeClass(el("compareBtn"), "active");
            addClass(el("compareBadge"), "hidden");
        }

        el("maskBoxBtn").disabled = !(state.viewMode === "context" && item.contextPath && item.maskRect && item.maskRect.length === 4);
        if (state.showMaskBox && !el("maskBoxBtn").disabled) {
            addClass(el("maskBoxBtn"), "active");
        } else {
            removeClass(el("maskBoxBtn"), "active");
        }

        if (state.payload.isRgba) {
            addClass(viewport, "is-rgba");
        } else {
            removeClass(viewport, "is-rgba");
        }

        setText("previewTitle", item.title || "Preview");
        if (item.seed !== undefined && item.seed !== null && item.seed !== "") {
            setText("previewSeedBadge", "Seed " + String(item.seed));
            removeClass(el("previewSeedBadge"), "hidden");
        } else {
            addClass(el("previewSeedBadge"), "hidden");
        }

        var total = state.payload.items.length;
        setText("candidateCounter", String(state.activeIndex + 1) + " / " + String(total));
        el("prevCandidateBtn").disabled = (total <= 1);
        el("nextCandidateBtn").disabled = (total <= 1);

        var applyBtn = el("applyFinalBtn");
        if (state.payload.isDraft && state.payload.canApply) {
            removeClass(applyBtn, "hidden");
        } else {
            addClass(applyBtn, "hidden");
        }

        var targetPath = resolveActiveImagePath(item);
        var nextUrl = toFileUrl(targetPath);
        if (img.getAttribute("data-src-path") !== targetPath) {
            img.setAttribute("data-src-path", targetPath);
            img.src = nextUrl;
        } else {
            applyTransform();
        }

        renderCandidatePills();
    }

    function selectCandidate(idx) {
        if (!state.payload || !state.payload.items || state.payload.items.length === 0) {
            return;
        }
        var total = state.payload.items.length;
        state.activeIndex = (idx + total) % total;
        render();
        var item = getCurrentItem();
        if (state.payload.isDraft && item && item.draftIndex !== undefined) {
            dispatchToPanel(PREVIEW_EVENT_SELECT, { draftIndex: item.draftIndex });
        }
    }

    function setZoom(scale) {
        var clamped = Math.max(0.1, Math.min(8.0, Number(scale)));
        state.zoomMode = "custom";
        state.zoomScale = clamped;
        applyTransform();
    }

    function resetFitZoom() {
        state.zoomMode = "fit";
        state.panX = 0;
        state.panY = 0;
        applyTransform();
    }

    function toggleFullscreen() {
        if (!state.cs || typeof state.cs.resizeContent !== "function") {
            return;
        }
        state.isFullscreen = !state.isFullscreen;
        if (state.isFullscreen) {
            var sw = (global.screen && global.screen.availWidth) ? (global.screen.availWidth - 40) : 1600;
            var sh = (global.screen && global.screen.availHeight) ? (global.screen.availHeight - 60) : 960;
            state.cs.resizeContent(Math.max(800, sw), Math.max(600, sh));
            setText("fullscreenBtn", "Restore");
            addClass(el("fullscreenBtn"), "active");
        } else {
            state.cs.resizeContent(1180, 780);
            setText("fullscreenBtn", "Fullscreen");
            removeClass(el("fullscreenBtn"), "active");
        }
        setTimeout(applyTransform, 120);
    }

    function loadPayload(newPayload) {
        if (!newPayload || !newPayload.items) {
            return;
        }
        state.payload = newPayload;
        state.activeIndex = Math.max(0, Math.min(newPayload.items.length - 1, Number(newPayload.activeIndex || 0)));
        var cur = getCurrentItem();
        state.viewMode = (cur && cur.contextPath) ? "context" : "crop";
        state.showBefore = false;
        state.spaceHeld = false;
        state.zoomMode = "fit";
        state.panX = 0;
        state.panY = 0;
        render();
    }

    function handleApplyFinal() {
        var item = getCurrentItem();
        if (!state.payload || !state.payload.isDraft || !item) {
            return;
        }
        dispatchToPanel(PREVIEW_EVENT_APPLY, {
            draftIndex: (item.draftIndex !== undefined) ? item.draftIndex : state.activeIndex,
            seed: item.seed
        });
        if (state.cs && typeof state.cs.closeExtension === "function") {
            state.cs.closeExtension();
        }
    }

    function bindEvents() {
        var img = el("previewImg");
        var viewport = el("previewViewport");

        img.onload = function () {
            applyTransform();
        };

        el("viewContextBtn").onclick = function () {
            state.viewMode = "context";
            state.zoomMode = "fit";
            render();
        };
        el("viewCropBtn").onclick = function () {
            state.viewMode = "crop";
            state.zoomMode = "fit";
            render();
        };
        el("compareBtn").onclick = function () {
            state.showBefore = !state.showBefore;
            render();
        };
        el("maskBoxBtn").onclick = function () {
            state.showMaskBox = !state.showMaskBox;
            render();
        };

        el("zoomOutBtn").onclick = function () {
            var base = (state.zoomMode === "fit") ? state.fitScale : state.zoomScale;
            setZoom(base / 1.25);
        };
        el("zoomInBtn").onclick = function () {
            var base = (state.zoomMode === "fit") ? state.fitScale : state.zoomScale;
            setZoom(base * 1.25);
        };
        el("zoomFitBtn").onclick = resetFitZoom;
        el("zoom100Btn").onclick = function () {
            setZoom(1.0);
        };
        el("fullscreenBtn").onclick = toggleFullscreen;
        el("closePreviewBtn").onclick = function () {
            if (state.cs && typeof state.cs.closeExtension === "function") {
                state.cs.closeExtension();
            } else if (global.close) {
                global.close();
            }
        };

        el("prevCandidateBtn").onclick = function () {
            selectCandidate(state.activeIndex - 1);
        };
        el("nextCandidateBtn").onclick = function () {
            selectCandidate(state.activeIndex + 1);
        };
        el("applyFinalBtn").onclick = handleApplyFinal;

        /* Mouse wheel zoom */
        viewport.addEventListener("wheel", function (ev) {
            if (ev.preventDefault) {
                ev.preventDefault();
            }
            var base = (state.zoomMode === "fit") ? state.fitScale : state.zoomScale;
            var factor = (ev.deltaY < 0) ? 1.18 : (1.0 / 1.18);
            setZoom(base * factor);
        }, false);

        /* Click-and-drag pan when zoomed */
        viewport.addEventListener("mousedown", function (ev) {
            if (state.zoomMode === "fit" || ev.button !== 0) {
                return;
            }
            state.dragging = true;
            state.dragStartX = ev.clientX;
            state.dragStartY = ev.clientY;
            state.dragPanX = state.panX;
            state.dragPanY = state.panY;
            addClass(viewport, "panning");
        }, false);

        document.addEventListener("mousemove", function (ev) {
            if (!state.dragging) {
                return;
            }
            state.panX = state.dragPanX + (ev.clientX - state.dragStartX);
            state.panY = state.dragPanY + (ev.clientY - state.dragStartY);
            applyTransform();
        }, false);

        document.addEventListener("mouseup", function () {
            if (state.dragging) {
                state.dragging = false;
                removeClass(viewport, "panning");
            }
        }, false);

        global.addEventListener("resize", function () {
            applyTransform();
        }, false);

        document.addEventListener("keydown", function (ev) {
            var key = ev.key || ev.keyCode;
            if (key === "Escape" || key === 27) {
                el("closePreviewBtn").onclick();
            } else if (key === "ArrowLeft" || key === 37) {
                selectCandidate(state.activeIndex - 1);
            } else if (key === "ArrowRight" || key === 39) {
                selectCandidate(state.activeIndex + 1);
            } else if (key === " " || key === 32) {
                if (ev.preventDefault) {
                    ev.preventDefault();
                }
                if (!state.spaceHeld) {
                    state.spaceHeld = true;
                    render();
                }
            } else if (key === "0" || key === 48) {
                resetFitZoom();
            } else if (key === "1" || key === 49) {
                setZoom(1.0);
            } else if (key === "+" || key === "=") {
                el("zoomInBtn").onclick();
            } else if (key === "-") {
                el("zoomOutBtn").onclick();
            }
        }, false);

        document.addEventListener("keyup", function (ev) {
            var key = ev.key || ev.keyCode;
            if ((key === " " || key === 32) && state.spaceHeld) {
                state.spaceHeld = false;
                render();
            }
        }, false);
    }

    function init() {
        state.cs = new global.CSInterface();
        state.config = global.QwenConfigLoader.loadConfig(state.cs);

        var req = (global.QwenConfigLoader && global.QwenConfigLoader.getNodeRequire)
            ? global.QwenConfigLoader.getNodeRequire()
            : null;
        if (req) {
            try {
                state.fs = req("fs");
                state.pathMod = req("path");
            } catch (err) {
                state.fs = null;
                state.pathMod = null;
            }
        }

        bindEvents();

        if (state.cs && typeof state.cs.addEventListener === "function") {
            state.cs.addEventListener(PREVIEW_EVENT_UPDATE, function () {
                var updated = readSharedState();
                if (updated) {
                    loadPayload(updated);
                }
            });
        }

        var initial = readSharedState();
        if (initial) {
            loadPayload(initial);
        } else {
            render();
        }
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})(window);
