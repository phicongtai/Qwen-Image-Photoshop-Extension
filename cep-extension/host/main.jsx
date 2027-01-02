/*
 * ExtendScript Host for Qwen Studio Photoshop CEP Extension.
 * Self-contained pure ES3/ES5 compatible for Photoshop CC 2015 through PS 2026+.
 * Preserves 32-bit RGBA transparency end-to-end and uses integer anchoring.
 */

if (typeof JSON !== "object") {
    JSON = {};
}

(function () {
    var rxEsc = /[\\"\u0000-\u001f\u007f-\u009f\u00ad\u0600-\u0604\u070f\u17b4\u17b5\u200c-\u200f\u2028-\u202f\u2060-\u206f\ufeff\ufff0-\uffff]/g;
    var rxOne = /^[\],:{}\s]*$/;
    var rxTwo = /\\(?:["\\\/bfnrt]|u[0-9a-fA-F]{4})/g;
    var rxThree = /"[^"\\\n\r]*"|true|false|null|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?/g;
    var rxFour = /(?:^|:|,)(?:\s*\[)+/g;
    var meta = {
        "\b": "\\b",
        "\t": "\\t",
        "\n": "\\n",
        "\f": "\\f",
        "\r": "\\r",
        "\"": "\\\"",
        "\\": "\\\\"
    };

    function quoteStr(str) {
        rxEsc.lastIndex = 0;
        if (!rxEsc.test(str)) {
            return "\"" + str + "\"";
        }
        return "\"" + str.replace(rxEsc, function (ch) {
            var c = meta[ch];
            if (typeof c === "string") {
                return c;
            }
            return "\\u" + ("0000" + ch.charCodeAt(0).toString(16)).slice(-4);
        }) + "\"";
    }

    function encodeValue(value) {
        if (value === null || value === undefined) {
            return "null";
        }
        var t = typeof value;
        if (t === "boolean") {
            return value ? "true" : "false";
        }
        if (t === "number") {
            return isFinite(value) ? String(value) : "null";
        }
        if (t === "string") {
            return quoteStr(value);
        }
        if (t === "object") {
            if (Object.prototype.toString.call(value) === "[object Array]") {
                var arrParts = [];
                var i;
                for (i = 0; i < value.length; i++) {
                    var ev = encodeValue(value[i]);
                    arrParts.push(ev === undefined ? "null" : ev);
                }
                return "[" + arrParts.join(",") + "]";
            }
            var objParts = [];
            var k;
            for (k in value) {
                if (Object.prototype.hasOwnProperty.call(value, k)) {
                    var pv = value[k];
                    if (pv !== undefined && typeof pv !== "function") {
                        objParts.push(quoteStr(String(k)) + ":" + encodeValue(pv));
                    }
                }
            }
            return "{" + objParts.join(",") + "}";
        }
        return undefined;
    }

    if (typeof JSON.stringify !== "function") {
        JSON.stringify = function (value) {
            return encodeValue(value);
        };
    }

    if (typeof JSON.parse !== "function") {
        JSON.parse = function (text) {
            var s = String(text);
            if (rxOne.test(s.replace(rxTwo, "@").replace(rxThree, "]").replace(rxFour, ""))) {
                return eval("(" + s + ")");
            }
            throw new SyntaxError("JSON.parse: invalid JSON string");
        };
    }
})();

(function (global) {
    var SELECTION_CHANNEL_NAME = "__qwen_ai_last_sel__";
    var OVERVIEW_MAX_DIM = 512;
    var SKIP_OVERVIEW_RATIO = 0.70;
    var XMP_PROJECT_NS = "http://qwen-studio.local/ns/1.0/";
    var XMP_PROJECT_PREFIX = "qwen";
    var XMP_PROJECT_PROP = "ProjectId";

    function cTID(s) { return app.charIDToTypeID(s); }
    function sTID(s) { return app.stringIDToTypeID(s); }

    function toJson(obj) {
        try {
            return JSON.stringify(obj);
        } catch (err) {
            return "{\"ok\":false,\"error\":\"JSON stringify failed\"}";
        }
    }

    function errorJson(msg) {
        return toJson({ ok: false, error: String(msg) });
    }

    function ensureFolder(folderPath) {
        var f = new Folder(folderPath);
        if (!f.exists) {
            if (f.parent && !f.parent.exists) {
                ensureFolder(f.parent.fsName);
            }
            f.create();
        }
        return f;
    }

    function makePxBounds(bbox) {
        return [
            new UnitValue(bbox[0], "px"),
            new UnitValue(bbox[1], "px"),
            new UnitValue(bbox[2], "px"),
            new UnitValue(bbox[3], "px")
        ];
    }

    function clampInt(val, minVal, maxVal) {
        var n = Math.round(Number(val));
        if (isNaN(n)) {
            return minVal;
        }
        if (n < minVal) {
            return minVal;
        }
        if (n > maxVal) {
            return maxVal;
        }
        return n;
    }

    function unitToPx(unitVal) {
        if (unitVal && typeof unitVal.as === "function") {
            return Number(unitVal.as("px"));
        }
        return Number(unitVal);
    }

    function withPixelRulers(fn) {
        var prevRuler = app.preferences.rulerUnits;
        var prevDialogs = app.displayDialogs;
        app.preferences.rulerUnits = Units.PIXELS;
        app.displayDialogs = DialogModes.NO;
        try {
            return fn();
        } finally {
            app.preferences.rulerUnits = prevRuler;
            app.displayDialogs = prevDialogs;
        }
    }

    function hasActiveSelection(doc) {
        try {
            var b = doc.selection.bounds;
            return !!(b && b.length === 4);
        } catch (err) {
            return false;
        }
    }

    function getSelectionBoundsInt(doc) {
        try {
            var b = doc.selection.bounds;
            var docW = Math.round(unitToPx(doc.width));
            var docH = Math.round(unitToPx(doc.height));
            var x1 = clampInt(Math.floor(unitToPx(b[0])), 0, docW);
            var y1 = clampInt(Math.floor(unitToPx(b[1])), 0, docH);
            var x2 = clampInt(Math.ceil(unitToPx(b[2])), 0, docW);
            var y2 = clampInt(Math.ceil(unitToPx(b[3])), 0, docH);
            if (x2 <= x1 || y2 <= y1) {
                return null;
            }
            return [x1, y1, x2, y2];
        } catch (err) {
            return null;
        }
    }

    function hasBackgroundLayer(doc) {
        try {
            var i;
            for (i = 0; i < doc.layers.length; i++) {
                if (doc.layers[i].isBackgroundLayer) {
                    return true;
                }
            }
        } catch (err) {
            return false;
        }
        return false;
    }

    function hasDocumentTransparency(doc) {
        /* Informational hint only; backend verifies actual exported pixel alpha via has_transparency(). */
        try {
            if (!hasBackgroundLayer(doc)) {
                return true;
            }
            var bg = null;
            var i;
            for (i = 0; i < doc.layers.length; i++) {
                if (doc.layers[i].isBackgroundLayer) {
                    bg = doc.layers[i];
                    break;
                }
            }
            if (bg && !bg.visible) {
                return true;
            }
        } catch (err) {
            return false;
        }
        return false;
    }

    function isDocumentEmptyCanvas(doc) {
        try {
            if (doc.layers.length === 1 && !doc.layers[0].isBackgroundLayer) {
                var b = doc.layers[0].bounds;
                var w = unitToPx(b[2]) - unitToPx(b[0]);
                var h = unitToPx(b[3]) - unitToPx(b[1]);
                if (w <= 0 || h <= 0) {
                    return true;
                }
            }
        } catch (err) {
            return false;
        }
        return false;
    }

    function collectVisibleLayerUnion(container, state) {
        var i;
        var layers = container.layers;
        for (i = 0; i < layers.length; i++) {
            var layer = layers[i];
            if (!layer || !layer.visible) {
                continue;
            }
            if (layer.typename === "LayerSet") {
                collectVisibleLayerUnion(layer, state);
                if (state.hasBackground) {
                    return;
                }
                continue;
            }
            if (layer.isBackgroundLayer) {
                state.hasBackground = true;
                return;
            }
            try {
                var lb = layer.bounds;
                var lx1 = unitToPx(lb[0]);
                var ly1 = unitToPx(lb[1]);
                var lx2 = unitToPx(lb[2]);
                var ly2 = unitToPx(lb[3]);
                if (lx2 > lx1 && ly2 > ly1) {
                    if (!state.hasBounds) {
                        state.ux1 = lx1;
                        state.uy1 = ly1;
                        state.ux2 = lx2;
                        state.uy2 = ly2;
                        state.hasBounds = true;
                    } else {
                        if (lx1 < state.ux1) { state.ux1 = lx1; }
                        if (ly1 < state.uy1) { state.uy1 = ly1; }
                        if (lx2 > state.ux2) { state.ux2 = lx2; }
                        if (ly2 > state.uy2) { state.uy2 = ly2; }
                    }
                }
            } catch (boundsErr) {
                /* Skip layers whose bounds cannot be queried. */
            }
        }
    }

    function detectLayerMaskOrSelectionEmpty(doc, bbox) {
        /* Check if merged visible document lacks pixels inside selection (genuine outpaint cue). */
        try {
            var docW = Math.round(unitToPx(doc.width));
            var docH = Math.round(unitToPx(doc.height));
            if (bbox && bbox[0] <= 0 && bbox[1] <= 0 && bbox[2] >= docW && bbox[3] >= docH) {
                return false;
            }
            if (!bbox) {
                return false;
            }
            var state = {
                hasBackground: false,
                hasBounds: false,
                ux1: 0,
                uy1: 0,
                ux2: 0,
                uy2: 0
            };
            collectVisibleLayerUnion(doc, state);
            if (state.hasBackground) {
                return false;
            }
            if (state.hasBounds) {
                var insideVisibleDoc = (
                    bbox[0] >= state.ux1 &&
                    bbox[1] >= state.uy1 &&
                    bbox[2] <= state.ux2 &&
                    bbox[3] <= state.uy2
                );
                if (insideVisibleDoc) {
                    return false;
                }
                return true;
            }
            return true;
        } catch (err) {
            return false;
        }
    }

    function savePngRgba(doc, outFile) {
        var opts = new PNGSaveOptions();
        opts.compression = 6;
        opts.interlaced = false;
        doc.saveAs(outFile, opts, true, Extension.LOWERCASE);
    }

    function removeExistingChannel(doc, name) {
        try {
            var ch = doc.channels.getByName(name);
            if (ch) {
                ch.remove();
            }
        } catch (err) {
            /* Channel does not exist. */
        }
    }

    function restoreRgbChannels(doc) {
        if (!doc) {
            return;
        }
        try {
            if (doc.componentChannels && doc.componentChannels.length > 0) {
                doc.activeChannels = doc.componentChannels;
                return;
            }
        } catch (err) {
            /* Fall back to ActionManager composite channel selection below. */
        }
        try {
            var desc = new ActionDescriptor();
            var ref = new ActionReference();
            ref.putEnumerated(cTID("Chnl"), cTID("Chnl"), cTID("RGB "));
            desc.putReference(cTID("null"), ref);
            executeAction(cTID("slct"), desc, DialogModes.NO);
        } catch (amErr) {
            /* Leave channels untouched if non-RGB fallback fails. */
        }
    }

    function storeCurrentSelection(doc) {
        var prevLayer = null;
        try {
            prevLayer = doc.activeLayer;
        } catch (prevErr) {
            prevLayer = null;
        }
        try {
            removeExistingChannel(doc, SELECTION_CHANNEL_NAME);
            var ch = doc.channels.add();
            ch.name = SELECTION_CHANNEL_NAME;
            doc.selection.store(ch, SelectionType.REPLACE);
            try {
                ch.visible = false;
            } catch (visErr) {}
            restoreRgbChannels(doc);
            if (prevLayer) {
                try {
                    doc.activeLayer = prevLayer;
                } catch (lyrErr) {}
            }
            return true;
        } catch (err) {
            restoreRgbChannels(doc);
            if (prevLayer) {
                try {
                    doc.activeLayer = prevLayer;
                } catch (lyrErr2) {}
            }
            return false;
        }
    }

    function loadStoredSelection(doc) {
        try {
            var ch = doc.channels.getByName(SELECTION_CHANNEL_NAME);
            if (ch) {
                doc.selection.load(ch, SelectionType.REPLACE, false);
                return true;
            }
        } catch (err) {
            return false;
        }
        return false;
    }

    function addLayerMaskFromSelection() {
        var desc = new ActionDescriptor();
        desc.putClass(cTID("Nw  "), cTID("Chnl"));
        var ref = new ActionReference();
        ref.putEnumerated(cTID("Chnl"), cTID("Chnl"), cTID("Msk "));
        desc.putReference(cTID("At  "), ref);
        desc.putEnumerated(cTID("Usng"), cTID("UsrM"), cTID("RvlS"));
        executeAction(cTID("Mk  "), desc, DialogModes.NO);
    }

    function makeBlackSelectionDoc(width, height, resolution, selDoc, bbox) {
        /* Rasterize cropped selection mask onto a transparent RGBA doc (white opaque inside, transparent outside). */
        var dupMaskDoc = selDoc.duplicate("__qwen_mask_dup__", false);
        try {
            app.activeDocument = dupMaskDoc;
            var i;
            /* Unlock Background and remove all existing layers so only the crisp mask remains. */
            for (i = 0; i < dupMaskDoc.layers.length; i++) {
                if (dupMaskDoc.layers[i].isBackgroundLayer) {
                    dupMaskDoc.layers[i].isBackgroundLayer = false;
                }
            }
            var maskLayer = dupMaskDoc.artLayers.add();
            maskLayer.name = "mask_fill";
            for (i = dupMaskDoc.layers.length - 1; i >= 0; i--) {
                if (dupMaskDoc.layers[i] !== maskLayer) {
                    try { dupMaskDoc.layers[i].remove(); } catch (remErr) {}
                }
            }
            dupMaskDoc.activeLayer = maskLayer;
            try {
                dupMaskDoc.selection.deselect();
            } catch (deselPreErr) {}
            dupMaskDoc.crop(makePxBounds(bbox));
            var croppedSelCh = dupMaskDoc.channels.getByName(SELECTION_CHANNEL_NAME);
            dupMaskDoc.selection.load(croppedSelCh, SelectionType.REPLACE, false);
            try {
                var white = new SolidColor();
                white.rgb.red = 255;
                white.rgb.green = 255;
                white.rgb.blue = 255;
                dupMaskDoc.selection.fill(white, ColorBlendMode.NORMAL, 100, false);
            } catch (fillErr) {
                /* Selection empty or unchanged. */
            }
            try {
                dupMaskDoc.selection.deselect();
            } catch (deselPostErr) {}
            removeExistingChannel(dupMaskDoc, SELECTION_CHANNEL_NAME);
            if (dupMaskDoc.bitsPerChannel !== BitsPerChannelType.EIGHT) {
                dupMaskDoc.bitsPerChannel = BitsPerChannelType.EIGHT;
            }
            if (dupMaskDoc.mode !== DocumentMode.RGB) {
                dupMaskDoc.changeMode(ChangeMode.RGB);
            }
            return dupMaskDoc;
        } catch (err) {
            try { dupMaskDoc.close(SaveOptions.DONOTSAVECHANGES); } catch (closeErr) {}
            return app.documents.add(
                width,
                height,
                resolution,
                "__qwen_mask_fallback__",
                NewDocumentMode.RGB,
                DocumentFill.TRANSPARENT,
                1.0,
                BitsPerChannelType.EIGHT
            );
        }
    }

    function exportMaskedRgbaCrop(srcDoc, bbox, outFile) {
        var cropW = bbox[2] - bbox[0];
        var cropH = bbox[3] - bbox[1];
        var dupDoc = null;
        try {
            dupDoc = srcDoc.duplicate("__qwen_crop__", false);
            app.activeDocument = dupDoc;
            /* Unlock Background layer if present so transparency is preserved cleanly. */
            var i;
            for (i = 0; i < dupDoc.layers.length; i++) {
                if (dupDoc.layers[i].isBackgroundLayer) {
                    dupDoc.layers[i].isBackgroundLayer = false;
                }
            }
            removeExistingChannel(dupDoc, SELECTION_CHANNEL_NAME);
            try {
                dupDoc.selection.deselect();
            } catch (deselCropErr) {}
            dupDoc.crop(makePxBounds(bbox));
            if (dupDoc.bitsPerChannel !== BitsPerChannelType.EIGHT) {
                dupDoc.bitsPerChannel = BitsPerChannelType.EIGHT;
            }
            if (dupDoc.mode !== DocumentMode.RGB) {
                dupDoc.changeMode(ChangeMode.RGB);
            }
            savePngRgba(dupDoc, outFile);
            dupDoc.close(SaveOptions.DONOTSAVECHANGES);
            return { ok: true, width: cropW, height: cropH };
        } catch (err) {
            if (dupDoc) {
                try { dupDoc.close(SaveOptions.DONOTSAVECHANGES); } catch (e2) {}
            }
            return { ok: false, error: String(err) };
        }
    }

    function exportWideContextPreview(srcDoc, contextBbox, outFile, maxDim) {
        var dupDoc = null;
        try {
            var ctxW = contextBbox[2] - contextBbox[0];
            var ctxH = contextBbox[3] - contextBbox[1];
            dupDoc = srcDoc.duplicate("__qwen_ctx_preview__", false);
            app.activeDocument = dupDoc;
            var i;
            for (i = 0; i < dupDoc.layers.length; i++) {
                if (dupDoc.layers[i].isBackgroundLayer) {
                    dupDoc.layers[i].isBackgroundLayer = false;
                }
            }
            removeExistingChannel(dupDoc, SELECTION_CHANNEL_NAME);
            try {
                dupDoc.selection.deselect();
            } catch (deselCtxErr) {}
            dupDoc.crop(makePxBounds(contextBbox));
            if (dupDoc.bitsPerChannel !== BitsPerChannelType.EIGHT) {
                dupDoc.bitsPerChannel = BitsPerChannelType.EIGHT;
            }
            if (dupDoc.mode !== DocumentMode.RGB) {
                dupDoc.changeMode(ChangeMode.RGB);
            }
            var maxSide = ctxW > ctxH ? ctxW : ctxH;
            var targetW = ctxW;
            var targetH = ctxH;
            if (maxDim && maxSide > maxDim) {
                var scale = Number(maxDim) / Number(maxSide);
                targetW = Math.max(1, Math.round(ctxW * scale));
                targetH = Math.max(1, Math.round(ctxH * scale));
                dupDoc.resizeImage(
                    new UnitValue(targetW, "px"),
                    new UnitValue(targetH, "px"),
                    null,
                    ResampleMethod.BICUBICAUTOMATIC
                );
            }
            savePngRgba(dupDoc, outFile);
            dupDoc.close(SaveOptions.DONOTSAVECHANGES);
            return { ok: true, width: targetW, height: targetH };
        } catch (err) {
            if (dupDoc) {
                try { dupDoc.close(SaveOptions.DONOTSAVECHANGES); } catch (e2) {}
            }
            return { ok: false, error: String(err) };
        }
    }

    function exportGlobalOverview(srcDoc, outFile, maxDim) {
        var dupDoc = null;
        try {
            var docW = Math.round(unitToPx(srcDoc.width));
            var docH = Math.round(unitToPx(srcDoc.height));
            var scale = 1.0;
            var maxSide = docW > docH ? docW : docH;
            if (maxSide > maxDim) {
                scale = Number(maxDim) / Number(maxSide);
            }
            var targetW = Math.max(1, Math.round(docW * scale));
            var targetH = Math.max(1, Math.round(docH * scale));

            dupDoc = srcDoc.duplicate("__qwen_overview__", false);
            app.activeDocument = dupDoc;
            var i;
            for (i = 0; i < dupDoc.layers.length; i++) {
                if (dupDoc.layers[i].isBackgroundLayer) {
                    dupDoc.layers[i].isBackgroundLayer = false;
                }
            }
            removeExistingChannel(dupDoc, SELECTION_CHANNEL_NAME);
            try {
                dupDoc.selection.deselect();
            } catch (deselOvErr) {}
            if (dupDoc.bitsPerChannel !== BitsPerChannelType.EIGHT) {
                dupDoc.bitsPerChannel = BitsPerChannelType.EIGHT;
            }
            if (dupDoc.mode !== DocumentMode.RGB) {
                dupDoc.changeMode(ChangeMode.RGB);
            }
            dupDoc.resizeImage(
                new UnitValue(targetW, "px"),
                new UnitValue(targetH, "px"),
                null,
                ResampleMethod.BICUBICAUTOMATIC
            );
            savePngRgba(dupDoc, outFile);
            dupDoc.close(SaveOptions.DONOTSAVECHANGES);
            return { ok: true, width: targetW, height: targetH };
        } catch (err) {
            if (dupDoc) {
                try { dupDoc.close(SaveOptions.DONOTSAVECHANGES); } catch (e2) {}
            }
            return { ok: false, error: String(err) };
        }
    }

    function findLayerGroup(doc, groupName) {
        try {
            var i;
            for (i = 0; i < doc.layerSets.length; i++) {
                if (doc.layerSets[i].name === groupName) {
                    return doc.layerSets[i];
                }
            }
        } catch (err) {
            return null;
        }
        return null;
    }

    function hasLayerMask(layer) {
        try {
            app.activeDocument.activeLayer = layer;
            var ref = new ActionReference();
            ref.putEnumerated(cTID("Lyr "), cTID("Ordn"), cTID("Trgt"));
            var desc = executeActionGet(ref);
            if (desc.hasKey(sTID("hasUserMask"))) {
                return desc.getBoolean(sTID("hasUserMask"));
            }
        } catch (err) {
            return false;
        }
        return false;
    }

    function loadActiveLayerMaskAsSelection(doc) {
        try {
            if (!doc || !doc.activeLayer || !hasLayerMask(doc.activeLayer)) {
                return false;
            }
            var desc = new ActionDescriptor();
            var refSel = new ActionReference();
            refSel.putProperty(cTID("Chnl"), cTID("fsel"));
            desc.putReference(cTID("null"), refSel);
            var refMask = new ActionReference();
            refMask.putEnumerated(cTID("Chnl"), cTID("Chnl"), cTID("Msk "));
            desc.putReference(cTID("T   "), refMask);
            executeAction(cTID("setd"), desc, DialogModes.NO);
            return hasActiveSelection(doc);
        } catch (err) {
            return false;
        }
    }

    function getLayerMaskBoundsInt(doc) {
        try {
            if (!loadActiveLayerMaskAsSelection(doc)) {
                return null;
            }
            var bounds = getSelectionBoundsInt(doc);
            try {
                doc.selection.deselect();
            } catch (deselErr) {}
            return bounds;
        } catch (err) {
            try {
                doc.selection.deselect();
            } catch (e2) {}
            return null;
        }
    }

    function loadXmpLib() {
        try {
            if (typeof XMPMeta === "function") {
                return true;
            }
            if (typeof ExternalObject !== "undefined") {
                ExternalObject.AdobeXMPScript = new ExternalObject("lib:AdobeXMPScript");
                return (typeof XMPMeta === "function");
            }
        } catch (err) {
            return false;
        }
        return false;
    }

    function readXmpProjectIdFromDoc(doc) {
        var raw = "";
        try {
            if (doc && doc.xmpMetadata && doc.xmpMetadata.rawData) {
                raw = String(doc.xmpMetadata.rawData);
            }
        } catch (rawErr) {
            raw = "";
        }
        if (!raw) {
            return "";
        }
        try {
            if (loadXmpLib()) {
                var xmp = new XMPMeta(raw);
                var prop = xmp.getProperty(XMP_PROJECT_NS, XMP_PROJECT_PROP);
                if (prop && prop.value) {
                    return String(prop.value);
                }
            }
        } catch (xmpErr) {
            /* Fall back to regex parse on raw XMP XML below. */
        }
        try {
            var mTag = raw.match(/<qwen:ProjectId[^>]*>([^<]+)<\/qwen:ProjectId>/i);
            if (mTag && mTag[1]) {
                return String(mTag[1]).replace(/^\s+|\s+$/g, "");
            }
            var mAttr = raw.match(/qwen:ProjectId=["']([^"']+)["']/i);
            if (mAttr && mAttr[1]) {
                return String(mAttr[1]).replace(/^\s+|\s+$/g, "");
            }
        } catch (rxErr) {
            return "";
        }
        return "";
    }

    function getDocPathInfo(doc) {
        var info = { isSaved: false, docPath: "" };
        try {
            var f = doc.fullName;
            if (f && f.fsName) {
                info.isSaved = true;
                info.docPath = String(f.fsName);
            }
        } catch (err) {
            info.isSaved = false;
            info.docPath = "";
        }
        return info;
    }

    function getDocIdSafe(doc) {
        try {
            return Number(doc.id);
        } catch (err) {
            return 0;
        }
    }

    function getDocDimPx(unitVal) {
        try {
            return Math.round(unitToPx(unitVal));
        } catch (err) {
            return 0;
        }
    }

    function getActiveDocumentIdentity() {
        try {
            if (!app.documents.length) {
                return toJson({
                    ok: true,
                    hasDocument: false,
                    docId: 0,
                    docName: "",
                    docPath: "",
                    isSaved: false,
                    xmpProjectId: "",
                    docWidth: 0,
                    docHeight: 0
                });
            }
            var doc = app.activeDocument;
            var pInfo = getDocPathInfo(doc);
            var xmpId = readXmpProjectIdFromDoc(doc);
            return toJson({
                ok: true,
                hasDocument: true,
                docId: getDocIdSafe(doc),
                docName: String(doc.name),
                docPath: pInfo.docPath,
                isSaved: pInfo.isSaved,
                xmpProjectId: xmpId,
                docWidth: getDocDimPx(doc.width),
                docHeight: getDocDimPx(doc.height)
            });
        } catch (err) {
            return errorJson("getActiveDocumentIdentity failed: " + err);
        }
    }

    function stampProjectId(projectId) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            var pid = String(projectId || "");
            if (!pid) {
                return errorJson("Missing projectId");
            }
            var doc = app.activeDocument;
            if (!loadXmpLib()) {
                return errorJson("AdobeXMPScript unavailable");
            }
            var raw = "";
            try {
                raw = String(doc.xmpMetadata.rawData || "");
            } catch (rawErr) {
                raw = "";
            }
            XMPMeta.registerNamespace(XMP_PROJECT_NS, XMP_PROJECT_PREFIX);
            var xmp = raw ? new XMPMeta(raw) : new XMPMeta();
            xmp.setProperty(XMP_PROJECT_NS, XMP_PROJECT_PROP, pid);
            doc.xmpMetadata.rawData = xmp.serialize();
            return toJson({
                ok: true,
                projectId: pid,
                method: "AdobeXMPScript"
            });
        } catch (err) {
            return errorJson("stampProjectId failed: " + err);
        }
    }

    function restoreSelectionRect(bboxJson) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            var bbox = (typeof bboxJson === "string") ? JSON.parse(bboxJson) : bboxJson;
            if (!bbox || bbox.length !== 4) {
                return errorJson("Invalid selection bbox");
            }
            return withPixelRulers(function () {
                var doc = app.activeDocument;
                var docW = Math.round(unitToPx(doc.width));
                var docH = Math.round(unitToPx(doc.height));
                var x1 = clampInt(Math.floor(Number(bbox[0])), 0, docW);
                var y1 = clampInt(Math.floor(Number(bbox[1])), 0, docH);
                var x2 = clampInt(Math.ceil(Number(bbox[2])), 0, docW);
                var y2 = clampInt(Math.ceil(Number(bbox[3])), 0, docH);
                if (x2 <= x1 || y2 <= y1) {
                    return errorJson("Selection bbox is outside current document bounds");
                }
                var region = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
                doc.selection.select(region, SelectionType.REPLACE, 0, false);
                return toJson({
                    ok: true,
                    bbox: [x1, y1, x2, y2]
                });
            });
        } catch (err) {
            return errorJson("restoreSelectionRect failed: " + err);
        }
    }

    function getDocumentContext() {
        try {
            if (!app.documents.length) {
                return toJson({ ok: false, hasDocument: false, error: "No active document" });
            }
            return withPixelRulers(function () {
                var doc = app.activeDocument;
                var docW = Math.round(unitToPx(doc.width));
                var docH = Math.round(unitToPx(doc.height));
                var hasSel = hasActiveSelection(doc);
                var bounds = hasSel ? getSelectionBoundsInt(doc) : null;
                var hasMask = false;
                var maskSource = "none";

                if (hasSel && bounds) {
                    maskSource = "selection";
                } else {
                    hasMask = !!(doc.activeLayer && hasLayerMask(doc.activeLayer));
                    if (hasMask) {
                        var maskBounds = getLayerMaskBoundsInt(doc);
                        if (maskBounds) {
                            bounds = maskBounds;
                            maskSource = "layer_mask";
                        }
                    }
                }

                var isEmpty = isDocumentEmptyCanvas(doc);
                var hasTrans = hasDocumentTransparency(doc);
                var isExpand = (maskSource === "selection" && bounds)
                    ? detectLayerMaskOrSelectionEmpty(doc, bounds)
                    : false;

                var detectedMode = "global_edit";
                if (isEmpty) {
                    detectedMode = "text_to_image";
                } else if (isExpand) {
                    detectedMode = "generative_expand";
                } else if (bounds && (maskSource === "selection" || maskSource === "layer_mask")) {
                    detectedMode = "generative_fill";
                }

                var activeName = "";
                try {
                    activeName = doc.activeLayer ? String(doc.activeLayer.name) : "";
                } catch (eName) {
                    activeName = "";
                }

                var pInfo = getDocPathInfo(doc);
                var xmpId = readXmpProjectIdFromDoc(doc);

                return toJson({
                    ok: true,
                    hasDocument: true,
                    docId: getDocIdSafe(doc),
                    docName: String(doc.name),
                    docPath: pInfo.docPath,
                    isSaved: pInfo.isSaved,
                    xmpProjectId: xmpId,
                    docWidth: docW,
                    docHeight: docH,
                    resolution: Number(doc.resolution),
                    activeLayerName: activeName,
                    hasSelection: (maskSource === "selection" && !!bounds),
                    hasLayerMask: hasMask,
                    maskSource: maskSource,
                    selectionBounds: bounds,
                    hasEmptyCanvas: isEmpty,
                    hasTransparency: hasTrans,
                    isExpandDetected: isExpand,
                    detectedMode: detectedMode
                });
            });
        } catch (err) {
            return errorJson("getDocumentContext failed: " + err);
        }
    }

    function exportDualViewAssets(workDir, paddingRatio, expandDetect, keepChannel, overrideBbox) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            return withPixelRulers(function () {
                var doc = app.activeDocument;
                var prevLayer = null;
                try {
                    prevLayer = doc.activeLayer;
                } catch (prevErr) {
                    prevLayer = null;
                }
                var shouldKeepChannel = (keepChannel !== false);
                var docW = Math.round(unitToPx(doc.width));
                var docH = Math.round(unitToPx(doc.height));
                var pad = Number(paddingRatio);
                if (isNaN(pad) || pad < 0) {
                    pad = 0.35;
                }
                if (pad > 2.0) {
                    pad = 2.0;
                }

                try {
                    ensureFolder(workDir);

                    var hasSel = hasActiveSelection(doc);
                    var selBounds = hasSel ? getSelectionBoundsInt(doc) : null;
                    var maskSource = "none";

                    if (hasSel && selBounds) {
                        maskSource = "selection";
                    } else if (doc.activeLayer && loadActiveLayerMaskAsSelection(doc)) {
                        selBounds = getSelectionBoundsInt(doc);
                        if (selBounds) {
                            maskSource = "layer_mask";
                        }
                    }

                    var isExpand = false;
                    if (expandDetect && maskSource === "selection" && selBounds) {
                        isExpand = detectLayerMaskOrSelectionEmpty(doc, selBounds);
                    }

                    if (selBounds) {
                        storeCurrentSelection(doc);
                    }

                    var bbox;
                    if (selBounds) {
                        if (
                            overrideBbox &&
                            overrideBbox.length === 4 &&
                            Number(overrideBbox[2]) > Number(overrideBbox[0]) &&
                            Number(overrideBbox[3]) > Number(overrideBbox[1])
                        ) {
                            var ox1 = clampInt(Math.round(Number(overrideBbox[0])), 0, docW);
                            var oy1 = clampInt(Math.round(Number(overrideBbox[1])), 0, docH);
                            var ox2 = clampInt(Math.round(Number(overrideBbox[2])), 0, docW);
                            var oy2 = clampInt(Math.round(Number(overrideBbox[3])), 0, docH);
                            ox1 = Math.min(ox1, selBounds[0]);
                            oy1 = Math.min(oy1, selBounds[1]);
                            ox2 = Math.max(ox2, selBounds[2]);
                            oy2 = Math.max(oy2, selBounds[3]);
                            bbox = [ox1, oy1, ox2, oy2];
                        } else {
                            var selW = selBounds[2] - selBounds[0];
                            var selH = selBounds[3] - selBounds[1];
                            var padX = Math.round(selW * pad);
                            var padY = Math.round(selH * pad);
                            var x1 = clampInt(selBounds[0] - padX, 0, docW);
                            var y1 = clampInt(selBounds[1] - padY, 0, docH);
                            var x2 = clampInt(selBounds[2] + padX, 0, docW);
                            var y2 = clampInt(selBounds[3] + padY, 0, docH);
                            bbox = [x1, y1, x2, y2];
                        }
                    } else {
                        bbox = [0, 0, docW, docH];
                    }

                    var cropW = bbox[2] - bbox[0];
                    var cropH = bbox[3] - bbox[1];
                    var cropFile = new File(workDir + "/local_crop.png");
                    var maskFile = new File(workDir + "/local_mask.png");
                    var overviewFile = new File(workDir + "/global_overview.png");

                    var cropRes = exportMaskedRgbaCrop(doc, bbox, cropFile);
                    if (!cropRes.ok) {
                        return errorJson("local_crop export failed: " + cropRes.error);
                    }

                    var maskDoc = null;
                    try {
                        if (selBounds) {
                            maskDoc = makeBlackSelectionDoc(cropW, cropH, doc.resolution, doc, bbox);
                        } else {
                            maskDoc = app.documents.add(
                                cropW,
                                cropH,
                                doc.resolution,
                                "__qwen_full_mask__",
                                NewDocumentMode.RGB,
                                DocumentFill.WHITE,
                                1.0,
                                BitsPerChannelType.EIGHT
                            );
                        }
                        app.activeDocument = maskDoc;
                        savePngRgba(maskDoc, maskFile);
                        maskDoc.close(SaveOptions.DONOTSAVECHANGES);
                        maskDoc = null;
                    } catch (maskErr) {
                        if (maskDoc) {
                            try { maskDoc.close(SaveOptions.DONOTSAVECHANGES); } catch (me2) {}
                        }
                        return errorJson("local_mask export failed: " + maskErr);
                    }

                    var selArea = selBounds ? ((selBounds[2] - selBounds[0]) * (selBounds[3] - selBounds[1])) : (docW * docH);
                    var docArea = Math.max(1, docW * docH);
                    var skipOverview = (!selBounds) || ((selArea / docArea) >= SKIP_OVERVIEW_RATIO);

                    var overviewPath = "";
                    if (!skipOverview) {
                        var ovRes = exportGlobalOverview(doc, overviewFile, OVERVIEW_MAX_DIM);
                        if (ovRes.ok) {
                            overviewPath = overviewFile.fsName;
                        }
                    }

                    var contextPreviewPath = "";
                    var contextBbox = null;
                    if (selBounds) {
                        var cSelW = selBounds[2] - selBounds[0];
                        var cSelH = selBounds[3] - selBounds[1];
                        var padCtxX = Math.max(Math.round(cSelW * 0.95), 260);
                        var padCtxY = Math.max(Math.round(cSelH * 0.95), 260);
                        var cx1 = clampInt(selBounds[0] - padCtxX, 0, docW);
                        var cy1 = clampInt(selBounds[1] - padCtxY, 0, docH);
                        var cx2 = clampInt(selBounds[2] + padCtxX, 0, docW);
                        var cy2 = clampInt(selBounds[3] + padCtxY, 0, docH);
                        if (cx2 > cx1 && cy2 > cy1) {
                            contextBbox = [cx1, cy1, cx2, cy2];
                            var ctxFile = new File(workDir + "/context_preview.png");
                            var ctxRes = exportWideContextPreview(doc, contextBbox, ctxFile, 1440);
                            if (ctxRes.ok) {
                                contextPreviewPath = ctxFile.fsName;
                            }
                        }
                    }

                    /* Restore active document focus and original selection state cleanly. */
                    app.activeDocument = doc;
                    if (maskSource === "selection" && selBounds) {
                        loadStoredSelection(doc);
                    } else if (maskSource === "layer_mask") {
                        try {
                            doc.selection.deselect();
                        } catch (deselRestoreErr) {}
                    }

                    return toJson({
                        ok: true,
                        workDir: new Folder(workDir).fsName,
                        bbox: bbox,
                        selectionBounds: selBounds || [0, 0, docW, docH],
                        maskSource: maskSource,
                        cropWidth: cropW,
                        cropHeight: cropH,
                        docWidth: docW,
                        docHeight: docH,
                        localCropPath: cropFile.fsName,
                        localMaskPath: maskFile.fsName,
                        globalOverviewPath: overviewPath,
                        skipGlobalOverview: skipOverview,
                        contextPreviewPath: contextPreviewPath,
                        contextBbox: contextBbox,
                        hasTransparency: hasDocumentTransparency(doc),
                        isExpand: isExpand
                    });
                } finally {
                    try {
                        app.activeDocument = doc;
                    } catch (docRestoreErr) {}
                    if (!shouldKeepChannel) {
                        removeExistingChannel(doc, SELECTION_CHANNEL_NAME);
                    }
                    restoreRgbChannels(doc);
                    if (prevLayer) {
                        try {
                            doc.activeLayer = prevLayer;
                        } catch (layerRestoreErr) {}
                    }
                }
            });
        } catch (err) {
            return errorJson("exportDualViewAssets failed: " + err);
        }
    }

    function exportActiveLayerAsRef(outPath) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            return withPixelRulers(function () {
                var doc = app.activeDocument;
                var layer = doc.activeLayer;
                var layerName = String(layer.name);
                var lb = layer.bounds;
                var lx1 = Math.floor(unitToPx(lb[0]));
                var ly1 = Math.floor(unitToPx(lb[1]));
                var lx2 = Math.ceil(unitToPx(lb[2]));
                var ly2 = Math.ceil(unitToPx(lb[3]));
                var lw = Math.max(1, lx2 - lx1);
                var lh = Math.max(1, ly2 - ly1);

                var outFile = new File(outPath);
                ensureFolder(outFile.parent.fsName);

                var refDoc = app.documents.add(
                    lw,
                    lh,
                    doc.resolution,
                    "__qwen_ref__",
                    NewDocumentMode.RGB,
                    DocumentFill.TRANSPARENT,
                    1.0,
                    BitsPerChannelType.EIGHT
                );

                app.activeDocument = doc;
                var dupLayer = layer.duplicate(refDoc, ElementPlacement.PLACEATBEGINNING);
                app.activeDocument = refDoc;
                if (dupLayer.isBackgroundLayer) {
                    dupLayer.isBackgroundLayer = false;
                }
                var db = dupLayer.bounds;
                var dx = -Math.round(unitToPx(db[0]));
                var dy = -Math.round(unitToPx(db[1]));
                dupLayer.translate(dx, dy);

                savePngRgba(refDoc, outFile);
                refDoc.close(SaveOptions.DONOTSAVECHANGES);
                app.activeDocument = doc;

                return toJson({
                    ok: true,
                    path: outFile.fsName,
                    name: layerName,
                    width: lw,
                    height: lh
                });
            });
        } catch (err) {
            return errorJson("exportActiveLayerAsRef failed: " + err);
        }
    }

    function alignImportedColorProfile(srcDoc, targetDoc) {
        try {
            if (
                targetDoc &&
                srcDoc &&
                targetDoc.colorProfileType !== ColorProfile.NONE &&
                targetDoc.colorProfileName &&
                srcDoc.colorProfileName !== targetDoc.colorProfileName
            ) {
                srcDoc.colorProfileName = targetDoc.colorProfileName;
            }
        } catch (err) {
            /* Ignore if host version or document mode refuses profile assignment. */
        }
    }

    function alignImportedResolution(srcDoc, targetDoc) {
        try {
            if (
                targetDoc &&
                srcDoc &&
                targetDoc.resolution &&
                srcDoc.resolution &&
                Math.abs(Number(srcDoc.resolution) - Number(targetDoc.resolution)) > 0.01
            ) {
                /* Match DPI metadata with zero pixel resampling so bounds align identically. */
                srcDoc.resizeImage(null, null, Number(targetDoc.resolution), ResampleMethod.NONE);
            }
        } catch (err) {
            /* Ignore if host version refuses metadata-only resolution alignment. */
        }
    }

    function moveActiveLayerByPx(dx, dy) {
        var ix = Math.round(Number(dx));
        var iy = Math.round(Number(dy));
        if (ix === 0 && iy === 0) {
            return;
        }
        try {
            var desc = new ActionDescriptor();
            var ref = new ActionReference();
            ref.putEnumerated(cTID("Lyr "), cTID("Ordn"), cTID("Trgt"));
            desc.putReference(cTID("null"), ref);
            var offset = new ActionDescriptor();
            offset.putUnitDouble(cTID("Hrzn"), cTID("#Pxl"), ix);
            offset.putUnitDouble(cTID("Vrtc"), cTID("#Pxl"), iy);
            desc.putObject(cTID("T   "), cTID("Ofst"), offset);
            executeAction(cTID("move"), desc, DialogModes.NO);
        } catch (err) {
            app.activeDocument.activeLayer.translate(ix, iy);
        }
    }

    function anchorLayerExactPx(doc, layer, targetX, targetY) {
        var tx = Math.round(Number(targetX));
        var ty = Math.round(Number(targetY));
        doc.activeLayer = layer;
        var lb = layer.bounds;
        var curX = Math.round(unitToPx(lb[0]));
        var curY = Math.round(unitToPx(lb[1]));
        var dx = tx - curX;
        var dy = ty - curY;
        if (dx !== 0 || dy !== 0) {
            moveActiveLayerByPx(dx, dy);
        }
        /* Post-move verification pass guarantees 0px drift across Photoshop versions and DPIs. */
        var lb2 = layer.bounds;
        var curX2 = Math.round(unitToPx(lb2[0]));
        var curY2 = Math.round(unitToPx(lb2[1]));
        var dx2 = tx - curX2;
        var dy2 = ty - curY2;
        if (dx2 !== 0 || dy2 !== 0) {
            moveActiveLayerByPx(dx2, dy2);
        }
        var fb = layer.bounds;
        return [Math.round(unitToPx(fb[0])), Math.round(unitToPx(fb[1]))];
    }

    function performImportInternal(pngPath, bboxJson, groupName, varLabel, maskExpandPx) {
        return withPixelRulers(function () {
            var targetDoc = app.activeDocument;
            var imgFile = new File(pngPath);
            var bbox = (typeof bboxJson === "string") ? JSON.parse(bboxJson) : bboxJson;
            var x1 = bbox && bbox.length >= 2 ? Math.round(Number(bbox[0])) : 0;
            var y1 = bbox && bbox.length >= 2 ? Math.round(Number(bbox[1])) : 0;
            var expandPx = Math.round(Number(maskExpandPx) || 0);
            if (expandPx < 0) {
                expandPx = 0;
            }

            var grpName = groupName ? String(groupName) : "[Qwen AI] Result";
            var group = findLayerGroup(targetDoc, grpName);
            var isNewGroup = false;

            if (!group) {
                group = targetDoc.layerSets.add();
                group.name = grpName;
                isNewGroup = true;
            }

            /* Apply original editable Photoshop Layer Mask to the new group if a selection is active or stored. */
            if (isNewGroup) {
                var hadSel = hasActiveSelection(targetDoc);
                if (!hadSel) {
                    hadSel = loadStoredSelection(targetDoc);
                }
                if (hadSel) {
                    if (expandPx > 0) {
                        try {
                            /* Keep Group Mask slightly wider than smoothstep halo so soft edges never clip. */
                            targetDoc.selection.expand(new UnitValue(expandPx + 2, "px"));
                        } catch (expErr) {
                            /* Proceed with original selection if expand fails. */
                        }
                    }
                    try {
                        targetDoc.activeLayer = group;
                        addLayerMaskFromSelection();
                    } catch (maskErr) {
                        /* Proceed safely without group mask if Photoshop refuses. */
                    }
                }
            }
            removeExistingChannel(targetDoc, SELECTION_CHANNEL_NAME);
            restoreRgbChannels(targetDoc);

            /* Open result PNG as RGBA document and preserve internal transparent margin offsets. */
            var srcDoc = app.open(imgFile);
            app.activeDocument = srcDoc;
            alignImportedColorProfile(srcDoc, targetDoc);
            alignImportedResolution(srcDoc, targetDoc);
            var srcLayer = srcDoc.layers[0];
            if (srcLayer.isBackgroundLayer) {
                srcLayer.isBackgroundLayer = false;
            }
            var sb = srcLayer.bounds;
            var padLeft = Math.round(unitToPx(sb[0]));
            var padTop = Math.round(unitToPx(sb[1]));
            var newLayer = srcLayer.duplicate(targetDoc, ElementPlacement.PLACEATBEGINNING);
            srcDoc.close(SaveOptions.DONOTSAVECHANGES);

            app.activeDocument = targetDoc;
            /* Anchor at exact document pixel coordinates BEFORE moving into the masked group. */
            var finalPos = anchorLayerExactPx(targetDoc, newLayer, x1 + padLeft, y1 + padTop);
            newLayer.move(group, ElementPlacement.INSIDE);

            /* Hide sibling variations and label the new variation clearly. */
            var count = group.artLayers.length;
            var label = varLabel ? String(varLabel) : ("Var " + String(count));
            newLayer.name = label;

            var i;
            var activeIdx = 0;
            for (i = 0; i < group.artLayers.length; i++) {
                var item = group.artLayers[i];
                if (item === newLayer) {
                    item.visible = true;
                    activeIdx = i;
                } else {
                    item.visible = false;
                }
            }
            targetDoc.activeLayer = newLayer;

            return toJson({
                ok: true,
                groupName: grpName,
                varLabel: label,
                activeIndex: activeIdx,
                totalVariations: group.artLayers.length,
                anchor: [x1, y1],
                finalBounds: finalPos,
                hasGroupMask: hasLayerMask(group)
            });
        });
    }

    function importFinalResultSafe(pngPath, bboxJson, groupName, varLabel, maskExpandPx) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            var imgFile = new File(pngPath);
            if (!imgFile.exists) {
                return errorJson("Result PNG not found: " + pngPath);
            }
            global.__qwenPendingImport = {
                pngPath: pngPath,
                bboxJson: bboxJson,
                groupName: groupName,
                varLabel: varLabel,
                maskExpandPx: maskExpandPx || 0,
                resultJson: ""
            };
            global.__qwenRunPendingImport = function () {
                var p = global.__qwenPendingImport;
                p.resultJson = performImportInternal(p.pngPath, p.bboxJson, p.groupName, p.varLabel, p.maskExpandPx);
            };
            app.activeDocument.suspendHistory("Qwen AI: " + String(varLabel || "Import"), "$.global.__qwenRunPendingImport()");
            var out = global.__qwenPendingImport.resultJson;
            global.__qwenPendingImport = null;
            return out || errorJson("Import produced no result");
        } catch (err) {
            global.__qwenPendingImport = null;
            return errorJson("importFinalResult failed: " + err);
        }
    }

    function performAssetImportInternal(pngPath, groupName, varLabel) {
        return withPixelRulers(function () {
            var targetDoc = app.activeDocument;
            var imgFile = new File(pngPath);
            var grpName = groupName ? String(groupName) : "[Qwen Asset] Result";
            var group = findLayerGroup(targetDoc, grpName);
            if (!group) {
                group = targetDoc.layerSets.add();
                group.name = grpName;
            }

            /* Never attach a Layer Mask or read selection for mask-free transparent assets. */
            var srcDoc = app.open(imgFile);
            app.activeDocument = srcDoc;
            alignImportedColorProfile(srcDoc, targetDoc);
            alignImportedResolution(srcDoc, targetDoc);
            var srcLayer = srcDoc.layers[0];
            if (srcLayer.isBackgroundLayer) {
                srcLayer.isBackgroundLayer = false;
            }
            var newLayer = srcLayer.duplicate(targetDoc, ElementPlacement.PLACEATBEGINNING);
            srcDoc.close(SaveOptions.DONOTSAVECHANGES);

            app.activeDocument = targetDoc;
            /* Center the imported RGBA asset on the active document canvas with exact #Pxl move. */
            var docW = Math.round(unitToPx(targetDoc.width));
            var docH = Math.round(unitToPx(targetDoc.height));
            var lb = newLayer.bounds;
            var layerW = unitToPx(lb[2]) - unitToPx(lb[0]);
            var layerH = unitToPx(lb[3]) - unitToPx(lb[1]);
            var tx = Math.round((docW - layerW) / 2);
            var ty = Math.round((docH - layerH) / 2);
            anchorLayerExactPx(targetDoc, newLayer, tx, ty);
            newLayer.move(group, ElementPlacement.INSIDE);

            var count = group.artLayers.length;
            var label = varLabel ? String(varLabel) : ("Asset " + String(count));
            newLayer.name = label;

            var i;
            var activeIdx = 0;
            for (i = 0; i < group.artLayers.length; i++) {
                var item = group.artLayers[i];
                if (item === newLayer) {
                    item.visible = true;
                    activeIdx = i;
                } else {
                    item.visible = false;
                }
            }
            targetDoc.activeLayer = newLayer;
            restoreRgbChannels(targetDoc);

            return toJson({
                ok: true,
                createdNewDoc: false,
                groupName: grpName,
                varLabel: label,
                activeIndex: activeIdx,
                totalVariations: group.artLayers.length,
                hasGroupMask: false
            });
        });
    }

    function importTransparentAssetSafe(pngPath, groupName, varLabel) {
        try {
            var imgFile = new File(pngPath);
            if (!imgFile.exists) {
                return errorJson("Asset PNG not found: " + pngPath);
            }
            if (!app.documents.length) {
                var newDoc = app.open(imgFile);
                app.activeDocument = newDoc;
                var baseLayer = newDoc.layers[0];
                if (baseLayer.isBackgroundLayer) {
                    baseLayer.isBackgroundLayer = false;
                }
                var docLabel = varLabel ? String(varLabel) : "Asset 1";
                baseLayer.name = docLabel;
                restoreRgbChannels(newDoc);
                return toJson({
                    ok: true,
                    createdNewDoc: true,
                    groupName: "",
                    varLabel: docLabel,
                    activeIndex: 0,
                    totalVariations: 1,
                    hasGroupMask: false
                });
            }
            global.__qwenPendingAsset = {
                pngPath: pngPath,
                groupName: groupName,
                varLabel: varLabel,
                resultJson: ""
            };
            global.__qwenRunPendingAsset = function () {
                var p = global.__qwenPendingAsset;
                p.resultJson = performAssetImportInternal(p.pngPath, p.groupName, p.varLabel);
            };
            app.activeDocument.suspendHistory("Qwen AI: " + String(varLabel || "Asset"), "$.global.__qwenRunPendingAsset()");
            var out = global.__qwenPendingAsset.resultJson;
            global.__qwenPendingAsset = null;
            return out || errorJson("Asset import produced no result");
        } catch (err) {
            global.__qwenPendingAsset = null;
            return errorJson("importTransparentAsset failed: " + err);
        }
    }

    function switchVariation(groupName, targetIndex) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            var doc = app.activeDocument;
            var group = findLayerGroup(doc, String(groupName));
            if (!group) {
                return errorJson("Layer group not found: " + groupName);
            }
            var total = group.artLayers.length;
            if (total === 0) {
                return errorJson("No variation layers inside group");
            }
            var idx = clampInt(targetIndex, 0, total - 1);
            var i;
            var activeName = "";
            for (i = 0; i < total; i++) {
                var isTarget = (i === idx);
                group.artLayers[i].visible = isTarget;
                if (isTarget) {
                    doc.activeLayer = group.artLayers[i];
                    activeName = String(group.artLayers[i].name);
                }
            }
            return toJson({
                ok: true,
                groupName: String(groupName),
                activeIndex: idx,
                totalVariations: total,
                varLabel: activeName
            });
        } catch (err) {
            return errorJson("switchVariation failed: " + err);
        }
    }

    function getVariationList(groupName) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            var doc = app.activeDocument;
            var group = findLayerGroup(doc, String(groupName));
            if (!group) {
                return toJson({ ok: true, groupName: String(groupName), layers: [], activeIndex: 0 });
            }
            var layers = [];
            var activeIndex = 0;
            var i;
            for (i = 0; i < group.artLayers.length; i++) {
                var lyr = group.artLayers[i];
                layers.push({ name: String(lyr.name), visible: !!lyr.visible });
                if (lyr.visible) {
                    activeIndex = i;
                }
            }
            return toJson({
                ok: true,
                groupName: String(groupName),
                layers: layers,
                activeIndex: activeIndex,
                totalVariations: layers.length
            });
        } catch (err) {
            return errorJson("getVariationList failed: " + err);
        }
    }

    function browseImageFile() {
        try {
            var res = File.openDialog("Select reference image(s)", "Images:*.png;*.jpg;*.jpeg;*.webp;*.tif;*.tiff;*.bmp", true);
            if (!res) {
                return toJson({ ok: true, cancelled: true, files: [], path: "", name: "" });
            }
            var list = [];
            var isArr = (Object.prototype.toString.call(res) === "[object Array]") ||
                (typeof res.length === "number" && typeof res.fsName !== "string");
            if (isArr) {
                var i;
                for (i = 0; i < res.length; i++) {
                    if (res[i] && res[i].fsName) {
                        list.push({
                            name: String(res[i].name || ""),
                            path: String(res[i].fsName)
                        });
                    }
                }
            } else if (res.fsName) {
                list.push({
                    name: String(res.name || ""),
                    path: String(res.fsName)
                });
            }
            if (list.length === 0) {
                return toJson({ ok: true, cancelled: true, files: [], path: "", name: "" });
            }
            return toJson({
                ok: true,
                cancelled: false,
                files: list,
                name: list[0].name,
                path: list[0].path
            });
        } catch (err) {
            return errorJson("browseImageFile failed: " + err);
        }
    }

    function exportSelectionAsRef(outPath) {
        try {
            if (!app.documents.length) {
                return errorJson("No active document");
            }
            return withPixelRulers(function () {
                var doc = app.activeDocument;
                var prevLayer = null;
                try {
                    prevLayer = doc.activeLayer;
                } catch (prevErr) {
                    prevLayer = null;
                }
                var maskSource = "none";
                var selBounds = null;
                var dupDoc = null;

                try {
                    if (hasActiveSelection(doc)) {
                        selBounds = getSelectionBoundsInt(doc);
                        if (selBounds) {
                            maskSource = "selection";
                        }
                    }
                    if (!selBounds && doc.activeLayer && loadActiveLayerMaskAsSelection(doc)) {
                        selBounds = getSelectionBoundsInt(doc);
                        if (selBounds) {
                            maskSource = "layer_mask";
                        }
                    }
                    if (!selBounds) {
                        return errorJson("No active selection to capture");
                    }

                    var selW = Math.max(1, selBounds[2] - selBounds[0]);
                    var selH = Math.max(1, selBounds[3] - selBounds[1]);
                    var outFile = new File(outPath);
                    ensureFolder(outFile.parent.fsName);

                    dupDoc = doc.duplicate("__qwen_sel_ref__", false);
                    app.activeDocument = dupDoc;

                    var i;
                    for (i = dupDoc.layers.length - 1; i >= 0; i--) {
                        try {
                            if (!dupDoc.layers[i].visible) {
                                dupDoc.layers[i].remove();
                            } else if (dupDoc.layers[i].isBackgroundLayer) {
                                dupDoc.layers[i].isBackgroundLayer = false;
                            }
                        } catch (cleanErr) {}
                    }
                    if (dupDoc.layers.length === 0) {
                        return errorJson("No visible layers inside selection");
                    }
                    try {
                        if (dupDoc.layers.length > 1) {
                            dupDoc.mergeVisibleLayers();
                        }
                    } catch (mergeErr) {}
                    if (dupDoc.layers.length > 0) {
                        try {
                            if (dupDoc.layers[0].isBackgroundLayer) {
                                dupDoc.layers[0].isBackgroundLayer = false;
                            }
                            dupDoc.activeLayer = dupDoc.layers[0];
                        } catch (unlockErr) {}
                    }

                    try {
                        dupDoc.selection.invert();
                        dupDoc.selection.clear();
                    } catch (invErr) {
                        /* Full-canvas selection leaves empty inverse selection. */
                    }
                    try {
                        dupDoc.selection.deselect();
                    } catch (deselDupErr) {}

                    removeExistingChannel(dupDoc, SELECTION_CHANNEL_NAME);
                    dupDoc.crop(makePxBounds(selBounds));
                    if (dupDoc.bitsPerChannel !== BitsPerChannelType.EIGHT) {
                        dupDoc.bitsPerChannel = BitsPerChannelType.EIGHT;
                    }
                    if (dupDoc.mode !== DocumentMode.RGB) {
                        dupDoc.changeMode(ChangeMode.RGB);
                    }
                    savePngRgba(dupDoc, outFile);
                    dupDoc.close(SaveOptions.DONOTSAVECHANGES);
                    dupDoc = null;

                    return toJson({
                        ok: true,
                        path: outFile.fsName,
                        name: "Sel " + selW + "x" + selH,
                        width: selW,
                        height: selH
                    });
                } finally {
                    if (dupDoc) {
                        try { dupDoc.close(SaveOptions.DONOTSAVECHANGES); } catch (closeDupErr) {}
                    }
                    try {
                        app.activeDocument = doc;
                    } catch (docRestoreErr) {}
                    if (maskSource === "layer_mask") {
                        try {
                            doc.selection.deselect();
                        } catch (deselRestoreErr) {}
                    }
                    restoreRgbChannels(doc);
                    if (prevLayer) {
                        try {
                            doc.activeLayer = prevLayer;
                        } catch (layerRestoreErr) {}
                    }
                }
            });
        } catch (err) {
            return errorJson("exportSelectionAsRef failed: " + err);
        }
    }

    global.QwenHost = {
        getActiveDocumentIdentity: getActiveDocumentIdentity,
        stampProjectId: stampProjectId,
        restoreSelectionRect: restoreSelectionRect,
        getDocumentContext: getDocumentContext,
        exportDualViewAssets: exportDualViewAssets,
        exportActiveLayerAsRef: exportActiveLayerAsRef,
        exportSelectionAsRef: exportSelectionAsRef,
        importFinalResult: importFinalResultSafe,
        importTransparentAsset: importTransparentAssetSafe,
        switchVariation: switchVariation,
        getVariationList: getVariationList,
        browseImageFile: browseImageFile
    };
})($.global);
