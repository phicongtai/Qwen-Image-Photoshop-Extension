/* Strict ES5 Photoshop Project Memory / Render History storage module (CSXS 6+ safe). */
(function (global) {
    "use strict";

    var MAX_ENTRIES_PER_PROJECT = 60;
    var THUMB_MAX_SIDE = 256;
    var THUMB_JPEG_QUALITY = 0.82;
    var INDEX_FILE = "index.json";
    var MANIFEST_FILE = "manifest.json";
    var THUMBS_DIR = "thumbs";

    var _fs = null;
    var _path = null;
    var _crypto = null;
    var _proc = null;
    var _memoryDir = "";
    var _hasNode = false;
    var _memIndex = { version: 1, pathHashes: {}, projects: {} };
    var _memManifests = {};

    function getNodeRequireSafe() {
        if (global.QwenConfigLoader && typeof global.QwenConfigLoader.getNodeRequire === "function") {
            return global.QwenConfigLoader.getNodeRequire();
        }
        if (typeof global.cep_node !== "undefined" && typeof global.cep_node.require === "function") {
            return global.cep_node.require;
        }
        if (typeof global.require === "function") {
            return global.require;
        }
        return null;
    }

    function initNodeMods() {
        var req = getNodeRequireSafe();
        if (!req) {
            _hasNode = false;
            return false;
        }
        try {
            _fs = req("fs");
            _path = req("path");
            _crypto = req("crypto");
            if (typeof global.process !== "undefined") {
                _proc = global.process;
            } else if (typeof global.cep_node !== "undefined" && global.cep_node.process) {
                _proc = global.cep_node.process;
            }
            _hasNode = !!(_fs && _path);
            return _hasNode;
        } catch (err) {
            _fs = null;
            _path = null;
            _crypto = null;
            _hasNode = false;
            return false;
        }
    }

    function ensureDirRecursive(dirPath) {
        if (!_hasNode || !dirPath) {
            return false;
        }
        var normalized = _path.normalize(dirPath);
        if (_fs.existsSync(normalized)) {
            return true;
        }
        var parent = _path.dirname(normalized);
        if (parent && parent !== normalized && !_fs.existsSync(parent)) {
            ensureDirRecursive(parent);
        }
        try {
            _fs.mkdirSync(normalized);
        } catch (err) {
            if (!_fs.existsSync(normalized)) {
                return false;
            }
        }
        return true;
    }

    function safeUnlink(filePath) {
        if (!_hasNode || !filePath) {
            return;
        }
        try {
            if (_fs.existsSync(filePath)) {
                _fs.unlinkSync(filePath);
            }
        } catch (err) {
            /* Ignore missing or locked file. */
        }
    }

    function atomicWriteBuffer(filePath, data) {
        if (!_hasNode || !filePath) {
            return false;
        }
        var dir = _path.dirname(filePath);
        if (!ensureDirRecursive(dir)) {
            return false;
        }
        var suffix = String((new Date()).getTime()) + "_" + String(Math.floor(Math.random() * 100000));
        var tmpPath = filePath + ".tmp." + suffix;
        try {
            _fs.writeFileSync(tmpPath, data);
            try {
                _fs.renameSync(tmpPath, filePath);
            } catch (renErr) {
                safeUnlink(filePath);
                _fs.renameSync(tmpPath, filePath);
            }
            return true;
        } catch (err) {
            safeUnlink(tmpPath);
            return false;
        }
    }

    function atomicWriteJson(filePath, obj) {
        if (!_hasNode || !filePath) {
            return false;
        }
        var text = "";
        try {
            text = JSON.stringify(obj, null, 2);
        } catch (serErr) {
            return false;
        }
        var dir = _path.dirname(filePath);
        if (!ensureDirRecursive(dir)) {
            return false;
        }
        var suffix = String((new Date()).getTime()) + "_" + String(Math.floor(Math.random() * 100000));
        var tmpPath = filePath + ".tmp." + suffix;
        try {
            _fs.writeFileSync(tmpPath, text, "utf8");
            try {
                _fs.renameSync(tmpPath, filePath);
            } catch (renErr) {
                safeUnlink(filePath);
                _fs.renameSync(tmpPath, filePath);
            }
            return true;
        } catch (err) {
            safeUnlink(tmpPath);
            return false;
        }
    }

    function readJsonSafe(filePath, fallback) {
        if (!_hasNode || !filePath) {
            return fallback;
        }
        try {
            if (!_fs.existsSync(filePath)) {
                return fallback;
            }
            var text = _fs.readFileSync(filePath, "utf8");
            var parsed = JSON.parse(text);
            return (parsed && typeof parsed === "object") ? parsed : fallback;
        } catch (err) {
            return fallback;
        }
    }

    function sanitizeId(raw) {
        var cleaned = String(raw || "").replace(/[^a-zA-Z0-9_\-]/g, "_");
        if (cleaned.length > 96) {
            cleaned = cleaned.slice(0, 96);
        }
        return cleaned || "unknown";
    }

    function generateEntryId() {
        var ts = (new Date()).getTime().toString(36);
        var rand = Math.floor(Math.random() * 1679616).toString(36);
        return "ent_" + ts + "_" + rand;
    }

    function normalizePathForHash(filePath) {
        var s = String(filePath || "").replace(/^\s+|\s+$/g, "");
        if (!s) {
            return "";
        }
        s = s.replace(/\\/g, "/");
        var isWin = (_proc && _proc.platform === "win32") || (/^[a-zA-Z]:\//.test(s));
        if (isWin) {
            s = s.toLowerCase();
        }
        return s;
    }

    function sha1Hex16(input) {
        var normalized = String(input || "");
        if (_crypto && typeof _crypto.createHash === "function") {
            return _crypto.createHash("sha1").update(normalized, "utf8").digest("hex").slice(0, 16);
        }
        /* Minimal non-crypto deterministic fallback hash if crypto module is unavailable. */
        var h1 = 0x811c9dc5;
        var h2 = 0x01000193;
        var i;
        for (i = 0; i < normalized.length; i++) {
            var ch = normalized.charCodeAt(i);
            h1 ^= ch;
            h1 = (h1 * 16777619) >>> 0;
            h2 ^= (ch + i);
            h2 = (h2 * 2246822519) >>> 0;
        }
        var hex1 = ("00000000" + h1.toString(16)).slice(-8);
        var hex2 = ("00000000" + h2.toString(16)).slice(-8);
        return (hex1 + hex2).slice(0, 16);
    }

    function getPathHash(docPath) {
        var norm = normalizePathForHash(docPath);
        if (!norm) {
            return "";
        }
        return sha1Hex16(norm);
    }

    function getIndexFilePath() {
        return (_hasNode && _memoryDir) ? _path.join(_memoryDir, INDEX_FILE) : "";
    }

    function getProjectDir(projectId) {
        return (_hasNode && _memoryDir && projectId) ? _path.join(_memoryDir, sanitizeId(projectId)) : "";
    }

    function getManifestFilePath(projectId) {
        var pDir = getProjectDir(projectId);
        return pDir ? _path.join(pDir, MANIFEST_FILE) : "";
    }

    function getThumbsDir(projectId) {
        var pDir = getProjectDir(projectId);
        return pDir ? _path.join(pDir, THUMBS_DIR) : "";
    }

    function readIndex() {
        var idx;
        if (!_hasNode || !_memoryDir) {
            idx = _memIndex;
        } else {
            idx = readJsonSafe(getIndexFilePath(), null);
            if (!idx) {
                idx = { version: 1, pathHashes: {}, projects: {} };
            }
        }
        if (!idx.pathHashes || typeof idx.pathHashes !== "object") {
            idx.pathHashes = {};
        }
        if (!idx.projects || typeof idx.projects !== "object") {
            idx.projects = {};
        }
        if (!idx.version) {
            idx.version = 1;
        }
        return idx;
    }

    function writeIndex(idx) {
        if (!_hasNode || !_memoryDir) {
            _memIndex = idx;
            return true;
        }
        return atomicWriteJson(getIndexFilePath(), idx);
    }

    function createEmptyManifest(projectId, identity) {
        return {
            version: 1,
            projectId: sanitizeId(projectId),
            docName: (identity && identity.docName) ? String(identity.docName) : "",
            docPath: (identity && identity.docPath) ? String(identity.docPath) : "",
            xmpProjectId: (identity && identity.xmpProjectId) ? String(identity.xmpProjectId) : "",
            updatedAt: (new Date()).getTime(),
            entries: []
        };
    }

    function readManifest(projectId, identity) {
        var pid = sanitizeId(projectId);
        var manifest;
        if (!_hasNode || !_memoryDir) {
            manifest = _memManifests[pid] || createEmptyManifest(pid, identity);
        } else {
            manifest = readJsonSafe(getManifestFilePath(pid), null);
            if (!manifest) {
                manifest = createEmptyManifest(pid, identity);
            }
        }
        if (!manifest.entries || Object.prototype.toString.call(manifest.entries) !== "[object Array]") {
            manifest.entries = [];
        }
        manifest.projectId = pid;
        return manifest;
    }

    function writeManifest(projectId, manifest) {
        var pid = sanitizeId(projectId);
        manifest.projectId = pid;
        manifest.updatedAt = (new Date()).getTime();
        if (!_hasNode || !_memoryDir) {
            _memManifests[pid] = manifest;
            return true;
        }
        return atomicWriteJson(getManifestFilePath(pid), manifest);
    }

    function getMimeTypeForPath(filePath) {
        var lower = String(filePath || "").toLowerCase();
        if (lower.slice(-4) === ".jpg" || lower.slice(-5) === ".jpeg") {
            return "image/jpeg";
        }
        if (lower.slice(-5) === ".webp") {
            return "image/webp";
        }
        return "image/png";
    }

    function base64ToBuffer(b64) {
        if (typeof Buffer !== "undefined" && typeof Buffer.from === "function") {
            return Buffer.from(b64, "base64");
        }
        return new Buffer(b64, "base64");
    }

    function generateThumbnail(projectId, entryId, sourceImagePath, preserveRgba, callback) {
        var ext = preserveRgba ? ".png" : ".jpg";
        var thumbFile = sanitizeId(entryId) + ext;
        if (!_hasNode || !_memoryDir) {
            callback(null, { thumbFile: thumbFile });
            return;
        }
        if (!sourceImagePath) {
            callback(new Error("Missing source image path"), null);
            return;
        }
        var exists = false;
        try {
            exists = _fs.existsSync(sourceImagePath);
        } catch (exErr) {
            exists = false;
        }
        if (!exists) {
            callback(new Error("Source image not found: " + sourceImagePath), null);
            return;
        }
        var thumbsDir = getThumbsDir(projectId);
        if (!ensureDirRecursive(thumbsDir)) {
            callback(new Error("Failed to create thumbs directory"), null);
            return;
        }
        var destPath = _path.join(thumbsDir, thumbFile);

        var rawBuf = null;
        try {
            rawBuf = _fs.readFileSync(sourceImagePath);
        } catch (readErr) {
            callback(new Error("Failed to read source image: " + readErr), null);
            return;
        }

        var canUseCanvas = (
            typeof document !== "undefined" &&
            typeof global.Image !== "undefined" &&
            typeof document.createElement === "function"
        );

        if (!canUseCanvas) {
            /* Node-only / headless fallback: keep original format bytes in thumbs dir. */
            var rawExtMatch = String(sourceImagePath).match(/\.(png|jpg|jpeg|webp)$/i);
            var fallbackExt = rawExtMatch ? ("." + rawExtMatch[1].toLowerCase()) : ext;
            if (fallbackExt === ".jpeg") {
                fallbackExt = ".jpg";
            }
            var fallbackFile = sanitizeId(entryId) + fallbackExt;
            var fallbackDest = _path.join(thumbsDir, fallbackFile);
            if (atomicWriteBuffer(fallbackDest, rawBuf)) {
                callback(null, { thumbFile: fallbackFile });
            } else {
                callback(new Error("Failed to write thumbnail file"), null);
            }
            return;
        }

        var mime = getMimeTypeForPath(sourceImagePath);
        var dataUrlIn = "data:" + mime + ";base64," + rawBuf.toString("base64");
        var img = new global.Image();
        var done = false;

        function finishOnce(err, info) {
            if (done) {
                return;
            }
            done = true;
            callback(err, info);
        }

        img.onload = function () {
            try {
                var w = img.naturalWidth || img.width || 1;
                var h = img.naturalHeight || img.height || 1;
                var maxSide = (w > h) ? w : h;
                var targetW = w;
                var targetH = h;
                if (maxSide > THUMB_MAX_SIDE) {
                    var scale = THUMB_MAX_SIDE / maxSide;
                    targetW = Math.max(1, Math.round(w * scale));
                    targetH = Math.max(1, Math.round(h * scale));
                }
                var canvas = document.createElement("canvas");
                canvas.width = targetW;
                canvas.height = targetH;
                var ctx = canvas.getContext("2d");
                if (!preserveRgba) {
                    ctx.fillStyle = "#ffffff";
                    ctx.fillRect(0, 0, targetW, targetH);
                }
                ctx.drawImage(img, 0, 0, targetW, targetH);
                var dataUrlOut = preserveRgba
                    ? canvas.toDataURL("image/png")
                    : canvas.toDataURL("image/jpeg", THUMB_JPEG_QUALITY);
                var commaIdx = dataUrlOut.indexOf(",");
                if (commaIdx < 0) {
                    throw new Error("Invalid canvas data URL");
                }
                var outBuf = base64ToBuffer(dataUrlOut.slice(commaIdx + 1));
                if (!atomicWriteBuffer(destPath, outBuf)) {
                    throw new Error("Failed to write thumbnail file");
                }
                finishOnce(null, { thumbFile: thumbFile, width: targetW, height: targetH });
            } catch (canvasErr) {
                if (atomicWriteBuffer(destPath, rawBuf)) {
                    finishOnce(null, { thumbFile: thumbFile });
                } else {
                    finishOnce(new Error("Thumbnail encoding failed: " + canvasErr), null);
                }
            }
        };

        img.onerror = function () {
            finishOnce(new Error("Failed to decode image for thumbnail"), null);
        };

        img.src = dataUrlIn;
    }

    function unlinkEntryThumb(projectId, entry) {
        if (!_hasNode || !entry || !entry.thumbFile) {
            return;
        }
        var abs = getThumbAbsPath(projectId, entry.thumbFile);
        if (abs) {
            safeUnlink(abs);
        }
    }

    function evictEntriesIfNeeded(projectId, entries) {
        while (entries.length > MAX_ENTRIES_PER_PROJECT) {
            var removeIdx = -1;
            var i;
            /* Priority 1: evict oldest unpinned draft. */
            for (i = entries.length - 1; i >= 0; i--) {
                if (!entries[i].pinned && entries[i].kind === "draft") {
                    removeIdx = i;
                    break;
                }
            }
            /* Priority 2: evict oldest unpinned final. */
            if (removeIdx < 0) {
                for (i = entries.length - 1; i >= 0; i--) {
                    if (!entries[i].pinned) {
                        removeIdx = i;
                        break;
                    }
                }
            }
            if (removeIdx < 0) {
                /* All remaining entries are pinned; keep them. */
                break;
            }
            var evicted = entries.splice(removeIdx, 1)[0];
            unlinkEntryThumb(projectId, evicted);
        }
    }

    function sanitizeRefSpecs(rawSpecs) {
        var out = [];
        if (!rawSpecs || Object.prototype.toString.call(rawSpecs) !== "[object Array]") {
            return out;
        }
        var i;
        for (i = 0; i < rawSpecs.length; i++) {
            var item = rawSpecs[i];
            if (!item || typeof item !== "object" || !item.path) {
                continue;
            }
            out.push({
                name: item.name ? String(item.name) : "",
                path: String(item.path),
                role: item.role ? String(item.role) : "auto"
            });
        }
        return out;
    }

    function cloneEntryWithDefaults(raw, entryId, thumbFile) {
        var out = {};
        var k;
        if (raw && typeof raw === "object") {
            for (k in raw) {
                if (Object.prototype.hasOwnProperty.call(raw, k)) {
                    out[k] = raw[k];
                }
            }
        }
        out.id = entryId;
        out.kind = (out.kind === "final") ? "final" : "draft";
        out.pinned = !!out.pinned;
        out.createdAt = out.createdAt || (new Date()).getTime();
        out.thumbFile = thumbFile || out.thumbFile || "";
        if (Object.prototype.hasOwnProperty.call(out, "ref_specs")) {
            out.ref_specs = sanitizeRefSpecs(out.ref_specs);
        }
        return out;
    }

    function init(memoryDir) {
        initNodeMods();
        _memoryDir = (memoryDir && _hasNode) ? _path.normalize(String(memoryDir)) : String(memoryDir || "");
        if (_hasNode && _memoryDir) {
            ensureDirRecursive(_memoryDir);
        }
        return _hasNode;
    }

    function resolveProjectId(identity) {
        if (!identity || typeof identity !== "object") {
            return "";
        }
        var xmpId = identity.xmpProjectId ? String(identity.xmpProjectId).replace(/^\s+|\s+$/g, "") : "";
        var isSaved = !!(identity.isSaved && identity.docPath);
        var pathHash = isSaved ? getPathHash(identity.docPath) : "";
        var idx = readIndex();

        /* Tier 1: XMP ProjectId (survives renames & moves). */
        if (xmpId) {
            var pidXmp = sanitizeId(xmpId);
            if (pathHash && idx.pathHashes[pathHash] !== pidXmp) {
                idx.pathHashes[pathHash] = pidXmp;
                writeIndex(idx);
            }
            return pidXmp;
        }

        /* Tier 2: Normalized saved path SHA-1 (first 16 hex chars). */
        if (pathHash) {
            if (idx.pathHashes[pathHash]) {
                return sanitizeId(idx.pathHashes[pathHash]);
            }
            var pidPath = "path_" + pathHash;
            idx.pathHashes[pathHash] = pidPath;
            writeIndex(idx);
            return pidPath;
        }

        /* Tier 3: Unsaved document ID. */
        var docId = (identity.docId !== undefined && identity.docId !== null && String(identity.docId) !== "")
            ? String(identity.docId)
            : "0";
        return "unsaved_" + sanitizeId(docId);
    }

    function loadProject(identity) {
        var pid = (typeof identity === "string") ? sanitizeId(identity) : resolveProjectId(identity);
        if (!pid) {
            return { projectId: "", docName: "", entries: [] };
        }
        var manifest = readManifest(pid, (typeof identity === "object") ? identity : null);
        return {
            projectId: pid,
            docName: manifest.docName || ((identity && identity.docName) ? String(identity.docName) : ""),
            entries: manifest.entries.slice(0)
        };
    }

    function saveEntry(identity, entryData, sourceImagePath, callback) {
        var cb = (typeof callback === "function") ? callback : function () {};
        if (!identity) {
            cb(new Error("Missing document identity"), null);
            return;
        }
        var pid = resolveProjectId(identity);
        if (!pid) {
            cb(new Error("Could not resolve projectId"), null);
            return;
        }
        var shouldStampXmp = !!(
            identity.isSaved &&
            identity.docPath &&
            !(identity.xmpProjectId && String(identity.xmpProjectId).length > 0)
        );
        var entryId = (entryData && entryData.id) ? sanitizeId(entryData.id) : generateEntryId();
        var preserveRgba = !!(entryData && entryData.preserve_rgba === true);

        generateThumbnail(pid, entryId, sourceImagePath, preserveRgba, function (thumbErr, thumbInfo) {
            if (thumbErr || !thumbInfo) {
                cb(thumbErr || new Error("Thumbnail creation failed"), null);
                return;
            }
            var manifest = readManifest(pid, identity);
            var entry = cloneEntryWithDefaults(entryData, entryId, thumbInfo.thumbFile);
            manifest.entries.unshift(entry);
            evictEntriesIfNeeded(pid, manifest.entries);

            if (identity.docName) {
                manifest.docName = String(identity.docName);
            }
            if (identity.docPath) {
                manifest.docPath = String(identity.docPath);
            }
            if (identity.xmpProjectId) {
                manifest.xmpProjectId = String(identity.xmpProjectId);
            }

            if (!writeManifest(pid, manifest)) {
                cb(new Error("Failed to write project manifest"), null);
                return;
            }

            var idx = readIndex();
            if (identity.isSaved && identity.docPath) {
                var ph = getPathHash(identity.docPath);
                if (ph) {
                    idx.pathHashes[ph] = pid;
                }
            }
            idx.projects[pid] = {
                docName: manifest.docName || "",
                docPath: manifest.docPath || "",
                entryCount: manifest.entries.length,
                updatedAt: (new Date()).getTime()
            };
            writeIndex(idx);

            cb(null, {
                projectId: pid,
                entry: entry,
                shouldStampXmp: shouldStampXmp
            });
        });
    }

    function deleteEntry(projectId, entryId) {
        var pid = sanitizeId(projectId);
        var manifest = readManifest(pid, null);
        var removed = false;
        var kept = [];
        var i;
        for (i = 0; i < manifest.entries.length; i++) {
            var item = manifest.entries[i];
            if (item && item.id === entryId) {
                unlinkEntryThumb(pid, item);
                removed = true;
            } else {
                kept.push(item);
            }
        }
        if (removed) {
            manifest.entries = kept;
            writeManifest(pid, manifest);
            var idx = readIndex();
            if (idx.projects[pid]) {
                idx.projects[pid].entryCount = kept.length;
                idx.projects[pid].updatedAt = (new Date()).getTime();
                writeIndex(idx);
            }
        }
        return { ok: removed, entries: kept };
    }

    function togglePin(projectId, entryId) {
        var pid = sanitizeId(projectId);
        var manifest = readManifest(pid, null);
        var found = null;
        var i;
        for (i = 0; i < manifest.entries.length; i++) {
            if (manifest.entries[i] && manifest.entries[i].id === entryId) {
                manifest.entries[i].pinned = !manifest.entries[i].pinned;
                found = manifest.entries[i];
                break;
            }
        }
        if (found) {
            writeManifest(pid, manifest);
            return { ok: true, pinned: !!found.pinned, entry: found, entries: manifest.entries.slice(0) };
        }
        return { ok: false, pinned: false, entry: null, entries: manifest.entries.slice(0) };
    }

    function clearProject(projectId, keepPinned) {
        var pid = sanitizeId(projectId);
        var manifest = readManifest(pid, null);
        var kept = [];
        var i;
        for (i = 0; i < manifest.entries.length; i++) {
            var item = manifest.entries[i];
            if (keepPinned && item && item.pinned) {
                kept.push(item);
            } else {
                unlinkEntryThumb(pid, item);
            }
        }
        manifest.entries = kept;
        writeManifest(pid, manifest);
        var idx = readIndex();
        if (idx.projects[pid]) {
            idx.projects[pid].entryCount = kept.length;
            idx.projects[pid].updatedAt = (new Date()).getTime();
            writeIndex(idx);
        }
        return { ok: true, entries: kept };
    }

    function removeDirRecursive(dirPath) {
        if (!_hasNode || !dirPath || !_fs.existsSync(dirPath)) {
            return;
        }
        try {
            var items = _fs.readdirSync(dirPath);
            var i;
            for (i = 0; i < items.length; i++) {
                var full = _path.join(dirPath, items[i]);
                var stat = _fs.statSync(full);
                if (stat.isDirectory()) {
                    removeDirRecursive(full);
                } else {
                    safeUnlink(full);
                }
            }
            _fs.rmdirSync(dirPath);
        } catch (err) {
            /* Ignore cleanup error. */
        }
    }

    function promoteUnsaved(oldProjectId, newIdentity) {
        var oldPid = sanitizeId(oldProjectId);
        var newPid = resolveProjectId(newIdentity);
        if (!oldPid || !newPid || oldPid === newPid) {
            return { ok: false, projectId: newPid };
        }

        if (!_hasNode || !_memoryDir) {
            var oldMem = _memManifests[oldPid];
            if (oldMem) {
                var targetMem = readManifest(newPid, newIdentity);
                var existingIds = {};
                var mi;
                for (mi = 0; mi < targetMem.entries.length; mi++) {
                    existingIds[targetMem.entries[mi].id] = true;
                }
                for (mi = oldMem.entries.length - 1; mi >= 0; mi--) {
                    if (!existingIds[oldMem.entries[mi].id]) {
                        targetMem.entries.unshift(oldMem.entries[mi]);
                    }
                }
                evictEntriesIfNeeded(newPid, targetMem.entries);
                writeManifest(newPid, targetMem);
                delete _memManifests[oldPid];
                return { ok: true, oldProjectId: oldPid, projectId: newPid, entries: targetMem.entries };
            }
            return { ok: false, projectId: newPid };
        }

        var oldDir = getProjectDir(oldPid);
        var newDir = getProjectDir(newPid);
        if (!_fs.existsSync(oldDir)) {
            return { ok: false, projectId: newPid };
        }

        var mergedManifest;
        if (!_fs.existsSync(newDir)) {
            try {
                _fs.renameSync(oldDir, newDir);
            } catch (renErr) {
                return { ok: false, projectId: newPid, error: String(renErr) };
            }
            mergedManifest = readManifest(newPid, newIdentity);
        } else {
            var oldManifest = readManifest(oldPid, null);
            mergedManifest = readManifest(newPid, newIdentity);
            var seen = {};
            var i;
            for (i = 0; i < mergedManifest.entries.length; i++) {
                if (mergedManifest.entries[i] && mergedManifest.entries[i].id) {
                    seen[mergedManifest.entries[i].id] = true;
                }
            }
            var oldThumbs = getThumbsDir(oldPid);
            var newThumbs = getThumbsDir(newPid);
            ensureDirRecursive(newThumbs);
            for (i = oldManifest.entries.length - 1; i >= 0; i--) {
                var e = oldManifest.entries[i];
                if (!e || !e.id || seen[e.id]) {
                    continue;
                }
                if (e.thumbFile) {
                    var srcThumb = _path.join(oldThumbs, _path.basename(e.thumbFile));
                    var dstThumb = _path.join(newThumbs, _path.basename(e.thumbFile));
                    if (_fs.existsSync(srcThumb)) {
                        try {
                            _fs.renameSync(srcThumb, dstThumb);
                        } catch (mvErr) {
                            try {
                                atomicWriteBuffer(dstThumb, _fs.readFileSync(srcThumb));
                            } catch (cpErr) {
                                /* Ignore single thumb failure. */
                            }
                        }
                    }
                }
                mergedManifest.entries.unshift(e);
            }
            evictEntriesIfNeeded(newPid, mergedManifest.entries);
            removeDirRecursive(oldDir);
        }

        mergedManifest.projectId = newPid;
        if (newIdentity && newIdentity.docName) {
            mergedManifest.docName = String(newIdentity.docName);
        }
        if (newIdentity && newIdentity.docPath) {
            mergedManifest.docPath = String(newIdentity.docPath);
        }
        if (newIdentity && newIdentity.xmpProjectId) {
            mergedManifest.xmpProjectId = String(newIdentity.xmpProjectId);
        }
        writeManifest(newPid, mergedManifest);

        var idx = readIndex();
        if (idx.projects[oldPid]) {
            delete idx.projects[oldPid];
        }
        if (newIdentity && newIdentity.isSaved && newIdentity.docPath) {
            var ph = getPathHash(newIdentity.docPath);
            if (ph) {
                idx.pathHashes[ph] = newPid;
            }
        }
        idx.projects[newPid] = {
            docName: mergedManifest.docName || "",
            docPath: mergedManifest.docPath || "",
            entryCount: mergedManifest.entries.length,
            updatedAt: (new Date()).getTime()
        };
        writeIndex(idx);

        return {
            ok: true,
            oldProjectId: oldPid,
            projectId: newPid,
            entries: mergedManifest.entries.slice(0)
        };
    }

    function getThumbAbsPath(projectId, thumbFile) {
        if (!_hasNode || !_memoryDir || !projectId || !thumbFile) {
            return "";
        }
        return _path.join(getThumbsDir(projectId), _path.basename(String(thumbFile)));
    }

    function fileExists(filePath) {
        if (!_hasNode || !filePath) {
            return false;
        }
        try {
            return _fs.existsSync(filePath);
        } catch (err) {
            return false;
        }
    }

    global.QwenProjectMemory = {
        MAX_ENTRIES_PER_PROJECT: MAX_ENTRIES_PER_PROJECT,
        init: init,
        resolveProjectId: resolveProjectId,
        loadProject: loadProject,
        saveEntry: saveEntry,
        deleteEntry: deleteEntry,
        togglePin: togglePin,
        clearProject: clearProject,
        promoteUnsaved: promoteUnsaved,
        getThumbAbsPath: getThumbAbsPath,
        fileExists: fileExists
    };
})(window);
