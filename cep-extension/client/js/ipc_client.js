/* Dual-transport ES5 IPC client: XMLHttpRequest HTTP primary + atomic Node fs File-Queue fallback. */
(function (global) {
    "use strict";

    function generateId(prefix) {
        var ts = (new Date()).getTime().toString(36);
        var rand = Math.floor(Math.random() * 1679616).toString(36);
        return (prefix || "req") + "_" + ts + "_" + rand;
    }

    function ensureDirRecursive(fs, pathMod, dirPath) {
        if (!dirPath) {
            return false;
        }
        var normalized = pathMod.normalize(dirPath);
        if (fs.existsSync(normalized)) {
            return true;
        }
        var parent = pathMod.dirname(normalized);
        if (parent && parent !== normalized && !fs.existsSync(parent)) {
            ensureDirRecursive(fs, pathMod, parent);
        }
        try {
            fs.mkdirSync(normalized);
        } catch (err) {
            if (!fs.existsSync(normalized)) {
                return false;
            }
        }
        return true;
    }

    function safeUnlink(fs, filePath) {
        try {
            if (filePath && fs.existsSync(filePath)) {
                fs.unlinkSync(filePath);
            }
        } catch (err) {
            /* Ignore cleanup failure. */
        }
    }

    function formatErrorDetail(raw, fallback) {
        if (raw === null || raw === undefined) {
            return String(fallback || "Request failed");
        }
        if (typeof raw === "string") {
            return raw || String(fallback || "Request failed");
        }
        if (Object.prototype.toString.call(raw) === "[object Array]") {
            var parts = [];
            var i;
            for (i = 0; i < raw.length; i++) {
                var item = raw[i];
                if (typeof item === "string") {
                    parts.push(item);
                } else if (item && typeof item === "object") {
                    var loc = "";
                    if (Object.prototype.toString.call(item.loc) === "[object Array]" && item.loc.length > 0) {
                        loc = String(item.loc[item.loc.length - 1]);
                    }
                    var itemMsg = item.msg || item.message || item.detail || item.error;
                    if (itemMsg) {
                        parts.push(loc ? (loc + ": " + String(itemMsg)) : String(itemMsg));
                    } else {
                        try {
                            parts.push(JSON.stringify(item));
                        } catch (jErr) {
                            parts.push("Validation error");
                        }
                    }
                }
            }
            if (parts.length > 0) {
                return parts.join("; ");
            }
        }
        if (typeof raw === "object") {
            var nested = raw.detail !== undefined ? raw.detail
                : (raw.message !== undefined ? raw.message : raw.error);
            if (nested !== undefined && nested !== raw) {
                return formatErrorDetail(nested, fallback);
            }
            try {
                var serialized = JSON.stringify(raw);
                if (serialized && serialized !== "{}") {
                    return serialized;
                }
            } catch (sErr) {
                /* Fall through to fallback string. */
            }
        }
        return String(fallback || "Request failed");
    }

    function IPCClient(config, onTransportChange) {
        this.config = config || {};
        this.onTransportChange = (typeof onTransportChange === "function") ? onTransportChange : null;
        this.transport = "HTTP";
        this.activeXhr = null;
        this.activePollTimer = null;
        this.activeProgressTimer = null;
        this.activeCancelled = false;

        var req = (global.QwenConfigLoader && global.QwenConfigLoader.getNodeRequire)
            ? global.QwenConfigLoader.getNodeRequire()
            : null;
        this.fs = null;
        this.pathMod = null;
        if (req) {
            try {
                this.fs = req("fs");
                this.pathMod = req("path");
            } catch (err) {
                this.fs = null;
                this.pathMod = null;
            }
        }
    }

    IPCClient.prototype.setTransport = function (mode) {
        if (this.transport !== mode) {
            this.transport = mode;
            if (this.onTransportChange) {
                this.onTransportChange(mode);
            }
        }
    };

    IPCClient.prototype.getTransport = function () {
        return this.transport;
    };

    IPCClient.prototype.canUseFileIpc = function () {
        return !!(this.fs && this.pathMod && this.config.ipcDir);
    };

    IPCClient.prototype.ensureIpcDirs = function () {
        if (!this.canUseFileIpc()) {
            return null;
        }
        var root = this.config.ipcDir;
        var dirs = {
            requests: this.pathMod.join(root, "requests"),
            responses: this.pathMod.join(root, "responses"),
            progress: this.pathMod.join(root, "progress")
        };
        ensureDirRecursive(this.fs, this.pathMod, dirs.requests);
        ensureDirRecursive(this.fs, this.pathMod, dirs.responses);
        ensureDirRecursive(this.fs, this.pathMod, dirs.progress);
        return dirs;
    };

    IPCClient.prototype.httpRequest = function (method, endpoint, payload, timeoutMs, callback) {
        var self = this;
        var xhr = new XMLHttpRequest();
        var url = this.config.baseUrl + endpoint;
        var finished = false;

        function done(err, data, isNetworkError) {
            if (finished) {
                return;
            }
            finished = true;
            if (self.activeXhr === xhr) {
                self.activeXhr = null;
            }
            callback(err, data, !!isNetworkError);
        }

        try {
            xhr.open(method, url, true);
        } catch (openErr) {
            done(openErr, null, true);
            return xhr;
        }

        xhr.timeout = timeoutMs || this.config.httpTimeoutMs || 300000;
        if (method !== "GET" && method !== "DELETE") {
            xhr.setRequestHeader("Content-Type", "application/json");
        }

        xhr.onreadystatechange = function () {
            if (xhr.readyState !== 4) {
                return;
            }
            if (xhr.status === 0) {
                done(new Error("HTTP network error or blocked loopback"), null, true);
                return;
            }
            var parsed = null;
            if (xhr.responseText) {
                try {
                    parsed = JSON.parse(xhr.responseText);
                } catch (parseErr) {
                    parsed = { raw: xhr.responseText };
                }
            }
            if (xhr.status >= 200 && xhr.status < 300) {
                self.setTransport("HTTP");
                done(null, parsed, false);
                return;
            }
            var detail = formatErrorDetail(
                parsed && (parsed.detail !== undefined ? parsed.detail : (parsed.error !== undefined ? parsed.error : parsed.message)),
                "HTTP " + String(xhr.status)
            );
            done(new Error(detail), parsed, false);
        };

        xhr.ontimeout = function () {
            done(
                new Error(
                    "HTTP request timed out (render exceeded timeout; check backend or increase GENERATION_TIMEOUT_MS)"
                ),
                null,
                false
            );
        };

        xhr.onerror = function () {
            done(new Error("HTTP connection failed"), null, true);
        };

        xhr.onabort = function () {
            done(new Error("Request cancelled"), null, false);
        };

        if (method !== "GET" && method !== "DELETE") {
            this.activeXhr = xhr;
        }

        try {
            if (payload !== null && payload !== undefined && method !== "GET") {
                xhr.send(JSON.stringify(payload));
            } else {
                xhr.send();
            }
        } catch (sendErr) {
            done(sendErr, null, true);
        }
        return xhr;
    };

    IPCClient.prototype.writeJsonAtomic = function (filePath, obj) {
        var tmpPath = filePath + ".tmp";
        var text = JSON.stringify(obj);
        this.fs.writeFileSync(tmpPath, text, "utf8");
        this.fs.renameSync(tmpPath, filePath);
    };

    IPCClient.prototype.fileIpcRequest = function (method, endpoint, payload, options, callback) {
        var self = this;
        var opts = options || {};
        if (!this.canUseFileIpc()) {
            callback(new Error("File-Queue IPC unavailable (Node fs disabled)"), null);
            return;
        }
        var dirs = this.ensureIpcDirs();
        var reqId = opts.requestId || generateId("ipc");
        var jobId = opts.jobId || reqId;
        var reqPath = this.pathMod.join(dirs.requests, reqId + ".json");
        var resPath = this.pathMod.join(dirs.responses, reqId + ".json");
        var progPath = this.pathMod.join(dirs.progress, jobId + ".json");

        var envelope = {
            id: reqId,
            job_id: jobId,
            method: method,
            endpoint: endpoint,
            payload: payload || {},
            timestamp: (new Date()).getTime()
        };

        try {
            this.writeJsonAtomic(reqPath, envelope);
        } catch (writeErr) {
            callback(new Error("Failed to write IPC request: " + writeErr.message), null);
            return;
        }

        this.setTransport("File-IPC");

        var timeoutMs = opts.timeoutMs || this.config.httpTimeoutMs || 300000;
        var pollMs = this.config.pollIntervalMs || 350;
        var startedAt = (new Date()).getTime();
        var onProgress = (typeof opts.onProgress === "function") ? opts.onProgress : null;
        var finished = false;

        function cleanupTimers() {
            if (self.activePollTimer) {
                clearInterval(self.activePollTimer);
                self.activePollTimer = null;
            }
            if (self.activeProgressTimer) {
                clearInterval(self.activeProgressTimer);
                self.activeProgressTimer = null;
            }
        }

        function finish(err, data) {
            if (finished) {
                return;
            }
            finished = true;
            cleanupTimers();
            safeUnlink(self.fs, resPath);
            callback(err, data);
        }

        if (onProgress) {
            this.activeProgressTimer = setInterval(function () {
                if (finished) {
                    return;
                }
                try {
                    if (self.fs.existsSync(progPath)) {
                        var progRaw = self.fs.readFileSync(progPath, "utf8");
                        if (progRaw) {
                            onProgress(JSON.parse(progRaw));
                        }
                    }
                } catch (err) {
                    /* Ignore partial progress read. */
                }
            }, pollMs);
        }

        this.activePollTimer = setInterval(function () {
            if (finished) {
                return;
            }
            if (self.activeCancelled && opts.cancellable) {
                safeUnlink(self.fs, reqPath);
                finish(new Error("Request cancelled"), null);
                return;
            }
            try {
                if (self.fs.existsSync(resPath)) {
                    var resText = self.fs.readFileSync(resPath, "utf8");
                    if (!resText) {
                        return;
                    }
                    var resObj = JSON.parse(resText);
                    var statusCode = resObj.status_code || resObj.status || 200;
                    var body = (resObj.body !== undefined) ? resObj.body : resObj.data;
                    if (resObj.ok === false || statusCode >= 400 || resObj.error) {
                        var rawErr = resObj.error !== undefined ? resObj.error
                            : (body && (body.detail !== undefined ? body.detail : body.message));
                        var errMsg = formatErrorDetail(rawErr, "IPC error " + String(statusCode));
                        finish(new Error(errMsg), body || resObj);
                        return;
                    }
                    finish(null, body !== undefined ? body : resObj);
                    return;
                }
            } catch (readErr) {
                /* Wait for next poll tick if writer is finishing. */
            }
            if (((new Date()).getTime() - startedAt) > timeoutMs) {
                safeUnlink(self.fs, reqPath);
                finish(new Error("File-IPC request timed out"), null);
            }
        }, pollMs);
    };

    IPCClient.prototype.request = function (method, endpoint, payload, options, callback) {
        var self = this;
        var opts = options || {};
        this.activeCancelled = false;

        if (opts.forceFileIpc) {
            this.fileIpcRequest(method, endpoint, payload, opts, callback);
            return;
        }

        var httpTimeout = opts.httpTimeoutMs || this.config.httpTimeoutMs || 300000;

        this.httpRequest(method, endpoint, payload, httpTimeout, function (err, data, isNetworkError) {
            if (!err) {
                callback(null, data);
                return;
            }
            if (isNetworkError && self.canUseFileIpc() && opts.allowFallback !== false) {
                self.fileIpcRequest(method, endpoint, payload, opts, callback);
                return;
            }
            callback(err, data);
        });
    };

    IPCClient.prototype.checkHealth = function (callback) {
        var self = this;
        var timeoutMs = this.config.healthTimeoutMs || 1800;
        this.httpRequest("GET", "/health", null, timeoutMs, function (err, data, isNetworkError) {
            if (!err) {
                self.setTransport("HTTP");
                callback(null, data, "HTTP");
                return;
            }
            if (isNetworkError && self.canUseFileIpc()) {
                self.fileIpcRequest("GET", "/health", null, { timeoutMs: timeoutMs + 1000, allowFallback: true }, function (ipcErr, ipcData) {
                    if (!ipcErr) {
                        self.setTransport("File-IPC");
                        callback(null, ipcData, "File-IPC");
                        return;
                    }
                    callback(ipcErr, null, self.transport);
                });
                return;
            }
            callback(err, null, self.transport);
        });
    };

    IPCClient.prototype.cancelActive = function () {
        this.activeCancelled = true;
        if (this.activeXhr) {
            try {
                this.activeXhr.abort();
            } catch (err) {
                /* Ignore abort failure. */
            }
            this.activeXhr = null;
        }
    };

    IPCClient.prototype.getStatus = function (cb) {
        this.request("GET", "/status", null, { httpTimeoutMs: 4000 }, cb);
    };

    IPCClient.prototype.getPresets = function (cb) {
        this.request("GET", "/presets", null, { httpTimeoutMs: 5000 }, cb);
    };

    IPCClient.prototype.planResolution = function (payload, cb) {
        this.request("POST", "/plan", payload, { httpTimeoutMs: 8000 }, cb);
    };

    IPCClient.prototype.generateDrafts = function (payload, opts, cb) {
        var reqOpts = opts || {};
        var genTimeout = this.config.generationTimeoutMs || 1800000;
        reqOpts.cancellable = true;
        reqOpts.httpTimeoutMs = reqOpts.httpTimeoutMs || genTimeout;
        reqOpts.timeoutMs = reqOpts.timeoutMs || genTimeout;
        this.request("POST", "/jobs/draft", payload, reqOpts, cb);
    };

    IPCClient.prototype.renderFinal = function (payload, opts, cb) {
        var reqOpts = opts || {};
        var genTimeout = this.config.generationTimeoutMs || 1800000;
        reqOpts.cancellable = true;
        reqOpts.httpTimeoutMs = reqOpts.httpTimeoutMs || genTimeout;
        reqOpts.timeoutMs = reqOpts.timeoutMs || genTimeout;
        this.request("POST", "/jobs/final", payload, reqOpts, cb);
    };

    IPCClient.prototype.getJobStatus = function (jobId, cb) {
        this.request("GET", "/jobs/" + encodeURIComponent(jobId), null, { httpTimeoutMs: 4000 }, cb);
    };

    IPCClient.prototype.cancelJob = function (jobId, cb) {
        this.cancelActive();
        if (!jobId) {
            if (cb) {
                cb(null, { cancelled: true });
            }
            return;
        }
        this.request("POST", "/jobs/" + encodeURIComponent(jobId) + "/cancel", {}, { httpTimeoutMs: 4000 }, cb || function () {});
    };

    IPCClient.prototype.freeVram = function (cb) {
        this.request("POST", "/vram/free", {}, { httpTimeoutMs: 10000 }, cb);
    };

    IPCClient.prototype.shutdownBackend = function (cb) {
        this.request("POST", "/shutdown", {}, { httpTimeoutMs: 4000, allowFallback: false }, cb);
    };

    global.QwenIPCClient = IPCClient;
    global.QwenGenerateId = generateId;
})(window);
