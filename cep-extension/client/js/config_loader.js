/* Dynamic ES5 configuration loader with zero hardcoded paths or environment values. */
(function (global) {
    "use strict";

    var DEFAULT_HOST = "127.0.0.1";
    var DEFAULT_PORT = 8765;
    var DEFAULT_IPC_REL = "runtime/ipc";
    var DEFAULT_WORK_REL = "runtime/jobs";
    var DEFAULT_MEMORY_REL = "runtime/project_memory";
    var DEFAULT_POLL_INTERVAL_MS = 350;
    var DEFAULT_HTTP_TIMEOUT_MS = 300000;
    var DEFAULT_GENERATION_TIMEOUT_MS = 1800000;
    var DEFAULT_HEALTH_TIMEOUT_MS = 1800;

    function getNodeRequire() {
        if (typeof global.cep_node !== "undefined" && typeof global.cep_node.require === "function") {
            return global.cep_node.require;
        }
        if (typeof global.require === "function") {
            return global.require;
        }
        return null;
    }

    function trimStr(value) {
        if (typeof value !== "string") {
            return "";
        }
        return value.replace(/^\s+|\s+$/g, "");
    }

    function parseBoolean(value, fallback) {
        if (typeof value === "boolean") {
            return value;
        }
        if (typeof value === "number") {
            return value !== 0;
        }
        if (typeof value === "string") {
            var lower = trimStr(value).toLowerCase();
            if (lower === "1" || lower === "true" || lower === "yes" || lower === "on") {
                return true;
            }
            if (lower === "0" || lower === "false" || lower === "no" || lower === "off") {
                return false;
            }
        }
        return fallback;
    }

    function parseDotEnv(content) {
        var result = {};
        if (!content) {
            return result;
        }
        var lines = content.split(/\r?\n/);
        var i;
        for (i = 0; i < lines.length; i++) {
            var line = trimStr(lines[i]);
            if (!line || line.charAt(0) === "#") {
                continue;
            }
            var eqIdx = line.indexOf("=");
            if (eqIdx <= 0) {
                continue;
            }
            var key = trimStr(line.slice(0, eqIdx));
            var rawVal = trimStr(line.slice(eqIdx + 1));
            if (
                rawVal.length >= 2 &&
                ((rawVal.charAt(0) === "\"" && rawVal.charAt(rawVal.length - 1) === "\"") ||
                    (rawVal.charAt(0) === "'" && rawVal.charAt(rawVal.length - 1) === "'"))
            ) {
                rawVal = rawVal.slice(1, rawVal.length - 1);
            }
            result[key] = rawVal;
        }
        return result;
    }

    function readJsonFileSafe(fs, filePath) {
        try {
            if (filePath && fs.existsSync(filePath)) {
                var text = fs.readFileSync(filePath, "utf8");
                return JSON.parse(text);
            }
        } catch (err) {
            return null;
        }
        return null;
    }

    function readTextFileSafe(fs, filePath) {
        try {
            if (filePath && fs.existsSync(filePath)) {
                return fs.readFileSync(filePath, "utf8");
            }
        } catch (err) {
            return "";
        }
        return "";
    }

    function resolveAgainst(pathMod, baseDir, targetPath) {
        if (!targetPath) {
            return "";
        }
        if (pathMod.isAbsolute(targetPath)) {
            return pathMod.normalize(targetPath);
        }
        if (!baseDir) {
            return pathMod.normalize(targetPath);
        }
        return pathMod.resolve(baseDir, targetPath);
    }

    function loadConfig(csInterface) {
        var req = getNodeRequire();
        var fs = null;
        var pathMod = null;
        var proc = null;

        if (req) {
            try {
                fs = req("fs");
                pathMod = req("path");
            } catch (err) {
                fs = null;
                pathMod = null;
            }
            if (typeof global.process !== "undefined") {
                proc = global.process;
            } else if (typeof global.cep_node !== "undefined" && global.cep_node.process) {
                proc = global.cep_node.process;
            }
        }

        var extensionRoot = "";
        if (csInterface && typeof csInterface.getSystemPath === "function") {
            var extSys = (global.SystemPath && global.SystemPath.EXTENSION) ? global.SystemPath.EXTENSION : "extension";
            extensionRoot = csInterface.getSystemPath(extSys);
        }
        if (!extensionRoot && pathMod && typeof global.__dirname === "string") {
            extensionRoot = pathMod.resolve(global.__dirname, "..");
        }

        var cepCfg = null;
        var projectRoot = "";
        var envVars = {};

        if (fs && pathMod && extensionRoot) {
            var normalizedExtRoot = pathMod.normalize(extensionRoot);
            extensionRoot = normalizedExtRoot;
            cepCfg = readJsonFileSafe(fs, pathMod.join(extensionRoot, "cep-config.json"));

            if (cepCfg && cepCfg.projectRoot) {
                projectRoot = resolveAgainst(pathMod, extensionRoot, String(cepCfg.projectRoot));
            } else {
                projectRoot = pathMod.resolve(extensionRoot, "..");
            }

            var envCandidates = [
                pathMod.join(projectRoot, ".env"),
                pathMod.join(extensionRoot, ".env")
            ];
            var idx;
            for (idx = 0; idx < envCandidates.length; idx++) {
                var content = readTextFileSafe(fs, envCandidates[idx]);
                if (content) {
                    envVars = parseDotEnv(content);
                    break;
                }
            }
        }

        var procEnv = (proc && proc.env) ? proc.env : {};

        function pick(keys, fallback) {
            var k;
            if (cepCfg) {
                for (k = 0; k < keys.length; k++) {
                    if (cepCfg[keys[k]] !== undefined && cepCfg[keys[k]] !== null && String(cepCfg[keys[k]]) !== "") {
                        return cepCfg[keys[k]];
                    }
                }
            }
            for (k = 0; k < keys.length; k++) {
                if (procEnv[keys[k]] !== undefined && String(procEnv[keys[k]]) !== "") {
                    return procEnv[keys[k]];
                }
            }
            for (k = 0; k < keys.length; k++) {
                if (envVars[keys[k]] !== undefined && String(envVars[keys[k]]) !== "") {
                    return envVars[keys[k]];
                }
            }
            return fallback;
        }

        var backendHost = String(pick(["backendHost", "BACKEND_HOST"], DEFAULT_HOST));
        var parsedPort = parseInt(String(pick(["backendPort", "BACKEND_PORT"], DEFAULT_PORT)), 10);
        if (isNaN(parsedPort) || parsedPort <= 0 || parsedPort > 65535) {
            parsedPort = DEFAULT_PORT;
        }

        var ipcDirRaw = String(pick(["ipcDir", "IPC_DIR"], DEFAULT_IPC_REL));
        var workDirRaw = String(pick(["workDir", "WORK_DIR"], DEFAULT_WORK_REL));
        var memoryDirRaw = String(pick(["memoryDir", "PROJECT_MEMORY_DIR"], DEFAULT_MEMORY_REL));
        var ipcDir = pathMod ? resolveAgainst(pathMod, projectRoot, ipcDirRaw) : ipcDirRaw;
        var workDir = pathMod ? resolveAgainst(pathMod, projectRoot, workDirRaw) : workDirRaw;
        var memoryDir = pathMod ? resolveAgainst(pathMod, projectRoot, memoryDirRaw) : memoryDirRaw;

        var pythonExecutable = String(pick(["pythonExecutable", "PYTHON_EXECUTABLE"], ""));
        if (pythonExecutable && pathMod && !pathMod.isAbsolute(pythonExecutable)) {
            pythonExecutable = resolveAgainst(pathMod, projectRoot, pythonExecutable);
        } else if (!pythonExecutable && fs && pathMod && projectRoot) {
            var isWin = proc && proc.platform === "win32";
            var venvPy = isWin
                ? pathMod.join(projectRoot, ".venv", "Scripts", "python.exe")
                : pathMod.join(projectRoot, ".venv", "bin", "python");
            if (fs.existsSync(venvPy)) {
                pythonExecutable = venvPy;
            }
        }

        var parsedGenTimeout = parseInt(
            String(pick(["generationTimeoutMs", "GENERATION_TIMEOUT_MS"], DEFAULT_GENERATION_TIMEOUT_MS)),
            10
        );
        if (isNaN(parsedGenTimeout) || parsedGenTimeout < 30000) {
            parsedGenTimeout = DEFAULT_GENERATION_TIMEOUT_MS;
        }

        var autoLaunch = parseBoolean(pick(["autoLaunch", "AUTO_LAUNCH_BACKEND"], true), true);
        var hardwareProfile = String(pick(["hardwareProfile", "HARDWARE_PROFILE"], "auto"));
        var defaultModelPreset = String(pick(["defaultModelPreset", "DEFAULT_MODEL_PRESET"], "qwen-image-2.1-turbo-q6k"));
        var defaultUpscalerPreset = String(pick(["defaultUpscalerPreset", "DEFAULT_UPSCALER_PRESET"], "4x-ultrasharp-v2-lite"));

        var baseUrl = "http://" + backendHost + ":" + String(parsedPort);

        return {
            extensionRoot: extensionRoot,
            projectRoot: projectRoot,
            backendHost: backendHost,
            backendPort: parsedPort,
            baseUrl: baseUrl,
            ipcDir: ipcDir,
            workDir: workDir,
            memoryDir: memoryDir,
            pythonExecutable: pythonExecutable,
            autoLaunch: autoLaunch,
            hardwareProfile: hardwareProfile,
            defaultModelPreset: defaultModelPreset,
            defaultUpscalerPreset: defaultUpscalerPreset,
            pollIntervalMs: DEFAULT_POLL_INTERVAL_MS,
            httpTimeoutMs: DEFAULT_HTTP_TIMEOUT_MS,
            generationTimeoutMs: parsedGenTimeout,
            healthTimeoutMs: DEFAULT_HEALTH_TIMEOUT_MS,
            hasNode: !!(fs && pathMod),
            source: cepCfg ? "cep-config.json" : (Object.keys(envVars).length > 0 ? ".env" : "defaults")
        };
    }

    global.QwenConfigLoader = {
        getNodeRequire: getNodeRequire,
        loadConfig: loadConfig,
        parseDotEnv: parseDotEnv
    };
})(window);
