/* ES5 local backend lifecycle manager: silent auto-launch when offline + clean stop. */
(function (global) {
    "use strict";

    function BackendLauncher(config, ipcClient) {
        this.config = config || {};
        this.ipcClient = ipcClient;
        this.childProcess = null;
        this.launchedByPanel = false;
        this.starting = false;
        this.showConsole = true;

        var req = (global.QwenConfigLoader && global.QwenConfigLoader.getNodeRequire)
            ? global.QwenConfigLoader.getNodeRequire()
            : null;
        this.fs = null;
        this.pathMod = null;
        this.cp = null;
        this.proc = null;

        if (req) {
            try {
                this.fs = req("fs");
                this.pathMod = req("path");
                this.cp = req("child_process");
            } catch (err) {
                this.fs = null;
                this.pathMod = null;
                this.cp = null;
            }
            if (typeof global.process !== "undefined") {
                this.proc = global.process;
            } else if (typeof global.cep_node !== "undefined" && global.cep_node.process) {
                this.proc = global.cep_node.process;
            }
        }
    }

    BackendLauncher.prototype.setShowConsole = function (enabled) {
        this.showConsole = !!enabled;
    };

    BackendLauncher.prototype.resolveLocalBackendEntry = function () {
        if (!this.fs || !this.pathMod || !this.config.projectRoot) {
            return null;
        }
        var backendDir = this.pathMod.join(this.config.projectRoot, "backend");
        var mainPy = this.pathMod.join(backendDir, "app", "main.py");
        if (!this.fs.existsSync(mainPy)) {
            return null;
        }
        var pythonBin = this.config.pythonExecutable || "";
        if (pythonBin && !this.fs.existsSync(pythonBin)) {
            pythonBin = "";
        }
        if (!pythonBin) {
            var isWin = this.proc && this.proc.platform === "win32";
            var venvCandidate = isWin
                ? this.pathMod.join(this.config.projectRoot, ".venv", "Scripts", "python.exe")
                : this.pathMod.join(this.config.projectRoot, ".venv", "bin", "python");
            if (this.fs.existsSync(venvCandidate)) {
                pythonBin = venvCandidate;
            } else {
                pythonBin = isWin ? "python.exe" : "python3";
            }
        }
        return {
            backendDir: backendDir,
            mainPy: mainPy,
            pythonBin: pythonBin
        };
    };

    BackendLauncher.prototype.waitForHealth = function (maxWaitMs, intervalMs, callback) {
        var self = this;
        var started = (new Date()).getTime();
        var done = false;

        function poll() {
            if (done) {
                return;
            }
            self.ipcClient.checkHealth(function (err, data, transport) {
                if (!err) {
                    done = true;
                    callback(null, data, transport);
                    return;
                }
                if (((new Date()).getTime() - started) >= maxWaitMs) {
                    done = true;
                    callback(new Error("Backend did not become ready in time"), null, transport);
                    return;
                }
                setTimeout(poll, intervalMs);
            });
        }
        setTimeout(poll, 450);
    };

    BackendLauncher.prototype.ensureRunning = function (onStateChange, callback) {
        var self = this;
        function notify(msg) {
            if (typeof onStateChange === "function") {
                onStateChange(msg);
            }
        }

        notify("Checking backend...");
        this.ipcClient.checkHealth(function (err, data, transport) {
            if (!err) {
                /* External, Docker, remote, or already-running backend reachable: skip auto-launch. */
                callback(null, { alreadyRunning: true, launched: false, transport: transport, health: data });
                return;
            }

            if (!self.config.autoLaunch) {
                callback(new Error("Backend offline (auto-launch disabled)"), { alreadyRunning: false, launched: false });
                return;
            }

            if (!self.cp) {
                callback(new Error("Backend offline (Node child_process unavailable)"), { alreadyRunning: false, launched: false });
                return;
            }

            var entry = self.resolveLocalBackendEntry();
            if (!entry) {
                callback(new Error("Backend offline (local backend not found)"), { alreadyRunning: false, launched: false });
                return;
            }

            if (self.starting) {
                self.waitForHealth(15000, 700, function (waitErr, waitData, waitTransport) {
                    callback(waitErr, { alreadyRunning: false, launched: false, transport: waitTransport, health: waitData });
                });
                return;
            }

            self.starting = true;
            notify("Starting local backend...");

            var spawnFailed = false;
            try {
                var isWin = !!(self.proc && self.proc.platform === "win32");
                var uvicornArgs = [
                    "-u",
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    String(self.config.backendHost),
                    "--port",
                    String(self.config.backendPort),
                    "--app-dir",
                    entry.backendDir
                ];

                var spawnOpts = {
                    cwd: self.config.projectRoot,
                    detached: true,
                    stdio: "ignore",
                    windowsHide: true
                };

                var baseEnv = (self.proc && self.proc.env) ? self.proc.env : null;
                if (baseEnv) {
                    var envKeys = Object.keys(baseEnv);
                    if (envKeys.length > 0) {
                        var childEnv = {};
                        var ei;
                        for (ei = 0; ei < envKeys.length; ei++) {
                            childEnv[envKeys[ei]] = baseEnv[envKeys[ei]];
                        }
                        childEnv.PYTHONUNBUFFERED = "1";
                        childEnv.QWEN_SHOW_CONSOLE = (isWin && self.showConsole) ? "1" : "0";
                        spawnOpts.env = childEnv;
                    }
                }

                var child = self.cp.spawn(entry.pythonBin, uvicornArgs, spawnOpts);
                self.childProcess = child;
                self.launchedByPanel = true;
                if (child && typeof child.unref === "function") {
                    child.unref();
                }
                if (child && typeof child.on === "function") {
                    child.on("error", function (spawnEvtErr) {
                        self.starting = false;
                        self.launchedByPanel = false;
                        self.childProcess = null;
                        if (!spawnFailed) {
                            spawnFailed = true;
                            callback(
                                new Error("Failed to launch backend: " + (spawnEvtErr ? spawnEvtErr.message : "spawn error")),
                                { alreadyRunning: false, launched: false }
                            );
                        }
                    });
                    child.on("exit", function () {
                        self.starting = false;
                        self.childProcess = null;
                    });
                }
            } catch (launchErr) {
                self.starting = false;
                self.launchedByPanel = false;
                self.childProcess = null;
                callback(new Error("Failed to launch backend: " + (launchErr ? launchErr.message : "unknown error")), { alreadyRunning: false, launched: false });
                return;
            }

            self.waitForHealth(25000, 700, function (waitErr, waitData, waitTransport) {
                self.starting = false;
                if (spawnFailed) {
                    return;
                }
                callback(waitErr, {
                    alreadyRunning: false,
                    launched: true,
                    transport: waitTransport,
                    health: waitData
                });
            });
        });
    };

    BackendLauncher.prototype.stopLocalBackend = function (callback) {
        var self = this;
        var done = (typeof callback === "function") ? callback : function () {};

        if (!this.childProcess || !this.childProcess.pid) {
            this.launchedByPanel = false;
            if (this.ipcClient && typeof this.ipcClient.shutdownBackend === "function") {
                this.ipcClient.shutdownBackend(function (err) {
                    if (err) {
                        done(null, { stopped: false, reason: "Could not stop backend (" + err.message + ")" });
                        return;
                    }
                    done(null, { stopped: true, viaApi: true });
                });
                return;
            }
            done(null, { stopped: false, reason: "No panel-owned backend process running" });
            return;
        }

        var pid = this.childProcess.pid;
        var isWin = this.proc && this.proc.platform === "win32";

        try {
            if (isWin && this.cp) {
                var killer = this.cp.spawn("taskkill", ["/PID", String(pid), "/T", "/F"], {
                    windowsHide: true,
                    stdio: "ignore"
                });
                if (killer && typeof killer.on === "function") {
                    killer.on("close", function () {
                        self.childProcess = null;
                        self.launchedByPanel = false;
                        done(null, { stopped: true, pid: pid });
                    });
                    killer.on("error", function (err) {
                        self.childProcess = null;
                        self.launchedByPanel = false;
                        done(err, { stopped: false, pid: pid });
                    });
                    return;
                }
            } else {
                this.childProcess.kill("SIGTERM");
            }
            this.childProcess = null;
            this.launchedByPanel = false;
            done(null, { stopped: true, pid: pid });
        } catch (err) {
            this.childProcess = null;
            this.launchedByPanel = false;
            done(err, { stopped: false, pid: pid });
        }
    };

    BackendLauncher.prototype.waitForOffline = function (maxWaitMs, intervalMs, callback) {
        var self = this;
        var started = (new Date()).getTime();
        var done = false;

        function poll() {
            if (done) {
                return;
            }
            self.ipcClient.checkHealth(function (err) {
                if (err) {
                    done = true;
                    callback(true);
                    return;
                }
                if (((new Date()).getTime() - started) >= maxWaitMs) {
                    done = true;
                    callback(false);
                    return;
                }
                setTimeout(poll, intervalMs);
            });
        }
        setTimeout(poll, 350);
    };

    BackendLauncher.prototype.restartLocalBackend = function (onStateChange, callback) {
        var self = this;
        var notify = (typeof onStateChange === "function") ? onStateChange : function () {};
        var done = (typeof callback === "function") ? callback : function () {};
        notify("Restarting...");
        this.stopLocalBackend(function () {
            self.waitForOffline(4500, 350, function (isOffline) {
                if (!isOffline) {
                    done(
                        new Error("Previous backend did not stop in time; close it manually and click Connect"),
                        { alreadyRunning: true, launched: false }
                    );
                    return;
                }
                self.ensureRunning(onStateChange, done);
            });
        });
    };

    global.QwenBackendLauncher = BackendLauncher;
})(window);
