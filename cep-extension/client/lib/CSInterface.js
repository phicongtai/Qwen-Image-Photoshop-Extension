/* Minimal ES5 CSInterface wrapper compatible with CSXS 6+ (Photoshop CC 2015 - 2025+). */
(function (global) {
    "use strict";

    function SystemPath() {}
    SystemPath.USER_DATA = "userData";
    SystemPath.COMMON_FILES = "commonFiles";
    SystemPath.MY_DOCUMENTS = "myDocuments";
    SystemPath.APPLICATION = "application";
    SystemPath.EXTENSION = "extension";
    SystemPath.HOST_APPLICATION = "hostApplication";

    function CSInterface() {}

    CSInterface.prototype.evalScript = function (script, callback) {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.evalScript) {
            global.__adobe_cep__.evalScript(script, callback || function () {});
            return;
        }
        if (typeof callback === "function") {
            callback("EvalScript error: __adobe_cep__ unavailable");
        }
    };

    CSInterface.prototype.getSystemPath = function (pathType) {
        var rawPath = "";
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.getSystemPath) {
            rawPath = global.__adobe_cep__.getSystemPath(pathType);
        }
        if (!rawPath) {
            return "";
        }
        var decoded = decodeURI(rawPath);
        if (decoded.indexOf("file:///") === 0) {
            decoded = decoded.slice(8);
            /* On POSIX-like systems preserve leading slash when no Windows drive letter follows. */
            if (!/^[A-Za-z]:/.test(decoded)) {
                decoded = "/" + decoded;
            }
        } else if (decoded.indexOf("file://") === 0) {
            decoded = decoded.slice(7);
        }
        return decoded;
    };

    CSInterface.prototype.getHostEnvironment = function () {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.getHostEnvironment) {
            try {
                return JSON.parse(global.__adobe_cep__.getHostEnvironment());
            } catch (err) {
                return null;
            }
        }
        return null;
    };

    CSInterface.prototype.addEventListener = function (type, listener, obj) {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.addEventListener) {
            global.__adobe_cep__.addEventListener(type, listener, obj);
        }
    };

    CSInterface.prototype.removeEventListener = function (type, listener, obj) {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.removeEventListener) {
            global.__adobe_cep__.removeEventListener(type, listener, obj);
        }
    };

    CSInterface.prototype.getExtensionID = function () {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.getExtensionId) {
            return global.__adobe_cep__.getExtensionId();
        }
        return "";
    };

    CSInterface.prototype.openURLInDefaultBrowser = function (url) {
        if (typeof global.cep !== "undefined" && global.cep.util && global.cep.util.openURLInDefaultBrowser) {
            return global.cep.util.openURLInDefaultBrowser(url);
        }
        return -1;
    };

    CSInterface.prototype.getOSInformation = function () {
        var userAgent = (typeof global.navigator !== "undefined" && global.navigator.userAgent) ? global.navigator.userAgent : "";
        if (userAgent.indexOf("Windows") !== -1) {
            return "Windows";
        }
        if (userAgent.indexOf("Mac") !== -1) {
            return "Mac OS";
        }
        return "Unknown";
    };

    function CSEvent(type, scope, appId, extensionId) {
        this.type = type || "";
        this.scope = scope || "APPLICATION";
        this.appId = appId || "";
        this.extensionId = extensionId || "";
        this.data = "";
    }

    CSInterface.prototype.dispatchEvent = function (event) {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.dispatchEvent) {
            if (typeof event.data === "object" && event.data !== null) {
                event.data = JSON.stringify(event.data);
            }
            global.__adobe_cep__.dispatchEvent(event);
        }
    };

    CSInterface.prototype.requestOpenExtension = function (extensionId, params) {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.requestOpenExtension) {
            global.__adobe_cep__.requestOpenExtension(extensionId, params || "");
            return true;
        }
        return false;
    };

    CSInterface.prototype.closeExtension = function () {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.closeExtension) {
            global.__adobe_cep__.closeExtension();
        }
    };

    CSInterface.prototype.resizeContent = function (width, height) {
        if (typeof global.__adobe_cep__ !== "undefined" && global.__adobe_cep__.resizeContent) {
            global.__adobe_cep__.resizeContent(Math.round(Number(width)), Math.round(Number(height)));
        }
    };

    CSInterface.prototype.THEME_COLOR_CHANGED_EVENT = "com.adobe.csxs.events.ThemeColorChanged";

    global.SystemPath = SystemPath;
    global.CSInterface = CSInterface;
    global.CSEvent = CSEvent;
})(window);
