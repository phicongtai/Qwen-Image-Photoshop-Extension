"""Static validator for the Qwen Image AI Photoshop CEP extension.

Checks:
1. XML well-formedness and required manifest metadata (manifest.xml, .debug).
2. Strict ES5 compatibility across all .js and .jsx files (outside comments/strings).
3. Zero-hardcode policy (no absolute OS paths, machine specs, or secrets).
4. DOM ID consistency between client/js/*.js and client/index.html.
5. Local asset reference integrity inside client/index.html.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

EXT_ROOT = Path(__file__).resolve().parent.parent


def strip_js_comments_and_strings(source: str) -> str:
    """Replace comments, single/double-quoted strings, and regex literals with spaces.

    Backticks are intentionally NOT consumed as strings so template literals are caught.
    """
    out: list[str] = []
    n = len(source)
    i = 0
    prev_sig = ""

    def can_start_regex(ch: str) -> bool:
        return ch in ("", "(", ",", "=", ":", "[", "!", "&", "|", "?", "{", "}", ";", "\n")

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue

        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue

        # Single or double quoted string literal
        if ch in ("'", '"'):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                sc = source[i]
                if sc == "\\" and i + 1 < n:
                    if source[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if sc == quote:
                    i += 1
                    break
                if sc == "\n":
                    out.append("\n")
                i += 1
            prev_sig = "s"
            continue

        # Regex literal heuristic (after operators/delimiters)
        if ch == "/" and nxt not in ("/", "*") and can_start_regex(prev_sig):
            out.append(" ")
            i += 1
            in_class = False
            while i < n:
                rc = source[i]
                if rc == "\\" and i + 1 < n:
                    i += 2
                    continue
                if rc == "[":
                    in_class = True
                elif rc == "]":
                    in_class = False
                elif rc == "/" and not in_class:
                    i += 1
                    while i < n and source[i].isalpha():
                        i += 1
                    break
                elif rc == "\n":
                    out.append("\n")
                    break
                i += 1
            prev_sig = "r"
            continue

        out.append(ch)
        if not ch.isspace():
            prev_sig = ch
        i += 1

    return "".join(out)


def check_xml_files(errors: list[str]) -> None:
    manifest_path = EXT_ROOT / "CSXS" / "manifest.xml"
    debug_path = EXT_ROOT / ".debug"

    for xml_path in (manifest_path, debug_path):
        if not xml_path.exists():
            errors.append(f"Missing XML file: {xml_path.relative_to(EXT_ROOT)}")
            continue
        try:
            ET.parse(xml_path)
        except ET.ParseError as exc:
            errors.append(f"Invalid XML in {xml_path.relative_to(EXT_ROOT)}: {exc}")

    if manifest_path.exists():
        tree = ET.parse(manifest_path)
        root = tree.getroot()
        if root.attrib.get("ExtensionBundleId") != "com.qwen.image.photoshop":
            errors.append("manifest.xml: ExtensionBundleId must be com.qwen.image.photoshop")
        if root.attrib.get("ExtensionBundleVersion") != "1.0.0":
            errors.append("manifest.xml: ExtensionBundleVersion must be 1.0.0")

        hosts = {
            h.attrib.get("Name"): h.attrib.get("Version")
            for h in root.findall(".//Host")
        }
        for host_name in ("PHXS", "PHSP"):
            if hosts.get(host_name) != "[16.0,99.9]":
                errors.append(f"manifest.xml: Host {host_name} must specify [16.0,99.9]")

        runtime = root.find(".//RequiredRuntime")
        if runtime is None or runtime.attrib.get("Name") != "CSXS" or runtime.attrib.get("Version") != "6.0":
            errors.append("manifest.xml: RequiredRuntime CSXS 6.0 missing")

        ext_ids = {ext.attrib.get("Id") for ext in root.findall(".//ExtensionList/Extension")}
        for required_id in ("com.qwen.image.photoshop.panel", "com.qwen.image.photoshop.preview"):
            if required_id not in ext_ids:
                errors.append(f"manifest.xml: missing Extension Id {required_id}")

        main_paths = {p.text for p in root.findall(".//MainPath") if p.text}
        if "./client/index.html" not in main_paths:
            errors.append("manifest.xml: missing MainPath ./client/index.html")
        if "./client/preview/preview.html" not in main_paths:
            errors.append("manifest.xml: missing MainPath ./client/preview/preview.html")
        script_path = root.find(".//ScriptPath")
        if script_path is None or script_path.text != "./host/main.jsx":
            errors.append("manifest.xml: ScriptPath must be ./host/main.jsx")

        cef_params = {p.text for p in root.findall(".//CEFCommandLine/Parameter") if p.text}
        for flag in ("--enable-nodejs", "--mixed-context"):
            if flag not in cef_params:
                errors.append(f"manifest.xml: missing CEF flag {flag}")


def check_es5_syntax(errors: list[str]) -> int:
    js_files = sorted(
        list(EXT_ROOT.rglob("*.js")) + list(EXT_ROOT.rglob("*.jsx"))
    )
    forbidden_patterns = [
        ("const declaration", re.compile(r"\bconst\b")),
        ("let declaration", re.compile(r"\blet\b")),
        ("arrow function", re.compile(r"=>")),
        ("template literal backtick", re.compile(r"`")),
        ("class keyword", re.compile(r"\bclass\b")),
        ("async keyword", re.compile(r"\basync\b")),
        ("await keyword", re.compile(r"\bawait\b")),
        ("fetch() call", re.compile(r"\bfetch\s*\(")),
        ("Promise identifier", re.compile(r"\bPromise\b")),
        ("spread/rest operator", re.compile(r"\.\.\.")),
        ("destructuring var", re.compile(r"\bvar\s*[\[{]")),
        ("default parameter", re.compile(r"\bfunction(?:\s+\w+)?\s*\([^)]*=")),
        ("for-of loop", re.compile(r"\bfor\s*\([^)]*\bof\b")),
    ]

    for js_file in js_files:
        raw = js_file.read_text(encoding="utf-8")
        cleaned = strip_js_comments_and_strings(raw)
        rel = js_file.relative_to(EXT_ROOT)
        for label, pattern in forbidden_patterns:
            match = pattern.search(cleaned)
            if match:
                line_no = cleaned.count("\n", 0, match.start()) + 1
                errors.append(f"ES5 violation ({label}) in {rel}:{line_no}: {match.group(0)!r}")

    return len(js_files)


def check_zero_hardcode(errors: list[str]) -> None:
    win_drive_re = re.compile(r"[A-Za-z]:\\")
    posix_users_re = re.compile("/" + "Users" + "/")
    posix_home_re = re.compile("/" + "home" + "/")
    secret_re = re.compile(r"(api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]", re.IGNORECASE)
    machine_re = re.compile(r"\b(RTX\s*\d{4}|i[3579]-\d{4,5}[A-Z]?)\b", re.IGNORECASE)

    checks = [
        ("hardcoded Windows drive path", win_drive_re),
        ("hardcoded POSIX user path", posix_users_re),
        ("hardcoded POSIX home path", posix_home_re),
        ("potential hardcoded secret", secret_re),
        ("hardcoded machine spec", machine_re),
    ]

    for path in sorted(EXT_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "validate_cep.py":
            continue
        if path.name != ".debug" and path.suffix.lower() not in {".xml", ".html", ".css", ".js", ".jsx", ".json"}:
            continue
        rel = path.relative_to(EXT_ROOT)
        text = path.read_text(encoding="utf-8")
        for label, rx in checks:
            match = rx.search(text)
            if match:
                line_no = text.count("\n", 0, match.start()) + 1
                errors.append(f"Zero-hardcode violation ({label}) in {rel}:{line_no}: {match.group(0)!r}")


def check_dom_ids_and_assets(errors: list[str]) -> tuple[int, int]:
    pairs = [
        (EXT_ROOT / "client" / "index.html", sorted((EXT_ROOT / "client" / "js").glob("*.js"))),
        (EXT_ROOT / "client" / "preview" / "preview.html", sorted((EXT_ROOT / "client" / "preview").glob("*.js"))),
    ]
    id_lookup_re = re.compile(r'(?:document\.getElementById|\bel)\(\s*["\']([^"\']+)["\']\s*\)')
    total_ids = 0
    checked_lookups = 0

    for html_path, js_files in pairs:
        if not html_path.exists():
            errors.append(f"Missing HTML file: {html_path.relative_to(EXT_ROOT)}")
            continue

        html = html_path.read_text(encoding="utf-8")
        html_ids = set(re.findall(r'\bid=["\']([^"\']+)["\']', html))
        total_ids += len(html_ids)

        asset_refs = re.findall(r'(?:src|href)=["\']((?:\./|\.\./)[^"\']+)["\']', html)
        for ref in asset_refs:
            asset_path = (html_path.parent / ref).resolve()
            if not asset_path.exists():
                errors.append(f"Missing HTML asset reference in {html_path.relative_to(EXT_ROOT)}: {ref}")

        for js_file in js_files:
            source = js_file.read_text(encoding="utf-8")
            rel = js_file.relative_to(EXT_ROOT)
            for match in id_lookup_re.finditer(source):
                dom_id = match.group(1)
                checked_lookups += 1
                if dom_id not in html_ids:
                    line_no = source.count("\n", 0, match.start()) + 1
                    errors.append(f"Missing DOM id {dom_id!r} referenced in {rel}:{line_no}")

    return total_ids, checked_lookups


def main() -> int:
    errors: list[str] = []
    check_xml_files(errors)
    js_count = check_es5_syntax(errors)
    check_zero_hardcode(errors)
    id_count, lookup_count = check_dom_ids_and_assets(errors)

    if errors:
        print(f"CEP VALIDATION FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("CEP VALIDATION PASSED:")
    print(f"  - XML files valid: manifest.xml, .debug")
    print(f"  - ES5 strict check passed: {js_count} .js/.jsx files")
    print(f"  - Zero-hardcode scan passed: 0 violations")
    print(f"  - DOM ID consistency passed: {lookup_count} lookups matched across {id_count} HTML IDs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
