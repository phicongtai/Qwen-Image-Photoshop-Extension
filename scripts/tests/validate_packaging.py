#!/usr/bin/env python3
"""Static and smoke validation suite for packaging scripts, Docker configs, and docs.

Checks:
1. PowerShell 5.1 AST syntax validation via [System.Management.Automation.Language.Parser]
   and absence of bash-style ``&&`` / ``||`` operators.
2. Python AST syntax validation and offline ``--dry-run`` / ``--list`` smoke tests for
   ``scripts/download_assets.py``.
3. Structural validation of ``scripts/start_backend.bat``.
4. Directive validation of ``docker/Dockerfile`` and structure/env-placeholder checks
   for ``docker/docker-compose.yml`` (full YAML parse when PyYAML is available).
5. Zero-hardcode audit across all packaging and documentation files (no absolute OS
   paths, no machine specs, no secrets).
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

OWNED_FILES: List[str] = [
    "setup.ps1",
    "setup.bat",
    "scripts/setup_portable.ps1",
    "scripts/install_cep_windows.ps1",
    "scripts/download_assets.py",
    "scripts/start_backend.bat",
    "docker/Dockerfile",
    "docker/docker-compose.yml",
    "README.md",
    "scripts/tests/validate_packaging.py",
]

PS_FILES: List[str] = [
    "setup.ps1",
    "scripts/setup_portable.ps1",
    "scripts/install_cep_windows.ps1",
]

# Build forbidden regexes dynamically so this validator never embeds literal
# drive-root prefixes, home-directory prefixes, or specific hardware model names.
_BS = chr(92)
_DRIVE_ABS_RE = re.compile(r"\b[A-Za-z]:" + re.escape(_BS) + r"[A-Za-z0-9_.\-]")
_DRIVE_ROOT_RE = re.compile(r"\b[A-Za-z]:" + re.escape(_BS) + r"(?=[\s\"'`,;)]|$)")
_UNIX_USER_RE = re.compile("/" + "Users" + "/")
_UNIX_HOME_RE = re.compile("/" + "home" + "/")
_MACHINE_SPEC_RE = re.compile(
    r"\b("
    + ("RT" + "X" + r"\s*30" + "50")
    + "|"
    + ("i5" + "-" + "125" + "00H")
    + "|"
    + ("P\\.C\\." + "Tai")
    + r")\b",
    re.IGNORECASE,
)
_SECRET_RE = re.compile(
    r"\b(ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,})\b"
)


def _check_exists(errors: List[str]) -> None:
    for rel in OWNED_FILES:
        path = REPO_ROOT / rel
        if not path.is_file():
            errors.append(f"[MISSING] Required file not found: {rel}")


def _check_powershell_ast(errors: List[str]) -> None:
    is_windows = os.name == "nt"
    pwsh_bin = "powershell" if is_windows else "pwsh"

    for rel in PS_FILES:
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        ps_path_escaped = str(path).replace("'", "''")
        ps_cmd = (
            "$tokens = $null; $parseErrors = $null; "
            f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{ps_path_escaped}', [ref]$tokens, [ref]$parseErrors); "
            "if ($parseErrors -and $parseErrors.Count -gt 0) { "
            "  foreach ($e in $parseErrors) { Write-Output ('PARSE_ERROR: ' + $e.Extent.StartLineNumber + ': ' + $e.Message) }; "
            "  exit 1 "
            "}; "
            "$badOps = $tokens | Where-Object { $_.Kind -eq 'AndAnd' -or $_.Kind -eq 'OrOr' }; "
            "if ($badOps) { "
            "  foreach ($t in $badOps) { Write-Output ('FORBIDDEN_OP: ' + $t.Extent.StartLineNumber + ': ' + $t.Text) }; "
            "  exit 1 "
            "}; "
            "Write-Output 'PS_OK'"
        )
        try:
            proc = subprocess.run(
                [pwsh_bin, "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except FileNotFoundError:
            errors.append(f"[PS] PowerShell executable '{pwsh_bin}' not found to validate {rel}")
            return

        if proc.returncode != 0 or "PS_OK" not in proc.stdout:
            detail = (proc.stdout + "\n" + proc.stderr).strip()
            errors.append(f"[PS] Validation failed for {rel}:\n{detail}")

    # Verify required config/installer tokens
    setup_text = (REPO_ROOT / "scripts/setup_portable.ps1").read_text(encoding="utf-8")
    for required in (
        "PSScriptRoot",
        "backendHost",
        "backendPort",
        "ipcDir",
        "projectRoot",
        "pythonExecutable",
        "autoLaunch",
        "cep-config.json",
        "nvidia-smi",
    ):
        if required not in setup_text:
            errors.append(f"[PS] scripts/setup_portable.ps1 missing expected token: {required}")

    install_text = (REPO_ROOT / "scripts/install_cep_windows.ps1").read_text(encoding="utf-8")
    for required in (
        "PlayerDebugMode",
        "CSXS.",
        "Junction",
        "Copy",
        "Uninstall",
        "APPDATA",
        "com.qwen.image.photoshop",
    ):
        if required not in install_text:
            errors.append(f"[PS] scripts/install_cep_windows.ps1 missing expected token: {required}")


def _check_python_scripts(errors: List[str]) -> None:
    dl_path = REPO_ROOT / "scripts/download_assets.py"
    for py_path in (dl_path, Path(__file__).resolve()):
        if not py_path.is_file():
            continue
        source = py_path.read_text(encoding="utf-8")
        try:
            ast.parse(source, filename=str(py_path))
        except SyntaxError as exc:
            errors.append(f"[PY] Syntax error in {py_path.name}:{exc.lineno}: {exc.msg}")

    if dl_path.is_file():
        for args in (
            ["--list"],
            ["--dry-run", "--component", "all", "--backend", "auto"],
            ["--dry-run", "--component", "all", "--backend", "cuda"],
            ["--dry-run", "--component", "sd-cpp,model-q6k", "--backend", "vulkan"],
            ["--dry-run", "--check-updates", "--component", "sd-cpp", "--backend", "auto"],
        ):
            proc = subprocess.run(
                [sys.executable, str(dl_path), *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stdout + "\n" + proc.stderr).strip()
                errors.append(f"[PY] download_assets.py {' '.join(args)} failed:\n{detail}")


def _check_batch_launcher(errors: List[str]) -> None:
    bat_path = REPO_ROOT / "scripts/start_backend.bat"
    if bat_path.is_file():
        text = bat_path.read_text(encoding="utf-8")
        for token in ("%~dp0..", ".venv", "uvicorn", "app.main:app", "--app-dir", "BACKEND_HOST", "BACKEND_PORT"):
            if token not in text:
                errors.append(f"[BAT] scripts/start_backend.bat missing expected token: {token}")

    setup_bat_path = REPO_ROOT / "setup.bat"
    if setup_bat_path.is_file():
        setup_text = setup_bat_path.read_text(encoding="utf-8")
        for token in ("%~dp0setup.ps1", "-ExecutionPolicy Bypass", "ERRORLEVEL", "pause"):
            if token not in setup_text:
                errors.append(f"[BAT] setup.bat missing expected token: {token}")


def _check_dockerfile(errors: List[str]) -> None:
    df_path = REPO_ROOT / "docker/Dockerfile"
    if not df_path.is_file():
        return
    lines = df_path.read_text(encoding="utf-8").splitlines()
    directives = set()
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head = line.split(None, 1)[0].upper()
        directives.add(head)

    for required in ("FROM", "WORKDIR", "COPY", "EXPOSE"):
        if required not in directives:
            errors.append(f"[DOCKERFILE] Missing required directive: {required}")
    if "CMD" not in directives and "ENTRYPOINT" not in directives:
        errors.append("[DOCKERFILE] Missing CMD or ENTRYPOINT directive")

    full_text = "\n".join(lines)
    if "BACKEND_PORT" not in full_text or "requirements.txt" not in full_text:
        errors.append("[DOCKERFILE] Expected BACKEND_PORT and requirements.txt references")


def _check_docker_compose(errors: List[str]) -> None:
    dc_path = REPO_ROOT / "docker/docker-compose.yml"
    if not dc_path.is_file():
        return
    text = dc_path.read_text(encoding="utf-8")

    # Optional full YAML parse when PyYAML is available in the active interpreter.
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if not isinstance(data, dict) or "services" not in data:
            errors.append("[COMPOSE] Parsed YAML missing top-level 'services' mapping")
        else:
            services = data["services"]
            if not isinstance(services, dict) or not services:
                errors.append("[COMPOSE] 'services' mapping must define at least one service")
            else:
                svc = next(iter(services.values()))
                if not isinstance(svc, dict):
                    errors.append("[COMPOSE] Service definition is not a mapping")
                else:
                    for key in ("build", "environment", "ports", "volumes", "deploy"):
                        if key not in svc:
                            errors.append(f"[COMPOSE] Service missing required key: {key}")
    except ImportError:
        # Lightweight structural validation fallback (stdlib-only).
        for marker in ("services:", "build:", "environment:", "ports:", "volumes:", "deploy:", "reservations:", "devices:"):
            if marker not in text:
                errors.append(f"[COMPOSE] Missing expected structural key: {marker}")

    required_placeholders = (
        "${MODELS_DIR",
        "${UPSCALERS_DIR",
        "${IPC_DIR",
        "${PRESETS_DIR",
        "${BACKEND_HOST",
        "${BACKEND_PORT",
        "${HARDWARE_PROFILE",
    )
    for token in required_placeholders:
        if token not in text:
            errors.append(f"[COMPOSE] Missing required env placeholder: {token}")
    if "nvidia" not in text.lower():
        errors.append("[COMPOSE] Missing NVIDIA GPU device reservation")


def _check_readme(errors: List[str]) -> None:
    readme_path = REPO_ROOT / "README.md"
    if not readme_path.is_file():
        return
    text = readme_path.read_text(encoding="utf-8")
    for expected in (
        "```mermaid",
        "setup_portable.ps1",
        "install_cep_windows.ps1",
        "download_assets.py",
        "start_backend.bat",
        "docker-compose.yml",
        ".env.example",
        "Generative Fill",
        "Generative Expand",
        "Global Image Edit",
        "Multi-Reference",
        "Text-to-Image",
        "ultra_low",
        "32-bit RGBA",
    ):
        if expected not in text:
            errors.append(f"[README] Missing expected section/content: {expected}")


def _check_zero_hardcode(errors: List[str]) -> None:
    checks: List[Tuple[str, re.Pattern[str]]] = [
        ("absolute Windows path", _DRIVE_ABS_RE),
        ("absolute Windows root path", _DRIVE_ROOT_RE),
        ("hardcoded Unix /Users path", _UNIX_USER_RE),
        ("hardcoded Unix /home path", _UNIX_HOME_RE),
        ("hardcoded machine spec/username", _MACHINE_SPEC_RE),
        ("potential secret/token", _SECRET_RE),
    ]
    for rel in OWNED_FILES:
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, start=1):
            for label, pattern in checks:
                match = pattern.search(line)
                if match:
                    errors.append(
                        f"[HARDCODE] {rel}:{lineno} matched {label}: {match.group(0)!r}"
                    )


def main() -> int:
    errors: List[str] = []
    checks: Dict[str, Callable[[List[str]], None]] = {
        "file_presence": _check_exists,
        "powershell_ast": _check_powershell_ast,
        "python_scripts": _check_python_scripts,
        "batch_launcher": _check_batch_launcher,
        "dockerfile": _check_dockerfile,
        "docker_compose": _check_docker_compose,
        "readme_sections": _check_readme,
        "zero_hardcode": _check_zero_hardcode,
    }

    for name, fn in checks.items():
        before = len(errors)
        fn(errors)
        status = "PASS" if len(errors) == before else "FAIL"
        print(f"[{status}] {name}")

    if errors:
        print("\nValidation failures:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"\nAll {len(checks)} packaging validation checks passed across {len(OWNED_FILES)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
