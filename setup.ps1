<#
.SYNOPSIS
    One-command end-to-end setup orchestrator for Qwen-Image-Photoshop-Extension on Windows.
.DESCRIPTION
    Runs preflight checks (Python 3.10+ / uv, free disk space, GPU/VRAM auto-detection),
    prepares the portable runtime (.venv, .env, runtime directories, cep-config.json),
    downloads stable-diffusion.cpp binaries and model weights, sideloads the CEP panel
    into Adobe Photoshop, and verifies imports and the backend /health endpoint.
.NOTES
    Windows PowerShell 5.1+ compatible. No administrator privileges required.
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "cuda", "vulkan", "cpu")]
    [string]$Backend = "auto",
    [switch]$SkipModels,
    [switch]$SkipAssets,
    [switch]$SkipVenv,
    [switch]$SkipCep,
    [switch]$SkipHealthCheck,
    [ValidateSet("Junction", "Copy")]
    [string]$CepMode = "Junction",
    [switch]$DryRun,
    [switch]$Force,
    [switch]$Upgrade,
    [switch]$SkipUpdateCheck,
    [switch]$StartBackend,
    [switch]$Uninstall
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Read-DotEnv {
    param([string]$Path)
    $values = @{}
    if (-not (Test-Path -LiteralPath $Path)) {
        return $values
    }
    foreach ($rawLine in Get-Content -LiteralPath $Path -Encoding UTF8) {
        $line = $rawLine.Trim()
        if ($line.Length -eq 0 -or $line.StartsWith("#")) {
            continue
        }
        $eqIndex = $line.IndexOf("=")
        if ($eqIndex -lt 1) {
            continue
        }
        $key = $line.Substring(0, $eqIndex).Trim()
        $val = $line.Substring($eqIndex + 1).Trim()
        if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
            if ($val.Length -ge 2) {
                $val = $val.Substring(1, $val.Length - 2)
            }
        }
        $values[$key] = $val
    }
    return $values
}

function Get-ConfigValue {
    param(
        [hashtable]$EnvMap,
        [string]$Key,
        [string]$Default
    )
    $procVal = [System.Environment]::GetEnvironmentVariable($Key)
    if (-not [string]::IsNullOrWhiteSpace($procVal)) {
        return $procVal.Trim()
    }
    if ($EnvMap.ContainsKey($Key) -and -not [string]::IsNullOrWhiteSpace($EnvMap[$Key])) {
        return $EnvMap[$Key].Trim()
    }
    return $Default
}

function Resolve-ProjectPath {
    param(
        [string]$BaseRoot,
        [string]$Value
    )
    if ([System.IO.Path]::IsPathRooted($Value)) {
        return [System.IO.Path]::GetFullPath($Value)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $BaseRoot $Value))
}

function Test-PythonCandidate {
    param(
        [string]$Executable,
        [string[]]$BaseArgs = @()
    )
    if ([string]::IsNullOrWhiteSpace($Executable)) {
        return [PSCustomObject]@{ Valid = $false; Version = ""; Path = ""; Reason = "Empty executable" }
    }
    if ($Executable -match "\\WindowsApps\\python(\d+(\.\d+)?)?\.exe$") {
        return [PSCustomObject]@{ Valid = $false; Version = ""; Path = $Executable; Reason = "Windows Store app-execution alias" }
    }
    try {
        $probeCode = "import sys; print(sys.executable); print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}'); raise SystemExit(0 if sys.version_info >= (3, 10) else 3)"
        $argsList = @()
        if ($null -ne $BaseArgs -and $BaseArgs.Count -gt 0) {
            $argsList += $BaseArgs
        }
        $argsList += @("-c", $probeCode)
        $out = & $Executable @argsList 2>$null
        $exitCode = $LASTEXITCODE
        $lines = @($out | Where-Object { $_ -and $_.ToString().Trim().Length -gt 0 } | ForEach-Object { $_.ToString().Trim() })
        $resolvedExe = if ($lines.Count -ge 1) { $lines[0] } else { $Executable }
        $verStr = if ($lines.Count -ge 2) { $lines[1] } else { "" }

        if ($resolvedExe -match "\\WindowsApps\\python(\d+(\.\d+)?)?\.exe$") {
            return [PSCustomObject]@{ Valid = $false; Version = $verStr; Path = $resolvedExe; Reason = "Windows Store app-execution alias" }
        }
        if ($exitCode -eq 0) {
            return [PSCustomObject]@{ Valid = $true; Version = $verStr; Path = $resolvedExe; Reason = "" }
        }
        if ($exitCode -eq 3 -and -not [string]::IsNullOrWhiteSpace($verStr)) {
            return [PSCustomObject]@{ Valid = $false; Version = $verStr; Path = $resolvedExe; Reason = "Python $verStr is older than required 3.10" }
        }
        return [PSCustomObject]@{ Valid = $false; Version = $verStr; Path = $resolvedExe; Reason = "Execution failed (exit code $exitCode)" }
    } catch {
        return [PSCustomObject]@{ Valid = $false; Version = ""; Path = $Executable; Reason = $_.Exception.Message }
    }
}

function Find-ValidSystemPython {
    $candidates = @()
    $pyCmd = Get-Command "py" -ErrorAction SilentlyContinue
    if ($null -ne $pyCmd) {
        $candidates += @{ Executable = $pyCmd.Source; BaseArgs = @("-3") }
    }
    $pythonCmds = @(Get-Command "python" -All -ErrorAction SilentlyContinue)
    foreach ($cmd in $pythonCmds) {
        if ($cmd.Source) {
            $candidates += @{ Executable = $cmd.Source; BaseArgs = @() }
        }
    }
    $python3Cmds = @(Get-Command "python3" -All -ErrorAction SilentlyContinue)
    foreach ($cmd in $python3Cmds) {
        if ($cmd.Source) {
            $candidates += @{ Executable = $cmd.Source; BaseArgs = @() }
        }
    }

    $rejectReasons = @()
    foreach ($cand in $candidates) {
        $res = Test-PythonCandidate -Executable $cand.Executable -BaseArgs $cand.BaseArgs
        if ($res.Valid) {
            return [PSCustomObject]@{
                Found      = $true
                Executable = $cand.Executable
                BaseArgs   = $cand.BaseArgs
                Resolved   = $res.Path
                Version    = $res.Version
                Reasons    = $rejectReasons
            }
        }
        if ($res.Reason) {
            $rejectReasons += "$($cand.Executable): $($res.Reason)"
        }
    }

    return [PSCustomObject]@{
        Found      = $false
        Executable = ""
        BaseArgs   = @()
        Resolved   = ""
        Version    = ""
        Reasons    = $rejectReasons
    }
}

function Get-HardwareRecommendation {
    $gpuName = "CPU Only (no NVIDIA GPU detected)"
    $vramMb = 0
    $ramMb = 0
    $backendType = "cpu"
    $virtualPattern = "(?i)(Microsoft\s+Basic\s+Display|Remote\s+Display|Virtual|Citrix|VMware|Parsec|Hyper-V|Mirror|Indirect|RDP)"

    try {
        $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
        if ($null -ne $cs -and $cs.TotalPhysicalMemory -gt 0) {
            $ramMb = [int][Math]::Round($cs.TotalPhysicalMemory / 1MB)
        }
    } catch {
        $ramMb = 0
    }

    $nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if ($null -ne $nvidiaSmi) {
        try {
            $smiOut = & $nvidiaSmi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
            if ($LASTEXITCODE -eq 0 -and $null -ne $smiOut) {
                $bestName = ""
                $bestVram = [double]-1
                $culture = [System.Globalization.CultureInfo]::InvariantCulture
                $styles = [System.Globalization.NumberStyles]::Float
                foreach ($rawLine in @($smiOut)) {
                    $line = $rawLine.ToString().Trim()
                    if ([string]::IsNullOrWhiteSpace($line)) {
                        continue
                    }
                    $commaIdx = $line.LastIndexOf(",")
                    if ($commaIdx -lt 1) {
                        continue
                    }
                    $candName = $line.Substring(0, $commaIdx).Trim()
                    $candMemStr = $line.Substring($commaIdx + 1).Trim()
                    $parsedMem = [double]0
                    if ([double]::TryParse($candMemStr, $styles, $culture, [ref]$parsedMem)) {
                        if ($parsedMem -gt $bestVram) {
                            $bestVram = $parsedMem
                            $bestName = $candName
                        }
                    } elseif ([string]::IsNullOrWhiteSpace($bestName)) {
                        $bestName = $candName
                        $bestVram = 0
                    }
                }
                if (-not [string]::IsNullOrWhiteSpace($bestName)) {
                    $gpuName = $bestName
                    $vramMb = if ($bestVram -gt 0) { [int][Math]::Round($bestVram) } else { 0 }
                    $backendType = "cuda"
                }
            }
        } catch {
            # Fall through to WMI probe.
        }
    }

    if ($backendType -eq "cpu") {
        try {
            $adapters = @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop | Where-Object {
                $_.Name -and ($_.Name.ToString().Trim() -notmatch $virtualPattern)
            })
            $bestAdapter = $null
            $bestBytes = [int64]0
            foreach ($adapter in $adapters) {
                $bytes = [int64]0
                if ($null -ne $adapter.AdapterRAM) {
                    $bytes = [int64]$adapter.AdapterRAM
                }
                if ($bytes -ge $bestBytes) {
                    $bestBytes = $bytes
                    $bestAdapter = $adapter
                }
            }
            if ($null -ne $bestAdapter) {
                $gpuName = $bestAdapter.Name.ToString().Trim()
                if ($bestBytes -gt 0) {
                    $vramMb = [int][Math]::Round($bestBytes / 1MB)
                    $backendType = "vulkan"
                }
            }
        } catch {
            # Keep CPU fallback.
        }
    }

    if ($vramMb -gt 14336) {
        $profile = "high"
    } elseif ($vramMb -gt 6144) {
        $profile = "mid"
    } else {
        $profile = "ultra_low"
    }

    return [PSCustomObject]@{
        GpuName     = $gpuName
        VramMb      = $vramMb
        RamMb       = $ramMb
        BackendType = $backendType
        Profile     = $profile
    }
}

$ProjectRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
$PortableScript = Join-Path $ProjectRoot "scripts\setup_portable.ps1"
$DownloadScript = Join-Path $ProjectRoot "scripts\download_assets.py"
$InstallCepScript = Join-Path $ProjectRoot "scripts\install_cep_windows.ps1"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$RequirementsPath = Join-Path $ProjectRoot "backend\requirements.txt"
$BackendDir = Join-Path $ProjectRoot "backend"

Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host "  Qwen-Image-Photoshop-Extension - End-to-End Setup" -ForegroundColor Cyan
Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host "Project root : $ProjectRoot"
if ($DryRun) {
    Write-Host "Mode         : DRY-RUN (no changes, no downloads)" -ForegroundColor Yellow
}

# Handle -Uninstall early
if ($Uninstall) {
    Write-Host ""
    Write-Host "[Step] Uninstalling sideloaded CEP panel..." -ForegroundColor Cyan
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would run: scripts\install_cep_windows.ps1 -Uninstall" -ForegroundColor Yellow
    } else {
        & $InstallCepScript -Uninstall
    }
    Write-Host ""
    Write-Host "=== Uninstall Complete ===" -ForegroundColor Cyan
    Write-Host "Preserved: .venv, .env, models/, and runtime/ (delete manually if desired)."
    exit 0
}

# Load .env (or .env.example as read-only preview during -DryRun)
$EnvPath = Join-Path $ProjectRoot ".env"
$EnvReadPath = $EnvPath
if (-not (Test-Path -LiteralPath $EnvReadPath)) {
    $EnvExample = Join-Path $ProjectRoot ".env.example"
    if (Test-Path -LiteralPath $EnvExample) {
        $EnvReadPath = $EnvExample
    }
}
$EnvMap = Read-DotEnv -Path $EnvReadPath
$BackendHost = Get-ConfigValue -EnvMap $EnvMap -Key "BACKEND_HOST" -Default "127.0.0.1"
$BackendPortRaw = Get-ConfigValue -EnvMap $EnvMap -Key "BACKEND_PORT" -Default "8765"
$BackendPort = 8765
if (-not [int]::TryParse($BackendPortRaw, [ref]$BackendPort)) {
    $BackendPort = 8765
}
$ModelsDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "MODELS_DIR" -Default "models")
$SdBinDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "SD_BIN_DIR" -Default "bin/stable-diffusion.cpp")
$SdCliBin = Get-ConfigValue -EnvMap $EnvMap -Key "SD_CLI_BIN" -Default "sd-cli.exe"

# ------------------------------------------------------------------
# Step 1: Preflight
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[1/6] Preflight checks..." -ForegroundColor Cyan

$UvCmd = Get-Command "uv" -ErrorAction SilentlyContinue
$SysPy = Find-ValidSystemPython
$HasVenv = Test-Path -LiteralPath $VenvPython

if ($null -ne $UvCmd) {
    Write-Host "  [OK] uv found: $($UvCmd.Source)" -ForegroundColor Green
}
if ($SysPy.Found) {
    Write-Host "  [OK] Python $($SysPy.Version) found: $($SysPy.Resolved)" -ForegroundColor Green
}
if ($null -eq $UvCmd -and -not $SysPy.Found -and -not $HasVenv) {
    $msg = "Neither uv nor a valid Python 3.10+ installation was found (Windows Store aliases are skipped). Install via 'winget install Python.Python.3.12' or 'winget install astral-sh.uv' and re-run setup."
    if ($DryRun) {
        Write-Warning $msg
    } else {
        throw $msg
    }
}

$WillDownloadModels = (-not $SkipAssets) -and (-not $SkipModels)
if ($WillDownloadModels) {
    try {
        $rootQualifier = [System.IO.Path]::GetPathRoot($ProjectRoot)
        if (-not [string]::IsNullOrWhiteSpace($rootQualifier)) {
            $driveInfo = New-Object System.IO.DriveInfo($rootQualifier)
            $freeGb = [Math]::Round($driveInfo.AvailableFreeSpace / 1GB, 1)
            if ($freeGb -lt 25) {
                Write-Warning "Low free disk space on $rootQualifier ($freeGb GB free). Downloading all models requires ~25 GB free space."
            } else {
                Write-Host "  [OK] Free disk space on ${rootQualifier}: $freeGb GB" -ForegroundColor Green
            }
        }
    } catch {
        # Skip disk check if drive info cannot be queried (e.g., UNC path).
    }
}

$Hw = Get-HardwareRecommendation
$EffectiveBackend = if ($Backend -eq "auto") { $Hw.BackendType } else { $Backend }
Write-Host "  [OK] GPU: $($Hw.GpuName) | VRAM: $($Hw.VramMb) MB | RAM: $($Hw.RamMb) MB" -ForegroundColor Green
Write-Host "  [OK] Selected backend: $EffectiveBackend (requested: $Backend) | Profile: $($Hw.Profile)" -ForegroundColor Green

# ------------------------------------------------------------------
# Step 2: Portable Runtime Setup
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[2/6] Setting up portable Python runtime & config..." -ForegroundColor Cyan

$setupArgs = @{ ForceConfig = $true }
if ($SkipVenv) {
    $setupArgs["SkipInstall"] = $true
}
if ($DryRun) {
    $setupArgs["DryRun"] = $true
}
& $PortableScript @setupArgs

$UpdateCheckStatus = if ($SkipUpdateCheck) { "Skipped (-SkipUpdateCheck)" } elseif ($DryRun) { "Dry-run" } else { "Enabled" }
if ($SkipVenv) {
    # Skip venv update check when venv step is skipped.
} elseif ($DryRun) {
    Write-Host "  [DRY-RUN] Would check for outdated Python packages and upgrade if newer versions exist" -ForegroundColor Yellow
} elseif ($Upgrade -or (-not $SkipUpdateCheck)) {
    if (Test-Path -LiteralPath $VenvPython) {
        $needPyUpgrade = [bool]$Upgrade
        $outdatedNames = @()
        if (-not $Upgrade) {
            Write-Host "  Checking Python packages for newer versions..." -ForegroundColor Cyan
            try {
                $outdatedRaw = & $VenvPython -m pip list --outdated --format=json 2>$null
                if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace(($outdatedRaw -join ""))) {
                    $outdatedList = @(($outdatedRaw -join "`n") | ConvertFrom-Json)
                    foreach ($pkg in $outdatedList) {
                        if ($pkg -and $pkg.name) {
                            $outdatedNames += "$($pkg.name) ($($pkg.version) -> $($pkg.latest_version))"
                        }
                    }
                    if ($outdatedNames.Count -gt 0) {
                        Write-Host "  [UPDATE] Outdated Python packages ($($outdatedNames.Count)): $($outdatedNames -join ', ')" -ForegroundColor Yellow
                        $needPyUpgrade = $true
                    } else {
                        Write-Host "  [OK] Python packages are up to date" -ForegroundColor Green
                        $UpdateCheckStatus = "Python up to date"
                    }
                } else {
                    Write-Warning "Could not query PyPI for outdated Python packages (offline or pip error); keeping installed versions."
                    $UpdateCheckStatus = "Warning (pip check offline)"
                }
            } catch {
                Write-Warning "Could not check Python package updates: $($_.Exception.Message)"
                $UpdateCheckStatus = "Warning (pip check failed)"
            }
        }
        if ($needPyUpgrade) {
            if ($null -ne $UvCmd) {
                Write-Host "  Upgrading backend packages with uv pip..." -ForegroundColor Yellow
                & $UvCmd.Source pip install --upgrade --python $VenvPython -r $RequirementsPath
            } else {
                Write-Host "  Upgrading backend packages with pip..." -ForegroundColor Yellow
                & $VenvPython -m pip install --upgrade -r $RequirementsPath
            }
            if ($LASTEXITCODE -ne 0) {
                if ($Upgrade) {
                    throw "Package upgrade failed (exit code $LASTEXITCODE)."
                }
                Write-Warning "Python package upgrade failed (exit code $LASTEXITCODE); continuing with installed versions."
                $UpdateCheckStatus = "Warning (upgrade failed)"
            } else {
                Write-Host "  [OK] Backend packages upgraded" -ForegroundColor Green
                $UpdateCheckStatus = if ($outdatedNames.Count -gt 0) { "Upgraded $($outdatedNames.Count) package(s)" } else { "Upgraded" }
            }
        }
    }
}

# ------------------------------------------------------------------
# Step 3: Assets & Models
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[3/6] Downloading binaries and models..." -ForegroundColor Cyan

$AssetsStatus = "Skipped"
if ($SkipAssets) {
    Write-Host "  [SKIP] Asset download skipped (-SkipAssets)" -ForegroundColor DarkYellow
} else {
    $Components = if ($SkipModels) { "sd-cpp" } else { "all" }
    $DlPython = ""
    if (Test-Path -LiteralPath $VenvPython) {
        $DlPython = $VenvPython
    } elseif ($DryRun -and $SysPy.Found) {
        $DlPython = $SysPy.Executable
    } else {
        throw "Virtual environment Python not found at $VenvPython. Run without -SkipVenv first."
    }

    $DlArgs = @()
    if ((-not (Test-Path -LiteralPath $VenvPython)) -and $DryRun -and $SysPy.Found -and $SysPy.BaseArgs.Count -gt 0) {
        $DlArgs += $SysPy.BaseArgs
    }
    $DlArgs += @($DownloadScript, "--component", $Components, "--backend", $EffectiveBackend)
    if ($Force) {
        $DlArgs += "--force"
    }
    if ($DryRun) {
        $DlArgs += "--dry-run"
        if (-not $SkipUpdateCheck -and -not $Force) {
            $DlArgs += "--check-updates"
        }
    } elseif ((-not $SkipUpdateCheck) -and (-not $Force)) {
        $DlArgs += "--check-updates"
    }

    & $DlPython @DlArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Asset download failed (exit code $LASTEXITCODE)."
    }
    $AssetsStatus = if ($DryRun) { "Dry-run ($Components, $EffectiveBackend)" } else { "Ready ($Components, $EffectiveBackend)" }
}

# ------------------------------------------------------------------
# Step 4: CEP Panel Installation
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[4/6] Installing Adobe Photoshop CEP panel..." -ForegroundColor Cyan

$CepStatus = "Skipped"
if ($SkipCep) {
    Write-Host "  [SKIP] CEP installation skipped (-SkipCep)" -ForegroundColor DarkYellow
} elseif ($DryRun) {
    $forceNote = if ($Force) { " -Force" } else { "" }
    Write-Host "  [DRY-RUN] Would run: scripts\install_cep_windows.ps1 -Mode $CepMode$forceNote" -ForegroundColor Yellow
    $CepStatus = "Dry-run ($CepMode)"
} else {
    $cepArgs = @{ Mode = $CepMode }
    if ($Force) {
        $cepArgs["Force"] = $true
    }
    & $InstallCepScript @cepArgs
    $CepStatus = "Installed ($CepMode)"
}

# ------------------------------------------------------------------
# Step 5: Smoke & Health Check
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[5/6] Smoke & health check..." -ForegroundColor Cyan

$HealthStatus = "Skipped"
if ($SkipHealthCheck -or $DryRun) {
    $reason = if ($DryRun) { "dry-run" } else { "-SkipHealthCheck" }
    Write-Host "  [SKIP] Smoke & health check skipped ($reason)" -ForegroundColor DarkYellow
} else {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        Write-Warning "Skipping smoke check because .venv\Scripts\python.exe does not exist."
        $HealthStatus = "Skipped (no .venv)"
    } else {
        # Verify core Python imports
        $importCode = "import sys; sys.path.insert(0, r'$BackendDir'); import fastapi, uvicorn, cv2, PIL, onnxruntime, app.main; print('IMPORTS_OK')"
        $importOut = & $VenvPython -c $importCode 2>&1
        if ($LASTEXITCODE -ne 0 -or ($importOut -notmatch "IMPORTS_OK")) {
            Write-Warning "Core Python import check failed: $importOut"
            $HealthStatus = "Warning (import error)"
        } else {
            Write-Host "  [OK] Core Python imports verified (fastapi, uvicorn, cv2, PIL, onnxruntime, app.main)" -ForegroundColor Green
        }

        # Check sd-cli binary and default model files
        $sdCliPath = Join-Path $SdBinDir $SdCliBin
        if (Test-Path -LiteralPath $sdCliPath) {
            Write-Host "  [OK] Found inference binary: $sdCliPath" -ForegroundColor Green
        } else {
            Write-Warning "Inference binary not found yet: $sdCliPath"
        }

        $expectedModels = @(
            "qwen-image-2.1-turbo-Q6_K.gguf",
            "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
            "mmproj-Qwen3-VL-8B-Instruct-F16.gguf",
            "qwen_image_2.1_vae_bf16.safetensors"
        )
        $missingModels = @()
        foreach ($mf in $expectedModels) {
            $mPath = Join-Path $ModelsDir $mf
            if (-not (Test-Path -LiteralPath $mPath)) {
                $missingModels += $mf
            }
        }
        if ($missingModels.Count -eq 0) {
            Write-Host "  [OK] All default model files present in $ModelsDir" -ForegroundColor Green
        } else {
            Write-Warning "Missing model file(s) in $ModelsDir : $($missingModels -join ', ')"
        }

        # Probe /health (start temporary server if not already running)
        $probeHost = if ($BackendHost -eq "0.0.0.0" -or $BackendHost -eq "::") { "127.0.0.1" } else { $BackendHost }
        $healthUrl = "http://${probeHost}:${BackendPort}/health"
        $alreadyRunning = $false
        try {
            $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 -ErrorAction Stop
            $alreadyRunning = $true
            Write-Host "  [OK] Backend already running at $healthUrl" -ForegroundColor Green
            $HealthStatus = "OK (already running)"
        } catch {
            $alreadyRunning = $false
        }

        if (-not $alreadyRunning) {
            $tmpProc = $null
            $startedOk = $false
            try {
                Write-Host "  Starting temporary backend for health check at $healthUrl ..." -ForegroundColor Yellow
                $uvicornArgs = @(
                    "-u", "-m", "uvicorn", "app.main:app",
                    "--app-dir", $BackendDir,
                    "--host", $BackendHost,
                    "--port", "$BackendPort"
                )
                $tmpProc = Start-Process -FilePath $VenvPython -ArgumentList $uvicornArgs -WorkingDirectory $ProjectRoot -PassThru -WindowStyle Hidden
                $deadline = (Get-Date).AddSeconds(15)
                while ((Get-Date) -lt $deadline) {
                    if ($tmpProc.HasExited) {
                        Write-Warning "Temporary backend process exited early with code $($tmpProc.ExitCode)."
                        break
                    }
                    try {
                        $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 -ErrorAction Stop
                        $startedOk = $true
                        Write-Host "  [OK] Health check passed at $healthUrl" -ForegroundColor Green
                        $HealthStatus = "OK"
                        break
                    } catch {
                        Start-Sleep -Milliseconds 500
                    }
                }
                if (-not $startedOk -and ($HealthStatus -eq "Skipped" -or $HealthStatus -eq "Warning (import error)")) {
                    Write-Warning "Backend did not respond at $healthUrl within 15 seconds."
                    $HealthStatus = "Warning (health timeout)"
                }
            } finally {
                if ($null -ne $tmpProc -and (-not $tmpProc.HasExited)) {
                    if ($StartBackend -and $startedOk) {
                        Write-Host "  [OK] Leaving backend running (PID $($tmpProc.Id)) because -StartBackend was specified." -ForegroundColor Green
                        $HealthStatus = "OK (running, PID $($tmpProc.Id))"
                    } else {
                        try {
                            Stop-Process -Id $tmpProc.Id -Force -ErrorAction SilentlyContinue
                        } catch {
                            # Ignore cleanup errors.
                        }
                    }
                }
            }
        }
    }
}

# ------------------------------------------------------------------
# Step 6: Summary
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[6/6] Setup Summary" -ForegroundColor Cyan
Write-Host "  Backend      : $EffectiveBackend (profile: $($Hw.Profile))"
Write-Host "  Venv         : $(if ($SkipVenv) { 'Skipped' } elseif ($DryRun) { 'Dry-run' } else { 'Ready' })"
Write-Host "  Update Check : $UpdateCheckStatus"
Write-Host "  Assets       : $AssetsStatus"
Write-Host "  CEP Panel    : $CepStatus"
Write-Host "  Health Check : $HealthStatus"
Write-Host ""
if ($DryRun) {
    Write-Host "[DRY-RUN] No files were created or modified, and nothing was downloaded." -ForegroundColor Yellow
} else {
    Write-Host "Next step: Restart Photoshop -> Window -> Extensions -> Qwen Image AI" -ForegroundColor Green
}
