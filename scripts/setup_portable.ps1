<#
.SYNOPSIS
    Prepares a self-contained Native Windows Portable environment for Qwen-Image-Photoshop-Extension.
.DESCRIPTION
    Resolves the repository root dynamically, creates an isolated Python virtual environment
    (preferring `uv` when available, otherwise falling back to Python 3.10+ `-m venv`), installs
    backend dependencies, initializes `.env` from `.env.example`, creates runtime directories,
    probes GPU/VRAM to recommend a Hardware Profile, and keeps untracked
    `cep-extension/cep-config.json` synchronized with dynamically resolved paths.
.NOTES
    Windows PowerShell 5.1+ compatible. No administrator privileges required.
#>
[CmdletBinding()]
param(
    [switch]$SkipInstall,
    [switch]$ForceConfig,
    [switch]$DryRun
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

function ConvertTo-SlashPath {
    param([string]$Value)
    return ($Value -replace "\\", "/")
}

function ConvertTo-BoolValue {
    param([string]$Value, [bool]$Default = $true)
    if ([string]::IsNullOrWhiteSpace($Value)) {
        return $Default
    }
    switch ($Value.Trim().ToLowerInvariant()) {
        "1"     { return $true }
        "true"  { return $true }
        "yes"   { return $true }
        "on"    { return $true }
        "0"     { return $false }
        "false" { return $false }
        "no"    { return $false }
        "off"   { return $false }
        default { return $Default }
    }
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
        $engine = "sd-server (warm)"
        $maxDim = 2048
    } elseif ($vramMb -gt 6144) {
        $profile = "mid"
        $engine = "sd-cli (on-demand)"
        $maxDim = 1536
    } else {
        $profile = "ultra_low"
        $engine = "sd-cli (on-demand)"
        $maxDim = 1024
    }

    return [PSCustomObject]@{
        GpuName     = $gpuName
        VramMb      = $vramMb
        RamMb       = $ramMb
        BackendType = $backendType
        Profile     = $profile
        Engine      = $engine
        MaxDim      = $maxDim
    }
}

$ProjectRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
Write-Host "=== Qwen-Image-Photoshop-Extension Portable Setup ===" -ForegroundColor Cyan
Write-Host "Project root: $ProjectRoot"
if ($DryRun) {
    Write-Host "Mode        : DRY-RUN (no files will be created or modified)" -ForegroundColor Yellow
}

# 1. Initialize .env from .env.example if missing
$EnvExamplePath = Join-Path $ProjectRoot ".env.example"
$EnvPath = Join-Path $ProjectRoot ".env"
$EnvReadPath = $EnvPath
if (-not (Test-Path -LiteralPath $EnvPath)) {
    if (Test-Path -LiteralPath $EnvExamplePath) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would create .env from .env.example" -ForegroundColor Yellow
            $EnvReadPath = $EnvExamplePath
        } else {
            Copy-Item -LiteralPath $EnvExamplePath -Destination $EnvPath
            Write-Host "[OK] Created .env from .env.example" -ForegroundColor Green
        }
    } else {
        Write-Warning ".env.example not found; proceeding with default configuration values."
    }
} else {
    Write-Host "[OK] Existing .env preserved" -ForegroundColor Green
}

$EnvMap = Read-DotEnv -Path $EnvReadPath

# 2. Resolve configured paths
$BackendHost = Get-ConfigValue -EnvMap $EnvMap -Key "BACKEND_HOST" -Default "127.0.0.1"
$BackendPortRaw = Get-ConfigValue -EnvMap $EnvMap -Key "BACKEND_PORT" -Default "8765"
$BackendPort = 8765
if (-not [int]::TryParse($BackendPortRaw, [ref]$BackendPort)) {
    Write-Warning "Invalid BACKEND_PORT '$BackendPortRaw'; falling back to 8765."
    $BackendPort = 8765
}
$AutoLaunchRaw = Get-ConfigValue -EnvMap $EnvMap -Key "AUTO_LAUNCH_BACKEND" -Default "true"
$AutoLaunch = ConvertTo-BoolValue -Value $AutoLaunchRaw -Default $true

$ModelsDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "MODELS_DIR" -Default "models")
$UpscalersDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "UPSCALERS_DIR" -Default "models/upscalers")
$SdBinDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "SD_BIN_DIR" -Default "bin/stable-diffusion.cpp")
$IpcDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "IPC_DIR" -Default "runtime/ipc")
$WorkDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "WORK_DIR" -Default "runtime/jobs")
$MemoryDir = Resolve-ProjectPath -BaseRoot $ProjectRoot -Value (Get-ConfigValue -EnvMap $EnvMap -Key "MEMORY_DIR" -Default "runtime/project_memory")

# 3. Create required runtime directories
$DirsToCreate = @(
    $ModelsDir,
    $UpscalersDir,
    $SdBinDir,
    $IpcDir,
    (Join-Path $IpcDir "requests"),
    (Join-Path $IpcDir "responses"),
    (Join-Path $IpcDir "progress"),
    $WorkDir,
    $MemoryDir
)
if ($DryRun) {
    Write-Host "[DRY-RUN] Would ensure runtime directories exist (models, upscalers, bin, ipc, jobs, project_memory)" -ForegroundColor Yellow
} else {
    foreach ($dirPath in $DirsToCreate) {
        if (-not (Test-Path -LiteralPath $dirPath)) {
            New-Item -ItemType Directory -Path $dirPath -Force | Out-Null
        }
    }
    Write-Host "[OK] Runtime directories ready (models, upscalers, bin, ipc, jobs, project_memory)" -ForegroundColor Green
}

# 4. Create isolated Python virtual environment and install dependencies
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$RequirementsPath = Join-Path $ProjectRoot "backend\requirements.txt"
$UvCmd = Get-Command "uv" -ErrorAction SilentlyContinue

if (-not $SkipInstall) {
    if ($DryRun) {
        if (Test-Path -LiteralPath $VenvPython) {
            Write-Host "[DRY-RUN] Existing .venv found at .venv" -ForegroundColor Yellow
        } elseif ($null -ne $UvCmd) {
            Write-Host "[DRY-RUN] Would create virtual environment using uv" -ForegroundColor Yellow
        } else {
            $sysPy = Find-ValidSystemPython
            if ($sysPy.Found) {
                Write-Host "[DRY-RUN] Would create virtual environment using Python $($sysPy.Version) ($($sysPy.Resolved))" -ForegroundColor Yellow
            } else {
                Write-Warning "No Python 3.10+ or uv found on PATH. Install Python 3.12 via 'winget install Python.Python.3.12' or uv via 'winget install astral-sh.uv'."
            }
        }
        if (Test-Path -LiteralPath $RequirementsPath) {
            $installer = if ($null -ne $UvCmd) { "uv pip" } else { "pip" }
            Write-Host "[DRY-RUN] Would install backend/requirements.txt using $installer" -ForegroundColor Yellow
        }
    } else {
        if (-not (Test-Path -LiteralPath $VenvPython)) {
            if ($null -ne $UvCmd) {
                Write-Host "Creating virtual environment using uv..." -ForegroundColor Yellow
                & $UvCmd.Source venv $VenvDir
                if ($LASTEXITCODE -ne 0) {
                    throw "Failed to create virtual environment with uv (exit code $LASTEXITCODE)."
                }
            } else {
                $sysPy = Find-ValidSystemPython
                if (-not $sysPy.Found) {
                    $details = if ($sysPy.Reasons.Count -gt 0) { " Checked: " + ($sysPy.Reasons -join "; ") + "." } else { "" }
                    throw "No valid Python 3.10+ installation was found (Microsoft Store app-execution aliases are skipped).$details Install via 'winget install Python.Python.3.12' or 'winget install astral-sh.uv' and re-run setup."
                }
                Write-Host "Creating virtual environment using Python $($sysPy.Version) ($($sysPy.Resolved))..." -ForegroundColor Yellow
                $venvArgs = @()
                if ($sysPy.BaseArgs.Count -gt 0) {
                    $venvArgs += $sysPy.BaseArgs
                }
                $venvArgs += @("-m", "venv", $VenvDir)
                & $sysPy.Executable @venvArgs
                if ($LASTEXITCODE -ne 0) {
                    throw "Failed to create virtual environment (exit code $LASTEXITCODE)."
                }
            }
            Write-Host "[OK] Virtual environment created at .venv" -ForegroundColor Green
        } else {
            $venvCheck = Test-PythonCandidate -Executable $VenvPython
            if (-not $venvCheck.Valid) {
                throw "Existing .venv Python is invalid ($($venvCheck.Reason)). Delete .venv and re-run setup. Install Python 3.12 via 'winget install Python.Python.3.12' or uv via 'winget install astral-sh.uv'."
            }
            Write-Host "[OK] Virtual environment ready at .venv (Python $($venvCheck.Version))" -ForegroundColor Green
        }

        if (Test-Path -LiteralPath $RequirementsPath) {
            if ($null -ne $UvCmd) {
                Write-Host "Installing backend dependencies using uv pip..." -ForegroundColor Yellow
                & $UvCmd.Source pip install --python $VenvPython -r $RequirementsPath
            } else {
                Write-Host "Installing backend dependencies using pip..." -ForegroundColor Yellow
                & $VenvPython -m pip install --upgrade pip
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning "pip upgrade returned exit code $LASTEXITCODE; continuing with existing pip."
                }
                & $VenvPython -m pip install -r $RequirementsPath
            }
            if ($LASTEXITCODE -ne 0) {
                throw "Dependency installation failed (exit code $LASTEXITCODE)."
            }
            Write-Host "[OK] Backend dependencies installed" -ForegroundColor Green
        } else {
            Write-Warning "backend/requirements.txt not found; skipping dependency installation."
        }
    }
} else {
    Write-Host "[SKIP] Dependency installation skipped (-SkipInstall)" -ForegroundColor DarkYellow
}

# 5. Probe GPU / VRAM / RAM and print recommended profile
$Hw = Get-HardwareRecommendation
Write-Host ""
Write-Host "--- Hardware Probe ---" -ForegroundColor Cyan
Write-Host "GPU Detected : $($Hw.GpuName)"
Write-Host "VRAM         : $($Hw.VramMb) MB"
Write-Host "System RAM   : $($Hw.RamMb) MB"
Write-Host "Backend Type : $($Hw.BackendType)"
Write-Host "Recommended  : $($Hw.Profile) ($($Hw.Engine), safe VRAM cap $($Hw.MaxDim)px opt-in)" -ForegroundColor Green
Write-Host "Resolution   : Mask-driven 4-tier up to Model 2K Max (2048-2752px)" -ForegroundColor Cyan

# 6. Always sync untracked cep-extension/cep-config.json with resolved paths (unless -DryRun)
$CepDir = Join-Path $ProjectRoot "cep-extension"
$CepConfigPath = Join-Path $CepDir "cep-config.json"

$ExistingPython = ""
if (Test-Path -LiteralPath $CepConfigPath) {
    try {
        $existingObj = Get-Content -LiteralPath $CepConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($null -ne $existingObj -and $null -ne $existingObj.PSObject.Properties["pythonExecutable"]) {
            $ExistingPython = $existingObj.pythonExecutable.ToString().Trim()
        }
    } catch {
        $ExistingPython = ""
    }
}

$ResolvedPython = ""
if (Test-Path -LiteralPath $VenvPython) {
    $ResolvedPython = ConvertTo-SlashPath -Value $VenvPython
} elseif (-not [string]::IsNullOrWhiteSpace($ExistingPython)) {
    $ResolvedPython = ConvertTo-SlashPath -Value $ExistingPython
    if ($SkipInstall) {
        Write-Host "[INFO] .venv not found yet (-SkipInstall); keeping existing pythonExecutable in cep-config.json." -ForegroundColor Yellow
    }
} else {
    $ResolvedPython = "python"
    if ($SkipInstall) {
        Write-Warning ".venv\Scripts\python.exe does not exist yet (-SkipInstall). Re-run without -SkipInstall to populate pythonExecutable."
    }
}

if ($DryRun) {
    Write-Host "[DRY-RUN] Would sync cep-extension/cep-config.json (projectRoot=$(ConvertTo-SlashPath -Value $ProjectRoot), pythonExecutable=$ResolvedPython)" -ForegroundColor Yellow
} else {
    if (-not (Test-Path -LiteralPath $CepDir)) {
        New-Item -ItemType Directory -Path $CepDir -Force | Out-Null
    }
    $CepConfig = [ordered]@{
        backendHost      = $BackendHost
        backendPort      = $BackendPort
        ipcDir           = ConvertTo-SlashPath -Value $IpcDir
        memoryDir        = ConvertTo-SlashPath -Value $MemoryDir
        projectRoot      = ConvertTo-SlashPath -Value $ProjectRoot
        pythonExecutable = $ResolvedPython
        autoLaunch       = $AutoLaunch
    }
    $JsonContent = $CepConfig | ConvertTo-Json -Depth 4
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($CepConfigPath, $JsonContent + [Environment]::NewLine, $Utf8NoBom)
    Write-Host "[OK] Synced untracked cep-extension/cep-config.json" -ForegroundColor Green
}

Write-Host ""
Write-Host "=== Portable Runtime Ready ===" -ForegroundColor Cyan
Write-Host "Next steps (or run setup.bat / .\setup.ps1 to do everything automatically):"
Write-Host "  1. Download models & stable-diffusion.cpp binaries:"
Write-Host "     .venv\Scripts\python.exe scripts\download_assets.py --component all --backend $($Hw.BackendType)"
Write-Host "  2. Sideload the offline CEP panel into Photoshop (Windows):"
Write-Host "     powershell -ExecutionPolicy Bypass -File scripts\install_cep_windows.ps1"
Write-Host "  3. Restart Photoshop -> Window -> Extensions -> Qwen Image AI"
