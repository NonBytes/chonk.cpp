<#
.SYNOPSIS
1-line public installer for chonk.cpp prebuilt Windows binaries (CUDA or Vulkan).
.EXAMPLE
irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex
#>
param(
    [ValidateSet("auto", "cuda", "vulkan")][string]$Backend = "auto",
    [string]$Version = "latest",
    [string]$InstallDir = "",
    [string]$Repo = "V3sr/chonk.cpp",
    [switch]$NoPath,
    [switch]$DryRun,
    [switch]$Help
)

$prevErrorAction = $ErrorActionPreference
$prevTls = [Net.ServicePointManager]::SecurityProtocol
$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @"
Usage: install.ps1 [options]

Options:
  -Backend auto|cuda|vulkan   Force backend or auto-detect GPU (default: auto)
  -Version TAG                Release tag or 'latest' (default: latest)
  -InstallDir PATH            Install directory (default: %LOCALAPPDATA%\chonk)
  -Repo OWNER/REPO            GitHub repository (default: V3sr/chonk.cpp)
  -NoPath                     Do not add chonk to the user PATH
  -DryRun                     Show resolved URLs, backend, and commands without downloading
  -Help                       Show help
"@
    $ErrorActionPreference = $prevErrorAction
    return
}

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    if ($env:LOCALAPPDATA) {
        $InstallDir = Join-Path $env:LOCALAPPDATA "chonk"
    } else {
        $InstallDir = Join-Path $HOME "AppData\Local\chonk"
    }
}

$installMarker = ".chonk-install"

function Assert-ChonkInstallDir([string]$Dir) {
    if ([string]::IsNullOrWhiteSpace($Dir)) { throw "Install dir is empty." }
    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dir)
    $full = [System.IO.Path]::GetFullPath($full).TrimEnd('\', '/')
    $root = [System.IO.Path]::GetPathRoot($full + '\').TrimEnd('\', '/')
    $homes = @($HOME, $env:USERPROFILE) | Where-Object { $_ } | ForEach-Object { [System.IO.Path]::GetFullPath($_).TrimEnd('\', '/') }
    if ($full -eq "" -or $full -ieq $root) {
        throw "Refusing to use '$Dir' as install dir: it is a drive root."
    }
    foreach ($h in $homes) {
        if ($h -ieq $full -or $h.StartsWith($full + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to use '$Dir' as install dir: it is your user profile folder (or a parent of it)."
        }
    }
    if (Test-Path -LiteralPath $full -PathType Leaf) {
        throw "Install dir '$Dir' exists and is not a directory."
    }
    if (Test-Path -LiteralPath $full -PathType Container) {
        $hasItems = @(Get-ChildItem -LiteralPath $full -Force -ErrorAction SilentlyContinue | Select-Object -First 1).Count -gt 0
        $hasLauncher = (Test-Path -LiteralPath (Join-Path $full "chonk_launch.py")) -and (Test-Path -LiteralPath (Join-Path $full "bin\llama-server.exe"))
        $isChonk = (Test-Path -LiteralPath (Join-Path $full $installMarker)) -or $hasLauncher
        if ($hasItems -and -not $isChonk) {
            throw "Install dir '$Dir' is not empty and does not look like a chonk install; refusing to install there. Pick another -InstallDir or remove it yourself."
        }
    }
}

function Update-ChonkInstall($stageDir, $installFull, $backupDir) {
    $changes = New-Object System.Collections.Stack
    try {
        foreach ($entry in (Get-ChildItem -LiteralPath $stageDir -Recurse -Force | Sort-Object FullName)) {
            $relative = $entry.FullName.Substring($stageDir.Length + 1)
            $target = Join-Path $installFull $relative
            $existing = Get-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue
            if ($existing -and ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw "Refusing to update a linked path: $target"
            }
            if ($entry.PSIsContainer) {
                if ($existing -and $existing.PSIsContainer) { continue }
                [IO.Directory]::CreateDirectory($target) | Out-Null
                $changes.Push(@{Target=$target; Directory=$true})
            } else {
                $saved = $null
                if ($existing) {
                    if ($existing.PSIsContainer) { throw "Refusing to replace a directory: $target" }
                    $saved = Join-Path $backupDir $relative
                    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($saved)) | Out-Null
                    [IO.File]::Replace($entry.FullName, $target, $saved)
                } else {
                    [IO.File]::Move($entry.FullName, $target)
                }
                $changes.Push(@{Target=$target; Backup=$saved; Source=$entry.FullName})
            }
        }
    } catch {
        foreach ($change in $changes) {
            if ($change.Directory) {
                [IO.Directory]::Delete($change.Target)
            } elseif ($change.Backup) {
                [IO.File]::Replace($change.Backup, $change.Target, $change.Source)
            } else {
                [IO.File]::Move($change.Target, $change.Source)
            }
        }
        throw
    }
}

Assert-ChonkInstallDir $InstallDir

$effBackend = $Backend.ToLowerInvariant()
$gpuName = "unknown"
$vramLabel = "unknown"

if ($effBackend -eq "vulkan") {
    $gpuName = "Vulkan GPU"
} elseif ($DryRun) {
    if ($effBackend -eq "auto") { $effBackend = "cuda" }
    $gpuName = "DryRun-GPU ($effBackend)"
} else {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $smiOut = & $smi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $smiOut) {
            $firstLine = ($smiOut | Select-Object -First 1).ToString()
            $parts = $firstLine.Split(",")
            if ($parts.Count -ge 2) {
                $gpuName = $parts[0].Trim()
                $mib = 0.0
                if ([double]::TryParse($parts[1].Trim(), [ref]$mib)) {
                    $vramLabel = "$([Math]::Round($mib / 1024.0, 1))"
                }
                $effBackend = "cuda"
            }
        }
    }
    if ($effBackend -eq "auto") {
        $adapters = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue
        foreach ($ad in $adapters) {
            if ($ad.Name -match "AMD|Radeon|Intel|Arc") {
                $effBackend = "vulkan"
                $gpuName = $ad.Name
                break
            }
        }
    }
    if ($effBackend -eq "auto") {
        throw "Could not detect NVIDIA CUDA (nvidia-smi) or AMD/Intel Vulkan GPU. Re-run with -Backend cuda or -Backend vulkan."
    }
    if ($effBackend -eq "cuda" -and $gpuName -eq "unknown") {
        Write-Warning "nvidia-smi is missing or found no GPU, so the CUDA build is installed without checking your GPU."
        Write-Warning "chonk needs nvidia-smi to size a launch. Fix the NVIDIA driver, or pass --vram-gib to chonk."
    }
}

if ($Version -eq "latest") {
    $downloadBase = "https://github.com/$Repo/releases/latest/download"
} else {
    $downloadBase = "https://github.com/$Repo/releases/download/$Version"
}

$sumsUrl = "$downloadBase/SHA256SUMS.txt"
$targetSuffix = "windows-x64-$effBackend.zip"
$InstallDir = [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir)).TrimEnd('\', '/')
$shimBinDir = Join-Path $InstallDir "bin"
$shimCmdPath = Join-Path $shimBinDir "chonk.cmd"

if ($DryRun) {
    Write-Host "[dry-run] repo=$Repo version=$Version"
    Write-Host "[dry-run] backend=$effBackend gpu='$gpuName'"
    Write-Host "[dry-run] sha256sums_url=$sumsUrl"
    Write-Host "[dry-run] asset_pattern=chonk-*-$targetSuffix"
    Write-Host "[dry-run] install_dir=$InstallDir"
    Write-Host "[dry-run] shim_path=$shimCmdPath"
    Write-Host "chonk --model D:\models\NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --preset auto"
    Write-Host "chonk run nemochonk   # v2.3.0 and later: downloads the model, then starts it"
    $ErrorActionPreference = $prevErrorAction
    return
}

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Run each candidate: "python" can be the Microsoft Store stub, which only prints a message.
$pyExe = $null
foreach ($pyCmd in (Get-Command python, python3 -CommandType Application -ErrorAction SilentlyContinue)) {
    try {
        $pyOk = & $pyCmd.Source -c "import sys; print(sys.version_info >= (3, 10) and sys.maxsize > 2**32)" 2>$null
    } catch {
        $pyOk = ""
    }
    if ("$pyOk".Trim() -eq "True") { $pyExe = $pyCmd.Source; break }
}
if (-not $pyExe) {
    $ErrorActionPreference = $prevErrorAction
    [Net.ServicePointManager]::SecurityProtocol = $prevTls
    throw "64-bit Python 3.10 or newer is required on PATH to run chonk."
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("chonk_install_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir | Out-Null
$stageDir = $null

try {
    $sumsPath = Join-Path $tmpDir "SHA256SUMS.txt"
    Write-Host "Fetching checksum manifest from $sumsUrl..."
    Invoke-WebRequest -Uri $sumsUrl -OutFile $sumsPath -UseBasicParsing

    $pattern = "^([0-9a-fA-F]{64})\s+\*?(chonk-[A-Za-z0-9._-]+-" + [Regex]::Escape($targetSuffix) + ")$"
    $hits = @()
    foreach ($line in (Get-Content -LiteralPath $sumsPath)) {
        if ($line.Trim() -match $pattern) {
            $hits += ,@($Matches[1].ToLowerInvariant(), $Matches[2])
        }
    }
    if ($hits.Count -ne 1) {
        throw "Expected exactly 1 entry matching '*$targetSuffix' in $sumsUrl, found $($hits.Count)"
    }
    $expectedSha = $hits[0][0]
    $assetName = $hits[0][1]
    if ($assetName.Contains("..") -or $assetName.Contains("/") -or $assetName.Contains("\")) {
        throw "Unsafe asset filename in manifest: $assetName"
    }

    $assetUrl = "$downloadBase/$assetName"
    $zipPath = Join-Path $tmpDir $assetName
    Write-Host "Downloading $assetUrl..."
    Invoke-WebRequest -Uri $assetUrl -OutFile $zipPath -UseBasicParsing

    $actualSha = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualSha -ne $expectedSha) {
        throw "SHA256 mismatch for $assetName! expected=$expectedSha actual=$actualSha"
    }
    Write-Host "SHA256 verified: $actualSha"

    $extractDir = Join-Path $tmpDir "extract"
    Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force

    $launcherHit = Get-ChildItem -LiteralPath $extractDir -Filter "chonk_launch.py" -Recurse | Select-Object -First 1
    if (-not $launcherHit) {
        throw "Unexpected archive structure in $assetName (missing chonk_launch.py)"
    }
    $bundleRoot = $launcherHit.Directory.FullName
    if (-not (Test-Path -LiteralPath (Join-Path $bundleRoot "bin\llama-server.exe"))) {
        throw "Unexpected archive structure in $assetName (missing bin\llama-server.exe)"
    }

    Assert-ChonkInstallDir $InstallDir
    $installFull = [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir)).TrimEnd('\', '/')
    $installParent = Split-Path -Path $installFull -Parent
    if (-not (Test-Path -LiteralPath $installParent)) {
        New-Item -ItemType Directory -Force -Path $installParent | Out-Null
    }
    $stagePath = [IO.Path]::Combine($installParent, [Guid]::NewGuid().ToString("N"))
    $backupDir = [IO.Path]::Combine($installParent, [Guid]::NewGuid().ToString("N"))
    $stageDir = (New-Item -ItemType Directory -Path $stagePath).FullName
    if (Get-ChildItem -LiteralPath $bundleRoot -Filter "*.gguf" -Recurse -Force) {
        throw "Refusing to install a bundle containing model files."
    }
    Copy-Item -Path (Join-Path $bundleRoot "*") -Destination $stageDir -Recurse -Force
    Set-Content -LiteralPath (Join-Path $stageDir $installMarker) -Value "chonk.cpp $Version $effBackend" -Encoding ASCII

    $cmdShim = @"
@echo off
setlocal
set "CHONK_HOME=%~dp0.."
"$pyExe" -B "%CHONK_HOME%\chonk_launch.py" --bin-dir "%CHONK_HOME%\bin" --backend $effBackend --os windows %*
exit /b %ERRORLEVEL%
"@
    Set-Content -LiteralPath (Join-Path $stageDir "bin\chonk.cmd") -Value $cmdShim -Encoding OEM

    if (Test-Path -LiteralPath $installFull) {
        New-Item -ItemType Directory -Path $backupDir | Out-Null
        try {
            Update-ChonkInstall $stageDir $installFull $backupDir
        } catch {
            if (Get-ChildItem -LiteralPath $backupDir -File -Recurse -Force) {
                Write-Warning "Rollback incomplete. Previous files retained in $backupDir"
            } else {
                Remove-Item -LiteralPath $backupDir -Recurse -Force -ErrorAction SilentlyContinue
            }
            throw
        }
        Remove-Item -LiteralPath $backupDir -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $backupDir) {
            Write-Warning "Upgrade succeeded, but locked previous binaries remain in $backupDir; remove it after stopping chonk."
        }
    } else {
        Move-Item -LiteralPath $stageDir -Destination $installFull
    }

    $userPath = [Environment]::GetEnvironmentVariable("PATH", "User")
    if (-not $userPath) { $userPath = "" }
    $pathParts = $userPath.Split(";") | Where-Object { $_ -ne "" }
    if (-not $NoPath -and $pathParts -notcontains $shimBinDir) {
        $newPath = if ($userPath) { "$userPath;$shimBinDir" } else { $shimBinDir }
        [Environment]::SetEnvironmentVariable("PATH", $newPath, "User")
        $env:PATH = "$env:PATH;$shimBinDir"
        Write-Host "Added $shimBinDir to User PATH (open a new terminal if needed)."
    }

    Write-Host ""
    Write-Host "Installed chonk.cpp ($effBackend, GPU: $gpuName, $vramLabel GiB) to $InstallDir"
    Write-Host "CLI shim installed at $shimCmdPath"
    Write-Host ""
    if (Select-String -LiteralPath (Join-Path $installFull "chonk_launch.py") -Pattern "^MODEL_PACKS" -Quiet) {
        Write-Host "Check this machine, then download and start a model:"
        Write-Host "chonk doctor"
        Write-Host "chonk run nemochonk"
    } else {
        Write-Host "Run with 1 line:"
        Write-Host "chonk --model D:\models\NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --preset auto"
    }
} finally {
    $ErrorActionPreference = $prevErrorAction
    [Net.ServicePointManager]::SecurityProtocol = $prevTls
    if ($stageDir -and (Test-Path -LiteralPath $stageDir)) {
        Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
