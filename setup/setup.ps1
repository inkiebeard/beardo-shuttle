<#
.SYNOPSIS
Sets up beardo-shuttle on this Windows machine: Ollama, the shuttle program
with its window, Piper with the voices in voices.txt, and the models in
models.txt.

.DESCRIPTION
Every download is kept in the cache folder (setup\cache beside this
script) and taken from there next time, so a copy of this folder that has
been run once can set up another machine with no network (-Offline).
Running it again is safe: it skips whatever is already in place and
resumes interrupted downloads.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File setup\setup.ps1

.EXAMPLE
powershell -ExecutionPolicy Bypass -File setup\setup.ps1 -Offline
#>
[CmdletBinding()]
param(
    # Use only what is in the cache; never touch the network.
    [switch]$Offline,
    # Also cache Piper and Ollama for macOS and Linux, for a machine running another OS.
    [switch]$AllPlatforms,
    # Models to set up instead of those in models.txt.
    [string[]]$Models,
    [switch]$SkipBuild,
    [switch]$SkipVoices,
    # Leave Ollama and the models alone.
    [switch]$SkipModels,
    # Don't copy models into the cache (they are the bulk of it).
    [switch]$NoExport,
    # Where downloads are kept; setup\cache by default.
    [string]$Cache
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Windows PowerShell's progress bar slows downloads badly

$Repo = Split-Path $PSScriptRoot -Parent
if (-not $Cache) { $Cache = Join-Path $PSScriptRoot 'cache' }
# The folders shuttle itself uses. It asks Windows for them, so the
# LOCALAPPDATA and APPDATA variables don't move them; nor do they here.
$Data = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'beardo-shuttle'
$ConfigFile = Join-Path ([Environment]::GetFolderPath('ApplicationData')) 'beardo-shuttle\config.toml'
$Arch = $env:PROCESSOR_ARCHITECTURE.ToLower()   # amd64, arm64
$Plat = "windows-$Arch"

$PiperRelease = 'https://github.com/rhasspy/piper/releases/download/2023.11.14-2'
$PiperAssets = @('piper_windows_amd64.zip', 'piper_macos_aarch64.tar.gz', 'piper_macos_x64.tar.gz',
    'piper_linux_x86_64.tar.gz', 'piper_linux_aarch64.tar.gz', 'piper_linux_armv7l.tar.gz')
$OllamaAssets = @('OllamaSetup.exe', 'Ollama-darwin.zip', 'ollama-linux-amd64.tar.zst', 'ollama-linux-arm64.tar.zst')
$Voices = 'https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0'
# The server the ollama command talks to: OLLAMA_HOST, as it reads it.
$OllamaUrl = 'http://127.0.0.1:11434'
if ($env:OLLAMA_HOST) {
    $OllamaUrl = $env:OLLAMA_HOST -replace '0\.0\.0\.0', '127.0.0.1'
    if ($OllamaUrl -notmatch '^https?://') { $OllamaUrl = "http://$OllamaUrl" }
}

$script:Problems = @()

function Write-Step($m) { Write-Host "==> $m" -ForegroundColor Cyan }
function Write-Note($m) { Write-Host "    $m" }
function Write-Problem($m) {
    Write-Host "    ! $m" -ForegroundColor Yellow
    $script:Problems += $m
}

# A list file's entries: comments and blank lines dropped.
function Read-List($file) {
    Get-Content $file | ForEach-Object { ($_ -replace '#.*$', '').Trim() } | Where-Object { $_ }
}

# Download into the cache unless it is there already. False when offline
# and missing. Partial downloads resume.
function Get-Cached($url, $dest) {
    if (Test-Path $dest) { return $true }
    if ($Offline) { return $false }
    New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
    Write-Note "downloading $url"
    & curl.exe -fL --retry 3 -C - --progress-bar -o "$dest.part" $url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $url" }
    Move-Item -Force "$dest.part" $dest
    return $true
}

# SHA-256 by file name, from checksums.txt.
$Checksums = @{}
foreach ($line in Read-List (Join-Path $PSScriptRoot 'checksums.txt')) {
    $hash, $name = $line -split '\s+', 2
    $Checksums[$name] = $hash.ToLower()
}

# Check a download against checksums.txt. A file that doesn't match is
# deleted, so the next run fetches it afresh. With -Required a file with no
# checksum is refused too; otherwise it is only warned about.
function Assert-Checksum($file, [switch]$Required) {
    $name = Split-Path $file -Leaf
    $want = $Checksums[$name]
    if (-not $want) {
        if ($Required) { throw "$name has no checksum in setup\checksums.txt" }
        Write-Note "warning: $name has no checksum in setup\checksums.txt; not verified"
        return
    }
    $got = (Get-FileHash -Algorithm SHA256 $file).Hash.ToLower()
    if ($got -ne $want) {
        Remove-Item -Force $file
        throw "$name failed its checksum (expected $want, got $got); removed it from the cache"
    }
}

# Ollama isn't pinned, so its installer is checked by its code signature.
function Assert-OllamaSigned($file) {
    $sig = Get-AuthenticodeSignature $file
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch '(^|, )O=Ollama Inc\.(,|$)') {
        Remove-Item -Force $file
        throw "$(Split-Path $file -Leaf) isn't validly signed by Ollama Inc. ($($sig.Status)); removed it from the cache"
    }
}

function Test-SameText($a, $b) {
    (Test-Path $a) -and (Test-Path $b) -and
    (((Get-Content -Raw $a) -replace "`r", '') -eq ((Get-Content -Raw $b) -replace "`r", ''))
}

# ---------------------------------------------------------------- Ollama

function Find-Ollama {
    $c = Get-Command ollama -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (Test-Path $p) { return $p }
    return $null
}

function Test-OllamaUp {
    try { Invoke-RestMethod -TimeoutSec 3 "$OllamaUrl/api/version" | Out-Null; return $true } catch { return $false }
}

function Install-Ollama {
    Write-Step 'Ollama'
    $script:Ollama = Find-Ollama
    if (-not $script:Ollama) {
        $installer = Join-Path $Cache 'ollama\OllamaSetup.exe'
        if (-not (Get-Cached 'https://ollama.com/download/OllamaSetup.exe' $installer)) {
            throw "Ollama isn't installed and its installer isn't cached in $Cache\ollama"
        }
        Assert-OllamaSigned $installer
        Write-Note 'installing Ollama'
        Start-Process -Wait $installer -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART'
        $script:Ollama = Find-Ollama
        if (-not $script:Ollama) { throw 'the Ollama installer ran but ollama.exe was not found' }
    }
    Write-Note "found $script:Ollama"
    if (-not (Test-OllamaUp)) {
        Write-Note 'starting the Ollama server'
        Start-Process $script:Ollama -ArgumentList 'serve' -WindowStyle Hidden
        $deadline = (Get-Date).AddSeconds(30)
        while (-not (Test-OllamaUp)) {
            if ((Get-Date) -gt $deadline) { throw 'the Ollama server did not start within 30 seconds' }
            Start-Sleep -Milliseconds 500
        }
    }
}

# ---------------------------------------------------------------- shuttle

function Find-Cargo {
    $c = Get-Command cargo -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'
    if (Test-Path $p) { return $p }
    return $null
}

function Install-Rust {
    Write-Note 'installing Rust (rustup)'
    & winget install --id Rustlang.Rustup -e --silent --accept-package-agreements --accept-source-agreements
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $tools = $null
    if (Test-Path $vswhere) {
        $tools = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
    if (-not $tools) {
        Write-Note 'installing the Visual Studio C++ build tools Rust links with (a large download)'
        & winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements `
            --override '--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
    }
    $env:Path += ";$env:USERPROFILE\.cargo\bin"
    $rustup = Join-Path $env:USERPROFILE '.cargo\bin\rustup.exe'
    if (Test-Path $rustup) { & $rustup default stable }
}

function Add-UserPath($dir) {
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $user) { $user = '' }
    if (($user -split ';') -notcontains $dir) {
        [Environment]::SetEnvironmentVariable('Path', ($user.TrimEnd(';') + ";$dir").TrimStart(';'), 'User')
        Write-Note "added $dir to your PATH (new terminals pick it up)"
    }
    if (($env:Path -split ';') -notcontains $dir) { $env:Path += ";$dir" }
}

function Install-Shuttle {
    Write-Step 'shuttle'
    $binCache = Join-Path $Cache "bin\$Plat\shuttle.exe"
    $cargo = Find-Cargo
    if (-not $cargo -and -not (Test-Path $binCache) -and -not $Offline) {
        Install-Rust
        $cargo = Find-Cargo
    }

    if (-not $cargo) {
        if (-not (Test-Path $binCache)) {
            throw "no Rust toolchain to build with, and no prebuilt shuttle for $Plat in the cache"
        }
        # No toolchain: use the programs a previous run on this kind of machine built.
        $binDir = Join-Path $Data 'bin'
        New-Item -ItemType Directory -Force $binDir | Out-Null
        Copy-Item -Force (Join-Path (Split-Path $binCache) '*.exe') $binDir
        Add-UserPath $binDir
        Write-Note "installed the cached build into $binDir"
        Add-StartMenuShortcut (Join-Path $binDir 'shuttlew.exe')
        return
    }

    # The crates are vendored into the cache so the build needs no network,
    # here or on the next machine. Refreshed when Cargo.lock changes.
    $vendor = Join-Path $Cache 'vendor'
    $stamp = Join-Path $Cache 'vendor.lock'
    $lock = Join-Path $Repo 'Cargo.lock'
    if (-not (Test-SameText $stamp $lock) -and -not $Offline) {
        Write-Note 'vendoring crates into the cache'
        & $cargo vendor --quiet --locked --manifest-path (Join-Path $Repo 'Cargo.toml') $vendor | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'cargo vendor failed' }
        Copy-Item -Force $lock $stamp
    }
    $source = @()
    if (Test-SameText $stamp $lock) {
        $v = $vendor -replace '\\', '/'
        $source = @('--config', "source.crates-io.replace-with='vendored'", '--config', "source.vendored.directory='$v'")
    } else {
        Write-Problem 'no vendored crates match Cargo.lock; building from cargo''s own download cache'
    }

    Write-Note 'building (the first build takes a few minutes)'
    # A static C runtime, so the program also runs where the Visual C++
    # runtime was never installed.
    $saved = $env:RUSTFLAGS
    $env:RUSTFLAGS = '-C target-feature=+crt-static'
    try {
        & $cargo install --path $Repo --features gui --locked --offline `
            --target-dir (Join-Path $Cache "target\$Plat") @source
        if ($LASTEXITCODE -ne 0) { throw 'the build failed' }
    } finally {
        $env:RUSTFLAGS = $saved
    }
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
    New-Item -ItemType Directory -Force (Split-Path $binCache) | Out-Null
    foreach ($exe in 'shuttle.exe', 'shuttlew.exe') {
        Copy-Item -Force (Join-Path $cargoHome "bin\$exe") (Split-Path $binCache)
    }
    Write-Note "cached the build for other $Plat machines"
    Add-StartMenuShortcut (Join-Path $cargoHome 'bin\shuttlew.exe')
}

# A Start menu entry that opens the window with no terminal beside it.
function Add-StartMenuShortcut($target) {
    if (-not (Test-Path $target)) { return }
    $programs = [Environment]::GetFolderPath('Programs')
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $programs 'shuttle.lnk'))
    $link.TargetPath = $target
    $link.WorkingDirectory = $env:USERPROFILE
    $link.Description = 'Local model shuttle'
    $link.Save()
    Write-Note 'added shuttle to the Start menu'
}

function Find-Shuttle {
    $c = Get-Command shuttle -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in @((Join-Path $env:USERPROFILE '.cargo\bin\shuttle.exe'), (Join-Path $Data 'bin\shuttle.exe'))) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

# ---------------------------------------------------------------- Piper

function Install-Piper {
    Write-Step 'Piper and voices'
    $piper = Join-Path $Data 'piper'
    if (Test-Path (Join-Path $piper 'piper.exe')) {
        Write-Note "found $piper\piper.exe"
    } else {
        $zip = Join-Path $Cache 'piper\piper_windows_amd64.zip'
        if (-not (Get-Cached "$PiperRelease/piper_windows_amd64.zip" $zip)) {
            throw "Piper isn't installed and its release isn't cached in $Cache\piper"
        }
        Assert-Checksum $zip -Required
        New-Item -ItemType Directory -Force $Data | Out-Null
        Expand-Archive -Force $zip $Data   # the archive holds a piper\ folder
        if (-not (Test-Path (Join-Path $piper 'piper.exe'))) { throw "unpacking Piper left no $piper\piper.exe" }
        Write-Note "installed into $piper"
    }

    $dir = Join-Path $piper 'voices'
    New-Item -ItemType Directory -Force $dir | Out-Null
    foreach ($name in Read-List (Join-Path $PSScriptRoot 'voices.txt')) {
        $parts = $name -split '-'
        if ($parts.Count -ne 3) { Write-Problem "voice $name isn't <locale>-<speaker>-<quality>"; continue }
        $loc, $speaker, $quality = $parts
        $url = "$Voices/$($loc.Split('_')[0])/$loc/$speaker/$quality/$name"
        try {
            foreach ($ext in '.onnx', '.onnx.json') {
                $dest = Join-Path $dir "$name$ext"
                if (Test-Path $dest) { continue }
                $cached = Join-Path $Cache "voices\$name$ext"
                if (-not (Get-Cached "$url$ext" $cached)) { throw 'not cached' }
                Assert-Checksum $cached
                Copy-Item $cached $dest
            }
            Write-Note "voice $name"
        } catch {
            Write-Problem "voice ${name}: $($_.Exception.Message)"
        }
    }
}

# ---------------------------------------------------------------- models

function Get-ModelsDir {
    if ($env:OLLAMA_MODELS) { return $env:OLLAMA_MODELS }
    return Join-Path $env:USERPROFILE '.ollama\models'
}

# Where Ollama keeps a model's manifest, relative to its models folder.
function Get-ManifestPath($name) {
    $base = $name; $tag = 'latest'
    $i = $name.LastIndexOf(':')
    if ($i -gt $name.LastIndexOf('/')) { $base = $name.Substring(0, $i); $tag = $name.Substring($i + 1) }
    $parts = @($base -split '/')
    if ($parts.Count -eq 1) { $parts = @('registry.ollama.ai', 'library') + $parts }
    elseif ($parts.Count -eq 2 -and $parts[0] -notmatch '\.') { $parts = @('registry.ollama.ai') + $parts }
    return (@('manifests') + $parts + @($tag)) -join '\'
}

# Copy one model (manifest and blobs) between models folders, skipping
# blobs already there. The manifest goes last, so a copy cut short is not
# mistaken for a model. False when the source doesn't have it.
function Copy-Model($name, $from, $to) {
    $rel = Get-ManifestPath $name
    $manifest = Join-Path $from $rel
    if (-not (Test-Path $manifest)) { return $false }
    $m = Get-Content -Raw $manifest | ConvertFrom-Json
    foreach ($layer in @($m.config) + @($m.layers)) {
        $blob = 'blobs\' + ($layer.digest -replace ':', '-')
        $src = Join-Path $from $blob
        $dest = Join-Path $to $blob
        if ((Test-Path $dest) -and (Get-Item $dest).Length -eq (Get-Item $src).Length) { continue }
        New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
        Copy-Item -Force $src "$dest.part"
        Move-Item -Force "$dest.part" $dest
    }
    New-Item -ItemType Directory -Force (Split-Path (Join-Path $to $rel)) | Out-Null
    Copy-Item -Force $manifest (Join-Path $to $rel)
    return $true
}

function Test-Model($name) {
    try {
        Invoke-RestMethod -Method Post -TimeoutSec 30 "$OllamaUrl/api/show" -ContentType 'application/json' `
            -Body (@{ model = $name } | ConvertTo-Json) | Out-Null
        return $true
    } catch { return $false }
}

function Install-Models {
    Write-Step 'models'
    $list = if ($Models) { $Models } else { Read-List (Join-Path $PSScriptRoot 'models.txt') }
    $store = Get-ModelsDir
    $cached = Join-Path $Cache 'models'
    foreach ($name in $list) {
        try {
            if (Test-Model $name) {
                Write-Note "$name is installed"
            } elseif ((Copy-Model $name $cached $store) -and (Test-Model $name)) {
                Write-Note "$name copied from the cache"
            } elseif (-not $Offline) {
                Write-Note "pulling $name"
                & $script:Ollama pull $name
                if ($LASTEXITCODE -ne 0) { throw 'pull failed' }
            } else {
                throw 'not installed and not in the cache'
            }
            if (-not $NoExport) {
                if (Copy-Model $name $store $cached) { Write-Note "$name is in the cache" }
                else { Write-Problem "${name}: installed, but its files weren't found under $store to cache" }
            }
        } catch {
            Write-Problem "model ${name}: $($_.Exception.Message)"
        }
    }
}

# ---------------------------------------------------------------- main

Write-Host "beardo-shuttle setup ($Plat)$(if ($Offline) { ', offline' })"
Write-Host "cache: $Cache"

$steps = @(
    @{ Name = 'Ollama'; Skip = $SkipModels; Run = { Install-Ollama } },
    @{ Name = 'Piper'; Skip = $SkipVoices; Run = { Install-Piper } },
    @{ Name = 'shuttle'; Skip = $SkipBuild; Run = { Install-Shuttle } },
    @{ Name = 'models'; Skip = $SkipModels; Run = { if ($script:Ollama) { Install-Models } else { Write-Problem 'models skipped: Ollama is not available' } } }
)
foreach ($s in $steps) {
    if ($s.Skip) { continue }
    try { & $s.Run } catch { Write-Problem "$($s.Name): $($_.Exception.Message)" }
}

if ($AllPlatforms -and -not $Offline) {
    Write-Step 'other platforms'
    foreach ($a in $PiperAssets) {
        try {
            $f = Join-Path $Cache "piper\$a"
            Get-Cached "$PiperRelease/$a" $f | Out-Null
            Assert-Checksum $f -Required
        } catch { Write-Problem $_.Exception.Message }
    }
    foreach ($a in $OllamaAssets) {
        try {
            $f = Join-Path $Cache "ollama\$a"
            Get-Cached "https://ollama.com/download/$a" $f | Out-Null
            # The others are checked by the machine that installs them.
            if ($a -eq 'OllamaSetup.exe') { Assert-OllamaSigned $f }
        } catch { Write-Problem $_.Exception.Message }
    }
}

$shuttle = Find-Shuttle
if ($shuttle) {
    Write-Step 'check'
    if (-not (Test-Path $ConfigFile)) { & $shuttle init }
    & $shuttle say --voices
    & $shuttle models
}

Write-Host ''
if ($script:Problems.Count -eq 0) {
    Write-Host 'Done. Run `shuttle` for the REPL or `shuttle --gui` for the window.' -ForegroundColor Green
} else {
    Write-Host "Finished with $($script:Problems.Count) problem(s):" -ForegroundColor Yellow
    $script:Problems | ForEach-Object { Write-Host "  - $_" }
    exit 1
}
