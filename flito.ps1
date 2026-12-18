# flito on Windows: runs ./flito inside WSL2 (Ubuntu), where Apple's Linux + NVIDIA setup works.
#
#   .\flito.cmd setup                       # step-by-step: checks this PC, installs WSL and Ubuntu, then Poppet
#   .\flito.cmd picture.png                 # writes picture.glb next to the picture
#   .\flito.cmd pics\*.png -o models\       # a batch
#   .\flito.cmd doctor                      # check Windows, WSL, the GPU and the install
#
# Paths are turned into WSL paths (C:\pics\a.png -> /mnt/c/pics/a.png), and wildcards are expanded here, since
# Windows doesn't expand them. Everything else is passed on to ./flito as is.

# Not 'Stop': Windows PowerShell 5.1 would then turn anything wsl.exe writes to stderr into an error.
$ErrorActionPreference = 'Continue'
$env:WSL_UTF8 = '1'   # wsl.exe's own messages in UTF-8 rather than UTF-16

$PreferredDistro = 'Ubuntu-24.04'
$MinBuild = 19044          # Windows 10 21H2: the oldest with GPU support in WSL2
$MinDriver = 570           # CUDA 12.8
$WantWslGB = 16

# ---------------------------------------------------------------------------------------------------------------
# Output and questions
# ---------------------------------------------------------------------------------------------------------------
function Step($n, $total, $msg) { Write-Host ''; Write-Host "[$n/$total] $msg" -ForegroundColor Magenta }
function Ok($msg) { Write-Host "  OK  $msg" -ForegroundColor Green }
function Info($msg) { Write-Host "      $msg" -ForegroundColor Gray }
function Warn($msg) { Write-Host "  !   $msg" -ForegroundColor Yellow }
function Bad($msg) { Write-Host "  X   $msg" -ForegroundColor Red }
function Fail($msg, $hint) {
    [Console]::Error.WriteLine("x $msg")
    if ($hint) { [Console]::Error.WriteLine("  $hint") }
    exit 1
}

function Ask($question, [bool]$default = $true) {
    if ($env:FLITO_YES -eq '1') { return $true }
    if ([Console]::IsInputRedirected) { return $false }
    $hint = $(if ($default) { '[Y/n]' } else { '[y/N]' })
    $answer = Read-Host "  ?   $question $hint"
    if ([string]::IsNullOrWhiteSpace($answer)) { return $default }
    return $answer.Trim().ToLower().StartsWith('y')
}

function Stop-Here($msg) {
    Write-Host ''
    Write-Host $msg -ForegroundColor Yellow
    Write-Host 'When that is done, run  .\flito.cmd setup  again: it picks up where it stopped.' -ForegroundColor Yellow
    exit 1
}

# ---------------------------------------------------------------------------------------------------------------
# WSL helpers
# ---------------------------------------------------------------------------------------------------------------
function Wsl-Out {
    # Runs wsl.exe and returns its output as one clean string (no NULs from older UTF-16 output).
    $text = (& wsl.exe @args 2>&1 | Out-String)
    return ($text -replace "`0", '').Trim()
}

function Has-Wsl {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { return $false }
    $null = Wsl-Out --version
    return ($LASTEXITCODE -eq 0)   # the inbox WSL of old Windows builds doesn't know --version
}

function Get-Distros {
    $text = Wsl-Out -l -q
    if ($LASTEXITCODE -ne 0) { return @() }
    return @($text -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -notmatch '^docker-desktop' })
}

function Distro-Version($name) {
    # 1 or 2, from `wsl -l -v`
    foreach ($line in ((Wsl-Out -l -v) -split "`r?`n")) {
        $cols = ($line -replace '^\s*\*?\s*', '') -split '\s+'
        if ($cols.Count -ge 3 -and $cols[0] -eq $name) { return [int]$cols[-1] }
    }
    return 0
}

# Runs a shell command inside the distribution and returns its output. Commands sent this way must not contain
# double quotes: Windows PowerShell 5.1 doesn't escape them when it passes arguments to wsl.exe.
function Run-In($name, $command, $user) {
    $u = @(); if ($user) { $u = @('-u', $user) }
    return Wsl-Out -d $name @u -e sh -c $command
}

function Ubuntu-Release($name) {
    $v = Run-In $name '. /etc/os-release 2>/dev/null && echo $ID $VERSION_ID'
    if ($v -match '^ubuntu (\d+)\.(\d+)') { return [double]("$($Matches[1]).$($Matches[2])") }
    return 0
}

# A Windows path (absolute or relative) as WSL sees it. Returns $null for anything that isn't a local or WSL path.
function To-WslPath([string]$path) {
    # Combine, not Join-Path: Join-Path glues an absolute path (C:\pics) onto the current folder.
    $full = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine((Get-Location).ProviderPath, $path))
    if ($full -match '^([A-Za-z]):\\?(.*)$') {
        return '/mnt/' + $Matches[1].ToLower() + '/' + ($Matches[2] -replace '\\', '/')
    }
    if ($full -match '^\\\\wsl(\$|\.localhost)\\([^\\]+)\\?(.*)$') {
        return '/' + ($Matches[3] -replace '\\', '/')
    }
    return $null
}

# The distribution to use: the one holding the repo (\\wsl.localhost\Ubuntu\...), else Ubuntu 24.04 or 22.04,
# else another Ubuntu 22.04+. Docker Desktop's own distributions are never used.
$RepoDistro = $null
if ($PSScriptRoot -match '^\\\\wsl(\$|\.localhost)\\([^\\]+)\\') { $RepoDistro = $Matches[2] }

function Pick-Distro {
    if ($RepoDistro) { return $RepoDistro }
    $all = Get-Distros
    foreach ($name in @('Ubuntu-24.04', 'Ubuntu-22.04')) { if ($all -contains $name) { return $name } }
    foreach ($name in $all) {
        if ($name -match '^Ubuntu' -and (Ubuntu-Release $name) -ge 22.04) { return $name }
    }
    return $null
}

# ---------------------------------------------------------------------------------------------------------------
# Windows-side facts
# ---------------------------------------------------------------------------------------------------------------
function Windows-Nvidia-Smi {
    $cmd = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $p = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
    if (Test-Path $p) { return $p }
    return $null
}

function Gpu-Info {
    $smi = Windows-Nvidia-Smi
    if (-not $smi) { return $null }
    $line = (& $smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
    if (-not $line) { return $null }
    $f = $line -split ',\s*'
    return [pscustomobject]@{ Name = $f[0]; Driver = $f[1]; Memory = $f[2]; Cap = $f[3] }
}

function Host-Memory-GB {
    return [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
}

function Set-WslMemory([int]$gb) {
    $path = Join-Path $env:USERPROFILE '.wslconfig'
    $lines = @()
    if (Test-Path $path) {
        Copy-Item $path "$path.bak" -Force
        $lines = @(Get-Content $path)
    }
    $out = New-Object System.Collections.Generic.List[string]
    $inWsl2 = $false; $hasSection = $false; $done = $false
    foreach ($l in $lines) {
        if ($l -match '^\s*\[(.+)\]\s*$') {
            if ($inWsl2 -and -not $done) { $out.Add("memory=${gb}GB"); $done = $true }
            $inWsl2 = ($Matches[1].Trim().ToLower() -eq 'wsl2'); if ($inWsl2) { $hasSection = $true }
            $out.Add($l); continue
        }
        if ($inWsl2 -and $l -match '^\s*memory\s*=') { $out.Add("memory=${gb}GB"); $done = $true; continue }
        $out.Add($l)
    }
    if ($inWsl2 -and -not $done) { $out.Add("memory=${gb}GB"); $done = $true }
    if (-not $hasSection) { $out.Add('[wsl2]'); $out.Add("memory=${gb}GB") }
    Set-Content -Path $path -Value $out -Encoding ASCII
    return $path
}

# ---------------------------------------------------------------------------------------------------------------
# The checks. Each prints what it found; with $fix it offers to put things right, and returns $false when the
# setup can't go on yet.
# ---------------------------------------------------------------------------------------------------------------
$Total = 9

function Check-Windows {
    Step 1 $Total 'Windows version'
    $build = [Environment]::OSVersion.Version.Build
    if ($build -lt $MinBuild) {
        Bad "Windows build $build is too old for GPU support in WSL2 (needs Windows 10 21H2, build $MinBuild, or Windows 11)."
        Info 'Update Windows: Settings > Windows Update > Check for updates.'
        return $false
    }
    Ok "Windows build $build$(if ($build -ge 22000) { ' (Windows 11)' } else { ' (Windows 10)' })"
    return $true
}

function Check-Virtualization {
    Step 2 $Total 'Virtualization (WSL2 runs Linux in a light virtual machine)'
    $cs = Get-CimInstance Win32_ComputerSystem
    if ($cs.HypervisorPresent) { Ok 'on'; return $true }
    $cpu = @(Get-CimInstance Win32_Processor)[0]
    if ($cpu.VirtualizationFirmwareEnabled) { Ok 'available in the firmware (WSL turns it on)'; return $true }
    Bad 'Virtualization is turned off in this PC''s firmware (BIOS/UEFI).'
    Info 'Restart into the BIOS/UEFI setup (usually F2, F10, Del or Esc while the PC starts) and turn on'
    Info '"Intel Virtualization Technology (VT-x)" or "AMD SVM", save, and start Windows again.'
    Info 'Your PC maker''s support site has the exact key and menu for your model.'
    return $false
}

function Check-Gpu($fix) {
    Step 3 $Total 'NVIDIA GPU and driver'
    $cards = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' })
    if ($cards.Count -eq 0) {
        Bad 'No NVIDIA graphics card found. Poppet on Windows needs one (RTX 30-series or newer).'
        Info 'On a Mac with Apple silicon it runs without one; on Windows there is no other way for now.'
        return $false
    }
    $gpu = Gpu-Info
    $url = 'https://www.nvidia.com/en-us/drivers/'
    if (-not $gpu) {
        Bad "Found $($cards[0].Name), but its NVIDIA driver isn't installed (nvidia-smi is missing)."
    } elseif ([int]($gpu.Driver -split '\.')[0] -lt $MinDriver) {
        Bad "$($gpu.Name) has driver $($gpu.Driver); Poppet needs $MinDriver or newer."
    } else {
        $cap = [double]$gpu.Cap
        if ($cap -lt 8.0) {
            Bad "$($gpu.Name) (compute capability $($gpu.Cap)) is too old: Poppet needs an RTX 30-series or newer."
            return $false
        }
        Ok "$($gpu.Name), $($gpu.Memory), driver $($gpu.Driver)"
        $mem = [int](($gpu.Memory -split '\s+')[0])
        if ($mem -lt 12000) { Warn 'Under 12 GB of GPU memory: the model may not fit. Try --fast if it runs out.' }
        return $true
    }
    Info "Install NVIDIA's latest Windows driver (Game Ready or Studio, either works) from $url"
    Info 'or with the NVIDIA App. WSL uses the Windows driver: never install an NVIDIA driver inside Ubuntu.'
    if ($fix -and (Ask 'Open the NVIDIA driver page in your browser now?')) { Start-Process $url }
    if ($fix) { Stop-Here 'Install the driver, restart Windows if the installer asks.' }
    return $false
}

function Check-Wsl($fix) {
    Step 4 $Total 'WSL (Windows Subsystem for Linux)'
    if (Has-Wsl) {
        $v = (Wsl-Out --version) -split "`r?`n" | Select-Object -First 1
        Ok $v
        $null = Wsl-Out --set-default-version 2
        return $true
    }
    $old = [bool](Get-Command wsl.exe -ErrorAction SilentlyContinue)
    if ($old) { Bad 'WSL is not installed, or is the old built-in version without GPU support.' }
    else { Bad 'WSL is not installed.' }
    Info 'Installing it needs administrator rights (Windows asks you to allow it) and then a restart.'
    if ($fix -and (Ask 'Install WSL now?')) {
        # --no-distribution: Ubuntu comes in the next step, as you. Older WSL doesn't know it; then plain --install.
        $cmd = 'wsl.exe --install --no-distribution; if ($LASTEXITCODE -ne 0) { wsl.exe --install }; wsl.exe --update'
        $p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -ErrorAction SilentlyContinue -ArgumentList @('-NoProfile', '-Command', "$cmd; Write-Host ''; Read-Host 'Done. Press Enter to close this window'")
        if (-not $p) { Stop-Here 'WSL was not installed: Windows needs your permission (click Yes on its prompt) to install it.' }
        if ($p.ExitCode -ne 0) { Warn "The installer exited with code $($p.ExitCode); see its window for why." }
        Write-Host ''
        Warn 'Windows has to restart to finish installing WSL.'
        if (Ask 'Restart now? Save your work in other programs first.' $false) { Restart-Computer }
        Stop-Here 'Restart Windows.'
    }
    if ($fix) { Stop-Here 'Install WSL: in an administrator PowerShell run  wsl --install --no-distribution  and restart.' }
    return $false
}

function Check-Distro($fix) {
    Step 5 $Total 'Ubuntu inside WSL'
    $d = Pick-Distro
    if (-not $d) {
        Bad 'No Ubuntu 22.04 or newer is installed in WSL.'
        Info "Installing $PreferredDistro downloads about 500 MB. When it finishes it asks you to create a Linux"
        Info 'username and password: they are separate from your Windows account, so pick any, and remember the'
        Info 'password. Then type  exit  to come back here.'
        if ($fix -and (Ask "Install $PreferredDistro now?")) {
            # in this console, not captured: it asks for the new Linux user's name and password
            Start-Process wsl.exe -ArgumentList @('--install', '-d', $PreferredDistro) -NoNewWindow -Wait
            $d = Pick-Distro
            if (-not $d) { Stop-Here "Ubuntu didn't finish installing. Open ""Ubuntu"" from the Start menu once to complete it." }
        } else {
            if ($fix) { Stop-Here "Install Ubuntu: wsl --install -d $PreferredDistro" }
            return $null
        }
    }
    if ((Distro-Version $d) -eq 1) {
        Bad "$d runs on WSL 1, which has no GPU access."
        if ($fix -and (Ask "Convert $d to WSL 2 now? (takes a few minutes)")) {
            & wsl.exe --set-version $d 2 | Out-Host
        } else { return $null }
    }
    $who = Run-In $d 'whoami'
    if ($who -eq 'root') {
        Warn "$d has no Linux user yet (it runs as root). That works, but to finish Ubuntu's own setup open ""Ubuntu"" from the Start menu once."
    }
    Ok "$d (Ubuntu $(Ubuntu-Release $d), WSL 2)"
    return $d
}

function Check-Memory($d, $fix) {
    Step 6 $Total 'Memory for Linux'
    $hostGB = Host-Memory-GB
    $kb = Run-In $d "awk '/^MemTotal:/ {print `$2}' /proc/meminfo"
    $wslGB = [math]::Round([double]$kb / 1MB)
    if ($wslGB -ge ($WantWslGB - 1)) { Ok "$wslGB GB for Linux (of $hostGB GB in this PC)"; return $true }
    Warn "Linux gets $wslGB GB of this PC's $hostGB GB; Poppet wants about $WantWslGB GB (WSL takes half by default)."
    if ($hostGB -lt 20) {
        Info 'This PC has little memory to spare: close other programs while Poppet runs, and try --fast.'
        return $true
    }
    $give = [math]::Max($WantWslGB, [math]::Min($hostGB - 6, [math]::Floor($hostGB * 0.75)))
    Info "Setting memory=$($give)GB in $env:USERPROFILE\.wslconfig fixes it. WSL then restarts, which closes any open Linux windows."
    if ($fix -and (Ask "Give Linux $give GB now?")) {
        $path = Set-WslMemory $give
        & wsl.exe --shutdown | Out-Host
        Ok "Wrote $path (the old one, if any, is .wslconfig.bak); WSL restarted."
    }
    return $true
}

function Check-WslGpu($d, $fix) {
    Step 7 $Total 'The GPU from inside Linux'
    $line = Run-In $d '/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1 | head -1'
    if ($LASTEXITCODE -eq 0 -and $line -and $line -notmatch 'not found|failed|error') { Ok $line; return $true }
    Bad 'Linux can''t see the GPU.'
    Info 'Usually fixed by: updating the NVIDIA Windows driver, then  wsl --update  and  wsl --shutdown.'
    Info 'Don''t install an NVIDIA driver inside Ubuntu: it replaces the one WSL provides.'
    if ($fix -and (Ask 'Run wsl --update and restart WSL now?')) {
        $p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -ErrorAction SilentlyContinue -ArgumentList @('-NoProfile', '-Command', 'wsl.exe --update')
        if (-not $p) { Warn 'Skipped: wsl --update needs your permission (click Yes on Windows'' prompt).'; return $false }
        & wsl.exe --shutdown | Out-Host
        $line = Run-In $d '/usr/lib/wsl/lib/nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -1'
        if ($LASTEXITCODE -eq 0 -and $line -notmatch 'not found|failed|error') { Ok $line; return $true }
    }
    return $false
}

$ToolCheck = 'for t in git curl; do command -v $t >/dev/null || echo $t; done'

function Check-Tools($d, $fix) {
    Step 8 $Total 'git and curl inside Ubuntu'
    $missing = ((Run-In $d $ToolCheck) -split '\s+' | Where-Object { $_ }) -join ' '
    if (-not $missing) { Ok 'both there'; return $true }
    Bad "Missing in Ubuntu: $missing"
    if ($fix -and (Ask "Install $missing with apt now? (runs as root inside Ubuntu)")) {
        & wsl.exe -d $d -u root -e sh -c "apt-get update -q && apt-get install -y -q $missing" | Out-Host
        $missing = ((Run-In $d $ToolCheck) -split '\s+' | Where-Object { $_ }) -join ' '
        if (-not $missing) { Ok 'installed'; return $true }
    }
    Info "In Ubuntu run: sudo apt update && sudo apt install -y $missing"
    return $false
}

function Check-Repo($fix) {
    Step 9 $Total 'This copy of Poppet'
    $bad = @()
    foreach ($f in @('flito') + @(Get-ChildItem (Join-Path $PSScriptRoot 'src') -Filter *.py | ForEach-Object { "src\$($_.Name)" })) {
        $p = Join-Path $PSScriptRoot $f
        if ((Test-Path $p) -and ([IO.File]::ReadAllText($p).Contains("`r"))) { $bad += $p }
    }
    if ($bad.Count) {
        Bad 'Some files have Windows line endings, which Linux can''t run (git converted them on clone).'
        if ($fix -and (Ask 'Convert them back to Linux line endings now?')) {
            foreach ($p in $bad) { [IO.File]::WriteAllText($p, ([IO.File]::ReadAllText($p) -replace "`r`n", "`n")) }
            Ok 'converted'
        } else { return $false }
    } else { Ok 'files ready for Linux' }
    if (-not $RepoDistro) {
        Info 'The repo is on a Windows drive: that''s fine. Poppet keeps its 10 GB environment inside Ubuntu'
        Info '(~/.cache/poppet), where Linux tools are fast.'
    }
    return $true
}

function Preflight($fix) {
    if (-not (Check-Windows)) { return $null }
    if (-not (Check-Virtualization)) { return $null }
    if (-not (Check-Gpu $fix)) { return $null }
    if (-not (Check-Wsl $fix)) { return $null }
    $d = Check-Distro $fix
    if (-not $d) { return $null }
    $null = Check-Memory $d $fix
    if (-not (Check-WslGpu $d $fix)) { return $null }
    if (-not (Check-Tools $d $fix)) { return $null }
    if (-not (Check-Repo $fix)) { return $null }
    return $d
}

# ---------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------
$first = $(if ($args.Count) { [string]$args[0] } else { '' })

if ($first -eq 'setup') {
    Write-Host 'Poppet setup for Windows' -ForegroundColor Magenta
    Write-Host 'Poppet runs Apple''s FLiTo inside WSL2 (Linux on Windows) on your NVIDIA GPU. This checks each thing it'
    Write-Host 'needs, in order, and offers to fix what''s missing. You can stop at any point and run it again.'
    $d = Preflight $true
    if (-not $d) { Stop-Here 'Setup stopped at the step above.' }
    Write-Host ''
    Write-Host 'Windows is ready. Last step: Poppet''s own setup inside Ubuntu.' -ForegroundColor Magenta
    Info 'It downloads about 10 GB and compiles GPU code for your card: an hour or more. Keep the PC plugged in and'
    Info 'awake. If it stops, run  .\flito.cmd setup  again; it resumes.'
    if (-not (Ask 'Start it now?')) { Write-Host 'Run  .\flito.cmd setup  when you''re ready.'; exit 0 }
    $script = To-WslPath (Join-Path $PSScriptRoot 'flito')
    & wsl.exe -d $d -e bash $script setup
    $code = $LASTEXITCODE
    if ($code -eq 0) {
        Write-Host ''
        Write-Host 'All set. Make your first model:' -ForegroundColor Green
        Write-Host '  .\flito.cmd examples\barbarian.jpg'
    }
    exit $code
}

if ($first -eq 'doctor') {
    $d = Preflight $false
    if (-not $d) { Write-Host ''; Write-Host 'Run  .\flito.cmd setup  to fix this step by step.' -ForegroundColor Yellow; exit 1 }
    Write-Host ''
    $script = To-WslPath (Join-Path $PSScriptRoot 'flito')
    & wsl.exe -d $d -e bash $script doctor
    exit $LASTEXITCODE
}

# Anything else runs ./flito in Ubuntu: first a quick check that WSL and Ubuntu are there.
if (-not (Has-Wsl)) { Fail 'WSL is not set up yet.' 'Run  .\flito.cmd setup  : it walks you through it.' }
$distro = Pick-Distro
if (-not $distro) { Fail 'No Ubuntu 22.04 or newer in WSL yet.' 'Run  .\flito.cmd setup  : it walks you through it.' }
$script = To-WslPath (Join-Path $PSScriptRoot 'flito')
if (-not $script) { Fail "Can't run flito from $PSScriptRoot." 'Clone the repo onto a local drive or into WSL.' }

$takesValue = @('--faces', '--smooth', '--texture', '--tries', '--quality', '--cells')
$takesPath = @('-o', '--output')
$commands = @('uninstall')

$out = New-Object System.Collections.Generic.List[string]
$next = $null
for ($i = 0; $i -lt $args.Count; $i++) {
    $a = [string]$args[$i]
    if ($next -eq 'value') { $out.Add($a); $next = $null; continue }
    if ($next -eq 'path') {
        $p = To-WslPath $a
        if ($p -and ($a.EndsWith('\') -or $a.EndsWith('/')) -and -not $p.EndsWith('/')) { $p = "$p/" }
        $out.Add($(if ($p) { $p } else { $a })); $next = $null; continue
    }
    if ($i -eq 0 -and $commands -contains $a) { $out.Add($a); continue }
    if ($a.StartsWith('-')) {
        if ($takesValue -contains $a) { $next = 'value' }
        elseif ($takesPath -contains $a) { $next = 'path' }
        $out.Add($a); continue
    }
    # a picture: expand wildcards here, since Windows programs get them as typed
    if ($a.Contains('*') -or $a.Contains('?')) {
        $found = @(Get-ChildItem -Path $a -File -ErrorAction SilentlyContinue | Sort-Object FullName)
        if ($found.Count -eq 0) { Fail "No pictures match $a" }
        foreach ($f in $found) { $out.Add((To-WslPath $f.FullName)) }
        continue
    }
    $p = To-WslPath $a
    $out.Add($(if ($p) { $p } else { $a }))
}

& wsl.exe -d $distro -e bash $script @out
exit $LASTEXITCODE
