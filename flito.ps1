# flito on Windows: runs ./flito inside WSL2 (Ubuntu), where Apple's Linux + NVIDIA setup works.
#
#   .\flito.cmd picture.png                 # writes picture.glb next to the picture
#   .\flito.cmd pics\*.png -o models\       # a batch
#   .\flito.cmd doctor                      # check WSL, the GPU and the install
#
# Paths are turned into WSL paths (C:\pics\a.png -> /mnt/c/pics/a.png), and wildcards are expanded here, since
# Windows doesn't expand them. Everything else is passed on as is. Needs WSL2 with Ubuntu 22.04 or newer and
# NVIDIA's Windows driver R570 or newer: see the README.

# Not 'Stop': Windows PowerShell 5.1 would then turn anything wsl.exe writes to stderr into an error.
$ErrorActionPreference = 'Continue'

function Fail($msg, $hint) {
    [Console]::Error.WriteLine("x $msg")
    if ($hint) { [Console]::Error.WriteLine("  $hint") }
    exit 1
}

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Fail 'WSL is not installed.' 'In an administrator PowerShell run: wsl --install -d Ubuntu-24.04   then restart Windows.'
}

# A Windows path (absolute or relative) as WSL sees it. Returns $null for anything that isn't a local or WSL path.
function To-WslPath([string]$path) {
    $full = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).ProviderPath $path))
    if ($full -match '^([A-Za-z]):\\?(.*)$') {
        return '/mnt/' + $Matches[1].ToLower() + '/' + ($Matches[2] -replace '\\', '/')
    }
    if ($full -match '^\\\\wsl(\$|\.localhost)\\([^\\]+)\\?(.*)$') {
        return '/' + ($Matches[3] -replace '\\', '/')
    }
    return $null
}

# The WSL distribution that holds the repo, when it lives inside WSL (\\wsl.localhost\Ubuntu\home\...).
$distro = $null
if ($PSScriptRoot -match '^\\\\wsl(\$|\.localhost)\\([^\\]+)\\') { $distro = $Matches[2] }
$script = To-WslPath (Join-Path $PSScriptRoot 'flito')
if (-not $script) { Fail "Can't run flito from $PSScriptRoot." 'Clone the repo onto a local drive or into WSL.' }

$wsl = @()
if ($distro) { $wsl += @('-d', $distro) }

& wsl.exe @wsl -e true 2>$null
if ($LASTEXITCODE -ne 0) {
    Fail 'WSL has no Linux distribution set up yet.' 'Run: wsl --install -d Ubuntu-24.04   and create your Linux user when it asks.'
}

$takesValue = @('--faces', '--smooth', '--texture', '--tries', '--quality', '--cells')
$takesPath = @('-o', '--output')
$commands = @('setup', 'doctor', 'uninstall')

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

& wsl.exe @wsl -e bash $script @out
exit $LASTEXITCODE
