<#
.SYNOPSIS
Generate MSVC import libraries (.lib) from prebuilt llama.cpp Windows DLLs.

.EXAMPLE
.\scripts\gen_import_libs.ps1 -DllDir "C:\Users\pic_j\AppData\Local\DuplexKit\llama-rocm" -OutDir ".\build\import_libs"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$DllDir,

    [Parameter(Mandatory = $true)]
    [string]$OutDir,

    [string[]]$DllNames = @("llama.dll", "mtmd.dll", "ggml.dll", "ggml-base.dll")
)

$ErrorActionPreference = "Stop"

# Locate MSVC tools via vswhere if dumpbin/lib are not in PATH
$dumpbin = (Get-Command dumpbin.exe -ErrorAction SilentlyContinue).Source
$libExe  = (Get-Command lib.exe -ErrorAction SilentlyContinue).Source

if (-not $dumpbin -or -not $libExe) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found and dumpbin.exe/lib.exe not in PATH."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "Visual Studio with C++ x64 tools not found."
    }
    $msvcDir = Get-ChildItem (Join-Path $vsPath "VC\Tools\MSVC") -Directory | Sort-Object Name -Descending | Select-Object -First 1
    $binDir  = Join-Path $msvcDir.FullName "bin\Hostx64\x64"
    $dumpbin = Join-Path $binDir "dumpbin.exe"
    $libExe  = Join-Path $binDir "lib.exe"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

foreach ($dllName in $DllNames) {
    $dllPath = Join-Path $DllDir $dllName
    if (-not (Test-Path $dllPath)) {
        Write-Warning "Skipping missing DLL: $dllPath"
        continue
    }

    $stem    = [System.IO.Path]::GetFileNameWithoutExtension($dllName)
    $defPath = Join-Path $OutDir "$stem.def"
    $libPath = Join-Path $OutDir "$stem.lib"

    $exports = & $dumpbin /EXPORTS $dllPath
    $symbols = New-Object System.Collections.Generic.List[string]
    $inTable = $false
    foreach ($line in $exports) {
        if ($line -match "^\s*ordinal\s+hint\s+RVA\s+name") {
            $inTable = $true
            continue
        }
        if ($inTable) {
            if ($line -match "^\s*Summary") {
                break
            }
            if ($line -match "^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)") {
                $sym = $matches[1]
                if ($sym -and $sym -ne "[NONAME]") {
                    $symbols.Add($sym)
                }
            }
        }
    }

    $defLines = @("LIBRARY $dllName", "EXPORTS") + ($symbols | ForEach-Object { "    $_" })
    Set-Content -Path $defPath -Value $defLines -Encoding ASCII

    & $libExe /NOLOGO /MACHINE:X64 "/DEF:$defPath" "/OUT:$libPath" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "lib.exe failed for $dllName"
    }
    Write-Host "[OK] $libPath ($($symbols.Count) symbols)"
}
