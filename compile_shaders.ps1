param(
    [string]$VulkanBin = "$env:VULKAN_SDK\Bin",
    [string]$OutputDirectory = ""
)

$ErrorActionPreference = "Stop"

$repo = $PSScriptRoot
$shaderRoot = Join-Path $repo "shaders"

if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $repo "shaders_out"
}

$glslc = Join-Path $VulkanBin "glslc.exe"

if (-not (Test-Path $glslc -PathType Leaf)) {
    throw "glslc.exe not found: $glslc"
}

New-Item -ItemType Directory -Force $OutputDirectory | Out-Null

$count = 0

$files = @(Get-ChildItem $shaderRoot -Recurse -File |
    Where-Object {
        $_.Extension -in @(".glsl", ".comp")
    })

foreach ($file in $files) {

    if ($file.Name -eq "hdrvdp3_map_reference.glsl") {
        continue
    }

    if (-not (Select-String -LiteralPath $file.FullName -Pattern "void main" -Quiet)) {
        continue
    }

    $relative = $file.FullName.Substring($shaderRoot.Length + 1)
    $relative = $relative -replace '\.(glsl|comp)$', '.inc'

    $target = Join-Path $OutputDirectory $relative

    New-Item -ItemType Directory -Force (Split-Path $target -Parent) | Out-Null

    & $glslc $file.FullName -o $target -mfmt=c --target-env=vulkan1.2

    if ($LASTEXITCODE -ne 0) {
        throw "Shader compilation failed: $relative"
    }

    if (-not (Test-Path $target -PathType Leaf)) {
        throw "Shader output missing: $relative"
    }

    $count++
}

$special = @(
    "hdrvdp3_corrdn_native_tail.inc"
    "hdrvdp3_corrdn_test.inc"
)

foreach ($name in $special) {

    $from = Join-Path $shaderRoot "hdrvdp3\$name"
    $to = Join-Path $OutputDirectory "hdrvdp3\$name"

    if (-not (Test-Path $from -PathType Leaf)) {
        throw "Required pre-generated include missing: $from"
    }

    New-Item -ItemType Directory -Force (Split-Path $to -Parent) | Out-Null

    Copy-Item -LiteralPath $from -Destination $to -Force

    if ((Get-FileHash $from).Hash -ne (Get-FileHash $to).Hash) {
        throw "Include copy mismatch: $name"
    }
}

Write-Host "COMPILED_SHADERS=$count"
Write-Host "SPECIAL_INCLUDES=$($special.Count)"
Write-Host "SHADER_GENERATION=PASS"