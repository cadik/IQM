# Image Quality Metrics

Full-reference image quality metrics implemented using C++20 and Vulkan.

## Metrics

PSNR, SSIM, FSIM, FLIP, LPIPS, SVD and HDR-VDP-3 (`HDRVDP3`).

## Usage

```bash
IQM --method METHOD --input INPUT --ref REF [--output OUTPUT]
```

Use `--help` for available options. PSNR supports `--psnr-variant` (rgb, luma, yuv). FLIP supports `--flip-width`, `--flip-res` and `--flip-distance`.
Library integration examples are in [bin/shared/wrappers](bin/shared/wrappers).

## HDR-VDP-3 v3.0.7

The HDR-VDP-3 v3.0.7 quality path is implemented as a Vulkan compute pipeline. Metric computation runs on the GPU; host-side decoding, fixed parameter and geometry preparation, dispatch orchestration and output readback remain outside GPU metric computation. The current production profile is `live-full-gpu`.

### Directory responsibilities

- `src/hdrvdp3` — HDR-VDP-3 C++20 implementation: adaptation input, CSF, FFT, JND, local adaptation, masking, mutual masking, optical response, pooling, quality scoring, SP0 model, spectral model loading, and the PQ/SRGB display and quality pathways.
- `include/IQM/hdrvdp3` — Public and internal C++ headers for the HDR-VDP-3 implementation, declaring the classes and functions used by `src/hdrvdp3` and the CLI.
- `shaders/hdrvdp3` — Vulkan GLSL compute shaders and include fragments (`comp`, `glsl`, `inc`, `spv` sources plus an FFT subdirectory) implementing the resident GPU math: FFT passes, CSF, adaptation, masking, mutual masking, JND, pooling, final score, optical MTF and visibility-map passes.
- `data/hdrvdp3/model` — Official HDR-VDP-3 v3.0.7 spectral model data copied into the runtime package at build time: CIE scotopic luminance, CIE 1931 XYZ colour matching functions, OLED and LED-LCD-sRGB emission spectra, and Smith-Pokorny 1975 log cone fundamentals. Licensed under the HDR-VDP redistribution terms in `data/hdrvdp3/UPSTREAM_license.txt`.

### Reproducible Windows build

#### Requirements

- Windows 11, x64
- Visual Studio Build Tools with C++20 support
- CMake and Ninja
- Git
- Vulkan SDK 1.4.363.0
- Vulkan 1.2 GPU with `shaderFloat64` support

The validated build uses MSVC 14.51.36231 and glslang 16.6.0 at the pinned source commit.

#### 1. Prepare dependencies

Run the following commands from the repository root in a Visual Studio Developer PowerShell.

```powershell
git submodule update --init --recursive

git -C lib/VkFFT checkout 539be29f30ef40384f3ccd24d7884166f82cbef8

$patch = (Resolve-Path "patches/hdrvdp3/vkfft-vulkan12.patch").Path

git -C lib/VkFFT apply --check $patch

git -C lib/VkFFT apply $patch
```

Apply the patch once to a clean VkFFT checkout. Do not apply it again to an already patched checkout. The `lib/VkFFT` submodule is intentionally left dirty (patched) and must not be staged.

```powershell
git clone https://github.com/KhronosGroup/glslang.git dependencies/glslang

git -C dependencies/glslang checkout e1b562a8bed273a02f30b59b66a5d499793cede5
```

Dependency versions and SHA-256 provenance are recorded in:

- `patches/hdrvdp3/dependencies.json`
- `patches/hdrvdp3/glslang-16.6.0-source-hashes.csv`

#### 2. Prepare shader includes

```powershell
powershell -ExecutionPolicy Bypass -File compile_shaders.ps1 -VulkanBin "C:\VulkanSDK\1.4.363.0\Bin"
```

The Windows shader preparation script compiles GLSL and compute shaders and copies two pinned corrdn include artifacts from the repository. All 91 original include artifacts were reproduced with identical SHA-256 hashes during delivery validation.

#### 3. Configure and build

```powershell
$glslang = (Resolve-Path "dependencies/glslang").Path

cmake -S . -B build-hdrvdp3 -G Ninja -DCMAKE_BUILD_TYPE=Release -DHDRVDP3=ON -DIQM_HDRVDP3_DELIVERY_ONLY=OFF -DENABLE_RENDERDOC=OFF "-DIQM_GLSLANG_SOURCE_DIR=$glslang"

cmake --build build-hdrvdp3 --target IQM --config Release --parallel 4
```

Expected executable:

```
build-hdrvdp3/bin/IQM.exe
```

Expected runtime directory:

```
build-hdrvdp3/runtime
```

### Run HDR-VDP-3

Example for a decoded HDR PQ BT.2020 RGB16 image pair:

```powershell
$runtime = (Resolve-Path "build-hdrvdp3/runtime").Path

$exe = (Resolve-Path "build-hdrvdp3/bin/IQM.exe").Path

$test = (Resolve-Path "test.png").Path

$reference = (Resolve-Path "reference.png").Path

$export = Join-Path (Get-Location).Path ("hdrvdp3-results-" + (Get-Date -Format "yyyyMMdd_HHmmss_fff"))

Push-Location "build-hdrvdp3"

try {
    & $exe --method HDRVDP3 --input $test --ref $reference --hdrvdp3-profile live-full-gpu --hdrvdp3-encoding pq-bt2020-rgb16 --hdrvdp3-runtime $runtime --hdrvdp3-ppd 62.729130063099447 --hdrvdp3-export $export --enable-validation
}
finally {
    Pop-Location
}
```

The example assumes the validated LIVE HDR display geometry and HDR encoding protocol.

#### Output files

`--hdrvdp3-export <dir>` writes a fresh export directory containing:

- `Q.f64` — scalar quality score, little-endian Float64 (8 bytes).
- `Q_JOD.f64` — scalar JOD quality score, little-endian Float64 (8 bytes).
- `P_det.f64`, `C_max.f64`, `S_max.f64` — scalar detection, contrast and visibility scores, little-endian Float64 (8 bytes each).
- `P_map.f64`, `C_map.f64` — visibility probability and contrast sensitivity maps, little-endian Float64, row-major, `width × height` values (8 bytes per value), described by `visibility_maps.txt`.
- `quality_execution_scope.txt` — text audit of the GPU execution scope (resident quality path, production mode, CPU offloads, host readbacks, Vulkan validation counts).
- `visibility_scores.txt`, `visibility_maps.txt`, `resident_final_score_consumer.txt` — scalar and map metadata.
- Additional diagnostic `.txt` files (e.g. `input_source.txt`, `pixels_per_degree.txt`) describing the configured viewing geometry.

All map and scalar values are little-endian Float64. `Q` and `Q_JOD` are reported as scalar doubles; maps are `width × height` grids.

### Validation status

| Criterion | Result |
| --- | --- |
| HDR frame pairs / distorted videos | 513 / 27 |
| `Q` bitwise identical | 513/513 |
| `Q_JOD` bitwise identical | 513/513 |
| All-field numerical acceptance | 512/513 |
| Previous independent build, runtime artifacts byte-identical | 83/83 |
| Subsequent fresh clone, byte-identical | 82/83 |
| Subsequent fresh clone, identical after line-ending normalization | 83/83 |
| Reproduced shader includes (SHA-256 exact) | 91/91 |

Status: `QUALITY_SCORE_PARITY_PASS_WITH_DOCUMENTED_C_MAP_EXCEPTION`. One localized `C_map` tolerance exception remains documented; no tolerance was relaxed.

The failing case is `4k_6M_football1_frame0150`. `Q` and `Q_JOD` remain bitwise identical and the other output comparisons pass; the discrepancy was reproduced in a repeat run and its root cause is not established. The failed case is retained as a failure.

Validated input: PQ BT.2020 RGB16 PNG, 3840 × 2160 reference geometry, documented LIVE HDR viewing conditions (62.729130063099447 pixels per degree). The selected public 27-video subset is not proven identical to the publication's private challenge test set; exact identity with it is not claimed.

Linux compatibility remains unverified. Validated on Windows 11, MSVC, Vulkan SDK 1.4.363.0 and Intel Arc Pro.

### Portable validation runner

The 513-case validation can be reproduced with the portable runner in `scripts/hdrvdp3/validation/`. See [`scripts/hdrvdp3/validation/README.md`](scripts/hdrvdp3/validation/README.md) for requirements, usage and the known `C_map` exception. The runner is driven by [`run_validation.ps1`](scripts/hdrvdp3/validation/run_validation.ps1) against the `validated_cases.csv` manifest (513 cases), FFmpeg, Octave 11.3.0, Python with NumPy and a clean official HDR-VDP-3 v3.0.7. No dataset or third-party binary is bundled.

### Historical documentation

- [Final validation report](docs/HDRVDP3_FINAL_VALIDATION_REPORT.md) — numerical acceptance protocol, provenance, scope and known limitations.
- [Historical development documentation](docs/HDRVDP3_DEVELOPMENT_HISTORY.md) — historical experimental profiles, not current production acceptance claims.
- [Dependency manifest](patches/hdrvdp3/dependencies.json)

## Compatibility and limitations

| Existing metric smoke test | Result |
| --- | --- |
| PSNR, SSIM, FLIP | Passed |
| FSIM | Storage-buffer alignment errors; non-finite score |
| LPIPS | Storage-buffer alignment errors; finite score |
| SVD | Descriptor-pool validation issue; finite score |

The upstream runtime comparison was subsequently completed
using upstream commit bef5c58deff043a63530482f1a1eba2100104c58
with local Windows compatibility adjustments required to
build the baseline. All six existing metrics reproduced the
same displayed scores or non-finite result on identical
benchmark inputs using Intel Arc Pro Graphics.

The baseline reproduced the same two FSIM storage-buffer
alignment errors, four LPIPS storage-buffer alignment errors,
and one SVD descriptor-pool validation warning. No new
regression was observed under these test conditions.
Smoke tests are not full numerical acceptance tests.

When LPIPS is enabled, the IQM build copies `lpips.dat` beside the executable. This does not establish equivalent packaging for IQM-profile.

### Independent delivery verification

A fresh delivery checkout was built successfully on Windows
using the documented dependency and shader preparation
procedure.

An independent numerical smoke test used the LIVE HDR
Bonfire case at frame 0, with a 4K reference and a 1080p
6 Mbps distorted input. The decoded input SHA-256 hashes
matched those used during the original validation.

All seven evaluated scalar and map outputs satisfied the
numerical acceptance criterion against the official
HDR-VDP-3 v3.0.7 reference. Q, Q_JOD and C_map were
bitwise identical for this case.

### Runtime metadata interpretation

Runtime fields such as numerical_parity_verified,
official_reference_parity_verified and
full_gpu_acceptance_pending are conservative execution
metadata. A standalone Vulkan invocation does not execute
the official reference implementation and therefore cannot
independently establish numerical parity.

Numerical acceptance is established separately by the
reference comparison procedure and its validation reports.

### Third-party licensing

The implementation includes third-party spectral model data,
FFTW-derived FFT shader code and reference test sources.
Their redistribution terms and copyright notices are
retained in the corresponding source directories.

In particular, FFTW-derived shader code is accompanied by
GPL licensing notices. Compatibility with the intended
licensing and distribution terms of the complete IQM
repository requires maintainer review before integration.
