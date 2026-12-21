# Image Quality Metrics
This library provides Vulkan implementations of SSIM, FSIM, FLIP, PSNR, LPIPS
image quality metrics.

## Prerequisites
- C++ 20
- Vulkan 1.2+
- VkFFT (only for FSIM)

## Binary Usage
Main executable is `IQM`: 
```bash
IQM --method METHOD --input INPUT --ref REF [--output OUTPUT]
```

### Arguments:
- `--method <METHOD>` : selects method to compute, one of SSIM, FSIM, FLIP, PSNR, LPIPS
- `--input <INPUT>` : path to tested image
- `--ref <REF>` : path to reference image
- `--output <OUTPUT>` : path to output image, optional
- `-v, --verbose` : enables more detailed output
- `-c, --colorize `: colorize final output
- `-h, --help` : prints help

### Method specific arguments:
#### PSNR:
- `--psnr-variant <VAR>` : One of `rgb`, `luma` or `yuv`
#### FLIP:
- `--flip-width <WIDTH>` : Width of display in meters
- `--flip-res <RES>` : Resolution of display in pixels
- `--flip-distance <DISTANCE>` : Distance to display in meters

## Library Usage
Example library usage can be found in `/bin/shared/wrappers` folder for each implemented method.
Simplified it can look like this:

```c++
IQM::FLIP flip(device); // init method with `vk::raii::Device`

// populate input structure with Vulkan objects and arguments to method
auto flipInput = IQM::FLIPInput {
    .args = flipArgs,
    ....
};

commandBuffer->begin();
flip.computeMetric(flipInput);
commandBuffer->end();
```

## Compilation
- needs properly configured Vulkan SDK (Tested on Ubuntu 25.04), or packages from system (Arch Linux)
  - in case of bad setup, link errors or missing includes will appear
- for FSIM, git submodule with `VkFFT` must be fetched
- before C++ compilation compile shaders by `./compile_shaders.sh`
- after compilation copy `lpips.dat` next to executable

## DeepJSD

DeepJSD is an optional full-reference image quality metric implemented
using Vulkan compute shaders. Lower scores indicate smaller differences
between the reference and distorted images.

The implementation supports 8-bit RGB PNG images. Image decoding is
performed on the CPU, while preprocessing, VGG19 feature extraction,
distribution comparison and score aggregation are performed on the GPU.

### Requirements

- Windows x64
- C++20 compiler (tested with MSVC)
- CMake and Ninja
- Vulkan SDK with glslc
- Vulkan 1.2 compatible GPU
- Python, PyTorch and NumPy for model export only

DeepJSD uses FP32 operations and does not require shaderFloat64 support.
The current implementation uses Windows BCrypt for model integrity checks.

### Build

DeepJSD is disabled by default. To build IQM with only DeepJSD enabled,
run the following commands from a configured developer terminal:

```powershell
cmake -S . -B build -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DDEEPJSD=ON `
    -DSSIM=OFF `
    -DSVD=OFF `
    -DFSIM=OFF `
    -DFLIP=OFF `
    -DPSNR=OFF `
    -DLPIPS=OFF

cmake --build build --target IQM
```

The DeepJSD compute shaders are compiled automatically by CMake and
placed in `build/deepjsd-shaders`.

DeepJSD can also be compiled together with the existing metrics.
For such builds, follow the existing legacy shader compilation and
dependency setup instructions.

### Model preparation

The model weights are not included in the repository. They can be
generated from the original VGG19 checkpoint using the provided exporter.

The exporter was tested with Python 3.11.9, PyTorch 2.3.1+cpu
and NumPy 1.26.4.

```powershell
python -m pip install torch==2.3.1 `
    --index-url https://download.pytorch.org/whl/cpu

python -m pip install numpy==1.26.4

Invoke-WebRequest `
    -Uri "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth" `
    -OutFile "vgg19-dcbb9e9d.pth"

python tools/deepjsd/export_model.py `
    --checkpoint vgg19-dcbb9e9d.pth `
    --output models/deepjsd
```

The output directory must not already exist.

The exporter generates:

- `weights.f32`: packed FP32 weights and biases.
- `layers.tsv`: convolution layer dimensions and parameter offsets.

The exported model contains 20,024,384 FP32 values and occupies
80,097,536 bytes.

Expected SHA-256 hashes:

Checkpoint:

```text
dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44
```

Exported weights:

```text
67f683396338584858049cc98ada0572672670ec5e9665e201caa2608ff45a58
```

The exporter verifies the checkpoint hash, tensor shapes, data types,
parameter count and exported model hash. The runtime verifies the
model weights and layer layout before uploading the parameters to the GPU.

### Usage

```powershell
.\build\bin\IQM.exe `
    --method DEEPJSD `
    --ref reference.png `
    --input distorted.png `
    --deepjsd-model models/deepjsd `
    --deepjsd-shaders build/deepjsd-shaders
```

Optional arguments:

- `--deepjsd-device SUBSTRING`: select a Vulkan device by name.
- `--deepjsd-repeat N`: perform repeated evaluations using one loaded model.
- `--enable-validation`: request Vulkan validation layers when available.

DeepJSD returns a scalar distortion score. Spatial output images and
colorized maps are not supported by this implementation.

### Reference implementation

The original DeepJSD implementation is available at:

https://github.com/Buka-Xing/Deep-network-based-distribution-measures-for-full-reference-image-quality-assessment

The reference revision used for validation was:

```text
b2c8993ee2223dae1f5dcee40550fa15d27ca590
```

Third-party shader license notices are provided in `shaders/deepjsd/`.

### Numerical validation

The Vulkan implementation was evaluated on all 3,000 image
pairs of the TID2013 dataset against the CPU reference
implementation. All evaluated pairs satisfied the numerical
acceptance criterion.

The rank correlation coefficients reported in the DeepJSD
publication were reproduced to four decimal places:

| Criterion | Result |
| --- | --- |
| Evaluated image pairs | 3,000 |
| Numerical acceptance | 3,000/3,000 |
| SRCC | 0.8790 |
| KRCC | 0.6973 |
| Published PLCC reproduction | Not established |

The reported PLCC value was not reproduced under the selected
nonlinear calibration protocol. This is distinct from numerical
agreement between the CPU reference and Vulkan implementation.

Runtime execution records showed 121 compute dispatches per
evaluation, no CPU metric fallback and no intermediate tensor
readback. Only the final 8-byte result was read back to the host.

An independent delivery build also reproduced the previously
validated CPU reference score for TID2013 case tid_r13_d01_s3
with bitwise equality at FP32 precision.

### Integration and legacy compatibility

Standalone and combined builds were verified on Windows
using MSVC and Vulkan SDK 1.4.363.0.

A regression smoke test was performed on the existing six
IQM metrics using identical benchmark inputs and Intel Arc
Pro Graphics. The comparison used upstream commit
bef5c58deff043a63530482f1a1eba2100104c58 with local Windows
compatibility adjustments required to build the baseline.

| Metric | Baseline and delivery result |
| --- | --- |
| PSNR | 26.5499 dB |
| SSIM | 0.693993 |
| FLIP | 0.124449 |
| FSIM | Non-finite result; two storage-buffer alignment errors |
| LPIPS | 0.428357; four storage-buffer alignment errors |
| SVD | 2.14576; one descriptor-pool validation warning |

The observed legacy issues were reproduced in the baseline.
No new regression was observed in this smoke test. These
results do not constitute exhaustive validation of the
existing metrics.

Linux execution has not been verified.
