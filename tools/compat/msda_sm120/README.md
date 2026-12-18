# Standalone FP32 MSDA on CUDA 12.8 / SM120

This opt-in example builds the existing multi-scale deformable attention
(MSDA) device kernels as a native cubin for compute capability 12.0. It uses
the upstream FP32 kernel templates, including the shared-memory backward
specialization for 32 channels per head. The eager PyTorch boundary accepts
mixed FP32/BF16/FP16 inputs; it uses contiguous FP32 compute and accumulation
internally and returns the value dtype. Autograd propagates first derivatives
to value, sampling locations, and attention weights. FP32 and BF16 are
covered by the supplied fixtures; FP16, double backward, CUDA graph capture
and Torch compilation are not qualified here.

This example does not change the packaged operator, build flags, device
dispatcher, defaults or the public MMCV API. Use the
[ordinary MMCV build instructions](../../../docs/en/get_started/build.md)
for general installation and other devices. The standalone variant requires
Linux, Torch 2.7.1+cu128 with C++11 ABI, CUDA Toolkit/NVRTC 12.8 and its
matched builtins, a compatible driver, and an SM120 device for CUDA
execution. Other architectures and toolchain versions were not tested.
An unsupported or missing explicit CUDA backend is an error, not a
silent fallback. Nothing automatically compiles when imported.

From the repository root:

```sh
python tools/compat/msda_sm120/build_cubin.py --check-source
python tools/compat/msda_sm120/reproduce.py --device cpu

# CPU-only offline compiler step (Linux with NVRTC installed).
build_dir="$(mktemp -d)"
CUDA_VISIBLE_DEVICES="" python tools/compat/msda_sm120/build_cubin.py \
  --nvrtc-lib /path/to/libnvrtc.so.12 --out-dir "$build_dir"

# Optional CUDA checks after the offline build. Use a trusted build directory.
python tools/compat/msda_sm120/reproduce.py --device cuda --build-dir "$build_dir"
python tools/compat/msda_sm120/benchmark.py --build-dir "$build_dir"
```

The builder verifies the source hashes, writes a cubin, leaf symbol names,
compiler/library digests and flags, and does not import PyTorch or load the
CUDA driver. The CUDA path requires the exact cubin that matches the
manifest in the locally built trusted directory. No CUDA library or
prebuilt binary is included. The CPU script compares against an independent
four-neighbor bilinear sum. The CUDA mode compares the output and all three
first derivatives with a PyTorch FP32 bilinear reference under explicit
numeric tolerances. Cases include asymmetric four- and five-level layouts,
noncontiguous inputs, mixed precision, boundary coordinates, and a CUDA
side-stream case. It is not a bit-for-bit equivalence claim.

For explicit integration, pass the feature maps' actual ordered `(height,
width)` sizes to `layout()`, and pass those two returned device metadata
tensors and a `CUDAKernel(build_dir)` instance to `apply()`. Keep metadata
read-only, and honor PyTorch's normal producer/current-stream ordering for
inputs. Finite inputs are required. Layout caching keys on the complete
ordered dimensions and exact device, not total length alone. Shape checks do
not copy metadata back to the CPU. The example is not a change to the
training recipe or an automatic replacement for any detector.

## Attribution

The Apache-2.0 kernel and its attribution comments remain in the existing
[upstream device header](../../../mmcv/ops/csrc/common/cuda/ms_deform_attn_cuda_kernel.cuh).
The builder uses that header unchanged and extracts just its required CUDA
loop macro from the adjacent OpenMMLab helper. See the repository
[LICENSE](../../../LICENSE). NVIDIA driver and NVRTC are separately installed
dependencies and are not redistributed here.
