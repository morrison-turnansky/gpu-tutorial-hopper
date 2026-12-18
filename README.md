# Hopper GEMM course labs

Thirteen labs take you from profiling a scalar GEMM to building and tuning
an FP16 GEMM for NVIDIA Hopper in CuTe DSL.

## Installation

From the project directory, use Python 3.10+ with CUDA-enabled PyTorch
and Triton in the same environment.

```bash
python -m pip install -e .
```

Check that Python sees a Hopper GPU (compute capability 9.0). WGMMA
uses the `sm_90a` target.

```bash
python -c 'import cutlass, torch, triton; print(cutlass.__version__, torch.__version__, triton.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
```

The profiling exercises use Nsight Systems, Nsight Compute, and Compute
Sanitizer. The examples use CUDA 13.0 tools.

## Summary

| Lesson | What you’ll do |
|---|---|
| [00 · Profiling](hopper_tutorial/lesson_00_profiling/) | Capture a tiled copy and profile the scalar GEMM baseline. |
| [01 · Shared memory](hopper_tutorial/lesson_01_shared_memory/) | Reuse operand tiles across scalar threads and guard partial copy tiles. |
| [02 · Warp-level Tensor Cores](hopper_tutorial/lesson_02_warp_mma/) | Feed warp MMA with `ldmatrix` and vectorize operand copies. |
| [03 · TMA operand loads](hopper_tutorial/lesson_03_tma_tile_copy/) | Load operands with TMA and wait on a transaction barrier. |
| [04 · Warpgroup MMA](hopper_tutorial/lesson_04_wgmma/) | Feed WGMMA from a single shared-memory stage. |
| [05 · Overlap loads with compute](hopper_tutorial/lesson_05_multistage_gemm/) | Pipeline TMA loads and WGMMA with multiple A/B stages. |
| [06 · CTA tiles and A/B stages](hopper_tutorial/lesson_06_tile_and_stage_tuning/) | Tune tile geometry, stage depth, and consumer warpgroup count. |
| [07 · Output-tile traversal](hopper_tutorial/lesson_07_output_tile_traversal/) | Group output tiles to improve L2 reuse. |
| [08 · TMA epilogue](hopper_tutorial/lesson_08_epilogue_tma/) | Compare direct, plain TMA, and swizzled TMA stores. |
| [09 · Persistent scheduling](hopper_tutorial/lesson_09_persistent_scheduling/) | Assign several output tiles to a resident CTA. |
| [10 · TMA store overlap](hopper_tutorial/lesson_10_tma_store_overlap/) | Overlap a persistent CTA's output store with its next tile. |
| [11 · Split-K](hopper_tutorial/lesson_11_split_k/) | Trade additional reduction work for more CTAs. |
| [12 · Tune by shape](hopper_tutorial/lesson_12_shape_aware_tuning/) | Find the fastest configuration from Labs 10 and 11 for each shape and compare it with `torch.mm`. |

Benchmarks verify FP16 outputs against a PyTorch reference before
timing. GEMMs use seeded FP16 inputs and FP32 accumulation. Labs 00–10
share the 8192³ workload. Lab 11 runs at 2048³ and 128×1024×8192.
Lab 12 tunes all four shapes in [Results](#results).

## Running the labs

Run each lab from the project directory. For example, Lab 02 times A1
scalar GEMM, A2 shared-memory tiling, and B2 vectorized warp MMA.

```bash
python hopper_tutorial/lesson_02_warp_mma/lesson_2.py
```

Cumulative benchmarks add one case per lab through Lab 10. Labs 00–11
use Triton's CUDA-event-based `do_bench` and report median latency in
microseconds. Lab 08's `--epilogue` compares one store path with cuBLAS
via `torch.mm`.

With the development dependencies installed, run
`python -m pytest tests/test_correctness.py` on Hopper. Add `-k lesson_11`
for the Split-K checks.

Labs 06–12 accept `--trace` for NVTX ranges. Labs 06–11 emit profiling
launches. Lab 12 labels its interleaved timing rounds.

```bash
trace_dir="$(mktemp -d /tmp/hopper-lab12.XXXXXX)"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    -o "$trace_dir/lab12" \
    python hopper_tutorial/lesson_12_shape_aware_tuning/lesson_12.py --compare-persistent --trace
nsys stats --report nvtx_kern_sum "$trace_dir/lab12.nsys-rep"
```

Lab 11's benchmark times Split-K GEMM and reduction together. A trace
shows the two kernels separately.

## Results

Run the Lab 12 grid search that produced these results on an NVIDIA H200
with 132 visible SMs.

```bash
python hopper_tutorial/lesson_12_shape_aware_tuning/lesson_12.py
```

The baseline is **NVIDIA cuBLAS**, called through PyTorch's CUDA
`torch.mm` with a preallocated FP16 output. Lab 12 reports median
latencies from 37 interleaved rounds. The benchmark measures GPU-stream
elapsed time with CUDA events and excludes Python wall-clock timing.
Any launch gaps between the events count toward latency.
Relative throughput is cuBLAS latency divided by candidate latency.
[CUDA event timing](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)

| M × N × K | cuBLAS via `torch.mm` (µs) | Lab 10 median (µs) | Lab 10 % of cuBLAS | Lab 11 median (µs) | Lab 11 % of cuBLAS |
|---|---:|---:|---:|---:|---:|
| 2048 × 2048 × 2048 | 29.31 | **29.06** | 100.88% | 34.21 | 85.69% |
| 4096 × 4096 × 4096 | 191.87 | **189.82** | 101.08% | 213.66 | 89.80% |
| 8192 × 8192 × 8192 | 1641.66 | **1564.74** | 104.92% | 1673.22 | 98.11% |
| 128 × 1024 × 8192 | 16.32 | 36.22 | 45.05% | **16.83** | 96.96% |

### Fastest configurations by lab

All Lab 10 winners use `tma_store="overlap"`. A Lab 11 configuration
with one K split runs a single GEMM without a separate reduction.

| M × N × K | Lab | CTA tile | WGMMA width | A/B stages | Consumer warpgroups | `group_m` | Lab-specific setting |
|---|---:|---|---:|---:|---:|---:|---|
| 2048 × 2048 × 2048 | 10 | 128 × 128 × 64 | 128 | 5 | 2 | 8 | `resident_ctas=132` |
| 2048 × 2048 × 2048 | 11 | 128 × 256 × 64 | 256 | 4 | 2 | 4 | `split_k=1` |
| 4096 × 4096 × 4096 | 10 | 128 × 256 × 64 | 256 | 3 | 2 | 8 | `resident_ctas=132` |
| 4096 × 4096 × 4096 | 11 | 128 × 256 × 64 | 256 | 4 | 2 | 8 | `split_k=1` |
| 8192 × 8192 × 8192 | 10 | 128 × 256 × 64 | 256 | 3 | 2 | 8 | `resident_ctas=132` |
| 8192 × 8192 × 8192 | 11 | 128 × 256 × 64 | 256 | 3 | 2 | 8 | `split_k=1` |
| 128 × 1024 × 8192 | 10 | 64 × 128 × 128 | 128 | 3 | 1 | 8 | `resident_ctas=16` |
| 128 × 1024 × 8192 | 11 | 64 × 128 × 128 | 128 | 3 | 1 | 8 | `split_k=8` |

### Reference workload

In an earlier 8192³ capture on a 60-SM H200 MIG slice, Lab 08's direct
stores reached **95.9% of cuBLAS throughput** in Nsight Systems.

| FP16 GEMM | Median kernel time (µs) | TFLOP/s |
|---|---:|---:|
| Fixed course kernel | 2,779.78 | 395.54 |
| cuBLAS via `torch.mm` | 2,665.51 | 412.50 |

To reproduce the comparison, use the profiling commands above with
`hopper_tutorial/lesson_08_epilogue_tma/lesson_8.py --epilogue direct --trace`.

## Code layout

Each lab keeps the implementation in `kernel_*.py` and the runner in
`lesson_N.py`. The settings factories expose tile geometry and execution
options. [GEMM settings](hopper_tutorial/utils/gemm_settings.py) ·
[Benchmark harness](hopper_tutorial/utils/benchmark.py)

Trace lane offsets and partial-tile guards in Lab 01, then follow
`ldmatrix` and `cute.gemm` in Lab 02. [Lab 01 tiled copy](hopper_tutorial/lesson_01_shared_memory/tiled_copy.py) ·
[Lab 02 warp MMA](hopper_tutorial/lesson_02_warp_mma/kernel_warp_mma.py)

## Checking Python style and types

In the tutorial's Python environment, install the development dependencies
and run these commands from the project directory.

```bash
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
python -m mypy --follow-imports=silent hopper_tutorial tests
```

## References

- Luong, The Cong. *learn-cutedsl*. [GitHub repository](https://github.com/luongthecong123/learn-cutedsl).
- [NVIDIA CuTe DSL Quick Start](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html) · [CuTe Layouts](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html) · [CuTe predication](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0y_predication.html)
- [NVIDIA Warp-Level MMA Programming Guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/wmma_programming.html) · [Warpgroup MMA Programming Guide](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html)
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [Thread-block synchronization](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#thread-block-synchronization-functions) · [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) · [PTX Instruction Set Architecture](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
- [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
