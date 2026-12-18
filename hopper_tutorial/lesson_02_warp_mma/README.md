# Lab 02 · Warp-level Tensor Cores

B1 keeps Lab 01's cooperative scalar copies and adds `ldmatrix` and
warp MMA. B2 vectorizes the copies in groups of four elements. Both
use a 128×128×64 CTA tile, four warps along M, padded shared memory,
and direct FP16 stores after FP32 accumulation.

The 8192³ runner adds B2. To study B1, pass `vectorized_copy=False`
and `warp_layout_mn=(4, 1)` to `make_warp_gemm_settings`.

```bash
python hopper_tutorial/lesson_02_warp_mma/lesson_2.py
```

## The warp MMA instruction

By default, `WarpMmaInstruction.M16N8K16` selects the FP16 MMA with
FP32 accumulation. [CuTe launcher](kernel_warp_mma.py#L84) · [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
```

One warp updates a 16×8 output fragment across 16 K elements.
`row.col` describes the logical A and `B.T` layouts, with B stored as
N×K. Pass `mma_instruction_shape=WarpMmaInstruction.M16N8K8` to
try eight K elements per instruction. [CuTe DSL warp MMA guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/wmma_programming.html)

## Trace the copies

Trace both copy branches to the CTA barrier before `ldmatrix`.
[Lab 01 tile setup](../lesson_01_shared_memory/kernel_shared_memory.py#L62) · [Lab 02 tile setup](kernel_warp_mma.py#L192)

On a full H200, A2, B1, and B2 took 52.530, 21.762, and 4.501 ms.
B1 and B2 fetched the same number of global-load sectors. With B2,
long-scoreboard stalls fell from 78.14% to 24.93% and tensor-pipe
activity rose from 9.76% to 49.22%.
