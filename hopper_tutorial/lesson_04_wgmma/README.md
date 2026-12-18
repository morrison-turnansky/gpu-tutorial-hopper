# Lab 04 · Warpgroup MMA

C1 keeps Lab 03's 128×128×64 tile, TMA loads, and direct stores.
Two 128-thread warpgroups feed WGMMA from a single shared-memory stage,
replacing the explicit `ldmatrix` loads. Follow the TMA wait before
reading the stage and the WGMMA wait before refilling it. The runner
adds C1 at 8192³. [Kernel source](kernel_wgmma.py)

```bash
python hopper_tutorial/lesson_04_wgmma/lesson_4.py
```

## The warpgroup MMA instruction

With FP16 inputs and FP32 accumulation, C1 uses a 64-row instruction
whose width defaults to the 128-column CTA tile. [CuTe helper](kernel_wgmma.py#L152) · [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma)

```ptx
wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16
```

Two warpgroups along M and four instruction steps along K cover
one CTA tile. Pass `mma_instruction_columns=WgmmaInstructionWidth.N64`
to `make_tma_warpgroup_gemm_settings` for `m64n64k16`. Explicit widths
must divide the CTA tile width. Lab 12 tunes this setting.
