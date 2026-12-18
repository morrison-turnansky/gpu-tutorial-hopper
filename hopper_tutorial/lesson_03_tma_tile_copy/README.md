# Lab 03 · TMA operand loads

B5 replaces B2's operand copies with TMA, swizzled shared-memory
layouts, and a transaction wait. Both use a 128×128×64 CTA tile,
four warps along M, `ldmatrix`, FP16 `m16n8k16` warp MMA, and direct
stores. The 8192³ runner adds B5. [Lab 02's warp MMA](../lesson_02_warp_mma/README.md#the-warp-mma-instruction)

## Run

```bash
python hopper_tutorial/lesson_03_tma_tile_copy/lesson_3.py
```

## Explore a TMA tile copy

The host builds a TMA descriptor and coordinate tensor.
`tma_partition` pairs global coordinates with the shared destination.
Lane zero initializes a barrier and expects `16 × 32 × 4 = 2048`
bytes. CuTe elects the issuing lane for `cute.copy`. The warp waits for
phase zero before reading shared memory, and PyTorch checks the copy
exactly.

```bash
python hopper_tutorial/lesson_03_tma_tile_copy/tma_copy.py --rows 48 --cols 64
compute-sanitizer --tool memcheck --error-exitcode 1 python hopper_tutorial/lesson_03_tma_tile_copy/tma_copy.py --profile
```

Try reusing the slot for two aligned tiles. Finish reading the first
tile before overwriting it and wait on the next barrier phase.

## Profile the copy

```bash
ncu --clock-control none --kernel-name 'regex:tma_copy_kernel' --launch-count 1 \
    --section LaunchStats --section Occupancy \
    python hopper_tutorial/lesson_03_tma_tile_copy/tma_copy.py --profile --rows 1024 --cols 1024
```

Expect a 64×32 grid and a 2048-byte tile payload. Account for the
barrier and alignment in the reported shared allocation. In B5, trace
both operands from the TMA descriptors to the wait before `ldmatrix`.
[Kernel source](kernel_tma_tile_copy.py)

## Profile evidence

Nsight Compute on a full H200 at 8192³, with the same tile size, warp MMA,
and direct output stores in both runs.

| Kernel | Thread global-load sectors | TMA operand traffic | LSU instructions | Registers/thread | Median time |
|---|---:|---:|---:|---:|---:|
| B2 · BK=64 | 536.871 million | 0 GiB | 219.169 million | 254 | 4.502 ms |
| B5 · BK=64 | 0 | 16 GiB | 87.605 million | 253 | 4.033 ms |

TMA moves the same 16 GiB with 60% fewer LSU instructions.

## References

- [NVIDIA Hopper Tuning Guide and TMA](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)
- [NVIDIA CuTe DSL TMA tutorial for Blackwell, with a standalone copy example](https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_tma)
- [Colfax TMA tutorial for Hopper](https://research.colfax-intl.com/tutorial-hopper-tma/)
