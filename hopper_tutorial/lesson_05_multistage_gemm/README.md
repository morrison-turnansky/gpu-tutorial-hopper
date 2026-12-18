# Lab 05 · Overlap TMA loads with WGMMA

At 8192³, C2 adds a TMA producer warp and three A/B stages to Lab 04's
128×128×64 tile, two consumer warpgroups, and direct stores. The CTA
grows from 256 to 288 threads.

Follow the ring through five K tiles. The producer acquires a slot and
issues both TMA loads. Consumers wait for the loads and release the slot
after WGMMA finishes reading it. Each wrap toggles the phase. One slot
serializes reuse, while three allow read-ahead. Each slot costs 32 KiB
on the benchmark tile and 24 KiB on the smaller profiling tile, before
barriers and padding. [Pipeline initialization](kernel_multistage_gemm.py#L345)

## Run

```bash
python hopper_tutorial/lesson_05_multistage_gemm/lesson_5.py
```

To time one and three stages on the same tile, run

```bash
python -c 'from hopper_tutorial.lesson_05_multistage_gemm.lesson_5 import main; main(stage_counts=(1, 3))'
```

## Profile

```bash
ncu --clock-control none --nvtx \
    --nvtx-include 'course_gemm/' --section LaunchStats --section Occupancy \
    --section SchedulerStats python -c 'from hopper_tutorial.lesson_05_multistage_gemm.lesson_5 import main; main(profile=True)'
```

The NVTX ranges select verified one- and three-stage launches on
the 64×128×64 tile with 160 threads. Compare registers, shared memory,
and active and eligible warps.

## Profile evidence

Earlier full-H200 Nsight Compute capture at 8192³ on the smaller tile,
before the current pipeline initialization and compile-time WGMMA loop.

| A/B stages | Dynamic shared memory/CTA | Achieved occupancy | Eligible warps/scheduler | DRAM reads | Median time |
|---|---:|---:|---:|---:|---:|
| 1 | 25 KiB | 30.06% | 0.11 | 2.15 GiB | 2.407 ms |
| 3 | 73 KiB | 23.19% | 0.17 | 6.96 GiB | 2.593 ms |

Three stages improved warp eligibility but reduced the residency limit
from four to three CTAs per SM. Measured DRAM traffic rose and tensor
activity fell. Lab 06 revisits stage depth on a wider tile.

## References

- [NVIDIA Hopper WGMMA with cp.async](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_sm90.cu)
- [NVIDIA Hopper WGMMA with a multistage TMA pipeline](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)
- [Colfax pipelined GEMM and warp specialization](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/)
- [PTX WGMMA register fence, commit and wait](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-fence)
