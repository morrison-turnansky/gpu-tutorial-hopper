# Lab 01 · Shared-memory tiling

A2 adds cooperative A/B copies to Lab 00's scalar GEMM. Both use a
128×128×64 CTA tile, 128 threads, and 128 outputs per thread. Find the
barriers after loading and before reusing shared memory. [Kernel source](kernel_shared_memory.py)

## Run

```bash
python hopper_tutorial/lesson_01_shared_memory/lesson_1.py
```

The runner verifies and times A1 and A2 on the same 8192³ inputs.

## Explore coalescing and predication with a copy

One 32-lane warp copies a 128-element tile. Striped layout maps
`(lane, value)` to `lane + 32 × value`. Blocked layout maps it to
`4 × lane + value`. Compare lane offsets for one scalar instruction.
An identity tensor supplies the global indices used to guard the tail.

```bash
python hopper_tutorial/lesson_01_shared_memory/tiled_copy.py --size 259 --mapping striped
python hopper_tutorial/lesson_01_shared_memory/tiled_copy.py --size 259 --mapping blocked
python hopper_tutorial/lesson_01_shared_memory/tiled_copy.py --size 1
```

Both mappings should copy exactly. Find the three valid offsets in
the final tile of the 259-element copy.

## Profile the copy

```bash
for mapping in striped blocked; do
    ncu --clock-control none --kernel-name 'regex:copy_kernel' --launch-count 1 \
        --section MemoryWorkloadAnalysis \
        python hopper_tutorial/lesson_01_shared_memory/tiled_copy.py --profile --size 1048579 --mapping "$mapping"
done
```

Compare generated load widths and global sectors per request.
On a full H200 at 8192³, A2 cut global-load sectors 40× and reduced
median time from 117.101 to 52.530 ms. Neither kernel recorded local
memory traffic.

## References

- [NVIDIA CuTe layout algebra](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)
- [NVIDIA CuTe predication with an identity tensor](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0y_predication.html)
- [Simon Boehm's CUDA GEMM worklog](https://siboehm.com/articles/22/CUDA-MMM)
