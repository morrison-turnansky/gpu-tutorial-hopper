# Lab 12 · Evaluate tradeoffs and tune by shape

```bash
python hopper_tutorial/lesson_12_shape_aware_tuning/lesson_12.py
```

The grid search tunes Labs 10 and 11 at 2048³, 4096³, 8192³,
and 128×1024×8192. It varies tile geometry, A/B stages, consumer
warpgroups, traversal, and persistence or split count. With few output
tiles it may try up to 16 splits. The search filters by
shape and shared memory, tries WGMMA widths 128 and 256 where they
divide the tile, and uses 64 on 64-column tiles. Each grid includes
direct-store cases. The runner validates candidates, then reports
each lab's winner against `torch.mm`. [Grid search](grid_search.py)

## Timing method

After five warmup rounds, CUDA events time each candidate in 37
seeded, shuffled rounds. A 256 MiB buffer clear precedes each
measurement, and Split-K timing includes reduction. Add `--trace`
to mark timed launches with NVTX.

Use `--compare-persistent` for `torch.mm`, Lab 08 swizzled TMA, and
Lab 10 overlapping TMA at 8192³. Set the GPU shown by
`nsys profile --gpu-metrics-devices=help` and inspect **GPC Clock Frequency**.

```bash
trace_dir="$(mktemp -d /tmp/hopper-persistent.XXXXXX)"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --gpu-metrics-devices=0 --gpu-metrics-set=gh100 \
    -o "$trace_dir/persistent" \
    python hopper_tutorial/lesson_12_shape_aware_tuning/lesson_12.py --compare-persistent --trace
nsys stats --report nvtx_kern_sum "$trace_dir/persistent.nsys-rep"
```

On a full H200, the focused trace measured 1,640, 1,633, and 1,595 µs
respectively. Median GPU clocks ranged from 1,342 to 1,347 MHz.

## Inspect the controlled sweep

`--compare-local` tests direct-store variants alongside the three
reference cases at all four shapes. It adds Split-K at 2048³ and
128×1024×8192. At 8192³, compare native and grouped traversal at
128×256×64 with three stages, then compare 160 and 288 threads at
128×128×64 with three stages and native traversal.

[Course kernel source](kernel_shape_aware_tuning.py) · [Benchmark setup](../utils/benchmark.py)
