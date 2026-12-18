# Lab 07 · Change the output-tile traversal

The runner adds grouped traversal (`group_m=8`). Compare it with
Lab 06's native row (`group_m=1`). Both use a 128×256×64 tile, four
A/B stages, two consumer warpgroups, and direct stores.

```bash
python hopper_tutorial/lesson_07_output_tile_traversal/lesson_7.py
```

Both launch a 64×32×1 grid with 288 threads per block at 8192³.
Native traversal visits every M row before advancing N. Grouped
traversal visits all N columns within each group of up to eight M
rows, bringing CTAs that share operand tiles closer in linear order.
Trace how a final group of two rows is mapped for ten M rows.
[Coordinate mapping](kernel_output_tile_traversal.py#L302)

Use `--trace` with the course profiling commands. [Profiling commands](../../README.md#running-the-labs)

## Profile evidence

Nsight Compute on a full H200 at 8192³, with the same tile, mainloop,
and epilogue.

| Traversal | L2 sector hit rate | DRAM reads | TMA operand traffic | Median time |
|---|---:|---:|---:|---:|
| Native | 66.30% | 2.19 GiB | 12 GiB | 1.679 ms |
| Groups of eight M tiles | 77.41% | 1.39 GiB | 12 GiB | 1.705 ms |

Grouping cut DRAM reads by 36% with overlapping timings on the full
H200. On a 60-SM H200 MIG slice, Nsight Systems measured 2.89 ms native
and 2.78 ms grouped.
