# Lab 10 · Overlap the TMA store with the next tile

Lab 10 gives C dedicated shared memory so TMA can store one output
tile while the CTA computes the next.

```bash
python hopper_tutorial/lesson_10_tma_store_overlap/lesson_10.py
```

The 8192³ runner adds an overlapping store on a 128×256×64 tile with
three A/B stages, two consumer warpgroups, and grouped traversal. Lab 09
uses four stages and stages C in B. Lab 11 uses Lab 10's row as its
persistent reference.

## Follow the store across two tiles

Compare `tma_store="sync"` with `tma_store="overlap"` at the same
positive `resident_ctas` and tile settings. Both keep ring state across
tiles and use a dedicated 64 KiB swizzled C tile.

- `sync` waits with `cp_async_bulk_wait_group(0, read=False)` after every store.
- `overlap` starts the next tile after committing the store. It uses
  `read=True` before writing C, then a consumer barrier before either
  warpgroup overwrites the buffer. A full wait drains the last store.

Trace when WGMMA finishes, when TMA reads C, and when C can be reused.
Use Lab 12's grid search with `--trace` to capture both modes.
[Kernel source](kernel_tma_store_overlap.py) · [Lab 12 sweep](../lesson_12_shape_aware_tuning/lesson_12.py)

## Profile evidence

Nsight Compute on a full H200 at 8192³. Both persistent TMA variants use
209 KiB of shared memory per CTA and write 128 MiB through TMA.

| Persistent TMA variant | Full store waits executed | Read waits executed | Median time |
|---|---:|---:|---:|
| Wait per tile | 2,048 | 0 | 1.622 ms |
| Overlap store | 132 | 2,048 | 1.622 ms |

The full-H200 Nsight Compute medians matched despite the change in
wait placement. An interleaved Nsight Systems capture measured
1.630 ms sync and 1.604 ms overlap. On the 128×1024×8192 case with
this tile and grid cap, four CTAs each handled one tile. Both variants
took about 101 µs in Nsight Compute.
