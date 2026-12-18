# Lab 06 · Tune the CTA tile and A/B stages

The runner adds a 128×256×64 tile with four A/B stages, two consumer
warpgroups, native traversal, and direct stores. Compared with Lab 05's
default, it changes both tile width and stage depth.

```bash
python hopper_tutorial/lesson_06_tile_and_stage_tuning/lesson_6.py
```

## Profile evidence

These matched Nsight Compute captures isolate each setting on a full
H200 at 8192³. They use BK=64, native traversal, and direct stores.
For FP16, each A/B stage takes `2 × BK × (BM + BN)` bytes before
padding. Lab 12's `--compare-local` also compares consumer counts.

| Matched change | Before → after | What changed |
|---|---|---|
| Tile height, 64×128 → 128×128 at 160 threads | 2.605 → 1.846 ms | DRAM reads fell from 6.78 to 4.44 GiB as the CTA count halved. |
| Consumer warpgroups, 1 → 2 at 128×128 | 1.846 → 1.879 ms | Registers/thread fell from 154 to 90 and occupancy rose from 15.39% to 27.70%. The timing ranges overlapped. |
| Tile width, 128×128 → 128×256 at 288 threads | 1.879 → 1.732 ms | At three stages, DRAM reads fell from 4.77 to 2.18 GiB. |
| A/B stages, 2 → 3 → 4 at 128×256 | 2.085 → 1.732 → 1.687 ms | Tensor-pipe activity rose from 72.19% to 88.70% to 89.18%. |

The third stage lifts tensor activity with roughly unchanged traffic
and occupancy. The fourth adds 48 KiB per CTA for a smaller gain.
[Kernel settings](kernel_tile_and_stage_tuning.py#L49) · [Shared layouts](kernel_tile_and_stage_tuning.py#L138)
