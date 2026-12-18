# Lab 09 · Assign multiple tiles to a resident CTA

Compare the new persistent row with Lab 08's swizzled TMA row at
8192³. Both use a 128×256×64 tile, four A/B stages, two consumer
warpgroups, and `group_m=8`.

```bash
python hopper_tutorial/lesson_09_persistent_scheduling/lesson_9.py
```

## Follow the persistent schedule

The persistent grid uses the smaller of the visible SM count and
output tile count. Each CTA starts at its block ID and advances by
the grid size. Both schedules support native (`group_m=1`) or grouped
traversal and all three Lab 08 epilogues.

Trace two tiles in one CTA. Each tile starts a fresh accumulator and
A/B pipeline. The warps synchronize after the epilogue. A TMA store
must finish before the next tile refills B.

## Profile evidence

An earlier 8192³ full-H200 capture held direct stores fixed. Persistence
cut the grid from 2,048 to 132 CTAs. Median times were 1.706 ms and
1.677 ms, with overlapping ranges.

[Kernel source](kernel_persistent_scheduling.py)
