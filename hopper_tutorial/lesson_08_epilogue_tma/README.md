# Lab 08 · TMA epilogue

The cumulative runner adds a swizzled TMA epilogue to Lab 07's
grouped direct-store case.

```bash
python hopper_tutorial/lesson_08_epilogue_tma/lesson_8.py
```

Use `--epilogue direct`, `--epilogue tma`, or `--epilogue tma_swizzle`
to compare one output path with `torch.mm` at 8192³. All three use a
128×256×64 tile, four A/B stages, two consumer warpgroups, and
`group_m=8`. The 64×32×1 grid uses 288 threads per block.

| Epilogue | Output path |
|---|---|
| `direct` | Store directly from registers to global memory. |
| `tma` | Write to a row-major shared-memory tile with `stmatrix`, then issue a TMA store and wait for it to finish. |
| `tma_swizzle` | Use the same instructions and waits with a swizzled shared-memory layout for the `stmatrix` destination and TMA source. Labs 10 and 12 build on this output path. |

Both TMA paths stage row-major 16-bit output in the B allocation
after consumers finish reading it. The allocation must fit the C tile.
The swizzled path gives `stmatrix` and TMA the same address mapping.
Use `--trace` to profile the verified launches.

```bash
for variant in tma tma_swizzle; do
    ncu --nvtx --nvtx-include 'regex:.*TMA epilogue.*/' --launch-count 1 \
        --clock-control none --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
        python hopper_tutorial/lesson_08_epilogue_tma/lesson_8.py --epilogue "$variant" --trace
done
```

[Kernel source](kernel_epilogue_tma.py) · [Direct-store reference measurement](../../README.md#reference-workload)

## Profile evidence

Nsight Compute on a full H200 at 8192³, holding the mainloop fixed.

| Epilogue | Thread global-store sectors | TMA output | Shared-store bank conflicts | Shared-store wavefronts | Median time |
|---|---:|---:|---:|---:|---:|
| Direct | 8,388,608 | 0 MiB | 0 | 0 | 1.707 ms |
| Plain TMA | 0 | 128 MiB | 7,340,032 | 8,388,608 | 1.658 ms |
| Swizzled TMA | 0 | 128 MiB | 0 | 1,048,576 | 1.642 ms |

The swizzle removed shared-store bank conflicts and cut shared-store
wavefronts 8×.
