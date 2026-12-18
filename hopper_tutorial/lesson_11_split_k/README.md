# Lab 11 · Split the K dimension to expose more CTAs

```bash
python hopper_tutorial/lesson_11_split_k/lesson_11.py
```

Compare 1, 2, 4, and 8 splits at 2048³ and 128×1024×8192. Lab 11
uses a 128×256×64 tile, four A/B stages, two consumer warpgroups,
`group_m=8`, and direct stores. Lab 10's persistent reference uses
three stages and overlapping TMA stores.

Multiple splits assign each grid plane an equal range of whole K
tiles. K must be divisible by `tile_depth × split_k`. Each plane
writes FP32 partials, then a second kernel reduces them into FP16.
The benchmark times both launches. `--trace` puts both in one NVTX
range. One split writes FP16 directly.

Trace `split_index` and `first_k_tile`. Eight splits grow the skinny
GEMM grid from 4 to 32 CTAs, while 2048³ starts at 128 CTAs. Weigh
the larger grid against the `4 × split_k × M × N` byte partial buffer.

[Partial output slice](kernel_split_k.py#L280) · [K range and offset](kernel_split_k.py#L419) · [CuTe DSL reduction](kernel_split_k.py#L565)
