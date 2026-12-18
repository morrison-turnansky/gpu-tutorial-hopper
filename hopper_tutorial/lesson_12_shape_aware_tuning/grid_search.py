"""Tune the GEMMs from Labs 10–11 and report each lab's winner by shape."""

from dataclasses import dataclass, replace
from functools import partial
from itertools import product

import torch

from hopper_tutorial.lesson_10_tma_store_overlap import (
    kernel_tma_store_overlap as persistent,
)
from hopper_tutorial.lesson_11_split_k import kernel_split_k as split_k
from hopper_tutorial.utils.benchmark import (
    SKINNY,
    SQUARES,
    GemmCompiler,
    Shape,
    benchmark_parser,
    bind_cute,
    prepare_candidates,
    setup_device,
    time_interleaved,
)
from hopper_tutorial.utils.gemm_settings import (
    GemmSettings,
    WgmmaInstructionWidth,
)

# Tile M/N trades reuse for CTA count. K depth and stage count trade
# pipeline lookahead against shared memory. WGMMA atoms are 64 M rows tall.
# https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html
GEOMETRIES = (
    ((64, 64, 64), 3, 1),
    ((64, 128, 32), 4, 1),
    ((64, 128, 64), 2, 1),
    ((64, 128, 64), 3, 1),
    ((64, 128, 64), 4, 1),
    ((64, 128, 128), 3, 1),
    ((64, 256, 64), 3, 1),
    ((128, 64, 64), 3, 2),
    ((128, 128, 64), 3, 1),
    ((128, 128, 64), 3, 2),
    ((128, 128, 64), 5, 2),
    ((128, 256, 32), 4, 2),
    ((128, 256, 64), 2, 2),
    ((128, 256, 64), 3, 2),
    ((128, 256, 64), 4, 2),
)

WGMMA_WIDTH_SWEEP = (WgmmaInstructionWidth.N128, WgmmaInstructionWidth.N256)


@dataclass
class LabGrid:
    """A lab's GEMM compiler and the settings to benchmark with it."""

    name: str
    compiler: GemmCompiler
    tuning_fields: tuple[str, ...]
    settings: list[GemmSettings]


def _shared_bytes(settings: GemmSettings) -> int:
    """Estimate the labs' FP16 shared storage including barriers and padding."""
    pattern = settings.pipelined_warpgroup
    assert pattern is not None
    alignment = pattern.buffer_alignment_bytes
    # The barriers occupy one aligned region. Each staged operand starts at
    # its own alignment boundary, as does the optional TMA output tile.
    buffers = [
        16 * pattern.num_stages,
        2 * settings.tile_rows * settings.tile_depth * pattern.num_stages,
        2 * settings.tile_columns * settings.tile_depth * pattern.num_stages,
    ]
    if pattern.tma_store is not None:
        buffers.append(2 * settings.tile_rows * settings.tile_columns)
    return sum(
        ((size + alignment - 1) // alignment) * alignment for size in buffers
    )


def lab_grids(
    shape: Shape, sm_count: int, max_shared_bytes: int
) -> tuple[LabGrid, ...]:
    """Combine Hopper CTA geometries with the features each lab implements."""
    persistent_grid = LabGrid(
        "Lab 10 · TMA store overlap",
        partial(bind_cute, persistent.launch_hopper_gemm),
        ("resident_ctas", "tma_store"),
        [],
    )
    split_grid = LabGrid(
        "Lab 11 · Split-K", split_k.compile_with_settings, ("split_k",), []
    )
    defaults = split_k.make_hopper_gemm_settings()
    default_pattern = defaults.pipelined_warpgroup
    assert default_pattern is not None

    m, n, k = shape
    for tile, stages, warpgroups in GEOMETRIES:
        rows, columns, depth = tile
        if m % rows or n % columns or k % depth:
            continue
        output_tiles = (m // rows) * (n // columns)
        original_tile = tile == defaults.tile_shape_mnk
        traversal_groups: tuple[int, ...] = (default_pattern.group_m,)
        if (tile, stages, warpgroups) in (
            ((128, 128, 64), 3, 2),
            ((128, 256, 64), 4, 2),
        ):
            traversal_groups += tuple(
                group for group in (1, 4) if group < m // rows
            )

        for group_m in traversal_groups:
            base = split_k.make_hopper_gemm_settings(
                cta_tiler=tile,
                stages=stages,
                num_mma_warp_groups=warpgroups,
                group_m=group_m,
            )
            if _shared_bytes(base) > max_shared_bytes:
                continue
            pattern = base.pipelined_warpgroup
            assert pattern is not None

            # Compare a direct nonpersistent launch and persistent overlap at
            # each geometry. Use the default tile to sweep the other modes.
            original_traversal = group_m == default_pattern.group_m
            original_geometry = original_tile and original_traversal
            targets: tuple[int, ...] = (sm_count,)
            stores: tuple[str | None, ...] = ("overlap",)
            if original_geometry and stages in (3, 4):
                targets = (max(1, sm_count // 2), sm_count, 2 * sm_count)
                stores = ("sync", "overlap") if stages == 3 else (None,)
            resident_counts = sorted(
                {min(output_tiles, count) for count in targets}
            )
            persistent_grid.settings.append(base)
            for count, store in product(resident_counts, stores):
                variant = replace(pattern, resident_ctas=count, tma_store=store)
                settings = replace(base, pipelined_warpgroup=variant)
                if _shared_bytes(settings) <= max_shared_bytes:
                    persistent_grid.settings.append(settings)

            # Additional splits help fill the GPU when M/N supply few CTAs.
            # Retain the original split sweep on the default geometry, and
            # try 16 splits where the output is especially narrow.
            split_counts: tuple[int, ...] = (1,)
            very_few_tiles = output_tiles < max(1, sm_count // 2)
            if output_tiles < 2 * sm_count:
                split_counts = (1, 4)
            if very_few_tiles and original_traversal:
                split_counts = (1, 4, 8, 16)
            if original_geometry and stages == default_pattern.num_stages:
                split_counts = (
                    (1, 2, 4, 8, 16) if very_few_tiles else (1, 2, 4, 8)
                )
            for count in split_counts:
                if k % (depth * count) == 0:
                    variant = replace(pattern, split_k=count)
                    split_grid.settings.append(
                        replace(base, pipelined_warpgroup=variant)
                    )
    grids = (persistent_grid, split_grid)
    for grid in grids:
        expanded: list[GemmSettings] = []
        for settings in grid.settings:
            pattern = settings.pipelined_warpgroup
            assert pattern is not None
            widths = [
                width
                for width in WGMMA_WIDTH_SWEEP
                if settings.tile_columns % width == 0
            ]
            if not widths:
                expanded.append(settings)
                continue
            expanded.extend(
                replace(
                    settings,
                    pipelined_warpgroup=replace(
                        pattern, mma_instruction_columns=width
                    ),
                )
                for width in widths
            )
        grid.settings = expanded
    return grids


def _describe(settings: GemmSettings, tuning_fields: tuple[str, ...]) -> str:
    pattern = settings.pipelined_warpgroup
    assert pattern is not None
    tile = "×".join(map(str, settings.tile_shape_mnk))
    fields = [f"{field}={getattr(pattern, field)!r}" for field in tuning_fields]
    return ", ".join(
        (
            f"tile={tile}",
            f"mma_instruction_columns={settings.wgmma_instruction_columns}",
            f"stages={pattern.num_stages}",
            f"warp_groups={pattern.num_mma_warp_groups}",
            f"group_m={pattern.group_m}",
            *fields,
        )
    )


def search_shape(
    shape: Shape, sm_count: int, max_shared_bytes: int, *, trace: bool
) -> None:
    """Time each configuration and print the fastest one from each lab."""
    cases: list[tuple[str, GemmCompiler]] = []
    labels_by_lab: dict[str, dict[str, str]] = {}
    for grid in lab_grids(shape, sm_count, max_shared_bytes):
        labels: dict[str, str] = {}
        for settings in grid.settings:
            description = _describe(settings, grid.tuning_fields)
            label = f"{grid.name} ({description})"
            labels[label] = description
            cases.append((label, partial(grid.compiler, settings=settings)))
        labels_by_lab[grid.name] = labels

    baseline = "torch.mm"
    candidates = prepare_candidates(shape, cases, torch_label=baseline)
    timings = dict(time_interleaved(candidates, shape, trace=trace))
    torch_us = timings[baseline]
    winners = []
    for lab, labels in labels_by_lab.items():
        winner = min(labels, key=timings.__getitem__)
        winners.append((lab, timings[winner], labels[winner]))

    dimensions = "×".join(map(str, shape))
    lab_width = max(len(lab) for lab, _, _ in winners)
    print(f"\nM×N×K = {dimensions} | torch.mm = {torch_us:.2f} µs")
    print(
        f"{'Lab':<{lab_width}} | {'Median (µs)':>11} | "
        f"{'% of torch.mm':>13} | GEMM settings"
    )
    for lab, elapsed_us, description in winners:
        relative_perf = torch_us / elapsed_us
        print(
            f"{lab:<{lab_width}} | {elapsed_us:11.2f} | "
            f"{relative_perf:13.2%} | {description}"
        )

    best_lab, best_us, _ = min(winners, key=lambda winner: winner[1])
    print(
        f"Best lab: {best_lab} | {best_us:.2f} µs | "
        f"{torch_us / best_us:.2%} of torch.mm",
        flush=True,
    )


def run_grid_search(sm_count: int, *, trace: bool) -> None:
    """Tune each lab at the standard course shapes."""
    limits = torch.cuda.get_device_properties(torch.cuda.current_device())
    for shape in (*SQUARES, SKINNY):
        search_shape(
            shape, sm_count, limits.shared_memory_per_block_optin, trace=trace
        )


def main() -> None:
    """Run the grid search for the standard course shapes."""
    parser = benchmark_parser(__doc__)
    args = parser.parse_args()
    run_grid_search(setup_device(parser), trace=args.trace)


if __name__ == "__main__":
    main()
