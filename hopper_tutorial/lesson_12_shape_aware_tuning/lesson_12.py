"""Tune the GEMMs from Labs 10–11 at each course shape."""

from collections.abc import Callable
from functools import partial

import torch
from typing_extensions import Unpack

from hopper_tutorial.lesson_12_shape_aware_tuning.grid_search import (
    run_grid_search,
)

# Shared input generation, correctness checks, and timing.
# Combined CuTe DSL kernel for the final sweep.
from hopper_tutorial.lesson_12_shape_aware_tuning.kernel_shape_aware_tuning import (
    GemmConfiguration,
    GemmOverrides,
    compile_local,
    compile_split_k,
)
from hopper_tutorial.utils.benchmark import (
    COURSE_SIZE,
    SKINNY,
    SQUARES,
    BenchmarkCase,
    benchmark,
    benchmark_parser,
    compile_persistent_overlap,
    compile_swizzled_core,
    lesson_label,
    setup_device,
)

CORE: GemmConfiguration = dict(cta_tiler=(128, 256, 64), stages=4, group_m=8)


def compile_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    split_k: int = 1,
    **settings: Unpack[GemmOverrides],
) -> Callable[[], object]:
    """Compile GEMM and bind its arguments for repeated launches.

    Args:
        a: Left operand with shape (M, K).
        b: Right operand with shape (N, K), before transposition.
        out: Output buffer written by the launch.
        split_k: Number of disjoint K slices assigned to CTAs.
        **settings: Overrides for the default GEMM configuration.

    Returns:
        A callable with the tensor arguments already bound.
    """
    configuration: GemmConfiguration = CORE | settings
    if split_k > 1:
        return compile_split_k(a, b, out, split_k, **configuration)
    return compile_local(a, b, out, **configuration)


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    parser = benchmark_parser(__doc__)
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument(
        "--compare-persistent",
        action="store_true",
        help="interleave torch.mm, Lab 08's swizzled TMA epilogue, and persistent TMA at 8192³",
    )
    comparisons.add_argument(
        "--compare-local",
        action="store_true",
        help="run the controlled sweep of Lab 12's combined kernel",
    )
    args = parser.parse_args()
    sm_count = setup_device(parser)
    if not (args.compare_persistent or args.compare_local):
        run_grid_search(sm_count, trace=args.trace)
        return

    persistent_overlap = partial(
        compile_persistent_overlap, resident_ctas=sm_count
    )
    torch_label = lesson_label(__file__, "torch.mm")
    fixed_case = (
        "lesson_08_epilogue_tma (swizzled TMA epilogue)",
        compile_swizzled_core,
    )
    persistent_case = (
        "lesson_10_tma_store_overlap (persistent TMA, overlap store)",
        persistent_overlap,
    )
    if args.compare_persistent:
        benchmark(
            (COURSE_SIZE,) * 3,
            [fixed_case, persistent_case],
            trace=args.trace,
            compile_gemm=compile_gemm,
            torch_label=torch_label,
            interleaved=True,
        )
        return

    for shape in (*SQUARES, SKINNY):
        cases: list[BenchmarkCase] = [
            ("native traversal", {"group_m": 1}),
            ("128×128×64, 4 stages", {"cta_tiler": (128, 128, 64)}),
            ("64×128×64, 3 stages", {"cta_tiler": (64, 128, 64), "stages": 3}),
            ("128×256×64, 3 stages", {"stages": 3}),
        ]
        if shape == (COURSE_SIZE,) * 3:
            native_three_stages = {"group_m": 1, "stages": 3}
            block_size_control = native_three_stages | {
                "cta_tiler": (128, 128, 64)
            }
            cases.extend(
                [
                    ("128×256×64, 3 stages, native", native_three_stages),
                    (
                        "128×128×64, 3 stages, 160 threads",
                        block_size_control | {"num_mma_warp_groups": 1},
                    ),
                    (
                        "128×128×64, 3 stages, 288 threads",
                        block_size_control | {"num_mma_warp_groups": 2},
                    ),
                ]
            )
        if shape in (SQUARES[0], SKINNY):
            cases.extend(
                (f"Split-K {split}", {"split_k": split}) for split in (2, 4, 8)
            )
        if shape == SKINNY:
            cases.append(
                (
                    "64×128×64, Split-K 4",
                    {"cta_tiler": (64, 128, 64), "stages": 3, "split_k": 4},
                )
            )
        benchmark(
            shape,
            [
                fixed_case,
                *((lesson_label(__file__, name), case) for name, case in cases),
                persistent_case,
            ],
            trace=args.trace,
            compile_gemm=compile_gemm,
            torch_label=torch_label,
            interleaved=True,
        )


if __name__ == "__main__":
    main()
