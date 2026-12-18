"""Compare native and grouped traversal with the same GEMM tile."""

from functools import partial

from hopper_tutorial.lesson_06_tile_and_stage_tuning import lesson_6
from hopper_tutorial.lesson_07_output_tile_traversal.kernel_output_tile_traversal import (
    compile_gemm,
)
from hopper_tutorial.utils.benchmark import (
    COURSE_SHAPE,
    LessonCase,
    benchmark,
    lesson_cases,
    setup,
)


def comparison_cases() -> list[LessonCase]:
    """Add grouped traversal to Lab 06's tuned tile."""
    compile_tuned_tile = partial(
        compile_gemm, cta_tiler=(128, 256, 64), stages=4, num_mma_warp_groups=2
    )
    return lesson_6.comparison_cases() + lesson_cases(
        __file__,
        [
            ("grouped traversal (8)", partial(compile_tuned_tile, group_m=8)),
        ],
    )


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    trace, _ = setup(__doc__)
    benchmark(COURSE_SHAPE, comparison_cases(), trace=trace)


if __name__ == "__main__":
    main()
