"""Compare TMA operand loads with warp-level Tensor Cores with the earlier GEMMs."""

from functools import partial

from hopper_tutorial.lesson_02_warp_mma import lesson_2
from hopper_tutorial.lesson_03_tma_tile_copy.kernel_tma_tile_copy import (
    launch_tma_warp_gemm,
    make_tma_warp_gemm_settings,
)
from hopper_tutorial.utils.benchmark import (
    COURSE_SHAPE,
    LessonCase,
    benchmark,
    bind_cute,
    lesson_cases,
)


def comparison_cases() -> list[LessonCase]:
    """Append this lesson's kernel to the earlier benchmark cases."""
    return lesson_2.comparison_cases() + lesson_cases(
        __file__,
        [
            (
                "B5 TMA + warp-level Tensor Cores",
                partial(
                    bind_cute,
                    launch_tma_warp_gemm,
                    settings=make_tma_warp_gemm_settings(warp_layout_mn=(4, 1)),
                ),
            ),
        ],
    )


def main() -> None:
    """Verify and time the GEMM variants on the course workload."""
    benchmark(COURSE_SHAPE, comparison_cases(), trace=False)


if __name__ == "__main__":
    main()
