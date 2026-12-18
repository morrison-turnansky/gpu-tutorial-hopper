"""Compare single-stage TMA and warpgroup MMA with the earlier GEMMs."""

from functools import partial

from hopper_tutorial.lesson_03_tma_tile_copy import lesson_3
from hopper_tutorial.lesson_04_wgmma.kernel_wgmma import (
    launch_tma_warpgroup_gemm,
    make_tma_warpgroup_gemm_settings,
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
    return lesson_3.comparison_cases() + lesson_cases(
        __file__,
        [
            (
                "C1 TMA + single-stage WGMMA",
                partial(
                    bind_cute,
                    launch_tma_warpgroup_gemm,
                    settings=make_tma_warpgroup_gemm_settings(),
                ),
            ),
        ],
    )


def main() -> None:
    """Verify and time the GEMM variants on the course workload."""
    benchmark(COURSE_SHAPE, comparison_cases(), trace=False)


if __name__ == "__main__":
    main()
