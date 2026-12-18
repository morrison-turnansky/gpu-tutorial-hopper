"""Compare one CTA per output tile with persistent scheduling."""

from functools import partial

from hopper_tutorial.lesson_08_epilogue_tma import lesson_8
from hopper_tutorial.lesson_09_persistent_scheduling.kernel_persistent_scheduling import (
    compile_gemm,
)
from hopper_tutorial.utils.benchmark import (
    COURSE_SHAPE,
    LessonCase,
    benchmark,
    lesson_cases,
    setup,
)


def comparison_cases(*, sm_count: int) -> list[LessonCase]:
    """Add persistence to Lab 08's swizzled TMA case."""
    return lesson_8.comparison_cases() + lesson_cases(
        __file__,
        [
            (
                "persistent swizzled TMA",
                partial(
                    compile_gemm,
                    epilogue="tma_swizzle",
                    resident_ctas=sm_count,
                    **lesson_8.BENCHMARK_CONFIGURATION,
                ),
            ),
        ],
    )


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    trace, sm_count = setup(__doc__)
    benchmark(COURSE_SHAPE, comparison_cases(sm_count=sm_count), trace=trace)


if __name__ == "__main__":
    main()
