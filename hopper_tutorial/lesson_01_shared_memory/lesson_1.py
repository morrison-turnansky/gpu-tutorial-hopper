"""Compare scalar GEMM with shared-memory tiling with the earlier GEMMs."""

from functools import partial

from hopper_tutorial.lesson_00_profiling import lesson_0
from hopper_tutorial.lesson_01_shared_memory.kernel_shared_memory import (
    naive_shared_mem_launcher,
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
    return lesson_0.comparison_cases() + lesson_cases(
        __file__,
        [
            (
                "A2 shared-memory tiling",
                partial(bind_cute, naive_shared_mem_launcher),
            ),
        ],
    )


def main() -> None:
    """Verify and time the GEMM variants on the course workload."""
    benchmark(COURSE_SHAPE, comparison_cases(), trace=False)


if __name__ == "__main__":
    main()
