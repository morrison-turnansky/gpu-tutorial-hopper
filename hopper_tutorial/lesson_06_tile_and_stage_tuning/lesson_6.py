"""Apply a tuned CTA tile and A/B pipeline depth to the Hopper GEMM."""

from functools import partial

from hopper_tutorial.lesson_05_multistage_gemm import lesson_5
from hopper_tutorial.lesson_06_tile_and_stage_tuning.kernel_tile_and_stage_tuning import (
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
    """Add the tuned tile and stage configuration."""
    return lesson_5.comparison_cases() + lesson_cases(
        __file__,
        [
            (
                "128×256×64, 4 stages",
                partial(compile_gemm, cta_tiler=(128, 256, 64), stages=4),
            ),
        ],
    )


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    trace, _ = setup(__doc__)
    benchmark(COURSE_SHAPE, comparison_cases(), trace=trace)


if __name__ == "__main__":
    main()
