"""Overlap a persistent CTA's TMA store with the next tile."""

from functools import partial

from hopper_tutorial.lesson_09_persistent_scheduling import lesson_9
from hopper_tutorial.lesson_10_tma_store_overlap.kernel_tma_store_overlap import (
    GemmConfiguration,
    compile_gemm,
)
from hopper_tutorial.utils.benchmark import (
    COURSE_SHAPE,
    LessonCase,
    benchmark,
    lesson_label,
    setup,
)

BENCHMARK_CONFIGURATION: GemmConfiguration = {
    "cta_tiler": (128, 256, 64),
    "stages": 3,
    "num_mma_warp_groups": 2,
    "group_m": 8,
    "epilogue": "tma_swizzle",
}


def overlap_case(sm_count: int) -> LessonCase:
    """Return the overlapping TMA variant used as a later lesson baseline."""
    return (
        lesson_label(__file__, "persistent TMA, overlap store"),
        partial(
            compile_gemm,
            resident_ctas=sm_count,
            tma_store="overlap",
            **BENCHMARK_CONFIGURATION,
        ),
    )


def comparison_cases(*, sm_count: int) -> list[LessonCase]:
    """Add the overlapped store case to Lab 09's persistent TMA case."""
    return [*lesson_9.comparison_cases(sm_count=sm_count), overlap_case(sm_count)]


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    trace, sm_count = setup(__doc__)
    benchmark(COURSE_SHAPE, comparison_cases(sm_count=sm_count), trace=trace)


if __name__ == "__main__":
    main()
