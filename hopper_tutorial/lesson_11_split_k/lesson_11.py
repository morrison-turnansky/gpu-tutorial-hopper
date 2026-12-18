"""Compare Split-K with Lab 10's persistent GEMM."""

from functools import partial

from hopper_tutorial.lesson_10_tma_store_overlap.lesson_10 import (
    overlap_case,
)
from hopper_tutorial.lesson_11_split_k.kernel_split_k import compile_gemm
from hopper_tutorial.utils.benchmark import (
    SKINNY,
    SQUARES,
    benchmark,
    lesson_cases,
    setup,
)


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    trace, sm_count = setup(__doc__)
    cases = [
        overlap_case(sm_count),
        *lesson_cases(
            __file__,
            (
                (f"Split-K {splits}", partial(compile_gemm, split_k=splits))
                for splits in (1, 2, 4, 8)
            ),
        ),
    ]
    for shape in (SQUARES[0], SKINNY):
        benchmark(shape, cases, trace=trace)


if __name__ == "__main__":
    main()
