"""Profile and time the scalar GPU GEMM baseline."""

from functools import partial

import torch

from hopper_tutorial.lesson_00_profiling.kernel_profiling import cute_naive
from hopper_tutorial.utils.benchmark import (
    COURSE_SHAPE,
    LessonCase,
    benchmark,
    bind_cute,
    lesson_cases,
)
from hopper_tutorial.utils.benchmarking import gemm_inputs


def comparison_cases() -> list[LessonCase]:
    """Return the timed scalar GEMM baseline."""
    return lesson_cases(
        __file__, [("A1 scalar baseline", partial(bind_cute, cute_naive))]
    )


def _profile_scalar() -> None:
    """Verify the scalar GEMM and mark one launch for Nsight Compute."""
    a, b = gemm_inputs(COURSE_SHAPE)
    out = torch.full_like(a, float("nan"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    reference = (a.float() @ b.float().T).half()
    launch = bind_cute(cute_naive, a, b, out)
    launch()
    torch.testing.assert_close(out, reference, atol=0.025, rtol=0.005)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("course_gemm"):
        launch()
    torch.cuda.synchronize()


def main(*, profile: bool = False) -> None:
    """Run the lesson benchmark and verify the results.

    Args:
        profile: Whether to run a profiling launch without timing.
    """
    if profile:
        _profile_scalar()
    else:
        benchmark(COURSE_SHAPE, comparison_cases(), trace=False)


if __name__ == "__main__":
    main()
