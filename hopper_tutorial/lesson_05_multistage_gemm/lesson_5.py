"""Add a multistage TMA pipeline to the Hopper GEMM."""

from collections.abc import Sequence
from functools import partial

import torch

from hopper_tutorial.lesson_04_wgmma import lesson_4
from hopper_tutorial.lesson_04_wgmma.kernel_wgmma import (
    make_tma_warpgroup_gemm_settings,
)
from hopper_tutorial.lesson_05_multistage_gemm.kernel_multistage_gemm import (
    compile_gemm,
)
from hopper_tutorial.utils.benchmark import (
    COURSE_SHAPE,
    LessonCase,
    benchmark,
    lesson_cases,
    print_timing,
)
from hopper_tutorial.utils.benchmarking import benchmark_us, gemm_inputs


def comparison_cases(
    *, stage_counts: Sequence[int] = (3,)
) -> list[LessonCase]:
    """Add the pipelined GEMM on Lab 04's CTA tile."""
    tile = make_tma_warpgroup_gemm_settings().tile_shape_mnk
    return lesson_4.comparison_cases() + lesson_cases(
        __file__,
        (
            (
                f"C2, Lab 04 tile, {stages} A/B stages",
                partial(compile_gemm, stages=stages, cta_tiler=tile),
            )
            for stages in stage_counts
        ),
    )


def main(
    *,
    stage_counts: Sequence[int] | None = None,
    profile: bool = False,
    fp32_output: bool = False,
) -> None:
    """Run the lesson benchmark and verify the results.

    Args:
        stage_counts: A/B stage counts. The cumulative benchmark defaults to
            three stages. Standalone mode defaults to one and three stages.
        profile: Whether to run a profiling launch without timing.
        fp32_output: Whether to store the GEMM output in FP32.
    """
    if stage_counts is None:
        stage_counts = (1, 3) if profile or fp32_output else (3,)
    if not stage_counts or any(
        stages not in (1, 2, 3, 4, 6) for stages in stage_counts
    ):
        raise ValueError("Choose from 1, 2, 3, 4, or 6 A/B stages")
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("This lab requires a Hopper GPU")

    if not profile and not fp32_output:
        benchmark(
            COURSE_SHAPE,
            comparison_cases(stage_counts=stage_counts),
            trace=False,
        )
        return

    m, n, _ = COURSE_SHAPE
    a, b = gemm_inputs(COURSE_SHAPE)
    output_type = torch.float32 if fp32_output else torch.float16
    out = torch.empty((m, n), device="cuda", dtype=output_type)
    transposed_b = b.T
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    reference = (a.float() @ transposed_b.float()).to(output_type)
    atol, rtol = (0.003, 0.0002) if fp32_output else (0.025, 0.005)

    for stages in stage_counts:
        launch = compile_gemm(a, b, out, stages=stages)
        out.fill_(float("nan"))
        launch()
        torch.testing.assert_close(out, reference, atol=atol, rtol=rtol)
        if profile:
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range("course_gemm"):
                launch()
            torch.cuda.synchronize()
        else:
            print_timing(
                f"lesson_05_multistage_gemm (C2, {stages} A/B stages, FP32 output)",
                COURSE_SHAPE,
                benchmark_us(launch),
            )


if __name__ == "__main__":
    main()
