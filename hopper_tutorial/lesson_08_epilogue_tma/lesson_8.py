"""Compare direct, plain TMA, and swizzled TMA output stores."""

from functools import partial

from hopper_tutorial.lesson_07_output_tile_traversal import lesson_7
from hopper_tutorial.lesson_07_output_tile_traversal.kernel_output_tile_traversal import (
    GemmConfiguration,
)
from hopper_tutorial.lesson_08_epilogue_tma.kernel_epilogue_tma import (
    compile_gemm,
)
from hopper_tutorial.utils.benchmark import (
    COURSE_SHAPE,
    LessonCase,
    benchmark,
    benchmark_parser,
    lesson_cases,
    lesson_label,
    setup_device,
)

EPILOGUES = {
    "direct": "direct stores",
    "tma": "plain TMA epilogue",
    "tma_swizzle": "swizzled TMA epilogue",
}

BENCHMARK_CONFIGURATION: GemmConfiguration = {
    "cta_tiler": (128, 256, 64),
    "stages": 4,
    "num_mma_warp_groups": 2,
    "group_m": 8,
}


def comparison_cases() -> list[LessonCase]:
    """Add the swizzled TMA epilogue to Lab 07's grouped traversal."""
    return lesson_7.comparison_cases() + lesson_cases(
        __file__,
        [
            (
                EPILOGUES["tma_swizzle"],
                partial(
                    compile_gemm,
                    epilogue="tma_swizzle",
                    **BENCHMARK_CONFIGURATION,
                ),
            )
        ],
    )


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    parser = benchmark_parser(__doc__)
    parser.add_argument(
        "--epilogue",
        choices=tuple(EPILOGUES),
        help="compare one output path with torch.mm",
    )
    args = parser.parse_args()
    setup_device(parser)
    if args.epilogue is None:
        benchmark(COURSE_SHAPE, comparison_cases(), trace=args.trace)
        return

    cases = lesson_cases(
        __file__,
        [
            (
                EPILOGUES[args.epilogue],
                partial(
                    compile_gemm,
                    epilogue=args.epilogue,
                    **BENCHMARK_CONFIGURATION,
                ),
            )
        ],
    )
    benchmark(
        COURSE_SHAPE,
        cases,
        trace=args.trace,
        torch_label=lesson_label(__file__, "torch.mm"),
    )


if __name__ == "__main__":
    main()
