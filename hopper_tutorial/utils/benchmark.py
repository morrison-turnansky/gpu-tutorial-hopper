"""Matched FP16 benchmarks for the course's local Hopper GEMM."""

import argparse
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from statistics import median
from typing import TypeAlias

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from hopper_tutorial.utils.benchmarking import benchmark_us, gemm_inputs

Shape: TypeAlias = tuple[int, int, int]
Launch: TypeAlias = Callable[[], object]
GemmCompiler: TypeAlias = Callable[..., Launch]
BenchmarkCase: TypeAlias = tuple[str, Mapping[str, object] | GemmCompiler]
LessonCase: TypeAlias = tuple[str, GemmCompiler]

SQUARE_SIZES = (2048, 4096, 8192)
SQUARES = tuple((size, size, size) for size in SQUARE_SIZES)
COURSE_SIZE = 8192
COURSE_SHAPE: Shape = (COURSE_SIZE, COURSE_SIZE, COURSE_SIZE)
SKINNY = (128, 1024, 8192)
SAMPLES = 7


def bind_cute(
    launcher: Callable[..., object],
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    **options: object,
) -> Launch:
    """Compile a CuTe launcher and bind its tensor arguments."""
    tensors = tuple(
        from_dlpack(tensor, assumed_align=16) for tensor in (a, b, out)
    )
    return partial(cute.compile(launcher, *tensors, **options), *tensors)


def lesson_cases(
    source_file: str, cases: Iterable[LessonCase]
) -> list[LessonCase]:
    """Label each configuration with its lesson folder."""
    return [
        (lesson_label(source_file, name), compiler) for name, compiler in cases
    ]


def lesson_label(source_file: str, variant: str) -> str:
    """Identify a benchmark variant by its lesson folder and name."""
    return f"{Path(source_file).parent.name} ({variant})"


def print_timing(name: str, shape: Shape, elapsed_us: float) -> None:
    """Print one lesson timing with its GEMM dimensions and latency."""
    dimensions = "×".join(map(str, shape))
    print(f"{name} | {dimensions} | {elapsed_us:.2f} µs", flush=True)


def _print_timing_summary(
    shape: Shape, timings: Sequence[tuple[str, float]]
) -> None:
    """Print a shape's timings with torch.mm as the first row and baseline."""
    (_, torch_us), *candidates = timings
    dimensions = "×".join(map(str, shape))
    header = f"M×N×K = {dimensions}"
    name_width = max(len(header), max(len(name) for name, _ in timings))
    print(f"\n{header:<{name_width}} | {'Median (µs)':>11} | {'% of torch.mm':>13}")
    for name, elapsed_us in timings:
        relative_perf = torch_us / elapsed_us
        print(f"{name:<{name_width}} | {elapsed_us:11.2f} | {relative_perf:13.2%}")

    if candidates:
        best_name, best_us = min(candidates, key=lambda timing: timing[1])
        print(
            f"Best candidate: {best_name} | {best_us:.2f} µs | "
            f"{torch_us / best_us:.2%} of torch.mm",
            flush=True,
        )


def compile_swizzled_core(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> Callable[[], object]:
    """Compile the fixed core with a swizzled TMA epilogue.

    Args:
        a: Left operand with shape (M, K).
        b: Right operand with shape (N, K), before transposition.
        out: Output buffer written by the launch.

    Returns:
        A callable with the tensor arguments already bound.
    """
    from hopper_tutorial.lesson_08_epilogue_tma.kernel_epilogue_tma import (
        compile_gemm,
    )

    return compile_gemm(a, b, out, epilogue="tma_swizzle")


def compile_persistent_overlap(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, *, resident_ctas: int
) -> Callable[[], object]:
    """Compile the persistent GEMM with overlapped TMA stores.

    Args:
        a: Left operand with shape (M, K).
        b: Right operand with shape (N, K), before transposition.
        out: Output buffer written by the launch.
        resident_ctas: Number of resident CTAs for persistent scheduling.

    Returns:
        A callable with the tensor arguments already bound.
    """
    from hopper_tutorial.lesson_10_tma_store_overlap.kernel_tma_store_overlap import (
        compile_gemm,
    )

    return compile_gemm(
        a, b, out, resident_ctas=resident_ctas, tma_store="overlap"
    )


def benchmark_parser(description: str | None) -> argparse.ArgumentParser:
    """Build a parser with the shared tracing option.

    Args:
        description: Description displayed in command-line help.

    Returns:
        The parser configured with the common benchmark options.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="label verified launches for Nsight Systems",
    )
    return parser


def setup_device(parser: argparse.ArgumentParser) -> int:
    """Validate the CUDA device and configure the reference GEMM.

    Args:
        parser: Command-line parser used to report an incompatible device.

    Returns:
        The number of visible streaming multiprocessors.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
        9,
        0,
    ):
        parser.error("This lesson requires a Hopper GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    return device.multi_processor_count


def setup(description: str | None) -> tuple[bool, int]:
    """Parse the tracing flag and prepare the Hopper device.

    Args:
        description: Description displayed in command-line help.

    Returns:
        The tracing flag and the number of visible streaming multiprocessors.
    """
    parser = benchmark_parser(description)
    args = parser.parse_args()
    return args.trace, setup_device(parser)


def trace_candidates(
    candidates: Sequence[tuple[str, Launch]], shape: Shape
) -> None:
    """Run each candidate under an NVTX range for profiling.

    Args:
        candidates: Pairs of display labels and candidate callables.
        shape: GEMM dimensions in M, N, K order.
    """
    torch.cuda.synchronize()
    for name, launch in candidates:
        label = f"{'x'.join(map(str, shape))} {name}"
        for _ in range(SAMPLES):
            with torch.cuda.nvtx.range(label):
                launch()
        torch.cuda.synchronize()


def time_interleaved(
    candidates: Sequence[tuple[str, Launch]],
    shape: Shape,
    *,
    trace: bool,
) -> list[tuple[str, float]]:
    """Measure launches in shuffled rounds with a cleared L2 cache.

    Args:
        candidates: Pairs of display labels and candidate callables.
        shape: GEMM dimensions in M, N, K order.
        trace: Whether to mark verified launches with NVTX ranges.

    Returns:
        Candidate labels and their median times in microseconds.
    """
    rounds = 37
    order = list(range(len(candidates)))
    random_generator = random.Random(1234)
    orders = [random_generator.sample(order, len(order)) for _ in range(rounds)]
    cache = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    events = [
        [
            (
                torch.cuda.Event(enable_timing=True),  # type: ignore[no-untyped-call]
                torch.cuda.Event(enable_timing=True),  # type: ignore[no-untyped-call]
            )
            for _ in candidates
        ]
        for _ in orders
    ]
    shape_label = "x".join(map(str, shape))
    for order in orders[:5]:
        for index in order:
            candidates[index][1]()
    torch.cuda.synchronize()

    for order, round_events in zip(orders, events):
        for index in order:
            name, launch = candidates[index]
            start, end = round_events[index]
            cache.zero_()
            start.record()
            if trace:
                with torch.cuda.nvtx.range(f"{shape_label} {name}"):
                    launch()
            else:
                launch()
            end.record()
    torch.cuda.synchronize()
    return [
        (name, median(start.elapsed_time(end) for start, end in samples) * 1000)
        for (name, _), samples in zip(candidates, zip(*events))
    ]


def prepare_candidates(
    shape: Shape,
    cases: Iterable[BenchmarkCase],
    *,
    compile_gemm: GemmCompiler | None = None,
    torch_label: str | None = None,
) -> list[tuple[str, Launch]]:
    """Compile and check named GEMM configurations against PyTorch.

    Args:
        shape: GEMM dimensions in M, N, K order.
        cases: Pairs of display labels and compiler options or dedicated
            compilers.
        compile_gemm: Compiler used for cases specified by options.
        torch_label: Label to use when including a timed torch.mm baseline.

    Returns:
        Verified launches with the torch.mm baseline first when requested.

    Raises:
        AssertionError: A candidate's output differs from the reference
            beyond the benchmark tolerances.
    """
    m, n, k = shape
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    a, b = gemm_inputs(shape)
    out = torch.empty((m, n), device="cuda", dtype=torch.float16)
    transposed_b = b.T
    reference = (a.float() @ transposed_b.float()).half()

    candidates: list[tuple[str, Launch]] = []
    if torch_label is not None:
        candidates.append(
            (torch_label, partial(torch.mm, a, transposed_b, out=out))
        )
    for name, case in cases:
        if callable(case):
            compiler = case
        else:
            if compile_gemm is None:
                raise ValueError(
                    "A benchmark case with options needs a compiler"
                )
            compiler = partial(compile_gemm, **case)
        candidates.append((name, compiler(a, b, out)))

    for name, launch in candidates:
        out.fill_(float("nan"))
        launch()
        try:
            torch.testing.assert_close(out, reference, atol=0.025, rtol=0.005)
        except AssertionError as error:
            raise AssertionError(
                f"{shape} {name} failed the GEMM check"
            ) from error
    return candidates


def benchmark(
    shape: Shape,
    cases: Iterable[BenchmarkCase],
    *,
    trace: bool,
    compile_gemm: GemmCompiler | None = None,
    torch_label: str | None = None,
    interleaved: bool = False,
) -> None:
    """Check and benchmark named GEMM configurations against PyTorch.

    With interleaved timing, trace marks the timed launches. Otherwise,
    trace runs the verified candidates for profiling without timing them.
    """
    candidates = prepare_candidates(
        shape, cases, compile_gemm=compile_gemm, torch_label=torch_label
    )

    if interleaved:
        timings = time_interleaved(candidates, shape, trace=trace)
        if torch_label is not None:
            _print_timing_summary(shape, timings)
        else:
            for name, elapsed in timings:
                print_timing(name, shape, elapsed)
    elif trace:
        trace_candidates(candidates, shape)
    else:
        for name, launch in candidates:
            print_timing(name, shape, benchmark_us(launch))
