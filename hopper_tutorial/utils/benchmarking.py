"""Generate matched GEMM inputs and measure CUDA launches."""

from collections.abc import Callable

import torch
from triton.testing import do_bench


def benchmark_us(launch: Callable[[], object]) -> float:
    """Return the median launch time in microseconds.

    Args:
        launch: Callable that launches one benchmark iteration.
    """
    # Triton performs at least one warmup launch with a zero warmup budget.
    elapsed_ms: float = do_bench(launch, warmup=0, return_mode="median")
    return elapsed_ms * 1000


def gemm_inputs(
    shape: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create reproducible FP16 CUDA inputs for a GEMM shape.

    Args:
        shape: GEMM dimensions in M, N, K order.

    Returns:
        The left operand and the untransposed right operand.
    """
    m, n, k = shape
    generator = torch.Generator(device="cuda").manual_seed(1234)
    a = torch.randn(
        (m, k), generator=generator, device="cuda", dtype=torch.float16
    )
    b = torch.randn(
        (n, k), generator=generator, device="cuda", dtype=torch.float16
    )
    return a, b
