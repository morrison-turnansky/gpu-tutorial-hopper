"""Add two CUDA vectors with a CuTe kernel."""

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack
from triton.testing import do_bench

# Vector addition: C[element_index] = A[element_index] + B[element_index]
# Each thread handles exactly one element.


@cute.jit
def vector_add(
    tensor_a: cute.Tensor, tensor_b: cute.Tensor, tensor_c: cute.Tensor
) -> None:
    """Launch elementwise addition into the output vector.

    Args:
        tensor_a: First input vector.
        tensor_b: Second input vector.
        tensor_c: Output vector.
    """
    element_count = tensor_a.shape[0]

    threads_per_block = 256

    vector_add_kernel(tensor_a, tensor_b, tensor_c, element_count).launch(
        grid=[
            (element_count + threads_per_block - 1) // threads_per_block,
            1,
            1,
        ],
        block=[threads_per_block, 1, 1],
    )


@cute.kernel
def vector_add_kernel(
    global_a: cute.Tensor,
    global_b: cute.Tensor,
    global_c: cute.Tensor,
    element_count: int,
) -> None:
    """Add vector elements assigned to the current thread.

    Args:
        global_a: First input vector.
        global_b: Second input vector.
        global_c: Output vector.
        element_count: Number of elements in each vector.
    """
    block_index_x, _, _ = cute.arch.block_idx()
    block_size_x, _, _ = cute.arch.block_dim()
    thread_index_x, _, _ = cute.arch.thread_idx()

    element_index = block_index_x * block_size_x + thread_index_x

    global_c[element_index] = global_a[element_index] + global_b[element_index]


def main() -> None:
    """Verify and time CUDA vector addition."""
    element_count = 1024 * 1024  # 1 M elements

    vector_a = torch.randn(element_count, device="cuda", dtype=torch.float32)
    vector_b = torch.randn(element_count, device="cuda", dtype=torch.float32)
    vector_c = torch.empty(element_count, device="cuda", dtype=torch.float32)

    cute_vector_a = from_dlpack(vector_a, assumed_align=16)
    cute_vector_b = from_dlpack(vector_b, assumed_align=16)
    cute_vector_c = from_dlpack(vector_c, assumed_align=16)

    compiled = cute.compile(
        vector_add, cute_vector_a, cute_vector_b, cute_vector_c
    )
    compiled(cute_vector_a, cute_vector_b, cute_vector_c)

    assert torch.allclose(
        vector_c, vector_a + vector_b, atol=1e-5, rtol=1e-5
    ), "CORRECTNESS FAILED"
    print("CORRECTNESS PASS")
    time = (
        do_bench(
            lambda: compiled(cute_vector_a, cute_vector_b, cute_vector_c),
            warmup=0,
            return_mode="median",
        )
        * 1000
    )
    print(
        f"DURATION: {time:>5.4f} µs\nTFLOP/s: {element_count / (time * 1e6):.4f}"
    )


if __name__ == "__main__":
    main()
