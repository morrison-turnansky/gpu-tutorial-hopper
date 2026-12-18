"""Profile contiguous and striped thread mappings for a CUDA copy."""

import argparse
from functools import partial

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack
from triton.testing import do_bench


@cute.kernel
def copy_kernel(
    source: cute.Tensor, destination: cute.Tensor, striped: cutlass.Constexpr
) -> None:
    """Copy elements using the selected thread-to-element mapping.

    Args:
        source: Source data in global memory.
        destination: Destination buffer in global memory.
        striped: Whether successive lanes copy successive elements.
    """
    thread_index, _, _ = cute.arch.thread_idx()
    tile_id, _, _ = cute.arch.block_idx()
    # Mode 0 is the lane, mode 1 is that lane's value. Both layouts
    # cover the same 4 x 32 row-major tile of 128 elements.
    stride = (1, 32) if striped else (4, 1)
    thread_value = cute.make_layout((32, 4), stride=stride)
    source_tile = cute.local_tile(source, (128,), (tile_id,))
    target_tile = cute.local_tile(destination, (128,), (tile_id,))
    coordinates = cute.local_tile(
        cute.make_identity_tensor(source.shape), (128,), (tile_id,)
    )
    for value in cutlass.range_constexpr(4):
        slot = thread_value((thread_index, value))
        index = coordinates[slot]
        if cute.elem_less(index, source.shape):
            target_tile[slot] = source_tile[slot]


@cute.jit
def tiled_copy(
    source: cute.Tensor, destination: cute.Tensor, striped: cutlass.Constexpr
) -> None:
    """Launch the copy with the selected thread mapping.

    Args:
        source: Source data in global memory.
        destination: Destination buffer in global memory.
        striped: Whether successive lanes copy successive elements.
    """
    copy_kernel(source, destination, striped).launch(
        grid=(cute.ceil_div(source.shape[0], 128), 1, 1), block=(32, 1, 1)
    )


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    parser = argparse.ArgumentParser(
        description="Copy a vector with one warp per tile"
    )
    parser.add_argument("--size", type=int, default=1048579)
    parser.add_argument(
        "--mapping", choices=("striped", "blocked"), default="striped"
    )
    parser.add_argument(
        "--profile", action="store_true", help="launch once for profiling"
    )
    args = parser.parse_args()
    if args.size < 1:
        parser.error("size must be positive")

    source = torch.arange(args.size, device="cuda", dtype=torch.int32)
    destination = torch.full_like(source, -1)
    tensors = (from_dlpack(source), from_dlpack(destination))
    compiled = cute.compile(tiled_copy, *tensors, args.mapping == "striped")
    launch = partial(compiled, *tensors)
    launch()
    torch.testing.assert_close(destination, source, rtol=0, atol=0)
    print(f"Copied {args.size} elements exactly with {args.mapping} mapping.")
    if not args.profile:
        elapsed_us = do_bench(launch, warmup=0, return_mode="median") * 1000
        bandwidth = (
            2 * source.numel() * source.element_size() / (elapsed_us * 1000)
        )
        print(f"{elapsed_us:.2f} µs, {bandwidth:.2f} GB/s, 0.00 TFLOP/s (copy)")


if __name__ == "__main__":
    main()
