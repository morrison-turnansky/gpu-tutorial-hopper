"""Copy tiles from global memory through Hopper shared memory."""

import argparse
from functools import partial

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from cutlass.memory import SmemAllocator
from triton.testing import do_bench

ROWS, COLS = 16, 32


@cute.kernel
def tma_copy_kernel(
    atom: cute.CopyAtom,
    source: cute.Tensor,
    destination: cute.Tensor,
    shared_mem_layout: cute.Layout,
) -> None:
    """Load a tile with TMA and write it to global memory for verification.

    Args:
        atom: TMA copy operation for one source tile.
        source: Source data in global memory.
        destination: Destination buffer in global memory.
        shared_mem_layout: Layout of one tile in shared memory.
    """
    lane, _, _ = cute.arch.thread_idx()
    row_tile, column_tile, _ = cute.arch.block_idx()
    allocator = SmemAllocator()
    barrier = allocator.allocate_array(cutlass.Int64, 1)
    shared = allocator.allocate_tensor(
        cutlass.Float32, shared_mem_layout, byte_alignment=128
    )

    if lane == 0:
        cute.arch.mbarrier_init(barrier, 1)
        cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()

    global_tile = cute.local_tile(source, (ROWS, COLS), (row_tile, column_tile))
    shared_partition, global_partition = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(shared, 0, 2),
        cute.group_modes(global_tile, 0, 2),
    )
    if lane == 0:
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, ROWS * COLS * 4)
    # CuTe DSL elects the issuing lane. The whole warp calls cute.copy.
    cute.copy(atom, global_partition, shared_partition, tma_bar_ptr=barrier)
    cute.arch.mbarrier_wait(barrier, 0)

    # Ordinary coalesced stores expose the loaded values for verification.
    for row in range(ROWS):
        destination[row_tile * ROWS + row, column_tile * COLS + lane] = shared[
            row, lane
        ]


@cute.jit
def tma_copy(source: cute.Tensor, destination: cute.Tensor) -> None:
    """Build the TMA descriptor and launch the tiled copy.

    Args:
        source: Source data in global memory.
        destination: Destination buffer in global memory.
    """
    layout = cute.make_layout((ROWS, COLS), stride=(COLS, 1))
    atom, coordinate_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        source,
        layout,
        (ROWS, COLS),
    )
    tma_copy_kernel(atom, coordinate_tensor, destination, layout).launch(
        grid=(source.shape[0] // ROWS, source.shape[1] // COLS, 1),
        block=(32, 1, 1),
    )


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    parser = argparse.ArgumentParser(
        description="Copy tiles through Hopper shared memory"
    )
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--cols", type=int, default=128)
    parser.add_argument(
        "--profile", action="store_true", help="launch once for profiling"
    )
    args = parser.parse_args()
    if (
        args.rows < ROWS
        or args.rows % ROWS
        or args.cols < COLS
        or args.cols % COLS
    ):
        parser.error(
            f"rows and cols must be positive multiples of {ROWS} and {COLS}"
        )
    if torch.cuda.get_device_capability() != (9, 0):
        parser.error("use a Hopper GPU for this lab")

    source = torch.arange(
        args.rows * args.cols, device="cuda", dtype=torch.float32
    )
    source = source.reshape(args.rows, args.cols)
    destination = torch.full_like(source, float("nan"))
    tensors = tuple(
        from_dlpack(tensor, assumed_align=16)
        for tensor in (source, destination)
    )
    compiled = cute.compile(tma_copy, *tensors)
    launch = partial(compiled, *tensors)
    launch()
    torch.testing.assert_close(destination, source, rtol=0, atol=0)
    print(f"Copied {args.rows} x {args.cols} exactly through shared memory.")
    if not args.profile:
        elapsed_us = do_bench(launch, warmup=0, return_mode="median") * 1000
        bandwidth = (
            2 * source.numel() * source.element_size() / (elapsed_us * 1000)
        )
        print(f"{elapsed_us:.2f} µs, {bandwidth:.2f} GB/s, 0.00 TFLOP/s (copy)")


if __name__ == "__main__":
    main()
