"""Benchmark scalar GEMM in CuTe."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack
from triton.testing import do_bench


@cute.jit
def cute_naive(
    tensor_a: cute.Tensor, tensor_b: cute.Tensor, tensor_c: cute.Tensor
) -> None:
    """Launch the scalar GEMM into the output tensor.

    Args:
        tensor_a: Global-memory tensor for operand A.
        tensor_b: Global-memory tensor for operand B.
        tensor_c: Output buffer for the result.
    """
    tile_rows, tile_columns, _tile_depth = 16, 32, 16
    grid_m = (tensor_a.shape[0] + tile_rows - 1) // tile_rows
    grid_n = (tensor_b.shape[0] + tile_columns - 1) // tile_columns

    gemm_kernel(tensor_a, tensor_b, tensor_c).launch(
        grid=[grid_m, grid_n, 1], block=[256, 1, 1]
    )


@cute.kernel
def gemm_kernel(
    global_a: cute.Tensor, global_b: cute.Tensor, global_c: cute.Tensor
) -> None:
    """Compute a GEMM tile with scalar multiply-accumulate operations.

    Args:
        global_a: Global-memory tensor for operand A.
        global_b: Global-memory tensor for operand B.
        global_c: Output buffer for the result.
    """
    tile_rows, tile_columns, tile_depth = 16, 32, 16

    block_index_x, block_index_y, _ = cute.arch.block_idx()
    thread_index_x, _, _ = cute.arch.thread_idx()

    tiler = (tile_rows, tile_columns, tile_depth)
    coord = (block_index_x, block_index_y, None)
    # CTA partitioning
    # Step 1: use proj=(1, None, 1) to select tiler and coord
    # cute.select(coord, mode=[0,2])) -> (block_index_x, None)
    # cute.select(tiler, mode=[0,2])) -> (tile_rows, tile_depth)

    # Step 2: divide global_a with selected tiler
    # global_a_mk = cute.zipped_divide(global_a, cute.select(tiler, mode=[0,2]))) --> ((tile_rows, tile_depth), (M//tile_rows, K//tile_depth))
    # it means use a tile of shape (tile_rows, tile_depth) to partition global_a into (M//tile_rows)x(K//tile_depth) tiles

    # Step 3: We select a row of tiles in A for now, during the main loop, we will select a corresponding tile in the K dimension
    # Then we pass (block_index_x, None) to the second mode of global_a_mk to select one of M//tile_rows tiles, and keep K//tile_depth tiles intact
    # global_a = global_a_mk[(None, None), (block_index_x, None)] -> (tile_rows, tile_depth, K//tile_depth)

    global_a_tile = cute.local_tile(
        global_a, tiler=tiler, coord=coord, proj=(1, None, 1)
    )
    global_b_tile = cute.local_tile(
        global_b, tiler=tiler, coord=coord, proj=(None, 1, 1)
    )
    global_c_tile = cute.local_tile(
        global_c, tiler=tiler, coord=coord, proj=(1, 1, None)
    )

    # Tile the scalar MMA operation across a 16 by 16 layout.
    atoms_layout = cute.make_layout((16, 16, 1), stride=(16, 1, 0))
    mma_atom = cute.nvgpu.MmaUniversalOp(cutlass.Float32)
    tiled_mma = cute.make_tiled_mma(mma_atom, atoms_layout)
    print("tiled mma: ", tiled_mma)

    # Thread partitioning
    # Each output tile has 16 rows and 32 columns.
    thread_mma = tiled_mma.get_slice(thread_index_x)
    # Partition the output tile across the MMA threads.
    thread_global_c = thread_mma.partition_C(global_c_tile)
    thread_register_c = tiled_mma.make_fragment_C(thread_global_c)

    thread_register_c.fill(0)
    print("tCrC begin: ", thread_register_c)

    reduction_tile_count = global_a_tile.shape[2]
    for k in range(reduction_tile_count):
        global_a_k = global_a_tile[None, None, k]
        global_b_k = global_b_tile[None, None, k]
        print("gA_k: ", global_a_k)
        print("gB_k: ", global_b_k)

        thread_global_a = thread_mma.partition_A(global_a_k)
        thread_global_b = thread_mma.partition_B(global_b_k)

        thread_register_a = tiled_mma.make_fragment_A(thread_global_a)
        thread_register_b = tiled_mma.make_fragment_B(thread_global_b)

        print("tCrA: ", thread_register_a)
        print("tCrB: ", thread_register_b)

        # Widen the inputs before the scalar FP32 multiply-accumulate.
        thread_register_a.store(thread_global_a.load().to(cutlass.Float32))
        thread_register_b.store(thread_global_b.load().to(cutlass.Float32))

        cute.gemm(
            tiled_mma,
            thread_register_c,
            thread_register_a,
            thread_register_b,
            thread_register_c,
        )

    print("tCrC final: ", thread_register_c)

    thread_global_c.store(thread_register_c.load().to(global_c.element_type))


def main() -> None:
    """Run the lesson benchmark and verify the results."""
    dimension_m, dimension_n, dimension_k = 2048, 2048, 2048
    generator = torch.Generator(device="cuda").manual_seed(1234)

    matrix_a = torch.randn(
        (dimension_m, dimension_k),
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    matrix_b = torch.randn(
        (dimension_n, dimension_k),
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    matrix_c = torch.empty(
        (dimension_m, dimension_n), device="cuda", dtype=torch.float16
    )

    cute_matrix_a = from_dlpack(matrix_a, assumed_align=16)
    cute_matrix_b = from_dlpack(matrix_b, assumed_align=16)
    cute_matrix_c = from_dlpack(matrix_c, assumed_align=16)

    compiled = cute.compile(
        cute_naive, cute_matrix_a, cute_matrix_b, cute_matrix_c
    )
    compiled(cute_matrix_a, cute_matrix_b, cute_matrix_c)

    assert torch.allclose(
        matrix_c, torch.matmul(matrix_a, matrix_b.T), atol=1e-1, rtol=1e-1
    ), "CORRECTNESS FAILED"
    print("CORRECTNESS PASS")
    time = (
        do_bench(
            lambda: compiled(cute_matrix_a, cute_matrix_b, cute_matrix_c),
            warmup=0,
            return_mode="median",
        )
        * 1000
    )
    print(
        f"DURATION: {time:>5.4f} µs\nTFLOP/s: {(2 * dimension_m * dimension_n * dimension_k) / (time * 1e6):>5.4f}"
    )


if __name__ == "__main__":
    main()
