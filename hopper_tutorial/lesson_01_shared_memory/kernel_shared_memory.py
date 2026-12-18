"""Scalar GEMM with shared-memory tiling."""

import cutlass
import cutlass.cute as cute

from hopper_tutorial.lesson_00_profiling.kernel_profiling import (
    scalar_gemm_settings_for_shape,
)
from hopper_tutorial.utils.gemm_settings import GemmSettings


@cute.jit
def naive_shared_mem_launcher(
    tensor_a: cute.Tensor, tensor_b: cute.Tensor, tensor_c: cute.Tensor
) -> None:
    """Launch the shared-memory GEMM with the scalar baseline's geometry."""
    settings = scalar_gemm_settings_for_shape(
        (tensor_a.shape[0], tensor_b.shape[0], tensor_a.shape[1])
    )
    launch_shared_mem_gemm(tensor_a, tensor_b, tensor_c, settings=settings)


@cute.jit
def launch_shared_mem_gemm(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    *,
    settings: cutlass.Constexpr[GemmSettings],
) -> None:
    """Launch the scalar GEMM for dimensions divisible by the CTA tile.

    Args:
        a: Left operand with shape (M, K).
        b: Right operand with shape (N, K), before transposition.
        c: Output buffer for the GEMM result.
        settings: Compile-time settings built by make_scalar_gemm_settings.
    """
    grid_m = cute.ceil_div(a.shape[0], settings.tile_rows)
    grid_n = cute.ceil_div(b.shape[0], settings.tile_columns)
    naive_shared_mem_kernel(a, b, c, settings=settings).launch(
        grid=[grid_m, grid_n, 1], block=[settings.threads_per_cta, 1, 1]
    )


@cute.kernel
def naive_shared_mem_kernel(
    global_a: cute.Tensor,
    global_b: cute.Tensor,
    global_c: cute.Tensor,
    *,
    settings: cutlass.Constexpr[GemmSettings],
) -> None:
    """Compute a GEMM tile with scalar multiply-accumulate operations.

    Args:
        global_a: Global-memory tensor for operand A.
        global_b: Global-memory tensor for operand B.
        global_c: Output buffer for the result.
        settings: Compile-time tile and thread geometry.
    """
    block_index_x, block_index_y, _ = cute.arch.block_idx()
    thread_index_x, _, _ = cute.arch.thread_idx()

    tiler = settings.tile_shape_mnk
    coord = (block_index_x, block_index_y, None)
    # Select one row of A tiles and one column of B tiles for this CTA.
    # Keep every K tile in both operands for the reduction loop.
    global_a_tile = cute.local_tile(
        global_a, tiler=tiler, coord=coord, proj=(1, None, 1)
    )
    global_b_tile = cute.local_tile(
        global_b, tiler=tiler, coord=coord, proj=(None, 1, 1)
    )
    global_c_tile = cute.local_tile(
        global_c, tiler=tiler, coord=coord, proj=(1, 1, None)
    )

    # Padding matches the shared-memory layouts used in Lab 02.
    shared_stride = (settings.tile_depth + 8, 1)
    allocator = cutlass.utils.SmemAllocator()
    shared_a = allocator.allocate_tensor(
        global_a.element_type,
        cute.make_layout(
            (settings.tile_rows, settings.tile_depth), stride=shared_stride
        ),
        16,
    )
    shared_b = allocator.allocate_tensor(
        global_b.element_type,
        cute.make_layout(
            (settings.tile_columns, settings.tile_depth), stride=shared_stride
        ),
        16,
    )

    atoms_layout = cute.make_layout(
        settings.atom_layout_mnk, stride=(settings.atom_layout_mnk[1], 1, 0)
    )
    mma_atom = cute.nvgpu.MmaUniversalOp(cutlass.Float32)
    tiled_mma = cute.make_tiled_mma(mma_atom, atoms_layout)

    # Thread partitioning
    thread_mma = tiled_mma.get_slice(thread_index_x)
    # Partition the output tile across the MMA threads.
    thread_global_c = thread_mma.partition_C(global_c_tile)
    thread_register_c = tiled_mma.make_fragment_C(thread_global_c)

    thread_register_c.fill(0)

    thread_shared_a = thread_mma.partition_A(shared_a)
    thread_shared_b = thread_mma.partition_B(shared_b)

    reduction_tile_count = global_a_tile.shape[2]
    for k in range(reduction_tile_count):
        global_a_k = global_a_tile[None, None, k]
        global_b_k = global_b_tile[None, None, k]

        copy_operand_tile(global_a_k, shared_a, settings.threads_per_cta)
        copy_operand_tile(global_b_k, shared_b, settings.threads_per_cta)
        cute.arch.sync_threads()

        # Keep only one K position of A and B in registers at a time.
        for k_index in range(settings.tile_depth):
            a_slice = thread_shared_a[None, None, k_index]
            b_slice = thread_shared_b[None, None, k_index]
            thread_register_a = tiled_mma.make_fragment_A(a_slice)
            thread_register_b = tiled_mma.make_fragment_B(b_slice)

            thread_register_a.store(a_slice.load().to(cutlass.Float32))
            thread_register_b.store(b_slice.load().to(cutlass.Float32))

            cute.gemm(
                tiled_mma,
                thread_register_c,
                thread_register_a,
                thread_register_b,
                thread_register_c,
            )

        # Finish reading this tile before any thread refills the shared buffers.
        cute.arch.sync_threads()

    thread_global_c.store(thread_register_c.load().to(global_c.element_type))


@cute.jit
def copy_operand_tile(
    global_tile: cute.Tensor,
    shared_tile: cute.Tensor,
    thread_count: cutlass.Constexpr[int],
) -> None:
    """Cooperatively copy one operand tile into shared memory."""
    thread_index, _, _ = cute.arch.thread_idx()
    rows, depth = shared_tile.shape
    for index in range(thread_index, rows * depth, thread_count):
        row, k = index // depth, index % depth
        shared_tile[row, k] = global_tile[row, k]
