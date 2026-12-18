"""Scalar GPU GEMM used as the course baseline."""

import cutlass
import cutlass.cute as cute

from hopper_tutorial.utils.gemm_settings import GemmSettings


def make_scalar_gemm_settings(
    cta_tiler: tuple[int, int, int] = (128, 128, 64),
) -> GemmSettings:
    """Build settings for a scalar CTA tile in M, N, K order."""
    tile_rows, tile_columns, tile_depth = cta_tiler
    atom_rows, atom_columns = 8, 16
    if (
        min(cta_tiler) <= 0
        or tile_rows % atom_rows
        or tile_columns % atom_columns
    ):
        raise ValueError(
            "Scalar GEMM tiles need positive extents and M/N multiples of 8/16"
        )
    return GemmSettings(
        tile_shape_mnk=cta_tiler,
        tile_rows=tile_rows,
        tile_columns=tile_columns,
        tile_depth=tile_depth,
        atom_layout_mnk=(atom_rows, atom_columns, 1),
        threads_per_cta=atom_rows * atom_columns,
    )


_DEFAULT_SETTINGS = make_scalar_gemm_settings()
_SMALL_TILE_SETTINGS = make_scalar_gemm_settings((16, 32, 16))


def scalar_gemm_settings_for_shape(
    shape: tuple[int, int, int],
) -> GemmSettings:
    """Use the benchmark tile where it fits and keep smaller aligned shapes."""
    if not all(isinstance(extent, int) for extent in shape):
        return _DEFAULT_SETTINGS
    for settings in (_DEFAULT_SETTINGS, _SMALL_TILE_SETTINGS):
        if all(
            extent % tile == 0
            for extent, tile in zip(shape, settings.tile_shape_mnk)
        ):
            return settings
    raise ValueError("Scalar GEMM requires complete CTA tiles")


@cute.jit
def cute_naive(
    tensor_a: cute.Tensor, tensor_b: cute.Tensor, tensor_c: cute.Tensor
) -> None:
    """Launch the scalar GEMM with the lesson's default tile."""
    settings = scalar_gemm_settings_for_shape(
        (tensor_a.shape[0], tensor_b.shape[0], tensor_a.shape[1])
    )
    launch_scalar_gemm(tensor_a, tensor_b, tensor_c, settings=settings)


@cute.jit
def launch_scalar_gemm(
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
    gemm_kernel(a, b, c, settings=settings).launch(
        grid=[grid_m, grid_n, 1], block=[settings.threads_per_cta, 1, 1]
    )


@cute.kernel
def gemm_kernel(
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

    reduction_tile_count = global_a_tile.shape[2]
    for k in range(reduction_tile_count):
        global_a_k = global_a_tile[None, None, k]
        global_b_k = global_b_tile[None, None, k]

        thread_global_a = thread_mma.partition_A(global_a_k)
        thread_global_b = thread_mma.partition_B(global_b_k)

        # Keep only one K position of A and B in registers at a time.
        for k_index in range(settings.tile_depth):
            a_slice = thread_global_a[None, None, k_index]
            b_slice = thread_global_b[None, None, k_index]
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

    thread_global_c.store(thread_register_c.load().to(global_c.element_type))
