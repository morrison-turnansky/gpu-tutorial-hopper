"""Warp-level Tensor Core GEMM with scalar or vectorized operand copies."""

import cutlass
import cutlass.cute as cute

from hopper_tutorial.lesson_01_shared_memory.kernel_shared_memory import (
    copy_operand_tile,
)
from hopper_tutorial.utils.gemm_settings import (
    GemmSettings,
    VectorizedWarpPattern,
    WarpMmaInstruction,
)


def make_warp_gemm_settings(
    cta_tiler: tuple[int, int, int] = (128, 128, 64),
    *,
    warp_layout_mn: tuple[int, int] = (2, 2),
    vectorized_copy: bool = True,
    # The default selects mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
    mma_instruction_shape: WarpMmaInstruction | tuple[int, int, int] = (
        WarpMmaInstruction.M16N8K16
    ),
) -> GemmSettings:
    """Build the compile-time settings for the GEMM launch.

    Args:
        cta_tiler: CTA tile dimensions in M, N, K order.
        warp_layout_mn: Number of warps along the M and N tile dimensions.
        vectorized_copy: Use vectorized copies for the global-to-shared loads.
        mma_instruction_shape: A WarpMmaInstruction member or its M/N/K tuple.

    Returns:
        The tile and execution settings for the standalone launcher.
    """
    instruction = WarpMmaInstruction(mma_instruction_shape)
    tile_shape_mnk = cta_tiler
    tile_rows, tile_columns, tile_depth = tile_shape_mnk
    atom_layout_mnk = (*warp_layout_mn, 1)
    threads_per_cta = (
        cute.arch.WARP_SIZE * atom_layout_mnk[0] * atom_layout_mnk[1]
    )
    shared_mem_padding = 8
    elements_per_vector = 4

    return GemmSettings(
        tile_shape_mnk=tile_shape_mnk,
        tile_rows=tile_rows,
        tile_columns=tile_columns,
        tile_depth=tile_depth,
        atom_layout_mnk=atom_layout_mnk,
        threads_per_cta=threads_per_cta,
        vectorized_warp=VectorizedWarpPattern(
            mma_instruction_shape=instruction.value,
            shared_mem_padding=shared_mem_padding,
            elements_per_vector=elements_per_vector,
            vectorized_copy=vectorized_copy,
        ),
    )


@cute.jit
def launch_warp_gemm(
    tensor_a: cute.Tensor,
    tensor_b: cute.Tensor,
    tensor_c: cute.Tensor,
    *,
    settings: cutlass.Constexpr[GemmSettings],
) -> None:
    # MMA Layout
    """Build the tensor layouts and launch GEMM into the output tensor.

    Args:
        tensor_a: Global-memory tensor for operand A.
        tensor_b: Global-memory tensor for operand B.
        tensor_c: Output buffer for the result.
        settings: Compile-time tile and execution settings.
    """
    pattern = settings.vectorized_warp
    if cutlass.const_expr(pattern is None):
        raise ValueError("This launcher requires the vectorized warp pattern")

    mma_op = cute.nvgpu.warp.MmaF16BF16Op(
        ab_dtype=cutlass.Float16,
        acc_dtype=cutlass.Float32,
        shape_mnk=pattern.mma_instruction_shape,
    )

    permutation_mnk = (
        settings.atom_layout_mnk[0] * pattern.mma_instruction_shape[0],
        settings.atom_layout_mnk[1] * pattern.mma_instruction_shape[1] * 2,
        settings.atom_layout_mnk[2] * pattern.mma_instruction_shape[2],
    )

    tiled_mma = cute.make_tiled_mma(
        op_or_atom=mma_op,
        atom_layout_mnk=settings.atom_layout_mnk,
        permutation_mnk=permutation_mnk,
    )

    # SMEM layout
    padding = pattern.shared_mem_padding
    shared_a_layout = cute.make_layout(
        shape=(settings.tile_rows, settings.tile_depth),
        stride=(settings.tile_depth + padding, 1),
    )
    shared_b_layout = cute.make_layout(
        shape=(settings.tile_columns, settings.tile_depth),
        stride=(settings.tile_depth + padding, 1),
    )

    # B2 adds a vectorized alternative to the Lab 01 copies.
    tiled_copy_a, tiled_copy_b = None, None
    if cutlass.const_expr(pattern.vectorized_copy):
        elements_per_vector = pattern.elements_per_vector
        copy_atom_a = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            tensor_a.element_type,
            num_bits_per_copy=tensor_a.element_type.width * elements_per_vector,
        )
        copy_atom_b = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            tensor_b.element_type,
            num_bits_per_copy=tensor_b.element_type.width * elements_per_vector,
        )
        # K-major
        major_mode_size = settings.tile_depth // elements_per_vector
        thread_a = cute.make_layout(
            shape=(
                settings.threads_per_cta // major_mode_size,
                major_mode_size,
            ),
            stride=(major_mode_size, 1),
        )
        vector_a = cute.make_layout(
            shape=(1, elements_per_vector), stride=(0, 1)
        )

        tiled_copy_a = cute.make_tiled_copy_tv(copy_atom_a, thread_a, vector_a)
        tiled_copy_b = cute.make_tiled_copy_tv(copy_atom_b, thread_a, vector_a)

    # M, N, and K must be exact multiples of the CTA tile dimensions.
    grid_shape = (
        *cute.ceil_div(
            tensor_c.shape, (settings.tile_rows, settings.tile_columns)
        ),
        1,
    )
    warp_gemm_kernel(
        tensor_a,
        tensor_b,
        tensor_c,
        shared_a_layout,
        shared_b_layout,
        tiled_copy_a,
        tiled_copy_b,
        tiled_mma,
        settings=settings,
    ).launch(grid=grid_shape, block=(settings.threads_per_cta, 1, 1))


@cute.kernel
def warp_gemm_kernel(
    global_a: cute.Tensor,
    global_b: cute.Tensor,
    global_c: cute.Tensor,
    shared_a_layout: cute.Layout,
    shared_b_layout: cute.Layout,
    tiled_copy_a: cute.TiledCopy | None,
    tiled_copy_b: cute.TiledCopy | None,
    tiled_mma: cute.TiledMma,
    *,
    settings: cutlass.Constexpr[GemmSettings],
) -> None:
    """Compute the assigned GEMM tiles and write the output.

    Args:
        global_a: Global-memory tensor for operand A.
        global_b: Global-memory tensor for operand B.
        global_c: Output buffer for the result.
        shared_a_layout: Shared-memory tile layout for operand A.
        shared_b_layout: Shared-memory tile layout for operand B.
        tiled_copy_a: Thread mapping for loading operand A.
        tiled_copy_b: Thread mapping for loading operand B.
        tiled_mma: MMA operation and its thread layout.
        settings: Compile-time tile and execution settings.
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

    # Smem allocation and copy setup
    allocator = cutlass.utils.SmemAllocator()
    shared_a = allocator.allocate_tensor(
        cutlass.Float16, shared_a_layout, 16, None
    )
    shared_b = allocator.allocate_tensor(
        cutlass.Float16, shared_b_layout, 16, None
    )

    if cutlass.const_expr(tiled_copy_a is not None):
        assert tiled_copy_a is not None and tiled_copy_b is not None
        thread_copy_a = tiled_copy_a.get_slice(thread_index_x)
        thread_copy_b = tiled_copy_b.get_slice(thread_index_x)

        copy_global_a = thread_copy_a.partition_S(global_a_tile)
        copy_shared_a = thread_copy_a.partition_D(shared_a)
        copy_global_b = thread_copy_b.partition_S(global_b_tile)
        copy_shared_b = thread_copy_b.partition_D(shared_b)

    # Partition the operand and accumulator tensors across MMA threads.
    thread_mma = tiled_mma.get_slice(thread_index_x)
    thread_shared_a = thread_mma.partition_A(shared_a)
    thread_shared_b = thread_mma.partition_B(shared_b)

    thread_global_c = thread_mma.partition_C(global_c_tile)
    thread_register_a = tiled_mma.make_fragment_A(thread_shared_a)
    thread_register_b = tiled_mma.make_fragment_B(thread_shared_b)
    thread_register_c = tiled_mma.make_fragment_C(thread_global_c)

    # Shared memory to register copy
    shared_to_register_atom_a = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        global_a.element_type,
    )
    shared_to_register_atom_b = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        global_b.element_type,
    )

    shared_to_register_copy_a = cute.make_tiled_copy_A(
        shared_to_register_atom_a, tiled_mma
    )
    shared_to_register_copy_b = cute.make_tiled_copy_B(
        shared_to_register_atom_b, tiled_mma
    )

    thread_ldmatrix_a = shared_to_register_copy_a.get_slice(thread_index_x)
    thread_ldmatrix_b = shared_to_register_copy_b.get_slice(thread_index_x)
    thread_shared_a_copy_view = thread_ldmatrix_a.partition_S(shared_a)
    thread_register_a_copy_view = thread_ldmatrix_a.retile(thread_register_a)

    thread_shared_b_copy_view = thread_ldmatrix_b.partition_S(shared_b)
    thread_register_b_copy_view = thread_ldmatrix_b.retile(thread_register_b)

    # Main loop
    thread_register_c.fill(0.0)

    for reduction_tile_index in range(global_a.shape[1] // settings.tile_depth):
        # Load shared_a, shared_b: global memory -> shared memory
        if cutlass.const_expr(tiled_copy_a is None):
            # B1 keeps Lab 01's cooperative copies.
            copy_operand_tile(
                global_a_tile[None, None, reduction_tile_index],
                shared_a,
                settings.threads_per_cta,
            )
            copy_operand_tile(
                global_b_tile[None, None, reduction_tile_index],
                shared_b,
                settings.threads_per_cta,
            )
        else:
            # B2 changes only the operand copies.
            cute.copy(
                atom=tiled_copy_a,
                src=copy_global_a[None, None, None, reduction_tile_index],
                dst=copy_shared_a[None, None, None],
            )

            cute.copy(
                atom=tiled_copy_b,
                src=copy_global_b[None, None, None, reduction_tile_index],
                dst=copy_shared_b[None, None, None],
            )

        cute.arch.sync_threads()

        # Load shared_a -> register A
        cute.copy(
            atom=shared_to_register_copy_a,
            src=thread_shared_a_copy_view,
            dst=thread_register_a_copy_view,
        )

        cute.copy(
            atom=shared_to_register_copy_b,
            src=thread_shared_b_copy_view,
            dst=thread_register_b_copy_view,
        )

        # GEMM on register fragments
        cute.gemm(
            atom=tiled_mma,
            d=thread_register_c,
            a=thread_register_a,
            b=thread_register_b,
            c=thread_register_c,
        )

        cute.arch.sync_threads()

    # Store results
    atom_universal = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), global_c.element_type
    )

    thread_register_c_out = cute.make_fragment_like(
        thread_register_c, dtype=cutlass.Float16
    )

    for register_index in range(cute.size(thread_register_c_out)):
        thread_register_c_out[register_index] = cutlass.Float16(
            thread_register_c[register_index]
        )

    cute.copy(
        atom=atom_universal, src=thread_register_c_out, dst=thread_global_c
    )
