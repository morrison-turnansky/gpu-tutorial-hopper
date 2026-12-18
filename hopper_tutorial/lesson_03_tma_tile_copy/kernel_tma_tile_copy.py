"""Warp-level Tensor Core GEMM with TMA operand loads."""

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass.utils import hopper_helpers

from hopper_tutorial.utils.gemm_settings import (
    GemmSettings,
    TmaWarpPattern,
    WarpMmaInstruction,
)


def make_tma_warp_gemm_settings(
    cta_tiler: tuple[int, int, int] = (128, 128, 64),
    *,
    warp_layout_mn: tuple[int, int] = (2, 2),
    # The default selects mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
    mma_instruction_shape: WarpMmaInstruction | tuple[int, int, int] = (
        WarpMmaInstruction.M16N8K16
    ),
) -> GemmSettings:
    """Build the compile-time settings for the GEMM launch.

    Args:
        cta_tiler: CTA tile dimensions in M, N, K order.
        warp_layout_mn: Number of warps along the M and N tile dimensions.
        mma_instruction_shape: A WarpMmaInstruction member or its M/N/K tuple.

    Returns:
        The tile and execution settings for the standalone launcher.
    """
    instruction = WarpMmaInstruction(mma_instruction_shape)
    tile_shape_mnk = cta_tiler
    tile_rows, tile_columns, tile_depth = tile_shape_mnk
    atom_layout_mnk = (*warp_layout_mn, 1)
    warp_size = cute.arch.WARP_SIZE
    threads_per_cta = warp_size * atom_layout_mnk[0] * atom_layout_mnk[1]

    num_stages = 1
    assert num_stages == 1, (
        "Only single-stage TMA is supported in this implementation"
    )

    buffer_alignment_bytes = 1024

    return GemmSettings(
        tile_shape_mnk=tile_shape_mnk,
        tile_rows=tile_rows,
        tile_columns=tile_columns,
        tile_depth=tile_depth,
        atom_layout_mnk=atom_layout_mnk,
        threads_per_cta=threads_per_cta,
        tma_warp=TmaWarpPattern(
            mma_instruction_shape=instruction.value,
            num_stages=num_stages,
            buffer_alignment_bytes=buffer_alignment_bytes,
        ),
    )


@cute.jit
def launch_tma_warp_gemm(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    *,
    settings: cutlass.Constexpr[GemmSettings],
) -> None:
    """Build the tensor layouts and launch GEMM into the output tensor.

    Args:
        a: Left operand with shape (M, K).
        b: Right operand with shape (N, K), before transposition.
        c: Output buffer for the GEMM result.
        settings: Compile-time tile and execution settings.
    """
    pattern = settings.tma_warp
    if cutlass.const_expr(pattern is None):
        raise ValueError("This launcher requires the tma warp pattern")

    a_dtype = a.element_type
    b_dtype = b.element_type
    a_layout = cutlass_utils.LayoutEnum.from_tensor(a)
    b_layout = cutlass_utils.LayoutEnum.from_tensor(b)

    # Create swizzled layout: S<3,4,3> o 0 o ((8,8),(64,1),(1,1)):((64,512),(1,0),(0,0))
    a_shared_mem_layout_staged = hopper_helpers.make_smem_layout_a(
        a_layout=a_layout,
        mma_tiler_mnk=settings.tile_shape_mnk,
        a_dtype=a_dtype,
        num_stages=pattern.num_stages,
    )

    b_shared_mem_layout_staged = hopper_helpers.make_smem_layout_b(
        b_layout=b_layout,
        mma_tiler_mnk=settings.tile_shape_mnk,
        b_dtype=b_dtype,
        num_stages=pattern.num_stages,
    )

    tma_atom_a, tma_tensor_a = _make_tma_atoms_and_tensors(
        a,
        a_shared_mem_layout_staged,
        (settings.tile_rows, settings.tile_depth),
    )

    tma_atom_b, tma_tensor_b = _make_tma_atoms_and_tensors(
        b,
        b_shared_mem_layout_staged,
        (settings.tile_columns, settings.tile_depth),
    )

    @cute.struct
    class SharedStorage:
        """Describe the shared-memory buffers used by the kernel.

        Attributes:
            mainloop_barriers: Barrier slots for waiting on TMA operand loads.
            shared_a: Shared-memory buffer for tiles of operand A.
            shared_b: Shared-memory buffer for tiles of operand B.
        """

        mainloop_barriers: cute.struct.MemRange[
            cutlass.Int64, pattern.num_stages * 2
        ]
        shared_a: cute.struct.Align[
            cute.struct.MemRange[
                a_dtype, cute.cosize(a_shared_mem_layout_staged)
            ],
            pattern.buffer_alignment_bytes,
        ]
        shared_b: cute.struct.Align[
            cute.struct.MemRange[
                b_dtype, cute.cosize(b_shared_mem_layout_staged)
            ],
            pattern.buffer_alignment_bytes,
        ]

    #
    # MMA Layout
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

    # M, N, and K must be exact multiples of the CTA tile dimensions.
    grid_shape = (
        *cute.ceil_div(c.shape, (settings.tile_rows, settings.tile_columns)),
        1,
    )
    tma_warp_gemm_kernel(
        tma_atom_a,
        tma_tensor_a,
        tma_atom_b,
        tma_tensor_b,
        tiled_mma,
        c,
        a_shared_mem_layout_staged,
        b_shared_mem_layout_staged,
        settings=settings,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        shared_storage=SharedStorage,
    ).launch(grid=grid_shape, block=(settings.threads_per_cta, 1, 1))


@cute.kernel
def tma_warp_gemm_kernel(
    tma_atom_a: cute.CopyAtom,
    tma_coordinate_a: cute.Tensor,
    tma_atom_b: cute.CopyAtom,
    tma_coordinate_b: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tensor_c: cute.Tensor,
    a_shared_mem_layout_staged: cute.ComposedLayout,
    b_shared_mem_layout_staged: cute.ComposedLayout,
    *,
    settings: cutlass.Constexpr[GemmSettings],
    a_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    b_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    shared_storage: cutlass.Constexpr[cute.struct],
) -> None:
    # Thread, Block setup
    """Compute the assigned GEMM tiles and write the output.

    Args:
        tma_atom_a: TMA descriptor for operand A.
        tma_coordinate_a: TMA coordinate tensor for the left operand.
        tma_atom_b: TMA descriptor for operand B.
        tma_coordinate_b: TMA coordinate tensor for the right operand.
        tiled_mma: MMA operation and its thread layout.
        tensor_c: Output buffer for the result.
        a_shared_mem_layout_staged: Staged shared-memory layout for operand
            A.
        b_shared_mem_layout_staged: Staged shared-memory layout for operand
            B.
        settings: Compile-time tile and execution settings.
        a_dtype: Element type of the left operand.
        b_dtype: Element type of the right operand.
        shared_storage: Shared-memory storage descriptor for this tile.
    """
    warp_index = cute.arch.warp_idx()
    warp_index = cute.arch.make_warp_uniform(warp_index)

    if warp_index == 0:
        cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
        cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)

    block_index_x, block_index_y, _ = cute.arch.block_idx()
    thread_index_x, _, _ = cute.arch.thread_idx()

    # Smem allocation and copy setup
    a_shared_mem_layout = cute.slice_(
        a_shared_mem_layout_staged, (None, None, 0)
    )
    b_shared_mem_layout = cute.slice_(
        b_shared_mem_layout_staged, (None, None, 0)
    )

    shared_mem = cutlass.utils.SmemAllocator()
    storage = shared_mem.allocate(shared_storage)

    shared_a = storage.shared_a.get_tensor(
        layout=a_shared_mem_layout_staged.outer,
        swizzle=a_shared_mem_layout_staged.inner,
    )
    shared_b = storage.shared_b.get_tensor(
        layout=b_shared_mem_layout_staged.outer,
        swizzle=b_shared_mem_layout_staged.inner,
    )

    tile_coordinate_mnk = (block_index_x, block_index_y, None)

    global_a = cute.local_tile(
        tma_coordinate_a,
        settings.tile_shape_mnk,
        tile_coordinate_mnk,
        (1, None, 1),
    )

    global_b = cute.local_tile(
        tma_coordinate_b,
        settings.tile_shape_mnk,
        tile_coordinate_mnk,
        (None, 1, 1),
    )

    global_c = cute.local_tile(
        tensor_c, settings.tile_shape_mnk, tile_coordinate_mnk, (1, 1, None)
    )

    # TMA partition setup
    shared_a_for_tma_partition = cute.group_modes(shared_a, 0, 2)
    global_a_for_tma_partition = cute.group_modes(global_a, 0, 2)
    tma_shared_a, tma_global_a = cute.nvgpu.cpasync.tma_partition(
        tma_atom_a,
        0,
        cute.make_layout(1),
        shared_a_for_tma_partition,
        global_a_for_tma_partition,
    )

    shared_b_for_tma_partition = cute.group_modes(shared_b, 0, 2)
    global_b_for_tma_partition = cute.group_modes(global_b, 0, 2)
    tma_shared_b, tma_global_b = cute.nvgpu.cpasync.tma_partition(
        tma_atom_b,
        0,
        cute.make_layout(1),
        shared_b_for_tma_partition,
        global_b_for_tma_partition,
    )

    # Partition the operand and accumulator tensors across MMA threads.
    thread_mma = tiled_mma.get_slice(thread_index_x)

    shared_a_mma = cute.slice_(shared_a, (None, None, 0))
    shared_b_mma = cute.slice_(shared_b, (None, None, 0))

    thread_shared_a = thread_mma.partition_A(shared_a_mma)
    thread_shared_b = thread_mma.partition_B(shared_b_mma)

    thread_global_c = thread_mma.partition_C(global_c)
    thread_register_a = tiled_mma.make_fragment_A(thread_shared_a)
    thread_register_b = tiled_mma.make_fragment_B(thread_shared_b)
    thread_register_c = tiled_mma.make_fragment_C(thread_global_c)

    # Shared memory to register copy
    shared_to_register_atom_a = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        a_dtype,
    )
    shared_to_register_atom_b = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        b_dtype,
    )

    shared_to_register_copy_a = cute.make_tiled_copy_A(
        shared_to_register_atom_a, tiled_mma
    )
    shared_to_register_copy_b = cute.make_tiled_copy_B(
        shared_to_register_atom_b, tiled_mma
    )

    thread_ldmatrix_a = shared_to_register_copy_a.get_slice(thread_index_x)
    thread_ldmatrix_b = shared_to_register_copy_b.get_slice(thread_index_x)
    thread_shared_a_copy_view = thread_ldmatrix_a.partition_S(shared_a_mma)
    thread_register_a_copy_view = thread_ldmatrix_a.retile(thread_register_a)

    thread_shared_b_copy_view = thread_ldmatrix_b.partition_S(shared_b_mma)
    thread_register_b_copy_view = thread_ldmatrix_b.retile(thread_register_b)

    tma_transaction_bytes = cute.size_in_bytes(
        a_dtype, a_shared_mem_layout
    ) + cute.size_in_bytes(b_dtype, b_shared_mem_layout)

    barrier_pointer = storage.mainloop_barriers.data_ptr()

    # Main loop
    thread_register_c.fill(0.0)

    if warp_index == 0 and thread_index_x == 0:
        # One thread registers the expected TMA completion bytes.
        cute.arch.mbarrier_init(barrier_pointer, cnt=1)
        cute.arch.mbarrier_init_fence()
    # Make sure the mbarrier initialization is visible to all threads
    cute.arch.sync_threads()

    # The phase toggles after both operand transfers complete.
    phase = 0

    for reduction_tile_index in range(
        tma_coordinate_a.shape[1] // settings.tile_depth
    ):
        # CuTe elects the issuing lane within the first warp.
        if warp_index == 0:
            cute.copy(
                tma_atom_a,
                tma_global_a[None, reduction_tile_index],
                tma_shared_a[None, 0],
                tma_bar_ptr=barrier_pointer,
            )

            cute.copy(
                tma_atom_b,
                tma_global_b[None, reduction_tile_index],
                tma_shared_b[None, 0],
                tma_bar_ptr=barrier_pointer,
            )

            if thread_index_x == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    barrier_pointer,
                    tma_transaction_bytes,
                )

        cute.arch.mbarrier_wait(barrier_pointer, phase)

        # Flip the phase using XOR
        phase ^= 1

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

        cute.gemm(
            atom=tiled_mma,
            d=thread_register_c,
            a=thread_register_a,
            b=thread_register_b,
            c=thread_register_c,
        )

        cute.arch.sync_threads()

    atom_universal = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), tensor_c.element_type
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


def _make_tma_atoms_and_tensors(
    tensor: cute.Tensor,
    shared_mem_layout_staged: cute.ComposedLayout,
    shared_mem_tile: tuple[int, int],
) -> tuple[cute.CopyAtom, cute.Tensor]:
    """Build a TMA load descriptor for one operand.

    Args:
        tensor: Global-memory tensor used to build the load descriptor.
        shared_mem_layout_staged: Shared-memory layout including its
            pipeline stage mode.
        shared_mem_tile: Shape of one shared-memory operand tile.

    Returns:
        The TMA copy atom and its coordinate tensor.
    """
    op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
    shared_mem_layout = cute.slice_(shared_mem_layout_staged, (None, None, 0))
    tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
        op,
        tensor,
        shared_mem_layout,
        shared_mem_tile,
    )
    return tma_atom, tma_tensor
