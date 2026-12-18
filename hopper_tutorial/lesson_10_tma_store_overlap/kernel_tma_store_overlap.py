"""Overlap a persistent TMA output store with the next output tile."""

from collections.abc import Callable
from functools import partial
from typing import TypedDict

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass.cute.runtime import from_dlpack
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineTmaAsync,
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)
from cutlass.utils import hopper_helpers
from typing_extensions import Unpack

from hopper_tutorial.utils.gemm_settings import (
    GemmSettings,
    PipelinedWarpgroupPattern,
    WgmmaInstructionWidth,
)


class GemmConfiguration(TypedDict, total=False):
    """Keyword options forwarded to the Hopper GEMM settings factory.

    Attributes:
        epilogue: Output-store mode: direct, plain TMA, or swizzled TMA.
        group_m: Number of neighboring output tile rows in a traversal group.
        resident_ctas: Maximum resident CTAs. Zero uses one CTA per tile.
        tma_store: Dedicated swizzled TMA store with sync or overlap waits.
        stages: Number of shared-memory stages requested for the operands.
        cta_tiler: Requested CTA tile extents in M, N, K order.
        mma_instruction_columns: Columns per WGMMA instruction. By default,
            use the CTA tile width.
        num_mma_warp_groups: Override for the number of consumer warpgroups. If
            omitted, infer it from the tile.
    """

    epilogue: str | None
    group_m: int
    resident_ctas: int
    tma_store: str | None
    stages: int | None
    cta_tiler: tuple[int, int, int]
    num_mma_warp_groups: int | None
    mma_instruction_columns: WgmmaInstructionWidth | None


def make_hopper_gemm_settings(
    resident_ctas: int = 0,
    *,
    group_m: int = 8,
    stages: int | None = None,
    cta_tiler: tuple[int, int, int] = (128, 256, 64),
    num_mma_warp_groups: int | None = None,
    mma_instruction_columns: WgmmaInstructionWidth | None = None,
    epilogue: str | None = None,
    tma_store: str | None = None,  # user choice: Sync, overlap, or use epilogue
) -> GemmSettings:
    """Build the compile-time settings for the GEMM launch.

    Args:
        resident_ctas: Maximum resident CTAs. Zero uses one CTA per tile.
        tma_store: Dedicated swizzled TMA store with sync or overlap waits.
        group_m: Number of adjacent tile rows in a traversal group.
        stages: Number of shared-memory stages for the operands.
        cta_tiler: CTA tile dimensions in M, N, K order.
        mma_instruction_columns: Columns per WGMMA instruction. By default,
            use the CTA tile width.
        num_mma_warp_groups: MMA warpgroups per CTA, inferred from the tile
            when omitted.
        epilogue: Output storage variant to use.

    Returns:
        The tile and execution settings for the standalone launcher.
    """
    if resident_ctas < 0:
        raise ValueError("Resident CTA count must be nonnegative")
    if tma_store not in (None, "sync", "overlap"):
        raise ValueError("Choose sync or overlap for a dedicated TMA store")
    if tma_store is not None and resident_ctas == 0:
        raise ValueError(
            "Dedicated TMA stores require a positive resident CTA count"
        )
    if epilogue is None:
        epilogue = "direct" if tma_store is None else "tma_swizzle"
    if tma_store is not None and epilogue != "tma_swizzle":
        raise ValueError(
            "Dedicated TMA stores require the swizzled TMA epilogue"
        )
    if stages is None:
        stages = 4 if tma_store is None else 3
    if epilogue not in ("direct", "tma", "tma_swizzle"):
        raise ValueError("Choose direct, tma, or tma_swizzle for the epilogue")
    tile_shape_mnk = cta_tiler
    tile_rows, tile_columns, tile_depth = tile_shape_mnk

    if num_mma_warp_groups is None:
        num_mma_warp_groups = 2 if tile_rows > 64 and tile_columns > 64 else 1
    if num_mma_warp_groups not in (1, 2):
        raise ValueError("Choose one or two MMA warpgroups")
    atom_layout_mnk = (num_mma_warp_groups, 1, 1)

    threads_per_warp = 32
    threads_per_warp_group = 128  # 4 warps per warp group

    # Warp specialization: N MMA warp groups + 1 TMA warp
    num_mma_warps = num_mma_warp_groups * 4
    mma_warp_ids = tuple(range(num_mma_warps))
    tma_warp_id = num_mma_warps
    threads_per_cta = threads_per_warp * len((*mma_warp_ids, tma_warp_id))

    num_stages = stages
    buffer_alignment_bytes = 1024

    return GemmSettings(
        tile_shape_mnk=tile_shape_mnk,
        tile_rows=tile_rows,
        tile_columns=tile_columns,
        tile_depth=tile_depth,
        atom_layout_mnk=atom_layout_mnk,
        threads_per_cta=threads_per_cta,
        pipelined_warpgroup=PipelinedWarpgroupPattern(
            threads_per_warp_group=threads_per_warp_group,
            num_mma_warp_groups=num_mma_warp_groups,
            num_mma_warps=num_mma_warps,
            mma_warp_ids=mma_warp_ids,
            tma_warp_id=tma_warp_id,
            group_m=group_m,
            num_stages=num_stages,
            buffer_alignment_bytes=buffer_alignment_bytes,
            mma_instruction_columns=mma_instruction_columns,
            epilogue=epilogue,
            resident_ctas=resident_ctas,
            tma_store=tma_store,
        ),
    )


@cute.jit
def launch_hopper_gemm(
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
    pattern = settings.pipelined_warpgroup
    if cutlass.const_expr(pattern is None):
        raise ValueError(
            "This launcher requires the pipelined warpgroup pattern"
        )

    a_dtype = a.element_type
    b_dtype = b.element_type
    accumulator_dtype = cutlass.Float32
    a_layout = cutlass_utils.LayoutEnum.from_tensor(a)
    b_layout = cutlass_utils.LayoutEnum.from_tensor(b)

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

    tma_atom_c, tma_tensor_c, c_shared_mem_layout = None, None, None
    dedicated_output = pattern.tma_store is not None
    if cutlass.const_expr(pattern.epilogue != "direct" or dedicated_output):
        c_tile = (settings.tile_rows, settings.tile_columns)
        c_layout = cutlass_utils.LayoutEnum.from_tensor(c)
        if cutlass.const_expr(not c_layout.is_n_major_c()):
            raise ValueError("The stmatrix epilogues require row-major output")
        if cutlass.const_expr(
            pattern.epilogue == "tma_swizzle" or dedicated_output
        ):
            c_shared_mem_staged = hopper_helpers.make_smem_layout_epi(
                c.element_type,
                c_layout,
                c_tile,
                1,
            )
            c_shared_mem_layout = cute.slice_(
                c_shared_mem_staged, (None, None, 0)
            )
        else:
            c_shared_mem_layout = cute.make_layout(
                c_tile, stride=(settings.tile_columns, 1)
            )
        if cutlass.const_expr(
            not dedicated_output
            and cute.size_in_bytes(c.element_type, c_shared_mem_layout)
            > cute.size_in_bytes(b_dtype, b_shared_mem_layout_staged)
        ):
            raise ValueError("The shared B buffer is too small to stage C")
        tma_atom_c, tma_tensor_c = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
            c,
            c_shared_mem_layout,
            c_tile,
        )

    @cute.struct
    class SharedStorage:
        """Describe the shared-memory buffers used by the kernel.

        Attributes:
            mainloop_barriers: Barrier storage for producer and consumer
                handoffs across the pipeline stages.
            shared_a: Shared-memory buffer for tiles of operand A.
            shared_b: Shared-memory buffer for tiles of operand B.
            shared_c: Dedicated staging buffer for the TMA output, if used.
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

        shared_c: cute.struct.Align[
            cute.struct.MemRange[
                c.element_type,
                0 if not dedicated_output else cute.cosize(c_shared_mem_layout),
            ],
            pattern.buffer_alignment_bytes,
        ]

    tiled_mma = hopper_helpers.make_trivial_tiled_mma(
        a_dtype,
        b_dtype,
        a_layout.sm90_mma_major_mode(),
        b_layout.sm90_mma_major_mode(),
        accumulator_dtype,
        settings.atom_layout_mnk,
        tiler_mn=(64, settings.wgmma_instruction_columns),
    )

    m, n = c.shape[-2:]
    if cutlass.const_expr(pattern.resident_ctas > 0):
        grid_shape = (
            min(
                pattern.resident_ctas,
                (m // settings.tile_rows) * (n // settings.tile_columns),
            ),
            1,
            1,
        )
    else:
        grid_shape = (m // settings.tile_rows, n // settings.tile_columns, 1)
    hopper_gemm_kernel(
        tma_atom_a,
        tma_tensor_a,
        tma_atom_b,
        tma_tensor_b,
        tiled_mma,
        c,
        a_shared_mem_layout_staged,
        b_shared_mem_layout_staged,
        tma_atom_c,
        tma_tensor_c,
        c_shared_mem_layout,
        settings=settings,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        accumulator_dtype=accumulator_dtype,
        shared_storage=SharedStorage,
    ).launch(
        grid=grid_shape,
        block=(settings.threads_per_cta, 1, 1),
    )


@cute.kernel
def hopper_gemm_kernel(
    tma_atom_a: cute.CopyAtom,
    tma_coordinate_a: cute.Tensor,
    tma_atom_b: cute.CopyAtom,
    tma_coordinate_b: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tensor_c: cute.Tensor,
    a_shared_mem_layout_staged: cute.ComposedLayout,
    b_shared_mem_layout_staged: cute.ComposedLayout,
    tma_atom_c: cute.CopyAtom | None,
    tma_tensor_c: cute.Tensor | None,
    c_shared_mem_layout: cute.Layout | cute.ComposedLayout | None,
    *,
    settings: cutlass.Constexpr[GemmSettings],
    a_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    b_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    accumulator_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    shared_storage: cutlass.Constexpr[cute.struct],
) -> None:
    # Thread, Block setup
    """Compute the assigned GEMM tiles and write the output.

    Args:
        tma_atom_a: TMA descriptor for operand A.
        tma_coordinate_a: TMA coordinate tensor for operand A.
        tma_atom_b: TMA descriptor for operand B.
        tma_coordinate_b: TMA coordinate tensor for operand B.
        tiled_mma: MMA operation and its thread layout.
        tensor_c: Output buffer for the result.
        a_shared_mem_layout_staged: Staged shared-memory layout for operand
            A.
        b_shared_mem_layout_staged: Staged shared-memory layout for operand
            B.
        tma_atom_c: TMA descriptor for the output store.
        tma_tensor_c: TMA coordinate tensor for the output store, if used.
        c_shared_mem_layout: Shared-memory layout for the output tile, if
            used.
        settings: Compile-time tile and execution settings.
        a_dtype: Element type of the left operand.
        b_dtype: Element type of the right operand.
        accumulator_dtype: Element type of the MMA accumulators.
        shared_storage: Shared-memory storage descriptor for this tile.
    """
    pattern = settings.pipelined_warpgroup

    warp_index = cute.arch.warp_idx()
    warp_index = cute.arch.make_warp_uniform(warp_index)

    block_index_x, block_index_y, _ = cute.arch.block_idx()
    output = tensor_c
    thread_index_x, _, _ = cute.arch.thread_idx()

    is_mma_warp = warp_index <= pattern.mma_warp_ids[-1]
    is_tma_warp = warp_index == pattern.tma_warp_id

    if is_tma_warp:
        cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
        cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)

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

    barrier_pointer = storage.mainloop_barriers.data_ptr()
    rows = output.shape[0] // settings.tile_rows
    columns = output.shape[1] // settings.tile_columns
    first_tile = block_index_y * rows + block_index_x
    last_tile = first_tile + 1
    tile_stride = 1
    if cutlass.const_expr(pattern.resident_ctas > 0):
        first_tile = block_index_x
        last_tile = rows * columns
        tile_stride, _, _ = cute.arch.grid_dim()

    # Partition the operand and accumulator tensors across MMA threads.
    warp_group_index = cute.arch.make_warp_uniform(
        cutlass.min(
            thread_index_x // pattern.threads_per_warp_group,
            pattern.num_mma_warp_groups - 1,
        )
    )
    warp_group_thread_layout = cute.make_layout(
        pattern.num_mma_warp_groups, stride=pattern.threads_per_warp_group
    )
    thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_index))

    tma_transaction_bytes = cute.size_in_bytes(
        a_dtype, a_shared_mem_layout
    ) + cute.size_in_bytes(b_dtype, b_shared_mem_layout)

    dedicated_output = pattern.tma_store is not None
    mainloop_pipeline = _make_pipeline(
        barrier_pointer, tma_transaction_bytes, settings=settings
    )
    producer_state = make_pipeline_state(
        PipelineUserType.Producer, pattern.num_stages
    )
    consumer_state = make_pipeline_state(
        PipelineUserType.Consumer, pattern.num_stages
    )
    pipeline_init_wait(cluster_shape_mn=(1, 1))

    for tile in range(first_tile, last_tile, tile_stride):
        # The dedicated C buffer lets the A/B ring keep its state across tiles.
        if cutlass.const_expr(
            pattern.resident_ctas > 0 and not dedicated_output
        ):
            if tile != first_tile:
                mainloop_pipeline = _make_pipeline(
                    barrier_pointer, tma_transaction_bytes, settings=settings
                )
                producer_state = make_pipeline_state(
                    PipelineUserType.Producer, pattern.num_stages
                )
                consumer_state = make_pipeline_state(
                    PipelineUserType.Consumer, pattern.num_stages
                )
                pipeline_init_wait(cluster_shape_mn=(1, 1))

        tile_m = tile % rows
        tile_n = tile // rows
        # Group neighboring tile rows so consecutive CTAs can reuse A in L2.
        if cutlass.const_expr(pattern.group_m > 1):
            group_size = pattern.group_m * columns
            first_row = tile // group_size * pattern.group_m
            height = cutlass.min(pattern.group_m, rows - first_row)
            offset = tile % group_size
            tile_m = first_row + offset % height
            tile_n = offset // height
        tile_coordinate_mnk = (tile_m, tile_n, None)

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
            output, settings.tile_shape_mnk, tile_coordinate_mnk, (1, 1, None)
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

        thread_global_c = thread_mma.partition_C(global_c)
        thread_shared_a = thread_mma.partition_A(shared_a)
        thread_shared_b = thread_mma.partition_B(shared_b)
        thread_register_a = tiled_mma.make_fragment_A(thread_shared_a)
        thread_register_b = tiled_mma.make_fragment_B(thread_shared_b)

        accumulator_shape = thread_global_c.shape
        accumulators = cute.make_rmem_tensor(
            accumulator_shape, accumulator_dtype
        )

        # Main loop
        k_tiles = cute.ceil_div(tma_coordinate_a.shape[1], settings.tile_depth)

        # The producer fills available slots, then waits for the consumer to free one.
        if is_tma_warp:
            for reduction_tile_index in range(k_tiles):
                mainloop_pipeline.producer_acquire(producer_state)

                cute.copy(
                    tma_atom_a,
                    tma_global_a[None, reduction_tile_index],
                    tma_shared_a[None, producer_state.index],
                    tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                        producer_state
                    ),
                )
                cute.copy(
                    tma_atom_b,
                    tma_global_b[None, reduction_tile_index],
                    tma_shared_b[None, producer_state.index],
                    tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                        producer_state
                    ),
                )

                mainloop_pipeline.producer_commit(producer_state)
                producer_state.advance()

        # MMA warps (consumer)
        if is_mma_warp:
            tiled_mma.set(
                cute.nvgpu.warpgroup.Field.ACCUMULATE, False
            )  # accumulator fill(0)

            for reduction_tile_index in range(k_tiles):
                mainloop_pipeline.consumer_wait(consumer_state)

                cute.nvgpu.warpgroup.fence()

                for k_block_index in cutlass.range_constexpr(
                    settings.tile_depth // tiled_mma.shape_mnk[2]
                ):
                    cute.gemm(
                        tiled_mma,
                        accumulators,
                        thread_register_a[
                            None, None, k_block_index, consumer_state.index
                        ],
                        thread_register_b[
                            None, None, k_block_index, consumer_state.index
                        ],
                        accumulators,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)
                mainloop_pipeline.consumer_release(consumer_state)
                consumer_state.advance()

        if is_mma_warp:
            thread_register_c_out = cute.make_fragment_like(
                accumulators, dtype=output.element_type
            )

            for register_index in range(cute.size(thread_register_c_out)):
                thread_register_c_out[register_index] = output.element_type(
                    accumulators[register_index]
                )

            if cutlass.const_expr(
                pattern.epilogue == "direct" and not dedicated_output
            ):
                thread_mma_store = tiled_mma.get_slice(thread_index_x)
                thread_global_c_store = thread_mma_store.partition_C(global_c)
                atom_universal = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    output.element_type,
                )
                cute.copy(
                    atom_universal, thread_register_c_out, thread_global_c_store
                )
            else:
                consumer_threads = (
                    pattern.num_mma_warp_groups * pattern.threads_per_warp_group
                )
                if cutlass.const_expr(pattern.tma_store == "overlap"):
                    # The issuing warp waits until TMA is done reading the old C.
                    if warp_index == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                # Rendezvous before writing C. The B-alias path also needs
                # all consumers to finish reading B before it can do so.
                cute.arch.barrier(
                    barrier_id=1, number_of_threads=consumer_threads
                )
                if cutlass.const_expr(dedicated_output):
                    shared_c = storage.shared_c.get_tensor(
                        layout=c_shared_mem_layout.outer,  # type: ignore[union-attr]
                        swizzle=c_shared_mem_layout.inner,  # type: ignore[union-attr]
                    )
                else:
                    output_pointer = cute.recast_ptr(
                        storage.shared_b.data_ptr(), dtype=output.element_type
                    )
                    if cutlass.const_expr(pattern.epilogue == "tma_swizzle"):
                        output_pointer = cute.recast_ptr(
                            output_pointer,
                            swizzle_=c_shared_mem_layout.inner,  # type: ignore[union-attr]
                        )
                        shared_c = cute.make_tensor(
                            output_pointer,
                            c_shared_mem_layout.outer,  # type: ignore[union-attr]
                        )
                    else:
                        shared_c = cute.make_tensor(
                            output_pointer, c_shared_mem_layout
                        )

                store_atom = cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4),
                    output.element_type,
                )
                store_copy = cute.make_tiled_copy_C(store_atom, tiled_mma)
                store_thread = store_copy.get_slice(thread_index_x)
                cute.copy(
                    store_copy,
                    store_thread.retile(thread_register_c_out),
                    store_thread.partition_D(shared_c),
                )

                # Make each thread's stores visible to TMA, then rendezvous
                # before the first consumer warp issues the output transfer.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(
                    barrier_id=1, number_of_threads=consumer_threads
                )
                if warp_index == 0:
                    global_c_tma = cute.local_tile(
                        tma_tensor_c,
                        settings.tile_shape_mnk,
                        tile_coordinate_mnk,
                        (1, 1, None),
                    )
                    thread_shared_c, thread_global_c_tma = (
                        cute.nvgpu.cpasync.tma_partition(
                            tma_atom_c,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(shared_c, 0, 2),
                            cute.group_modes(global_c_tma, 0, 2),
                        )
                    )
                    cute.copy(tma_atom_c, thread_shared_c, thread_global_c_tma)
                    cute.arch.cp_async_bulk_commit_group()
                    if cutlass.const_expr(pattern.tma_store != "overlap"):
                        cute.arch.cp_async_bulk_wait_group(0, read=False)
                if cutlass.const_expr(pattern.tma_store != "overlap"):
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=consumer_threads
                    )

        if cutlass.const_expr(
            pattern.resident_ctas > 0 and not dedicated_output
        ):
            # Wait for the epilogue before the producer can refill B and
            # before any warp can reinitialize the pipeline for the next tile.
            cute.arch.sync_threads()

    if cutlass.const_expr(pattern.tma_store == "overlap"):
        # The last store has no successor to wait for it.
        if warp_index == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=False)


@cute.jit
def _make_pipeline(
    barrier_pointer: cute.Pointer,
    tma_transaction_bytes: int,
    *,
    settings: cutlass.Constexpr[GemmSettings],
) -> PipelineTmaAsync:
    # Pipeline: TMA warp is producer, MMA warps are consumers
    """Create the TMA pipeline and initialize its shared barriers.

    Args:
        barrier_pointer: Shared-memory pointer to the first pipeline
            barrier.
        tma_transaction_bytes: Number of bytes transferred into each
            pipeline stage.
        settings: Compile-time tile and execution settings.

    Returns:
        The initialized producer-consumer pipeline.
    """
    pattern = settings.pipelined_warpgroup

    mainloop_pipeline = PipelineTmaAsync.create(
        num_stages=pattern.num_stages,
        producer_group=CooperativeGroup(Agent.Thread, 1),
        consumer_group=CooperativeGroup(Agent.Thread, pattern.num_mma_warps),
        barrier_storage=barrier_pointer,
        tx_count=tma_transaction_bytes,
        cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        defer_sync=True,
    )

    pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
    return mainloop_pipeline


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


def compile_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    **configuration: Unpack[GemmConfiguration],
) -> Callable[[], object]:
    """Compile GEMM and bind its arguments for repeated launches.

    Args:
        a: Left operand with shape (M, K).
        b: Right operand with shape (N, K), before transposition.
        out: Output buffer written by the launch.
        **configuration: Keyword options forwarded to the GEMM settings factory.

    Returns:
        A callable with the tensor arguments already bound.
    """
    settings = make_hopper_gemm_settings(**configuration)
    pattern = settings.pipelined_warpgroup
    assert pattern is not None

    m, n = out.shape[-2:]
    if m % settings.tile_rows or n % settings.tile_columns:
        raise ValueError("Benchmarks require complete CTA tiles")
    if (
        pattern.epilogue != "direct" or pattern.tma_store is not None
    ) and out.element_size() != 2:
        raise ValueError("The stmatrix epilogues require 16-bit output")
    tensors = tuple(
        from_dlpack(tensor, assumed_align=16) for tensor in (a, b, out)
    )
    compiled = cute.compile(launch_hopper_gemm, *tensors, settings=settings)
    return partial(compiled, *tensors)
