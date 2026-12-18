"""Hopper GEMM with configurable WGMMA and CTA scheduling."""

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


class GemmOptions(TypedDict, total=False):
    """Optional settings shared by the default and per-case GEMM configurations.

    Attributes:
        cta_tiler: Requested CTA tile extents in M, N, K order.
        mma_instruction_columns: Columns per WGMMA instruction. By default,
            use the CTA tile width.
        num_mma_warp_groups: Override for the number of consumer warpgroups. If
            omitted, infer it from the tile.
        group_m: Number of neighboring output tile rows in a traversal group.
        resident_ctas: Number of resident CTAs for persistent scheduling. Zero
            uses one CTA per output tile.
    """

    cta_tiler: tuple[int, int, int]
    num_mma_warp_groups: int | None
    mma_instruction_columns: WgmmaInstructionWidth | None
    group_m: int
    resident_ctas: int


class GemmConfiguration(GemmOptions):
    """Complete keyword options forwarded to the Hopper GEMM settings factory.

    Attributes:
        stages: Number of shared-memory stages requested for the operands.
    """

    stages: int


class GemmOverrides(GemmOptions, total=False):
    """Overrides for the final lesson's default GEMM configuration.

    Attributes:
        stages: Number of shared-memory stages requested for the operands.
    """

    stages: int


class LocalGemmConfiguration(GemmConfiguration, total=False):
    """Local GEMM options, including a split-K slice count.

    Attributes:
        split_k: Number of disjoint K ranges computed as separate partial
            results.
    """

    split_k: int


def make_hopper_gemm_settings(
    stages: int,
    cta_tiler: tuple[int, int, int] = (128, 256, 64),
    *,
    num_mma_warp_groups: int | None = None,
    mma_instruction_columns: WgmmaInstructionWidth | None = None,
    group_m: int = 1,
    resident_ctas: int = 0,
    split_k: int = 1,
) -> GemmSettings:
    """Build the compile-time settings for the GEMM launch.

    Args:
        stages: Number of shared-memory stages for the operands.
        cta_tiler: CTA tile dimensions in M, N, K order.
        mma_instruction_columns: Columns per WGMMA instruction. By default,
            use the CTA tile width.
        num_mma_warp_groups: MMA warpgroups per CTA, inferred from the tile
            when omitted.
        group_m: Number of adjacent tile rows in a traversal group.
        resident_ctas: Number of resident CTAs for persistent scheduling.
        split_k: Number of disjoint K slices assigned to CTAs.

    Returns:
        The tile and execution settings for the standalone launcher.
    """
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

    if stages < 1:
        raise ValueError("Choose at least one A/B stage")
    if resident_ctas and split_k != 1:
        raise ValueError(
            "Persistent scheduling requires an unsplit K dimension"
        )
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
            resident_ctas=resident_ctas,
            split_k=split_k,
            group_m=group_m,
            num_stages=num_stages,
            buffer_alignment_bytes=buffer_alignment_bytes,
            mma_instruction_columns=mma_instruction_columns,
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

    @cute.struct
    class SharedStorage:
        """Describe the shared-memory buffers used by the kernel.

        Attributes:
            mainloop_barriers: Barrier storage for producer and consumer
                handoffs across the pipeline stages.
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
        grid_shape = (
            m // settings.tile_rows,
            n // settings.tile_columns,
            pattern.split_k,
        )
    hopper_gemm_kernel(
        tma_atom_a,
        tma_tensor_a,
        tma_atom_b,
        tma_tensor_b,
        tiled_mma,
        c,
        a_shared_mem_layout_staged,
        b_shared_mem_layout_staged,
        settings=settings,
        shared_storage=SharedStorage,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        accumulator_dtype=accumulator_dtype,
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
    *,
    settings: cutlass.Constexpr[GemmSettings],
    shared_storage: cutlass.Constexpr[cute.struct],
    a_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    b_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    accumulator_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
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
        settings: Compile-time tile and execution settings.
        shared_storage: Shared-memory storage descriptor for this tile.
        a_dtype: Element type of the left operand.
        b_dtype: Element type of the right operand.
        accumulator_dtype: Element type of the MMA accumulators.
    """
    pattern = settings.pipelined_warpgroup

    warp_index = cute.arch.warp_idx()
    warp_index = cute.arch.make_warp_uniform(warp_index)

    block_index_x, block_index_y, split_index = cute.arch.block_idx()
    output = tensor_c
    if cutlass.const_expr(pattern.split_k > 1):
        output = tensor_c[split_index, None, None]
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
    if cutlass.const_expr(pattern.resident_ctas > 0):
        rows = output.shape[0] // settings.tile_rows
        columns = output.shape[1] // settings.tile_columns
        grid_x, _, _ = cute.arch.grid_dim()
        for tile in range(block_index_x, rows * columns, grid_x):
            _run_tile(
                tma_atom_a,
                tma_coordinate_a,
                tma_atom_b,
                tma_coordinate_b,
                tiled_mma,
                output,
                shared_a,
                shared_b,
                a_shared_mem_layout,
                b_shared_mem_layout,
                barrier_pointer,
                tile % rows,
                tile // rows,
                split_index,
                thread_index_x,
                is_tma_warp,
                is_mma_warp,
                settings=settings,
                a_dtype=a_dtype,
                b_dtype=b_dtype,
                accumulator_dtype=accumulator_dtype,
            )
            # All warps finish the tile before reinitializing shared barriers.
            cute.arch.sync_threads()
    else:
        _run_tile(
            tma_atom_a,
            tma_coordinate_a,
            tma_atom_b,
            tma_coordinate_b,
            tiled_mma,
            output,
            shared_a,
            shared_b,
            a_shared_mem_layout,
            b_shared_mem_layout,
            barrier_pointer,
            block_index_x,
            block_index_y,
            split_index,
            thread_index_x,
            is_tma_warp,
            is_mma_warp,
            settings=settings,
            a_dtype=a_dtype,
            b_dtype=b_dtype,
            accumulator_dtype=accumulator_dtype,
        )


@cute.jit
def _run_tile(
    tma_atom_a: cute.CopyAtom,
    tma_coordinate_a: cute.Tensor,
    tma_atom_b: cute.CopyAtom,
    tma_coordinate_b: cute.Tensor,
    tiled_mma: cute.TiledMma,
    output: cute.Tensor,
    shared_a: cute.Tensor,
    shared_b: cute.Tensor,
    a_shared_mem_layout: cute.Layout,
    b_shared_mem_layout: cute.Layout,
    barrier_pointer: cute.Pointer,
    block_index_x: cutlass.Int32,
    block_index_y: cutlass.Int32,
    split_index: cutlass.Int32,
    thread_index_x: cutlass.Int32,
    is_tma_warp: cutlass.Boolean,
    is_mma_warp: cutlass.Boolean,
    *,
    settings: cutlass.Constexpr[GemmSettings],
    a_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    b_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
    accumulator_dtype: cutlass.Constexpr[type[cutlass.Numeric]],
) -> None:
    """Run the producer and consumer work for one output tile.

    Args:
        tma_atom_a: TMA descriptor for operand A.
        tma_coordinate_a: TMA coordinate tensor for operand A.
        tma_atom_b: TMA descriptor for operand B.
        tma_coordinate_b: TMA coordinate tensor for operand B.
        tiled_mma: MMA operation and its thread layout.
        output: Global-memory destination for the GEMM result.
        shared_a: Shared-memory tile for operand A.
        shared_b: Shared-memory tile for operand B.
        a_shared_mem_layout: Shared-memory tile layout for operand A.
        b_shared_mem_layout: Shared-memory tile layout for operand B.
        barrier_pointer: Shared-memory pointer to the first pipeline
            barrier.
        block_index_x: M coordinate of the CTA.
        block_index_y: N coordinate of the CTA.
        split_index: K slice assigned to this CTA.
        thread_index_x: Thread index within the CTA.
        is_tma_warp: Whether this warp produces operand tiles.
        is_mma_warp: Whether this warp consumes tiles for MMA.
        settings: Compile-time tile and execution settings.
        a_dtype: Element type of the left operand.
        b_dtype: Element type of the right operand.
        accumulator_dtype: Element type of the MMA accumulators.
    """
    pattern = settings.pipelined_warpgroup

    # Group neighboring tile rows to reuse operands in L2.
    if cutlass.const_expr(pattern.group_m > 1):
        rows = output.shape[0] // settings.tile_rows
        columns = output.shape[1] // settings.tile_columns
        tile_id = block_index_y * rows + block_index_x
        first_row = (tile_id // (pattern.group_m * columns)) * pattern.group_m
        height = cutlass.min(pattern.group_m, rows - first_row)
        offset = tile_id % (pattern.group_m * columns)
        block_index_x = first_row + offset % height
        block_index_y = offset // height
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

    thread_global_c = thread_mma.partition_C(global_c)
    thread_shared_a = thread_mma.partition_A(shared_a)
    thread_shared_b = thread_mma.partition_B(shared_b)
    thread_register_a = tiled_mma.make_fragment_A(thread_shared_a)
    thread_register_b = tiled_mma.make_fragment_B(thread_shared_b)

    accumulator_shape = thread_global_c.shape
    accumulators = cute.make_rmem_tensor(accumulator_shape, accumulator_dtype)

    tma_transaction_bytes = cute.size_in_bytes(
        a_dtype, a_shared_mem_layout
    ) + cute.size_in_bytes(b_dtype, b_shared_mem_layout)

    # Pipeline: TMA warp is producer, MMA warps are consumers
    mainloop_pipeline = PipelineTmaAsync.create(
        num_stages=pattern.num_stages,
        producer_group=CooperativeGroup(Agent.Thread, 1),
        consumer_group=CooperativeGroup(Agent.Thread, pattern.num_mma_warps),
        barrier_storage=barrier_pointer,
        tx_count=tma_transaction_bytes,
        defer_sync=True,
    )

    pipeline_init_arrive(is_relaxed=True)

    producer_state = make_pipeline_state(
        PipelineUserType.Producer, pattern.num_stages
    )
    consumer_state = make_pipeline_state(
        PipelineUserType.Consumer, pattern.num_stages
    )

    pipeline_init_wait()

    # Main loop
    k_tiles = (
        cute.ceil_div(tma_coordinate_a.shape[1], settings.tile_depth)
        // pattern.split_k
    )
    first_k_tile = split_index * k_tiles

    # The producer fills available slots, then waits for the consumer to free one.
    if is_tma_warp:
        for reduction_tile_index in range(k_tiles):
            mainloop_pipeline.producer_acquire(producer_state)

            cute.copy(
                tma_atom_a,
                tma_global_a[None, first_k_tile + producer_state.count],
                tma_shared_a[None, producer_state.index],
                tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                    producer_state
                ),
            )
            cute.copy(
                tma_atom_b,
                tma_global_b[None, first_k_tile + producer_state.count],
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
        # MMA warps store results from registers to global memory
        # Define a new thread partition for storing results
        thread_mma_store = tiled_mma.get_slice(thread_index_x)
        thread_global_c_store = thread_mma_store.partition_C(global_c)

        atom_universal = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), output.element_type
        )

        thread_register_c_out = cute.make_fragment_like(
            accumulators, dtype=output.element_type
        )

        for register_index in range(cute.size(thread_register_c_out)):
            thread_register_c_out[register_index] = output.element_type(
                accumulators[register_index]
            )

        cute.copy(atom_universal, thread_register_c_out, thread_global_c_store)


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


def compile_local(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    **configuration: Unpack[LocalGemmConfiguration],
) -> Callable[[], object]:
    """Compile the local GEMM and bind its tensor arguments.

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
    if pattern.split_k > 1 and a.shape[1] % (
        settings.tile_depth * pattern.split_k
    ):
        raise ValueError(
            "Split-K requires an equal whole number of CTA K tiles per split"
        )
    tensors = tuple(
        from_dlpack(tensor, assumed_align=16) for tensor in (a, b, out)
    )
    compiled = cute.compile(launch_hopper_gemm, *tensors, settings=settings)
    return partial(compiled, *tensors)


@cute.kernel
def reduce_k_partials(partials: cute.Tensor, out: cute.Tensor) -> None:
    """Sum the partial GEMM results and convert to the output precision.

    Args:
        partials: FP32 output tiles from the individual K slices.
        out: Output buffer written by the launch.
    """
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    index = block * 128 + thread
    if index < out.shape[0]:
        value = cutlass.Float32(0)
        for split in cutlass.range_constexpr(partials.shape[0]):
            value += partials[split, index]
        out[index] = out.element_type(value)


@cute.jit
def launch_k_reduction(partials: cute.Tensor, out: cute.Tensor) -> None:
    """Launch the reduction that combines the split-K results.

    Args:
        partials: FP32 output tiles from the individual K slices.
        out: Output buffer written by the launch.
    """
    reduce_k_partials(partials, out).launch(
        grid=(cute.ceil_div(out.shape[0], 128), 1, 1),
        block=(128, 1, 1),
    )


def compile_split_k(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    splits: int,
    **configuration: Unpack[GemmConfiguration],
) -> Callable[[], object]:
    """Compile the split-K GEMM and the reduction of its FP32 partials.

    Args:
        a: Left operand with shape (M, K).
        b: Right operand with shape (N, K), before transposition.
        out: Output buffer for the reduced result.
        splits: Number of disjoint K slices assigned to CTAs.
        **configuration: Keyword options forwarded to the GEMM settings factory.

    Returns:
        A callable that launches the GEMM and its reduction in order.
    """
    partials = torch.full(
        (splits, *out.shape),
        float("nan"),
        device=out.device,
        dtype=torch.float32,
    )
    gemm = compile_local(a, b, partials, split_k=splits, **configuration)
    views = (partials.view(splits, -1), out.view(-1))
    tensors = tuple(from_dlpack(view, assumed_align=16) for view in views)
    reduce = cute.compile(launch_k_reduction, *tensors)

    def launch() -> None:
        """Launch the split-K GEMM and then reduce the partial results."""
        gemm()
        reduce(*tensors)

    return launch
