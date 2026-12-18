"""Compile-time GEMM settings and mutually exclusive execution patterns."""

from dataclasses import dataclass
from enum import Enum, IntEnum


class WarpMmaInstruction(Enum):
    """Warp MMA shapes for FP16 operands and FP32 accumulation.

    NVIDIA PTX ISA
    https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma
    """

    M16N8K8 = (16, 8, 8)
    M16N8K16 = (16, 8, 16)


class WgmmaInstructionWidth(IntEnum):
    """Legal N extents for the Hopper WGMMA instructions used in the labs.

    NVIDIA PTX ISA
    https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma
    """

    N8 = 8
    N16 = 16
    N24 = 24
    N32 = 32
    N40 = 40
    N48 = 48
    N56 = 56
    N64 = 64
    N72 = 72
    N80 = 80
    N88 = 88
    N96 = 96
    N104 = 104
    N112 = 112
    N120 = 120
    N128 = 128
    N136 = 136
    N144 = 144
    N152 = 152
    N160 = 160
    N168 = 168
    N176 = 176
    N184 = 184
    N192 = 192
    N200 = 200
    N208 = 208
    N216 = 216
    N224 = 224
    N232 = 232
    N240 = 240
    N248 = 248
    N256 = 256


@dataclass(frozen=True)
class VectorizedWarpPattern:
    """Stage operands in shared memory and compute with warp MMA.

    Attributes:
        mma_instruction_shape: M, N, and K extents of one warp MMA instruction.
        shared_mem_padding: Extra elements at the end of each shared-memory
            operand row.
        elements_per_vector: Number of elements copied per vector.
        vectorized_copy: Use vectorized global-to-shared copies when enabled.
    """

    mma_instruction_shape: tuple[int, int, int]
    shared_mem_padding: int
    elements_per_vector: int
    vectorized_copy: bool = True


@dataclass(frozen=True)
class TmaWarpPattern:
    """Load operand tiles with TMA and compute with warp MMA.

    Attributes:
        mma_instruction_shape: M, N, and K extents of one warp MMA instruction.
        num_stages: Number of shared-memory operand stages.
        buffer_alignment_bytes: Alignment in bytes for shared-memory tensors.
    """

    mma_instruction_shape: tuple[int, int, int]
    num_stages: int
    buffer_alignment_bytes: int


@dataclass(frozen=True)
class SingleStageWarpgroupPattern:
    """Load and consume one shared-memory operand stage with WGMMA.

    Attributes:
        threads_per_warp_group: Number of threads in a warpgroup.
        num_mma_warp_groups: Number of warpgroups that perform MMA in the CTA.
        num_stages: Number of shared-memory operand stages.
        buffer_alignment_bytes: Alignment in bytes for shared-memory tensors.
        mma_instruction_columns: A WgmmaInstructionWidth value. When unset,
            use the CTA tile width.
    """

    threads_per_warp_group: int
    num_mma_warp_groups: int
    num_stages: int
    buffer_alignment_bytes: int
    mma_instruction_columns: WgmmaInstructionWidth | None = None


@dataclass(frozen=True)
class PipelinedWarpgroupPattern:
    """Specialize warps for TMA loads and pipelined WGMMA.

    Attributes:
        threads_per_warp_group: Number of threads in a warpgroup.
        num_mma_warp_groups: Number of warpgroups that perform MMA in the CTA.
        num_mma_warps: Number of individual warps that participate in MMA.
        mma_warp_ids: CTA-local indices of the warps that execute MMA.
        tma_warp_id: CTA-local index of the warp that issues TMA loads.
        num_stages: Number of shared-memory stages in the operand pipeline.
        buffer_alignment_bytes: Alignment in bytes for shared-memory tensors.
        group_m: Number of neighboring output tile rows in a traversal group.
        split_k: Number of disjoint K ranges computed as separate partial
            results.
        resident_ctas: Number of resident CTAs for persistent scheduling. Zero
            uses one CTA per output tile.
        epilogue: Output-store mode: direct, plain TMA, or swizzled TMA.
        tma_store: Dedicated persistent TMA store mode, synchronous or
            overlapped. When unset, the epilogue setting selects the store.
        mma_instruction_columns: A WgmmaInstructionWidth value. When unset,
            use the CTA tile width.
    """

    threads_per_warp_group: int
    num_mma_warp_groups: int
    num_mma_warps: int
    mma_warp_ids: tuple[int, ...]
    tma_warp_id: int
    num_stages: int
    buffer_alignment_bytes: int
    group_m: int = 1
    split_k: int = 1
    resident_ctas: int = 0
    epilogue: str = "direct"
    tma_store: str | None = None
    mma_instruction_columns: WgmmaInstructionWidth | None = None


@dataclass(frozen=True)
class GemmSettings:
    """Describe the shared CTA geometry and optional execution pattern.

    Attributes:
        tile_shape_mnk: CTA tile extents in output rows, output columns, and
            reduction elements.
        tile_rows: Output rows computed by one CTA.
        tile_columns: Output columns computed by one CTA.
        tile_depth: Reduction elements processed per mainloop iteration.
        atom_layout_mnk: Placement of MMA atoms across the M, N, and K tile
            modes.
        threads_per_cta: Number of threads launched for each CTA.
        vectorized_warp: Settings for warp MMA with vectorized operand copies.
        tma_warp: Settings for warp MMA with TMA operand loads.
        single_stage_warpgroup: Settings for single-stage TMA and WGMMA.
        pipelined_warpgroup: Settings for warp-specialized TMA and WGMMA.
    """

    tile_shape_mnk: tuple[int, int, int]
    tile_rows: int
    tile_columns: int
    tile_depth: int
    atom_layout_mnk: tuple[int, int, int]
    threads_per_cta: int
    vectorized_warp: VectorizedWarpPattern | None = None
    tma_warp: TmaWarpPattern | None = None
    single_stage_warpgroup: SingleStageWarpgroupPattern | None = None
    pipelined_warpgroup: PipelinedWarpgroupPattern | None = None

    def __post_init__(self) -> None:
        """Validate the execution pattern when constructing the record."""
        verify_gemm_settings(self)

    @property
    def wgmma_instruction_columns(self) -> int:
        """Return the configured WGMMA width or the CTA tile width."""
        pattern = self.single_stage_warpgroup or self.pipelined_warpgroup
        if pattern is not None and pattern.mma_instruction_columns is not None:
            return int(pattern.mma_instruction_columns)
        return self.tile_columns


def verify_gemm_settings(settings: GemmSettings) -> None:
    """Validate the active execution pattern.

    Args:
        settings: CTA geometry and optional pattern records.

    Raises:
        ValueError: Multiple patterns are set or the instruction is invalid.
    """
    patterns = (
        settings.vectorized_warp,
        settings.tma_warp,
        settings.single_stage_warpgroup,
        settings.pipelined_warpgroup,
    )
    active_patterns = [pattern for pattern in patterns if pattern is not None]
    if len(active_patterns) > 1:
        raise ValueError("At most one GEMM execution pattern can be active")
    if not active_patterns:
        return

    pattern = active_patterns[0]
    if isinstance(pattern, (VectorizedWarpPattern, TmaWarpPattern)):
        WarpMmaInstruction(pattern.mma_instruction_shape)
        return

    width = pattern.mma_instruction_columns
    if width is not None and settings.tile_columns % WgmmaInstructionWidth(width):
        raise ValueError("WGMMA width must divide the CTA tile width")
