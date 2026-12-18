"""Check the GEMM kernels from Labs 01–11 against torch.mm."""

import unittest
from collections.abc import Iterable
from functools import partial

import torch

from hopper_tutorial.lesson_00_profiling.kernel_profiling import cute_naive
from hopper_tutorial.lesson_01_shared_memory import (
    kernel_shared_memory as shared_memory,
)
from hopper_tutorial.lesson_02_warp_mma import kernel_warp_mma as warp_mma
from hopper_tutorial.lesson_03_tma_tile_copy import kernel_tma_tile_copy as tma
from hopper_tutorial.lesson_04_wgmma import kernel_wgmma as wgmma
from hopper_tutorial.lesson_05_multistage_gemm import (
    kernel_multistage_gemm as multistage,
)
from hopper_tutorial.lesson_06_tile_and_stage_tuning import (
    kernel_tile_and_stage_tuning as tile_tuning,
)
from hopper_tutorial.lesson_07_output_tile_traversal import (
    kernel_output_tile_traversal as traversal,
)
from hopper_tutorial.lesson_08_epilogue_tma import (
    kernel_epilogue_tma as epilogue,
)
from hopper_tutorial.lesson_09_persistent_scheduling import (
    kernel_persistent_scheduling as persistent,
)
from hopper_tutorial.lesson_10_tma_store_overlap import (
    kernel_tma_store_overlap as store_overlap,
)
from hopper_tutorial.lesson_11_split_k import kernel_split_k as split_k
from hopper_tutorial.utils.benchmark import SQUARES, GemmCompiler, bind_cute
from hopper_tutorial.utils.benchmarking import gemm_inputs

# Ten M tiles and three N tiles exercise a partial traversal group and
# multiple output tiles per persistent CTA. K allows eight splits with more
# than one K tile per split.
ALIGNED_SHAPE = (1280, 768, 1024)


class TestGemmCorrectness(unittest.TestCase):
    """Verify each lesson's GEMMs on Hopper."""

    @classmethod
    def setUpClass(cls) -> None:
        """Require a Hopper GPU for all lesson checks."""
        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (9, 0)
        ):
            raise unittest.SkipTest("GEMM correctness requires a Hopper GPU")

    def _check(self, cases: Iterable[tuple[str, GemmCompiler]]) -> None:
        """Check all variants on the rectangular and square workloads."""
        atol, rtol = 0.025, 0.005
        variants = tuple(cases)
        for shape in (ALIGNED_SHAPE, *SQUARES):
            a, b = gemm_inputs(shape)
            reference = torch.mm(a, b.T)
            out = torch.empty_like(reference)
            for label, compile_gemm in variants:
                with self.subTest(variant=label, shape=shape):
                    out.fill_(float("nan"))
                    compile_gemm(a, b, out)()
                    self.assertTrue(
                        torch.allclose(out, reference, atol=atol, rtol=rtol),
                        f"{label} at {shape} differs from torch.mm "
                        f"(atol={atol}, rtol={rtol})",
                    )

    def test_lesson_01_shared_memory(self) -> None:
        """Check the scalar baseline and the shared-memory GEMM."""
        self._check(
            [
                ("A1 scalar baseline", partial(bind_cute, cute_naive)),
                (
                    "A2 shared memory",
                    partial(bind_cute, shared_memory.naive_shared_mem_launcher),
                ),
            ]
        )

    def test_lesson_02_warp_mma(self) -> None:
        """Check warp-level Tensor Cores with both operand copy paths."""
        self._check(
            (
                f"warp MMA, vectorized_copy={vectorized_copy}",
                partial(
                    bind_cute,
                    warp_mma.launch_warp_gemm,
                    settings=warp_mma.make_warp_gemm_settings(
                        warp_layout_mn=(4, 1), vectorized_copy=vectorized_copy
                    ),
                ),
            )
            for vectorized_copy in (False, True)
        )

    def test_scalar_gemms_keep_small_aligned_shapes(self) -> None:
        """Check that both scalar kernels can still use the smaller CTA tile."""
        a, b = gemm_inputs((48, 96, 64))
        reference = torch.mm(a, b.T)
        out = torch.empty_like(reference)
        for launcher in (cute_naive, shared_memory.naive_shared_mem_launcher):
            out.fill_(float("nan"))
            bind_cute(launcher, a, b, out)()
            torch.testing.assert_close(out, reference, atol=0.025, rtol=0.005)

    def test_lesson_03_tma(self) -> None:
        """Check TMA operand loads feeding warp MMA."""
        self._check(
            [
                (
                    "B5 TMA and warp MMA",
                    partial(
                        bind_cute,
                        tma.launch_tma_warp_gemm,
                        settings=tma.make_tma_warp_gemm_settings(
                            warp_layout_mn=(4, 1)
                        ),
                    ),
                ),
            ]
        )

    def test_lesson_04_wgmma(self) -> None:
        """Check single-stage WGMMA with TMA loads and direct stores."""
        self._check(
            [
                (
                    "C1 single-stage WGMMA",
                    partial(
                        bind_cute,
                        wgmma.launch_tma_warpgroup_gemm,
                        settings=wgmma.make_tma_warpgroup_gemm_settings(),
                    ),
                ),
            ]
        )

    def test_lesson_05_multistage(self) -> None:
        """Check one and three stages at both lesson tile sizes."""
        lab_04_tile = wgmma.make_tma_warpgroup_gemm_settings().tile_shape_mnk
        self._check(
            (
                f"C2 tile={tile}, stages={stages}",
                partial(multistage.compile_gemm, stages=stages, cta_tiler=tile),
            )
            for tile in (lab_04_tile, (64, 128, 64))
            for stages in (1, 3)
        )

    def test_lesson_06_tile_and_stage_tuning(self) -> None:
        """Check the lesson's tile, stage count, and consumer warpgroup sweep."""
        self._check(
            [
                (
                    "64×128 tile",
                    partial(
                        tile_tuning.compile_gemm,
                        cta_tiler=(64, 128, 64),
                        stages=3,
                    ),
                ),
                *[
                    (
                        f"128×128 tile, consumer warpgroups={groups}",
                        partial(
                            tile_tuning.compile_gemm,
                            cta_tiler=(128, 128, 64),
                            stages=3,
                            num_mma_warp_groups=groups,
                        ),
                    )
                    for groups in (1, 2)
                ],
                *[
                    (
                        f"128×256 tile, stages={stages}",
                        partial(tile_tuning.compile_gemm, stages=stages),
                    )
                    for stages in (2, 3, 4)
                ],
            ]
        )

    def test_lesson_07_output_tile_traversal(self) -> None:
        """Check both traversals with the default and an alternate Lab 06 tile."""
        alternate_tile = partial(
            traversal.compile_gemm,
            cta_tiler=(128, 128, 64),
            stages=3,
            num_mma_warp_groups=1,
        )
        compilers: tuple[tuple[str, GemmCompiler], ...] = (
            ("default", traversal.compile_gemm),
            ("Lab 06 one-warpgroup tile", alternate_tile),
        )
        self._check(
            (
                f"{label}, group_m={group_m}",
                partial(compile_gemm, group_m=group_m),
            )
            for label, compile_gemm in compilers
            for group_m in (1, 8)
        )

    def test_lesson_08_epilogue(self) -> None:
        """Check direct, plain TMA, and swizzled TMA output stores."""
        self._check(
            (
                f"{mode}, group_m={group_m}",
                partial(epilogue.compile_gemm, epilogue=mode, group_m=group_m),
            )
            for group_m in (1, 8)
            for mode in ("direct", "tma", "tma_swizzle")
        )
        alternate_tile = partial(
            epilogue.compile_gemm,
            cta_tiler=(128, 128, 64),
            stages=2,
            num_mma_warp_groups=1,
        )
        self._check(
            (f"one warpgroup, {mode}", partial(alternate_tile, epilogue=mode))
            for mode in ("direct", "tma", "tma_swizzle")
        )

    def test_lesson_08_tma_requires_room_for_c(self) -> None:
        """Reject TMA stores when the B allocation cannot hold C."""
        a, b = gemm_inputs((128, 128, 64))
        out = torch.empty_like(torch.mm(a, b.T))
        with self.assertRaisesRegex(ValueError, "B buffer is too small"):
            epilogue.compile_gemm(
                a,
                b,
                out,
                cta_tiler=(128, 128, 64),
                stages=1,
                epilogue="tma_swizzle",
            )

    def test_lesson_09_persistent_scheduling(self) -> None:
        """Check persistent stores across both tile traversals."""
        self._check(
            [
                ("direct, one CTA per tile", persistent.compile_gemm),
                *[
                    (
                        f"persistent {mode}, group_m={group_m}",
                        partial(
                            persistent.compile_gemm,
                            resident_ctas=4,
                            epilogue=mode,
                            group_m=group_m,
                        ),
                    )
                    for group_m in (1, 8)
                    for mode in ("direct", "tma", "tma_swizzle")
                ],
            ]
        )

    def test_lesson_10_tma_store_overlap(self) -> None:
        """Check the inherited epilogues and the two dedicated-buffer modes."""
        self._check(
            [
                *(
                    (
                        f"inherited {epilogue}, group_m={group_m}",
                        partial(
                            store_overlap.compile_gemm,
                            resident_ctas=4,
                            group_m=group_m,
                            epilogue=epilogue,
                            cta_tiler=(128, 128, 64),
                            stages=3,
                            num_mma_warp_groups=1,
                        ),
                    )
                    for group_m in (1, 8)
                    for epilogue in ("direct", "tma", "tma_swizzle")
                ),
                *(
                    (
                        f"dedicated swizzled TMA, store={mode}",
                        partial(
                            store_overlap.compile_gemm,
                            resident_ctas=4,
                            tma_store=mode,
                        ),
                    )
                    for mode in ("sync", "overlap")
                ),
            ]
        )

    def test_lesson_11_split_k(self) -> None:
        """Check unsplit GEMM and Split-K with two, four, and eight splits."""
        self._check(
            (f"split_k={splits}", partial(split_k.compile_gemm, split_k=splits))
            for splits in (1, 2, 4, 8)
        )
