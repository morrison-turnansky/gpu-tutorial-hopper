# Hopper GEMM Resources

## Knowledge

- [Lab 01 copy kernel](hopper_tutorial/lesson_01_shared_memory/tiled_copy.py)\
  The runnable CuTe DSL example for tracing per-lane layout and partial-tile guards.
- [NVIDIA CuTe Layouts](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)  
  Use the shape-and-stride explanation to derive coordinate offsets.
- [NVIDIA CuTe predication guide](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0y_predication.html)  
  Shows how to tile an identity tensor to preserve original coordinates for bounds checks.
- [Lab 02 warp MMA kernel](hopper_tutorial/lesson_02_warp_mma/kernel_warp_mma.py)\
  Follow one CTA as it stages operands in shared memory and accumulates a GEMM tile in registers.
- [NVIDIA CuTe DSL warp-level MMA guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/wmma_programming.html)  
  Use the tiled MMA and fragment sections to connect warp placement, `ldmatrix`, `retile`, and `cute.gemm`.
- [NVIDIA CUDA thread-block synchronization](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#thread-block-synchronization-functions)  
  Use the block barrier semantics to reason about when other warps may read or reuse shared storage.
