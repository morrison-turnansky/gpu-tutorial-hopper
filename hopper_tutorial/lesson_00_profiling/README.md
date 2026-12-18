# Lab 00 · Profile your first kernel

Nsight Systems shows CUDA launches on a timeline. Nsight Compute
collects resources and counters for individual kernels, sometimes
replaying them.

## Run

From the project directory, verify and time the A1 scalar GEMM at
8192³. Its 128×128×64 CTA tile uses 128 threads, each accumulating
128 outputs. [Kernel source](kernel_profiling.py)

```bash
python hopper_tutorial/lesson_00_profiling/lesson_0.py
```

## Profile the baseline GEMM

Calling `main(profile=True)` marks a verified A1 launch with NVTX.

```bash
ncu --nvtx --nvtx-include 'course_gemm/' --launch-count 1 \
    --clock-control none --section LaunchStats \
    python -c 'from hopper_tutorial.lesson_00_profiling.lesson_0 import main; main(profile=True)'
```

## Profile a tiled copy

Capture one copy launch with each profiler.

```bash
python_bin=python
copy_script=hopper_tutorial/lesson_00_profiling/profile_copy.py

trace_dir="$(mktemp -d /tmp/hopper-copy.XXXXXX)"
nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true \
    --sample=none --cpuctxsw=none --export=sqlite \
    -o "$trace_dir/profile_out" \
    "$python_bin" "$copy_script" --profile
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "$trace_dir/profile_out.sqlite"

ncu --set full --clock-control none --kernel-name 'regex:copy_kernel' --launch-count 1 \
    -o "$trace_dir/profile_out.ncu-rep" \
    "$python_bin" "$copy_script" --profile
ncu --import "$trace_dir/profile_out.ncu-rep" --page details
printf 'Reports saved in %s\n' "$trace_dir"
```

Find `copy_kernel` among the PyTorch setup and validation kernels.
Expect 8,193 blocks of 32 threads, with three valid elements in the final
128-element tile. Record registers, shared memory, and theoretical and
achieved occupancy. Use `ncu --import … --page raw` for counter names
and values.

If `nsys --version` fails in the devcontainer, put
`/opt/nvidia/nsight-systems/2025.5.2/target-linux-x64` first in `PATH`.

### Add GPU metrics to the Systems timeline

Choose a device and metric set from the lists below. Hopper offers
`gh100` for general metrics and `gh100-ct` for compute triage where
available. Sampling requires GPU counter access. [Nsight Systems GPU metrics](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

```bash
nsys profile --gpu-metrics-devices=help
gpu_metrics_device=1  # Set this to the device index from the command above.
nsys profile --gpu-metrics-devices="$gpu_metrics_device" --gpu-metrics-set=help

nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true \
    --sample=none --cpuctxsw=none --export=sqlite \
    --gpu-metrics-devices="$gpu_metrics_device" --gpu-metrics-set=gh100 \
    --gpu-metrics-frequency=10000 -o "$trace_dir/profile_out_gpu_metrics" \
    "$python_bin" "$copy_script" --profile
```

## View the Nsight Systems timeline in Chrome

Run Nsight Streamer on the remote Podman host and access it through an
SSH tunnel from your laptop. The tunnel uses `127.0.0.2` to coexist
with VS Code forwards on `127.0.0.1`.

### In the GPU devcontainer

In the shell that captured the reports, print the container ID and
the report path.

```bash
cat /proc/sys/kernel/hostname
printf '%s\n' "$trace_dir/profile_out.nsys-rep"
```

### On the remote Podman host

Run on the remote GPU host outside the devcontainer. Replace the ID
and path with the values printed above.

```bash
devcontainer_id=YOUR_DEVCONTAINER_ID
report_path=/tmp/hopper-copy.REPLACE_ME/profile_out.nsys-rep

mkdir -p "$HOME/nsight-reports"
podman cp "$devcontainer_id:$report_path" "$HOME/nsight-reports/profile_out.nsys-rep"

podman run --rm -d --name nsight-streamer-demo \
    -p 127.0.0.1::8080/tcp \
    -p 127.0.0.1:33478:33478/tcp \
    -e TURN_PORT=33478 \
    -e ENCODER=vp9enc \
    -v "$HOME/nsight-reports:/reports:ro,Z" \
    nvcr.io/nvidia/devtools/nsight-streamer-nsys:2026.5.1

podman port nsight-streamer-demo 8080/tcp
```

Use the port from `podman port` as `remote_http_port`. Port 33478
carries WebRTC. [Nsight Systems Streamer image](https://catalog.ngc.nvidia.com/orgs/nvidia/devtools/containers/nsight-streamer-nsys/2026.5.1)

### On the laptop running Chrome

Set the SSH user, host, and HTTP port. Keep the tunnel open while
using Chrome.

```bash
ssh_user=YOUR_SSH_USERNAME
podman_node=YOUR_PODMAN_NODE
remote_http_port=PORT_FROM_PODMAN

ssh -N -o ExitOnForwardFailure=yes \
    -L "127.0.0.2:48081:127.0.0.1:$remote_http_port" \
    -L 127.0.0.2:33478:127.0.0.1:33478 \
    "$ssh_user@$podman_node"
```

Open [the Streamer in Chrome](http://127.0.0.2:48081/) and sign in with
`nvidia` as both username and password. Open
`/reports/profile_out.nsys-rep` in **Timeline View**. In the CUDA stream's
**Events View**, search for `copy_kernel` and double-click it to jump
to the timeline.

## View Nsight Compute metrics in Chrome

Switch to Compute Streamer to open the `.ncu-rep` report.
[Nsight Compute Streamer image](https://catalog.ngc.nvidia.com/orgs/nvidia/devtools/containers/nsight-streamer-ncu/-/tags)

### In the GPU devcontainer, locate the Compute report

In the shell that set `trace_dir`, print the container ID and report path.

```bash
cat /proc/sys/kernel/hostname
printf '%s\n' "$trace_dir/profile_out.ncu-rep"
```

### On the remote Podman host, start the Compute viewer

On the Podman host, substitute the ID and path from the devcontainer.

```bash
devcontainer_id=YOUR_DEVCONTAINER_ID
report_path=/tmp/hopper-copy.REPLACE_ME/profile_out.ncu-rep
image=nvcr.io/nvidia/devtools/nsight-streamer-ncu:2026.3.0

mkdir -p "$HOME/nsight-reports"
podman cp "$devcontainer_id:$report_path" "$HOME/nsight-reports/profile_out.ncu-rep"
podman pull "$image"
```

In the same shell, start the Compute viewer. It reuses the Systems
viewer’s HTTP port when that container is running.

```bash
remote_http_port=
if systems_http_address=$(podman port nsight-streamer-demo 8080/tcp 2>/dev/null) &&
    [ -n "$systems_http_address" ]; then
    remote_http_port=${systems_http_address##*:}
    podman stop nsight-streamer-demo
fi

podman run --rm -d --name nsight-streamer-ncu \
    -p "127.0.0.1:$remote_http_port:8080/tcp" \
    -p 127.0.0.1:33478:33478/tcp \
    -e TURN_PORT=33478 \
    -e ENCODER=vp9enc \
    -v "$HOME/nsight-reports:/reports:ro,Z" \
    "$image"

podman port nsight-streamer-ncu 8080/tcp
```

### On the laptop, open or reuse the SSH tunnel

Reuse the [SSH tunnel above](#on-the-laptop-running-chrome) if the HTTP
port stayed the same. Otherwise, restart it with the new port.

Open [the Streamer in Chrome](http://127.0.0.2:48081/), sign in as
`nvidia` with password `nvidia`, and open `/reports/profile_out.ncu-rep`.
Select `copy_kernel` and inspect **Launch Statistics** or
**GPU Speed of Light Throughput**. [Nsight Compute report guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)

## Workflow for later labs

Verify output, then time outside the profiler. Vary one setting at a
time and record the GPU, MIG profile if applicable, and software versions.
Use Nsight Systems for launch gaps and Nsight Compute for kernel counters.

## From CPU GEMM to a GPU baseline

Write a CPU GEMM with three loops, accumulating `A[m, k] * B[n, k]`
over K for each output. Validate a small case. A0 maps GPU threads to
vector elements, and A1 distributes the same GEMM across GPU threads.

```bash
python hopper_tutorial/lesson_00_profiling/a0_vector_addition.py
python hopper_tutorial/lesson_00_profiling/a1_naive_cute.py
```

Standalone A1 uses 2048³. The main benchmark uses the 8192³ workload shared with [Lab 01](../lesson_01_shared_memory/).

## References

- [NVIDIA Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [NVIDIA Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- [NVIDIA Nsight Compute triage workflow](https://docs.nvidia.com/nsight-compute/ComputeTriage/)
- [NVIDIA CuTe DSL IKET in-kernel event tracing](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/iket_profiling.html)
- [Dhanuka's GEMM profiling exercises](https://gunjandhanuka.github.io/research-hub/learn/gpu/05-optimizing-gemm)
