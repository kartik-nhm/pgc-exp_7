# Experiment 7: Profiling and GPU Utilization — Overlapping Data Transfers with Computation

- **Course:** Parallel & Distributed / GPU Computing Laboratory
- **Target GPU / Architecture:** NVIDIA RTX 4500 Ada Generation (AD104, Compute Capability 8.9, 24 GB GDDR6, Driver 582.16)
- **Host Platform & Software Stack:** Linux x86_64, PyTorch 2.11.0+cu128, Python 3, `torch.profiler`, `nvidia-smi`
- **Workload:** 200 Batches of Heavy GPU Deep Learning Pipeline (GEMM + Elementwise ReLU/Mul/Add + Column Sum Reduction), $67\text{ MB}$ per batch, $13.4\text{ GB}$ total data movement
- **Optimization Strategy:** Pinned (Page-Locked) Host Memory (`pin_memory()`), Asynchronous Host-to-Device Memory Transfers (`non_blocking=True`), Dual Concurrent CUDA Streams (`copy_stream`, `compute_stream`), Double Buffering (`d_buf[0]`, `d_buf[1]`), and Hardware Event Synchronization (`torch.cuda.Event`)

---

## 1. Objective

The primary objectives of this experiment are:
1. **GPU Timeline Profiling:** Capture detailed hardware execution timelines using `torch.profiler` and Chrome trace JSON visualization to identify serialized execution bottlenecks, PCIe host-to-device transfer overhead, and idle GPU gaps.
2. **Arithmetic Intensity & Roofline Classification:** Classify individual workload kernels (GEMM, ReLU, Mul, Add, Sum Reduction) as compute-bound or memory-bound using Arithmetic Intensity ($\text{AI} = \text{FLOPs} / \text{bytes moved}$) and the GPU's hardware ridge point.
3. **Pipeline Overlapping via Dual CUDA Streams:** Apply pinned (page-locked) host memory and asynchronous dual CUDA streams with double buffering to execute data transfer of batch $i+1$ concurrently with GPU compute kernel execution of batch $i$.
4. **Quantified Performance Evaluation:** Measure end-to-end speedup, batch throughput ($\text{batches/s}$), active GPU utilization, copy-compute overlap duration, and idle gap reduction.
5. **Numerical Correctness Verification:** Ensure exact floating-point checksum equality between baseline sequential and optimized pipelined execution.

---

## 2. Theory & Concepts

### 2.1 The GPU Utilization Bottleneck: Serialized Execution
In naive GPU applications, each data batch is processed through a synchronous, three-phase loop:
1. Copy batch data from host RAM to GPU VRAM (`cudaMemcpy` H2D).
2. Execute GPU kernels (GEMM, activations, reductions).
3. Copy batch results from GPU VRAM back to host RAM (`cudaMemcpy` D2H).

Because each step blocks until the preceding step finishes:
- While the PCIe DMA copy engine transfers data, the GPU Streaming Multiprocessors (SMs) sit **completely idle**.
- While the SMs execute compute kernels, the PCIe DMA copy engine sits **completely idle**.
- Overall GPU hardware utilization remains severely depressed (often below $50\%$), wasting expensive accelerator capacity.

```
BEFORE - Baseline (Serialized: Copy and Compute take turns, SMs idle during copy):
Copy Engine   [ Copy B0 ]             [ Copy B1 ]             [ Copy B2 ]
Compute (SMs)            [ Kernels B0 ]          [ Kernels B1 ]          [ Kernels B2 ]
Time (ms)     0─────────►10──────────►20────────►30──────────►40────────►50──────────►60

AFTER - Optimized (Pipelined Overlap: Copy of B(i+1) hidden behind Kernels of B(i)):
Copy Stream   [ Copy B0 ][ Copy B1 ][ Copy B2 ][ Copy B3 ]
Compute Stream           [ Kernels B0 ][ Kernels B1 ][ Kernels B2 ]
Time (ms)     0─────────►10──────────►20────────►30──────────►40────────►50
```

---

### 2.2 Memory Architecture: Pageable vs. Pinned Host Memory

- **Pageable Host Memory (Default):** Normal user-allocated host memory is managed by the operating system virtual memory subsystem with dynamic paging. The OS may page out or relocate virtual pages at any time. Because the GPU's DMA copy engine cannot service virtual memory page faults, the NVIDIA driver must allocate an intermediate pinned staging buffer, copy data synchronously from user memory to the staging buffer, and only then DMA it across the PCIe bus. This induces double-copy latency and blocks the host thread.
- **Pinned (Page-Locked) Memory:** Allocated via `cudaMallocHost` (or PyTorch `.pin_memory()`). Pinned pages are guaranteed to remain permanently resident in physical RAM. The GPU DMA engine accesses physical pages directly via PCI bus master DMA, bypassing host CPU involvement, doubling transfer bandwidth, and permitting asynchronous `non_blocking=True` copies that return immediately.

| Feature | Pageable Memory (Default) | Pinned Memory (`pin_memory()`) |
| :--- | :--- | :--- |
| **Paging Behavior** | Can be swapped to disk by OS | Locked in physical RAM |
| **PCIe DMA Path** | Host RAM $\to$ Staging Buffer $\to$ GPU | Host RAM $\xrightarrow{\text{Direct DMA}}$ GPU |
| **Asynchronous Transfers** | No (Blocks CPU thread) | **Yes (`non_blocking=True`)** |
| **Copy Bandwidth** | Lower ($\approx 6–8\text{ GB/s}$) | **High ($\approx 12–25+\text{ GB/s}$)** |

---

### 2.3 Concurrent CUDA Streams & Double Buffering
- **CUDA Streams:** A stream is an in-order queue of GPU commands. Commands in the *same* stream execute sequentially (FIFO). Commands in *different* streams can execute concurrently on separate hardware engines (the Copy Engine and the SM Execution Engines).
- **Double Buffering:** Overlapping copy and compute requires two device memory allocations:
  - `d_buf[0]`: Buffer A
  - `d_buf[1]`: Buffer B
  While the compute stream processes `d_buf[i % 2]`, the copy stream asynchronously DMAs batch $i+1$ into `d_buf[(i + 1) % 2]`.
- **Event Synchronization (`ready_events` & `done_events`):**
  - Compute must wait for copy: `compute_stream.wait_event(ready_events[slot])` ensures kernels never execute on uncopied data.
  - Copy must wait for compute: `copy_stream.wait_event(done_events[slot])` ensures the copy engine never overwrites a buffer still being read by active kernels.

---

### 2.4 Arithmetic Intensity & The Roofline Model
The **Arithmetic Intensity (AI)** of an algorithm is defined as:
$$\text{Arithmetic Intensity (FLOP/byte)} = \frac{\text{Floating-Point Operations (FLOPs)}}{\text{Memory Traffic Moved (Bytes)}}$$

The **Roofline Ridge Point** of a GPU determines whether an operational kernel is compute-bound or memory-bound:
$$\text{Ridge Point} = \frac{\text{Peak FP32 Compute Performance (FLOP/s)}}{\text{Peak Memory Bandwidth (Bytes/s)}}$$

- **Compute-Bound:** $\text{AI} > \text{Ridge Point}$. Performance is limited by the raw processing speed of the SM execution units.
- **Memory-Bound:** $\text{AI} < \text{Ridge Point}$. Performance is limited by DRAM bandwidth; SMs stall waiting for memory operands.

#### Workload Kernel Classification (Batch: $16384 \times 1024$ floats):

| Kernel Operation | FLOPs Performed | Bytes Moved (Read + Write) | Arithmetic Intensity | Classification |
| :--- | :---: | :---: | :---: | :---: |
| **GEMM ($16384 \times 1024 \times 1024$)** | $2 \times 16384 \times 1024^2 \approx 34.36\text{ GFLOPs}$ | $\approx 138\text{ MB}$ | **$\approx 249.0\text{ FLOP/B}$** | **Compute-Bound** |
| **ReLU Activation** | $16384 \times 1024 \approx 16.78\text{ MFLOPs}$ | $134.22\text{ MB}$ | **$0.125\text{ FLOP/B}$** | **Memory-Bound** |
| **In-place Multiply (`mul_`)** | $16384 \times 1024 \approx 16.78\text{ MFLOPs}$ | $134.22\text{ MB}$ | **$0.125\text{ FLOP/B}$** | **Memory-Bound** |
| **In-place Add (`add_`)** | $16384 \times 1024 \approx 16.78\text{ MFLOPs}$ | $134.22\text{ MB}$ | **$0.125\text{ FLOP/B}$** | **Memory-Bound** |
| **Sum Reduction (`sum(dim=1)`)** | $16384 \times 1024 \approx 16.78\text{ MFLOPs}$ | $\approx 67.11\text{ MB}$ | **$0.250\text{ FLOP/B}$** | **Memory-Bound** |

---

## 3. Repository Structure

```
exp-7/
├── .gitignore                    # Ignores python cache and pdf files
├── gpu_workload.py               # Main workload script (baseline vs stream-overlapped execution)
├── analyze_trace.py              # Chrome trace JSON analysis parser (GPU busy %, overlap, gaps)
├── exp7_results.txt              # Complete benchmark log captured on RTX 4500 Ada
├── smi_baseline.csv              # nvidia-smi periodic telemetry log during baseline run
├── smi_optimized.csv             # nvidia-smi periodic telemetry log during optimized run
├── trace_baseline.json           # Chrome trace JSON captured during baseline execution
├── trace_optimized.json          # Chrome trace JSON captured during optimized execution
├── Screenshot 2026-11-28 093202.png # Terminal screenshot: Step 1 Baseline run & profiler trace
├── Screenshot 2026-11-28 093209.png # Terminal screenshot: Step 2 Optimized run & profiler trace
├── Screenshot 2026-11-28 093214.png # Terminal screenshot: Step 3 Trace analysis comparison
└── README.md                     # Comprehensive lab report, analysis, and viva guide
```

---

## 4. Compilation & Execution Guide

### 4.1 Prerequisites
- Python 3.9+ with PyTorch installed (`torch` with CUDA $\ge 12.0$).
- NVIDIA Driver $\ge 525.0$ (benchmarked on Driver 582.16 with CUDA 12.8).
- Standard UNIX utilities: `nvidia-smi`.

### 4.2 Benchmark Execution Commands

1. **Run Baseline Benchmark with Profiling:**
   ```bash
   python3 gpu_workload.py --mode baseline --batches 200 --profile 10 --trace-out trace_baseline.json
   ```

2. **Run Optimized Benchmark with Profiling:**
   ```bash
   python3 gpu_workload.py --mode optimized --batches 200 --profile 10 --trace-out trace_optimized.json
   ```

3. **Analyze and Compare Chrome Traces:**
   ```bash
   python3 analyze_trace.py trace_baseline.json trace_optimized.json
   ```

---

## 5. Experimental Results & Verification

### 5.1 Terminal Execution Screenshots

#### Step 1: Baseline Workload Execution & Profiling Table
![Baseline Workload Execution](Screenshot%202026-11-28%20093202.png)

#### Step 2: Optimized Stream-Overlapped Execution & Profiling Table
![Optimized Workload Execution](Screenshot%202026-11-28%20093209.png)

#### Step 3: Automated Trace Analysis & Comparative Metrics
![Trace Analysis Comparison](Screenshot%202026-11-28%20093214.png)

---

### 5.2 End-to-End Performance Summary (200 Batches)

Each batch represents a $16384 \times 1024$ single-precision tensor ($67.11\text{ MB}$ payload). A full benchmark run processes 200 batches, totaling **$13.42\text{ GB}$ of host-to-device data movement**.

| Performance Metric | Baseline (Sequential) | Optimized (Streams + Pinned) | Improvement / Delta |
| :--- | :---: | :---: | :---: |
| **Total Execution Time** | **$2.357\text{ s}$** | **$1.520\text{ s}$** | **1.55x faster ($35.5\%$ reduction)** |
| **Latency Per Batch** | **$11.78\text{ ms}$** | **$7.60\text{ ms}$** | **$-4.18\text{ ms}$ per batch** |
| **Batch Throughput** | **$84.9\text{ batches/s}$** | **$131.6\text{ batches/s}$** | **+55.0% throughput increase** |
| **Result Checksum** | `4.198830e+09` | `4.198830e+09` | **EXACT MATCH (Deterministic)** |

---

### 5.3 Detailed Profiling & Trace Window Analysis (10 Profiled Batches)

Captured via `torch.profiler` and extracted using `analyze_trace.py`:

| Trace Window Metric | Baseline (`trace_baseline.json`) | Optimized (`trace_optimized.json`) | Improvement / Analysis |
| :--- | :---: | :---: | :--- |
| **Profiled Window Duration** | $368.75\text{ ms}$ | $339.93\text{ ms}$ | $28.82\text{ ms}$ shorter window |
| **Kernel Active Busy Time** | $302.22\text{ ms}$ | $326.73\text{ ms}$ | SMs continuously occupied |
| **GPU Utilization (Busy / Window)** | **82.0 %** | **96.1 %** | **+14.1 percentage points!** |
| **Total Memcpy Busy Time** | $62.77\text{ ms}$ | $83.36\text{ ms}$ | Pinned DMA transfers |
| **Memcpy Overlapped with Kernels** | **0.00 ms (0%)** | **70.70 ms (84.8%)** | **84.8% of copy latency hidden!** |
| **Idle Gaps ($> 50\ \mu\text{s}$)** | **10 gaps ($55.40\text{ ms}$)** | **8 gaps ($1.43\text{ ms}$)** | **97.4% reduction in idle time!** |
| **Host-to-Device Copy Mechanism** | Pageable (`cudaMemcpy`) | Pinned Asynchronous DMA | Bypasses CPU staging buffers |

---

### 5.4 Kernel Breakdown & Execution Statistics

From the PyTorch Profiler call traces across 10 sample batches:

| Kernel / Operation Name | Profiler Label | # Calls | Total GPU Time (ms) | Avg GPU Time | CUDA % |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cutlass_80_simt_sgemm_256x128` | **Compute-Bound** | 30 | $163.614\text{ ms}$ | $5.454\text{ ms}$ | $44.83\%$ |
| `vectorized_elementwise_kernel` (`relu`) | **Memory-Bound** | 30 | $56.881\text{ ms}$ | $1.896\text{ ms}$ | $15.58\%$ |
| `vectorized_elementwise_kernel` (`mul_`) | **Memory-Bound** | 30 | $58.029\text{ ms}$ | $1.934\text{ ms}$ | $15.89\%$ |
| `vectorized_elementwise_kernel` (`add_`) | **Memory-Bound** | 30 | $59.019\text{ ms}$ | $1.967\text{ ms}$ | $16.16\%$ |
| `reduce_kernel` (`sum`) | **Memory-Bound** | 10 | $15.540\text{ ms}$ | $1.554\text{ ms}$ | $4.26\%$ |
| `Memcpy HtoD (Pinned -> Device)` | Copy Engine | 10 | $83.287\text{ ms}$ | $8.329\text{ ms}$ | Overlapped |

---

## 6. In-Depth Analysis & Discussion

### 6.1 The Mechanism of Overlap: Hiding Copy Latency Behind GEMM
In the baseline version, the GPU execution engine remained completely idle during the $62.77\text{ ms}$ required to copy pageable batches across the PCIe bus (`Copy Overlapped: 0.00 ms`).
In the optimized pipeline:
1. Pinned memory (`pin_memory()`) provides fixed physical DMA addresses, allowing the GPU DMA engine to transfer data autonomously without OS page intervention.
2. Two independent CUDA streams (`copy_stream` and `compute_stream`) allow the hardware to dispatch DMA transfers concurrently with compute instructions.
3. The heavy CUTLASS GEMM kernel takes $\approx 5.45\text{ ms}$ per call, while the H2D transfer takes $\approx 8.3\text{ ms}$. Because the compute stream is continuously occupied by GEMM and elementwise kernels, **$70.70\text{ ms}$ of transfer time** occurs completely in parallel with ongoing kernel execution.

### 6.2 Eradication of Idle Stalls
The Chrome trace analysis extracted via `analyze_trace.py` revealed a dramatic collapse in idle gaps ($> 50\ \mu\text{s}$):
- **Baseline:** 10 major idle gaps totaling **$55.40\text{ ms}$** of completely dead SM time while waiting for synchronous CPU copies.
- **Optimized:** Idle gaps fell to **$1.43\text{ ms}$** (a **97.4% reduction**).
- As a direct consequence, the active GPU compute utilization jumped from **$82.0\%$ to $96.1\%$**, keeping the RTX 4500 Ada nearly continuously saturated with useful matrix math.

### 6.3 Why Speedup (1.55×) is Less Than the Infinite Theoretical Bound
Amdahl's law and hardware pipeline bounds govern the attainable speedup:
1. **Initial and Final Pipeline Drain:** The first batch ($B_0$) must be copied before any kernel can run, and the final batch ($B_{199}$) must complete before final reduction.
2. **Transfer vs. Compute Asymmetry:** The transfer time ($8.33\text{ ms}$) slightly exceeds the individual GEMM compute duration ($5.45\text{ ms}$), meaning the pipeline is slightly transfer-bound. Even with $100\%$ overlap of kernel compute time, total execution is lower-bounded by total DMA transfer duration.

---

## 7. Observations & Key Takeaways

1. **Asynchronous Overlap Works:** Overlapping data transfers with computation boosted batch throughput from **$84.9$ to $131.6\text{ batches/s}$** (**+55%**).
2. **Pinned Memory is Crucial:** Pinned memory is mandatory for asynchronous DMA transfers (`non_blocking=True`); pageable memory forces the driver to serialize transfers.
3. **Double Buffering Eliminates Hazards:** Two distinct device memory buffers coupled with CUDA events ensure race-free execution without CPU-GPU synchronization stalls.
4. **Near-Perfect GPU Saturation:** GPU compute utilization reached **$96.1\%$**, virtually eliminating SM idle gaps.

---

## 8. Viva-Voce Questions & Comprehensive Answers

### Q1: Define GPU utilization. Why can `nvidia-smi` show 100% even when the GPU is not fully efficient?
**Answer:** GPU utilization is the fraction of time over a sampling window during which one or more GPU kernels are actively executing on the Streaming Multiprocessors (SMs). 
`nvidia-smi` reports utilization based on whether *any* kernel was active during the sample interval (typically 1 second). A program that launches a tiny, single-thread kernel that occupies only 1 warp on 1 SM will register as active utilization in `nvidia-smi`, even though 99% of the GPU's SM compute units and memory bandwidth are completely unutilized. True efficiency requires examining SM active cycles, warp occupancy, and arithmetic throughput via detailed profilers like `torch.profiler` or Nsight Systems.

### Q2: Why is pinned memory faster than pageable memory for host-to-device transfers?
**Answer:** Standard host memory is pageable: the operating system can migrate pages between physical addresses or swap them to disk. The GPU DMA engine operates directly on physical bus addresses and cannot handle virtual page faults. Therefore, transfers from pageable memory require the NVIDIA driver to first copy data into a hidden pinned staging buffer in RAM before performing the DMA transfer. Pinned memory locks pages into physical RAM permanently, allowing the GPU DMA engine to access host memory directly via bus master DMA, eliminating intermediate buffer copying, reducing CPU overhead, and enabling asynchronous transfers.

### Q3: Why does overlapping copy and compute need two streams, and why are two device buffers needed?
**Answer:**
- **Two Streams:** CUDA commands within the same stream are executed strictly in order (FIFO). To execute a memory transfer concurrently with a compute kernel, the operations must be queued in separate, independent streams (`copy_stream` and `compute_stream`) so the GPU can schedule them simultaneously on the independent DMA copy engine and SM execution pipelines.
- **Two Device Buffers (Double Buffering):** If only one device buffer existed, launching a copy of batch $i+1$ while batch $i$ is computing would overwrite the input data currently being processed by the kernels, causing a data race. Two buffers ensure the compute stream safely reads from buffer $i \pmod 2$ while the copy stream writes into buffer $(i+1) \pmod 2$.

### Q4: Define arithmetic intensity and ridge point. Is a GEMM always compute-bound? What if the matrix is tiny?
**Answer:**
- **Arithmetic Intensity (AI):** The ratio of total floating-point operations performed to total bytes transferred to/from device memory: $\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}}$.
- **Ridge Point:** The hardware threshold defined as $\frac{\text{Peak Compute Performance (FLOP/s)}}{\text{Peak Memory Bandwidth (Bytes/s)}}$. An algorithm with $\text{AI} > \text{Ridge Point}$ is compute-bound; otherwise, it is memory-bound.
- **Is GEMM always compute-bound?** No. While large GEMMs have $\text{AI} \approx \frac{2 M N K}{4(M K + K N + M N)}$ which grows linearly with matrix dimension, tiny matrices (e.g., $4 \times 4$ or $16 \times 16$) perform very few FLOPs per element loaded, and kernel launch overheads dominate. For small matrices, GEMM is memory-bandwidth or latency bound.

### Q5: After the optimization, the speedup was less than the theoretical limit. Give two reasons.
**Answer:**
1. **Pipeline Latency (Amdahl's Drain):** The pipeline has warm-up and drain phases: the first batch cannot be overlapped with compute because no previous batch is ready to execute, and the last batch's compute cannot overlap with a subsequent transfer.
2. **Transfer vs. Compute Imbalance:** If transfer time ($T_{\text{copy}}$) and compute time ($T_{\text{comp}}$) are not perfectly equal, the slower stage dictates overall throughput. In our benchmark, $T_{\text{copy}} \approx 8.3\text{ ms} > T_{\text{comp}} \approx 5.5\text{ ms}$, meaning execution is lower-bounded by total PCIe transfer duration even when compute is $100\%$ hidden.

### Q6: Why must the checksum of the two versions match?
**Answer:** In parallel computing and asynchronous stream orchestration, performance optimizations must preserve algebraic and numerical correctness. Validating that the final output checksum matches to 6 decimal places (`4.198830e+09`) proves that double-buffering event synchronization (`ready_events` and `done_events`) functioned flawlessly, avoiding race conditions, data corruption, or stale buffer reads.

---

## 9. Conclusion

In this experiment, comprehensive GPU timeline profiling with `torch.profiler` revealed that naive sequential processing wasted $55.40\text{ ms}$ in idle stalls and kept the GPU copy and compute engines serialized. Implementing pinned host memory, asynchronous transfers, dual CUDA streams, and double buffering achieved **$70.70\text{ ms}$ of concurrent copy-compute overlap**, reducing idle gaps by **$97.4\%$** and raising GPU utilization to **$96.1\%$**. The optimized pipeline delivered an end-to-end **1.55x speedup** ($131.6\text{ batches/s}$ vs. $84.9\text{ batches/s}$) with complete checksum determinism.
