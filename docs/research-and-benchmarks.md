# Research Methodology, Root-Cause Debugging & Benchmarks

This document records the experimental methodology, profiling findings, and engineering trade-offs discovered while building a 3-phone Snapdragon 8 Elite (`SM8750`, 16 GB RAM each) distributed LLM server on an Ubuntu 26.04 x86_64 host.

---

## 1. Host & Android Hardware Findings

### USB / PCIe Topology
- **Avoid flaky third-party USB 3.1 controllers under sustained load**: An onboard ASMedia `ASM2142/ASM3142` (`09:00.0`) controller hung (`xhci_hcd: xHCI host controller not responding, assume dead / HC died; cleaning up`) during heavy transfers.
- **Dedicated per-port xHCI cards work best**: A PCIe switch card housing 4 independent Renesas `uPD720202` controllers (`03:00.0`–`06:00.0`) provides dedicated 5 Gbps channels per phone without hub contention (ensure auxiliary SATA/Molex power is attached if powering 3 charging phones). Native AMD 600-series (`0c:00.0`) and Phoenix CPU-direct USB 3.2 (`0f:00.3`, `11:00.3`, `11:00.4`) ports are also rock-solid at 5000M.
- **USB 3.0 bandwidth is NOT the decode bottleneck**: Model push reaches `175–456 MB/s`, whereas decode transfers only a few KB per token. Per-op RPC latency and compute backend efficiency dominate decode speed.

### Android 16 vs. Android 17 Firmware Comparison (Same SM8750 Hardware)

| Metric | Android 16 (`SM-F9680`, SDK 36) | Android 17 (`SM-F968B`/`SM-F9680`, SDK 37) |
| :--- | :--- | :--- |
| **Linux Kernel** | `6.6.77` | `6.6.127` (+50 LTS fixes) |
| **Adreno 830 Driver** | `V@0800.40` (`2025-05-02`) | `V@0800.64.8` (`2026-06-22`, >1 yr newer) |
| **Max GPU Clock** | `1.20 GHz` | `1.20 GHz` |
| **Available RAM (after debloat)** | `~11.3 GB` | `~11.9–12.3 GB` |
| **Build / Root Status** | `user/release-keys`, locked bootloader | `user/release-keys`, locked bootloader |
| **ADB Note** | Fewer default USB restrictions | Samsung Auto Blocker ("Block commands by USB cable") causes `adb shell` to return `error: closed` until disabled |

**Takeaway**: Android 17 is preferred for dedicated non-rooted compute nodes (newer GPU driver, newer kernel, ~0.7–1.0 GB more free RAM after debloat). Disable Samsung **Auto Blocker** (`Settings → Security and privacy → Auto Blocker → Off`) if `adb devices` lists a phone as `device` but `adb shell`/`push` immediately returns `error: closed`.

---

## 2. Backend Debugging: OpenCL vs. Vulkan vs. Oryon CPU

### Issue A: Prebuilt Snapdragon OpenCL Crashes Under `ggml-rpc`
The official `llama-b13743-bin-android-arm64-snapdragon.tar.gz` detects both `GPUOpenCL` (Adreno 830, 7551 MiB cap / 1024 MB max alloc) and `HTP0` (Hexagon v79 NPU) cleanly, **but crashes on RPC tensor upload**:
```text
ggml/src/ggml-opencl/repack.cpp:2755: GGML_ASSERT(extra) failed
  ggml_backend_opencl_buffer_set_tensor
  rpc_server::set_tensor
```
**Root cause**: `ggml-opencl` with `GGML_OPENCL_SOA_Q=ON` relies on `tensor->extra` populated by `init_tensor`, whereas `ggml-rpc.cpp` (`ggml_backend_rpc_buffer_init_tensor`) skips calling `RPC_CMD_INIT_TENSOR` for tensors where `ne[0] % 512 == 0`.

### Issue B: Vulkan `mul_mat_vec_q4_k` Fails Pipeline Creation on Adreno 830
Cross-compiling `ggml-vulkan` + `ggml-rpc-server` with Android NDK r29 resolved the OpenCL memory cap (Vulkan exposes full unified RAM) and worked immediately for `Q8_0`, **but crashed on `Q4_K` models**:
```text
ggml_vulkan: compute pipeline creation failed for mul_mat_vec_q4_k_f32_f32:
  vk::Device::createComputePipeline: ErrorUnknown
```
**Root cause**: Upstream `ggml-vulkan.cpp` explicitly sets `ggml_vk_should_use_mmvq()` to `return false;` for `VK_VENDOR_ID_QUALCOMM`, forcing the legacy `mul_mat_vec_q4_k.comp` shader which Qualcomm's QGLC Vulkan compiler rejects with `ErrorUnknown`.
**Fix** ([`patches/vulkan-qualcomm-mmvq.patch`](../patches/vulkan-qualcomm-mmvq.patch)): Changing `VK_VENDOR_ID_QUALCOMM` in `ggml_vk_should_use_mmvq()` to `return true;` routes `Q4_K`/`Q5_K`/`IQ4_XS` through the `Q8_1` integer dot-product (`int dot`) `mul_mat_vecq.comp` shaders, fixing both `qwen4b` (`Q4_K_M`) and `qwen4-35b` (`qwen4exp`) cleanly.

### Issue C: Profiling Exposed Why Adreno 830 Vulkan Was Slow
Running `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=10` on `qwen4b-tw-dpo-v2-q4_k_m` (2.54 GiB) showed:
- Total GPU time = `175 ms/token` out of `237 ms/token` wall time (**74% spent inside Adreno Vulkan compute**, NOT USB network).
- Effective memory bandwidth = `2.54 GiB / 0.175 s ≈ 14.5 GB/s` (less than 20% of SM8750's ~80+ GB/s LPDDR5X bandwidth!).
- Additionally, `qwen4exp` logged `Flash Attention over K/V rows is assigned to device CPU`, forcing per-layer host ↔ phone ping-pong.

### Breakthrough: Native Head-to-Head Benchmark on SM8750
Running `llama-bench` directly on a single SM8750 phone (`qwen35 4B Q4_K_M`, zero RPC):

| Backend (Single SM8750 Phone, Native) | `pp64` | `tg32` |
| :--- | :---: | :---: |
| **Adreno 830 Vulkan (`-ngl 99`)** | `19.44 tok/s` | `5.74 tok/s` |
| **Oryon CPU (`-ngl 0 -t 6`)** | `18.45 tok/s` | **`12.43 tok/s` (2.17× faster!)** |

Switching `ggml-rpc-server` from `-d Vulkan0` to **`-d CPU`** immediately:
- Eliminated Flash Attention CPU fallback ping-pong (`-fa on` runs natively on the phone).
- Exposed true physical RAM (`~15.1 GiB`) instead of swap-inflated Vulkan heap (`~19.2 GiB`).
- Boosted 35B prompt processing from `2.18 tok/s` → **`35.02 tok/s` (16× faster)** and 4B generation from `3.88 tok/s` → **`15.86 tok/s` (4.1× faster)**.

---

## 3. Transport Optimization: `adb forward` vs. Direct USB RNDIS

`adb forward` multiplexes TCP through `adb server` ↔ `usbfs` ↔ `adbd` in userspace (`0.87 ms` avg, `21.57 ms` tail spikes). Enabling Android's built-in USB Ethernet gadget via `svc usb setFunctions rndis` keeps `adb` alive (`rndis,adb`), assigns each phone a unique randomized `/24` subnet (`10.x.y.z`), and is automatically brought up by `systemd-networkd` on Ubuntu with `metric 1024` (leaving the host's primary `enp3s0` `metric 100` LAN route untouched — no `sudo` required!).

**Measured impact on 2-phone Vulkan RPC (`qwen4-35b-tw-dpo-v2`, 41/41 layers)**:
- Prompt eval: `1.17 tok/s` → **`2.48 tok/s` (2.12× faster)**
- Generation: `3.12 tok/s` → **`5.28 tok/s` (1.69× faster)**

---

## 4. Oryon CPU Tuning: Thread Count, Core Pinning, ISA & KleidiAI

SM8750 (`Snapdragon 8 Elite for Galaxy`) topology:
- `cpu0..cpu5`: 6× Oryon Performance @ `3.53 GHz`
- `cpu6..cpu7`: 2× Oryon Prime @ `4.47 GHz`
- ISA features: `fp16`, `fp16fml`, `dotprod` (`asimddp`), `i8mm`, `bf16` (no SVE/SME).

### Thread Count & Core Pinning Sweep (`qwen4-35b-tw-dpo-v2`, 3 phones over USB RNDIS)

| Config | `pp64` | `tg32` | Observation |
| :--- | :---: | :---: | :--- |
| `-t 8` (unpinned) | **`39.57 tok/s`** | `4.21 tok/s` | Barrier overhead across 8 cores hurts tiny 512-dim MoE experts |
| `-t 4` (unpinned) | `25.82 tok/s` | `6.47 tok/s` | Lower barrier overhead, leaves 2 cores idle on prefill |
| `-t 6` pinned to `0x3f` (`cpu0..5`, Perf only) | `26.73 tok/s` | `6.09 tok/s` | Excluding the two 4.47 GHz Prime cores hurts both `pp` and `tg` |
| **`-t 6` (unpinned, Prime + Perf)** | **`35.02 tok/s`** | **`7.28 tok/s`** | **Best overall sweet spot** |

### Additional Findings
- **Row split (`-sm row`)**: Not supported by `ggml-rpc` (`device RPC0 does not support split buffers`); layer split (`-sm layer`) is required.
- **ARM KleidiAI (`-DGGML_CPU_KLEIDIAI=ON`) & `CPU_REPACK` (`-DGGML_CPU_REPACK=ON`) over RPC**: Initially triggered `free(): invalid next size` or fell back to un-repacked `CPU` buffers because `ggml-rpc` never exposed extra buffer types, lost `tensor->extra` across deserializations, and allocated `ggml_nbytes(tensor)` without KleidiAI's 64-byte aligned header padding. Fixed in [`patches/rpc-kleidiai-repack.patch`](../patches/rpc-kleidiai-repack.patch) (see §8), yielding up to **4.48× faster prefill** (`198.56 tok/s` on 4B `Q8_0`) and **+45% faster decode** (`16.97 tok/s` on 4B `Q4_K_M`).
- **Per-model device pinning (`models-preset.ini`)**: Splitting `qwen4b` (2.7 GB) across 3 phones dropped decode from `12.20 tok/s` → `8.36 tok/s` due to unnecessary cross-phone hops. Pinning 4B models to `device = RPC0` yielded **`15.86 tok/s`** live (faster than the host Ryzen 5 8600G CPU's `14.96 tok/s`).
- **Why 35B MoE (`5.84–7.28 tok/s`) outran 4B Dense (`3.88 tok/s` on Vulkan)**: `qwen4-35b` (`qwen4exp`) activates only 8 of 256 experts (~3B active parameters, `embedding_length=2048`), whereas `qwen4b` (`qwen35`) is dense (4.21B active parameters every token, `embedding_length=2560`).

---

## 5. Non-Root Memory Reclamation (Debloat)

Before optimization, background Samsung/Google daemons (`smartsuggestions`, `gms`, `vending`, `scloud`, `rubin`, `spay`, `aodservice`, `gos`, `offline.languagemodel`, etc.) consumed ~2–2.5 GB RAM and caused memory pressure under `lmkd`.

Running [`scripts/optimize-phone.sh`](../scripts/optimize-phone.sh) disabled 42–77 user-0 packages per phone (logged to `disabled-packages-<serial>.txt`, 100% reversible via `restore-phone.sh`), raising free memory headroom so:
- 2 phones fit 100% (41/41 layers) of `qwen4-35b-tw-dpo-v2` (eliminating 4 CPU-overflow layers → **2.6× speedup**).
- 3 phones hold 35B with **32K context** using only ~7.1–7.3 GB RSS per phone and leaving **~5.5 GB free RAM** on each phone.

---

## 6. Further Optimization Ideas (Status & Remaining Roadmap)

1. **Speculative Decoding (`draft-mtp`)**: Tested initially in §7 (`+11%` when inter-phone RPC latency was high) and re-profiled in §14–§15 once KleidiAI repack + IOV coalescing + active spin reduced hop latency to `~1 ms` (where uncached MTP subgraphs + 2-token verify overhead made stock `draft-mtp` slower than pure 1-token decode; addressed via canonical content-hash RPC graph caching + Top-K logits compression in §15).
2. **On-Device Top-K Logits Compression (`RPC_CMD_GET_TENSOR_TOPK`)**: Eliminates the `993 KB/token` (`248,320 × FP32`) `result_output` USB RNDIS transfer from `RPC2` by extracting exact Top-1024 FP32 `(idx, logit)` pairs on-device (`8.2 KB/token`, **121× wire reduction**; implemented and benchmarked in §15).
3. **`Q4_0` Requantization of `35B` MoE Weights (`Q5_K`/`Q6_K` → `Q4_0`)**: Since Stage 2 `[MOE-PROF]` proved `98%` of MoE `MUL_MAT_ID` time is pure LPDDR5X weight streaming, requantizing `Q5_K`/`Q6_K` experts and `output.weight` to `Q4_0` directly reduces memory bandwidth per token and routes 2D projections into native ARM `CPU_KLEIDIAI` `I8MM` kernels (evaluated in §15).
4. **Data-Parallel Native Multi-Instance Mode**: For high concurrency with `≤ 2.8–6.5 GiB` models, run independent on-device `llama-server` / RPC instances using Hexagon `HTP0` NPU (`1,312 tok/s` prefill, §13.4) or Adreno `GPUOpenCL` behind the `:11434` ETA load-aware proxy router (§13.1).

---

## 7. Speculative Decoding & Tensor Parallelism Experiments

All runs: 3× SM8750 over USB RNDIS, `ggml-rpc-server -d CPU -t 6`, `-fa on`, No-Think, `temperature=0`, 200 generated tokens, same Traditional Chinese prompt. Driver: [`bench/spec_bench.py`](../bench/spec_bench.py).

### 7.1 Speculative decoding on `qwen4-35b-tw-dpo-v2` (35B-A3B MoE)

The GGUF ships one built-in MTP/NextN block (`qwen4exp.nextn_predict_layers = 1`, `blk.40.nextn.*`) that is ignored unless `--spec-type draft-mtp` is set.

| Config | Draft acceptance | Mean accepted len | `tg` (tok/s) | vs. baseline |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (no speculation) | — | — | `6.46` | — |
| **`--spec-type draft-mtp --spec-draft-n-max 1`** | **67.2%** (80/119) | 1.67 | **`7.19`** (live: `7.27`) | **+11%** |
| `draft-mtp`, `n-max 2` | 40.0% (88/220) | 1.80 | `5.84` | −10% |
| `draft-mtp`, `n-max 3` | 34.7% (101/291) | 2.03 | `5.93` | −8% |
| `draft-simple`, 4B Q4_K_M draft on host CPU (`-devd none`), `n-max 3` | 30.4% (66/217) | 1.90 | `1.75` | **−73%** |

Findings:
- **Only MTP with one draft token helps.** On a MoE model, verifying K draft tokens in one batch touches more distinct experts than decoding 1 token, so verification cost grows with K. Combined with falling acceptance, `n-max ≥ 2` is a net loss.
- **A separate 4B draft model is much worse**: low acceptance (different fine-tune / architecture) plus the draft itself costs ~65 ms/token on the host CPU.
- **4B MTP is not available**: `qwen4b-tw-dpo-v2` declares `nextn_predict_layers = 1`, but its MTP tensors were dropped during the fine-tune export (`GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj")`).
- **Historical status vs. §14–§15 update**: At this pre-repack stage (`6.46 → 7.19 tok/s`), `draft-mtp` (`n-max 1`) was enabled for 35B because it amortized ~65 ms of per-step RPC overhead. Once KleidiAI/`I8MM` repacking (§8), persistent threadpools (§12), scatter-gather `sendmsg` (§13), and `GGML_RPC_SPIN_MS` (§14) cut inter-phone hop latency to `~1 ms`, Stage 1–3 profiling (§14.1, §14.3) showed stock `draft-mtp` became a `-16.5%` regression (`7.84` vs `9.39 tok/s`) due to 2-token verify cost, `GRAPH_COMPUTE` UID invalidation, and `2× 993 KB` logits transfers — so `cluster.sh` now defaults to **`MTP off`** (`ENABLE_MTP=1` to opt in; see §15 for content-hash MTP graph caching + Top-K logits results).

### 7.2 Tensor parallelism (`-sm tensor`) across phones

Note: `--shard`/`--ple` in this build only loads extra GGUF shard files; it is **not** tensor parallelism. The parallel mode is `-sm tensor` (experimental, requires flash attention, `--fit` not supported). It uses the meta backend, which all-reduces each layer's partial results either:
- **directly between RPC servers** (`ggml_backend_rpc_comm_init`, port = rank-0 port + 1000, **2 ranks only**, endpoints must be mutually reachable), or
- via a **host-mediated fallback** (tensor copies through the host) when direct comm is unavailable (`GGML_RPC_NO_COMM=1`, >2 ranks, or unreachable peers).

Phones on separate RNDIS subnets cannot reach each other, so direct comm was tested by chaining `adb forward` (host → phone A:51052) with `adb reverse` (phone B:51052 → host:51052).

`qwen4b-tw-dpo-v2-q4_k_m`, `llama-bench -p 64 -n 32`:

| Phones | Transport / all-reduce path | `-sm layer` pp64 / tg32 | `-sm tensor` pp64 / tg32 |
| :---: | :--- | :---: | :---: |
| 2 | RNDIS, host-mediated fallback | `48.38` / `9.64` | `20.07` / **`1.20`** |
| 3 | RNDIS, host-mediated fallback | `47.45` / `8.46` | `13.78` / **`0.62`** |
| 2 | adb, **direct phone↔phone** (forward+reverse chain) | `49.42` / `9.78` | `28.81` / *timed out (>4 min for 32 tokens)* |

Findings:
- **Tensor parallelism works functionally, but is 8–14× slower on decode.** Every layer needs at least one all-reduce. With ~1–2 ms per USB/TCP round trip, 33–41 layers × multiple round trips costs far more than the compute saved by splitting each layer.
- Direct phone↔phone all-reduce improves prefill (20 → 29 tok/s) but decode remains unusable.
- **Conclusion**: on USB-tethered phones, keep `-sm layer`. Tensor parallelism would need a low-latency interconnect (RDMA / NVLink-class), not 1 ms TCP hops.

---

## 8. Fixing ARM KleidiAI & `I8MM` Weight Repacking over `ggml-rpc`

### 8.1 Root Causes in Upstream `ggml-rpc`
1. **No `extra_buffer_type` or `tensor->extra` propagation**: `rpc_server` allocates every remote buffer via `ggml_backend_get_default_buffer_type(backends[dev_id])` (`CPU`, never `CPU_KLEIDIAI` or `CPU_REPACK`), explicitly rejects `tensor->extra != nullptr` in `rpc_server::init_tensor`, and reconstructs fresh `ggml_tensor` structs (`extra = nullptr`) on each RPC request.
2. **Buffer size overflow (`free(): invalid next size`)**: KleidiAI prepends a `kleidiai_weight_header` plus 64-byte alignment (e.g. `+64 B` on `Q4_0`, `+22.5%` on `Q6_K` re-quantized to per-row `Q8`), whereas `ggml_backend_rpc_buffer_type_get_alloc_size` does not query the server when `ne[0] % 512 == 0` and reserves only `ggml_nbytes(tensor)`.
3. **16 MB chunked `set_tensor` incompatibility**: Both `CPU_KLEIDIAI` and `CPU_REPACK` assert `offset == 0 && size == ggml_nbytes(tensor)` inside `set_tensor`, incompatible with uncached 16 MB chunked `rpc_server::set_tensor` transfers.

### 8.2 Fix (`patches/rpc-kleidiai-repack.patch`)
Implemented **server-side lazy weight repacking** inside `rpc_server::graph_compute` with zero wire-protocol changes and full `-c` disk-cache compatibility:
- Scans the deserialized graph to exclude non-weight tensors (`GET_ROWS` / tied `token_embd.weight`, `view_src`, computed op outputs, and non-`src[0]` operands) and invalidates any repacked region if subsequently written via `set_tensor*` / `memset_tensor` / `copy_tensor`.
- Repacks in-place with zero permanent RAM overhead whenever `alloc_size <= ggml_nbytes(src0)`, and allocates an aligned `side_buf` of `alloc_size` bytes whenever `alloc_size > ggml_nbytes(src0)` (preventing heap corruption).
- Routes 2D `Q8_0` / `Q4_0` `MUL_MAT` weights to **`CPU_KLEIDIAI` (`I8MM`)**, and routes `Q4_K` / `Q5_K` / `Q6_K` (`q6_K_8x8_q8_K`, lossless in-place) plus all 3D MoE `MUL_MAT_ID` expert tensors to **`CPU_REPACK` (`I8MM`)** (tunable via `GGML_RPC_WEIGHT_REPACK=0|1|2`).

### 8.3 Measured Speedup (`-d CPU -t 6 -c`, `-fa on`, USB RNDIS)

| Model | Metric | Baseline (No Repack) | `CPU_REPACK` Only (`Mode 2`) | **KleidiAI + `CPU_REPACK` (`Mode 1`)** | Gain |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`qwen4b-tw-dpo-v2-q8_0`** (1 phone) | Prefill `pp64` | `44.36 tok/s` | `118.86 tok/s` | **`198.56 tok/s`** | **4.48×** |
| **`qwen4b-tw-dpo-v2-q8_0`** (1 phone) | Decode `tg32` | `11.95 tok/s` | **`12.22 tok/s`** | `11.57 tok/s` | +2% (Mode 2) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (1 phone) | Prefill `pp64` | `43.00 tok/s` | — | **`81.39 tok/s`** | **1.89× (+89%)** |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (1 phone) | Decode `tg16` | `11.72 tok/s` | — | **`16.97 tok/s`** | **+45%** |
| **`qwen4-35b-tw-dpo-v2`** (3 phones) | Prefill `pp64` | `34.56 tok/s` | — | **`47.38 tok/s`** | **+37%** |
| **`qwen4-35b-tw-ud35-vl-64k`** (3 phones, 64K ctx + VL + MTP, live HTTP) | `pp561` / `tg128` | `tg = 6.81 tok/s` | — | **`35.01` / `7.38 tok/s`** | **+8% decode, fast prefill** |

---

## 9. Scaling to a 6-Device Heterogeneous Cluster (`SM8750` + `MT6991` + `SM8550` + `SM8250`, 80 GB RAM)

Adding a MediaTek Dimensity 9400+ (`MT6991`, 12 GB RAM), a Snapdragon 8 Gen 2 (`SM8550`, 12 GB RAM), and a Snapdragon 865+ (`SM8250`, 8 GB RAM) tablet alongside the three 16 GB `SM8750` phones brings total cluster RAM to **73.6 GiB physical (`80 GB` marketed)** across 6 dedicated USB 3.0 RNDIS links.

### 9.1 Single-Device SoC, Memory Speed & Backend Comparison (`qwen4b-tw-dpo-v2-q4_k_m`, 2.54 GiB / 2.73 GB)

| SoC | CPU Topology | Memory Specs (64-bit, 4×16-bit) & Peak BW | Backend / Threads | Prefill `pp64` | Decode `tg32` | Effective LLM BW |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Qualcomm `SM8750`** (16 GB) | 2× Oryon-L (4.47 GHz) + 6× Oryon-M (3.53 GHz) | LPDDR5X-9600/10667 (`76.8–85.3 GB/s`) | `CPU -t 6` (`I8MM` Repack) | **`81.39 tok/s`** | **`16.97 tok/s`** | **`46.3 GB/s`** (54–60%) |
| **MediaTek `MT6991Z`** (12 GB) | 1× X925 (3.73 GHz) + 3× X4 (3.30 GHz) + 4× A720 (2.40 GHz) | LPDDR5X-9600/10667 (`76.8–85.3 GB/s`) | `CPU -t 6` (`I8MM` Repack) | **`54.59 tok/s`** | **`11.49 tok/s`** | **`31.4 GB/s`** (37–41%) |
| **MediaTek `MT6991Z`** (12 GB) | Mali-G925-Immortalis MC12 (`KHR_coopmat`) | LPDDR5X-9600/10667 (`76.8–85.3 GB/s`) | `Vulkan0` | `12.75 tok/s` | `9.80 tok/s` | `26.8 GB/s` (31–35%) |
| **Qualcomm `SM8550`** (12 GB) | 1× X3 (3.36 GHz) + 4× A715/A710 (2.80 GHz) + 3× A510 (2.02 GHz) | LPDDR5X-8533 (`68.3 GB/s`) | `CPU -t 5` (`I8MM` Repack) | **`43.14 tok/s`** | **`8.60 tok/s`** | **`23.5 GB/s`** (34%) |
| **Qualcomm `SM8250`** (8 GB) | 1× A77 (3.09 GHz) + 3× A77 (2.42 GHz) + 4× A55 (1.80 GHz) | LPDDR5-5500 (`44.0 GB/s`) | `CPU -t 4` (`ARMv8.2 DotProd`) | **`24.71 tok/s`** | **`5.28 tok/s`** | **`14.4 GB/s`** (33%) |

### 9.2 Does `MT6991` (ARMv9.2-A with SVE2) Need a Separate Binary?
**No — the shared `armv8.7-a+fp16+fp16fml+dotprod+i8mm+bf16` + `KleidiAI` + `CPU_REPACK` bundle is already optimal:**
- Cortex-X925 / Cortex-X4 / Cortex-A720 implement **128-bit SVE2 (`sve_cnt = 16` bytes)**, identical in vector width to **128-bit NEON `I8MM`** (`SMMLA`/`UMMLA`/`USMMLA`), and `MT6991` does not implement SME/SME2.
- In `llama.cpp`, both `ggml-cpu/arch/arm/repack.cpp` (`ggml_cpu_get_sve_cnt() == QK8_0`) and `ggml-cpu/kleidiai/kleidiai.cpp` (`runtime_feat.sve_cnt == QK8_0`) only dispatch to SVE microkernels when `sve_cnt == 32` (**256-bit SVE**, e.g. Graviton 3/4). Furthermore, `KleidiAI v1.32.0` compiles its microkernels with per-file target flags and dispatches dynamically at runtime, while keeping global `-march` free of `+sve` preserves a single universal binary across `SM8750` (no SVE), `MT6991`, and `SM8550`.

### 9.3 Heterogeneous Cluster Scheduling (`scripts/cluster.sh`)
- **RAM-descending greedy tiering**: `llama-server --fit on` fills `RPC0 → RPC1 → ... → RPCn` greedily. Sorting devices by `MemTotal` descending places the 16 GB `SM8750` flagships at `RPC0..RPC2`, `MT6991` at `RPC3`, and `SM8550` at `RPC4`, so 4B models (`RPC0`) and ≤33 GB models stay on the fastest `SM8750` tier while 35B+ / 50B+ models spill cleanly onto `MT6991` and `SM8550`.
- **Per-SoC auto thread count (`RPC_THREADS=auto`)**: Counts cores with `cpuinfo_max_freq > 2.2 GHz` capped at `6`, automatically selecting `-t 6` on `SM8750` & `MT6991` and `-t 5` on `SM8550`.
- **Dynamic per-device `fit-target` CSV**: Because `ggml-cpu` reports `MemTotal` rather than `MemAvailable`, `cluster.sh` computes `max(FIT_TARGET, MemTotal - MemAvailable + 1800 MiB)` per device so non-debloated 12 GB tablets never exceed physical free RAM or trigger zram/`kswapd` thrashing.

### 9.4 Google Gemma 4 (`QAT Q4_0`) Benchmarks on ARM KleidiAI RPC

Because Google's official Gemma 4 QAT GGUFs (`ggml-org/gemma-4-*-it-GGUF`) use **`Q4_0`** weights, 100% of 2D linear layers route directly into ARM **`CPU_KLEIDIAI`** (`I8MM` on `SM8750`/`MT6991Z`/`SM8550`, `DOTPROD` on `SM8250`), while 3D MoE expert tensors route into `CPU_REPACK` (`q4_0_4x8`):

| Model | Cluster Placement | Prefill (`pp64` / `pp256`) | Decode (`tg`) | Key Finding |
| :--- | :--- | :---: | :---: | :--- |
| **`gemma-4-e2b-it` (`Q4_0`)** | 1× `SM8750` (`RPC0`, `-t 6`) | **`244.02` / `274.82 tok/s`** | **`24.87 tok/s`** | 275/275 tensors in `CPU_KLEIDIAI` `I8MM` |
| **`gemma-4-e2b-it` (`Q4_0` + `mmproj`)** | 1× `SM8250` (`RPC5`, `-t 4`, Pool 4 resident) | **`103.18 tok/s`** (`pp64`) | **`8.10 tok/s`** (`7.06` w/ MTP) | **4.18×** faster prefill & **+53%** faster decode than 4B `Q4_K_M` (`24.71` / `5.28`) on 2020 Snapdragon 865+ |
| **`gemma-4-26b-a4b-it` (`Q4_0` MoE + `mmproj`)** | **2× `SM8750` (`RPC0,RPC1`)** | **`73.73` / `77.11 tok/s`** | **`10.53 tok/s`** (`10.41` live HTTP) | **Best 26B-A4B config** (265 tensors repacked; leaves `RPC2` free!) |
| **`gemma-4-26b-a4b-it` (`Q4_0` MoE)** | 3× `SM8750` (`RPC0,RPC1,RPC2`) | `68.77` / `75.80 tok/s` | `9.71 tok/s` | Extra USB RNDIS hop makes 3 phones 8% slower than 2 phones |
| **`gemma-4-26b-a4b-it + External MTP (`Q8_0`)`** | 2× `SM8750` (`draft-mtp`, `n-max 1`) | `28.12 tok/s` (`pp41`) | `6.40 tok/s` (51.6% accept) | Separate 441 MB `gemma4-assistant` `Q8_0` 262K-vocab head adds extra RPC pass → disabled |

---

## 10. Long-Context & Multi-Turn Agent Parameter A/B Tuning (`128K` + `Q8_0` KV, `ubatch`, Checkpoints & MTP Gate)

Following a disciplined keep-only-verified-speedups methodology (benchmarking each parameter group independently and reverting regressions), four runtime tuning axes were evaluated across `gemma-4-26b-a4b-it` (`2× SM8750`) and `qwen4-35b-tw-ud35-vl` (`Qwen4-35B-A3B` across 3 ARMv9 `I8MM` nodes, 0 layers on host CPU):

### 10.1 Micro-Batch Size (`--ubatch-size` / `-ub`): L2 Cache Working Set vs. RPC Hop Count

`llama-bench` (`-b 2048 -fa on`, `2× SM8750`) and live `llama-server` (`3.3K` / `1.9K` token prompts):

| Model & Topology | `ubatch = 128` | `ubatch = 256` | `ubatch = 512` (Default) | `ubatch = 1024` | `ubatch = 2048` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gemma-4-26b-a4b-it` (`2× SM8750`)** `pp1024` | **`72.79 tok/s`** | `66.71 tok/s` | `60.60–71.33 tok/s` | `54.89 tok/s` (−23%) | `51.67 tok/s` (−28%) | **Set `ubatch-size = 128`** (+8–10% faster warm 2.1K–3.3K prefill: `58.22` vs `53.87 tok/s`) |
| **`gemma-4-26b-a4b-it` (`2× SM8750`)** `pp2048` | — | — | **`68.99 tok/s`** | `59.14 tok/s` (−14%) | `45.12 tok/s` (−35%) | Reject `1024` / `2048` |
| **`qwen4-35b-tw-ud35-vl` (`3× ARMv9`)** `pp1867` | `26.74 tok/s` | `26.95 tok/s` | **`28.01 tok/s`** | — | — | **Keep `ubatch-size = 512`** |

**Why**:
- Raising `ubatch` above `512` (`1024`–`2048` tokens = `11–22 MiB` activation tiles) spills out of `SM8750`'s **12 MB shared L2 cache** into LPDDR5X, causing a **14%–35% prefill slowdown**.
- On 2-phone `gemma-4-26b-a4b-it` (`Q4_0` `CPU_KLEIDIAI`), shrinking `ubatch` to **`128`** (`1.4 MiB` tile) maximizes L2 residency and boosts sustained 2.1K–3.3K prefill by **+8.1% to +10.0%**. Across 3 devices (`qwen4-35b`), the extra cross-device RPC round-trips at `ubatch = 128` slightly outweigh the L2 gain, so `512` remains optimal.

### 10.2 KV Cache Quantization (`f16` vs. `q8_0` vs. `q4_0`) + `128K` (`131,072`) Context Window

| Model | Config | `pp512 @ d2048` | `tg32 @ d2048` | Live `3.3K`-ctx Decode (`tg`) | Max Context & Memory Impact | Decision |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`gemma-4-26b-a4b-it`** | `f16` KV, `64K` ctx | `50.64 tok/s` | `7.25 tok/s` | `5.90–6.39 tok/s` | `65,536` (`1.0×` KV RAM) | Baseline |
| **`gemma-4-26b-a4b-it`** | **`q8_0` KV, `128K` ctx** | `45.41 tok/s` | **`7.69 tok/s` (+6.1%)** | **`7.40–7.68 tok/s` (+16% to +30%)** | **`131,072` (~47% less KV RAM/tok)** | **Enabled globally** |
| **`gemma-4-26b-a4b-it`** | `q4_0` KV, `64K` ctx | `45.20 tok/s` | `7.67 tok/s` | — | 4-bit NEON unpack overhead, lower precision | **Rejected** (keep `q8_0`) |
| **`qwen4-35b-tw-ud35-vl`** | **`q8_0` KV, `128K` ctx** | — | — | **`5.76–5.84 tok/s`** (+6% vs `5.48`) | **`131,072` (`1.33 GiB` total KV across 3 nodes, load `144s → 106s`)** | **Enabled globally** |

**Why**: Because `Qwen4-35B-A3B` has only 10 full GQA layers (with 30 O(1)-memory Gated DeltaNet recurrent layers), `q8_0` KV cache holds a full **`128K` (`131,072`) context window** in just **`1.33 GiB`** across 3 devices (~`450 MiB`/device — almost identical RAM to `64K` at `f16`!), while accelerating long-context attention decode by **+6% to +30%**. Going further to `q4_0` gives zero additional speedup (`7.69 → 7.67 tok/s`) due to 4-bit unpacking overhead on ARM NEON, so `q4_0` was discarded in favor of near-lossless `q8_0`.

### 10.3 Multi-Turn Context Checkpoints (`--checkpoint-min-step`), KV Shifting & Host Slot Cache

| Experiment (`Qwen4-35B-TW-UD35-VL` & `Gemma-4-26B-A4B`) | Measured Impact | Decision |
| :--- | :--- | :--- |
| **`--checkpoint-min-step 256`** (vs. default `8192`) on Agent/WebUI edit & rollback (`~1.9K` prompt) | Cached prefix jumped `1364 → 1748` tokens; Turn-2 rollback TTFT dropped **`18.50 s → 8.55 s` (2.16× faster, −53.8%)**, zero Turn-1 penalty | **Enabled (`checkpoint-min-step = 256`)** |
| `--checkpoint-min-step 0` (unlimited checkpoint frequency) | Ring buffer (`32` max checkpoints) evicted earlier checkpoints (`cache_n = 1620`, TTFT `10.77 s` vs `8.55 s` @ `256`) | **Rejected** (`256` wins) |
| `--cache-reuse 256` (KV RoPE shifting on mutated early headers) | No-op (`cache_n = 1`) on hybrid Gated DeltaNet (`Qwen4`) and rolling SWA (`Gemma 4`) models because recurrent/SWA states cannot shift arbitrary interior positions | **Omitted** (not applicable to DeltaNet/SWA) |
| `--cache-ram 0` (disabling 8 GiB host idle-slot cache) | Did not speed up new-session Turn-3 (`51.81` vs `56.97 tok/s` with default `8192`) and loses multi-session restoration | **Reverted** (keep default `8192`) |

### 10.4 Built-in MTP Draft Confidence Gate (`--spec-draft-p-min` on `Qwen4-35B-TW-UD35-VL`)

| `--spec-draft-p-min` | Draft Acceptance (`accepted / drafted`) | Net `140`-Token Decode (`tg`) | Decision |
| :---: | :---: | :---: | :--- |
| **`0.00` (Default)** | `60 / 79` (`75.9%`) | **`5.42 tok/s`** (`adb forward`; `7.38 tok/s` on 3× `SM8750` RNDIS) | **Keep `0.00` default** |
| `0.50` | `59 / 71` (`83.1%`) | `5.12 tok/s` (**−5.5%**) | **Reverted** |
| `0.75` | `57 / 64` (`89.1%`) | `5.05 tok/s` (**−6.8%**) | **Reverted** |

**Why**: Because `Qwen4-35B`'s built-in MTP head already achieves **~76% unconditional greedy acceptance** at `n-max = 1`, gating draft verification on softmax probability (`0.50` / `0.75`) discards valid argmax matches (`60 → 57` accepted bonus tokens), reducing overall token generation throughput.

---

## 11. Host Kernel Tuning (`scripts/tune-host.sh`) & Custom `Linux 7.4.0-zen4-allm` Benchmarks

Even though the AMD Ryzen 5 8600G host runs **0 AI layers**, it acts as a high-frequency 6-port USB 3.0 RNDIS TCP packet switch (~40–80 micro-RPC round-trips per generated token). Inspecting `ggml-rpc/transport.cpp` and host kernel telemetry exposed several host-side bottlenecks and tuning opportunities:

### 11.1 Host OS & Network Stack Optimizations (`scripts/tune-host.sh`)
1. **USB RNDIS Route & DNS Isolation (`Driver=rndis_host cdc_ether`)**: Android USB tethering advertises itself via DHCPv4 as both a default gateway and DNS server even when phone Wi-Fi is disabled, hijacking host DNS/routing if the primary LAN NIC flaps. Matching `Driver=rndis_host cdc_ether` with `UseDNS=false`, `UseRoutes=false`, `UseGateway=false`, and `[Link] RequiredForOnline=no` (avoiding `Alternative Names: enx<mac>` collisions on PCI NICs and avoiding 120 s `systemd-networkd-wait-online` boot delays) isolates RNDIS strictly to `/24` point-to-point RPC subnets.
2. **Eliminating 40 ms TCP Delayed ACK (`QuickAck=true`, `initcwnd 64`)**: `ggml-rpc` sets `TCP_NODELAY` but does **not** set `TCP_QUICKACK`. Enabling per-route `QuickAck=true` (`quickack 1`) and `InitialCongestionWindow=64` on all USB RNDIS routes removes Delayed ACK tail stalls.
3. **Low-Latency Socket & TCP Pacing (`99-allm-rpc.conf`)**:
   - `net.ipv4.tcp_slow_start_after_idle = 0` (preserves full TCP congestion window between user chat turns)
   - `net.ipv4.tcp_autocorking = 0` & `net.ipv4.tcp_thin_linear_timeouts = 1` (immediate SSE/RPC flush)
   - `net.core.busy_poll = 50` & `net.core.busy_read = 50` (50 µs socket poll before sleeping)
   - `net.core.default_qdisc = fq` & `net.ipv4.tcp_congestion_control = bbr` (replaces `pfifo_fast` + `cubic`)
4. **CPU `amd-pstate-epp` `performance` & xHCI MSI IRQ Spreading**: Switching `amd-pstate-epp` from `powersave` (`balance_performance`) to `performance`, setting `usbcore.autosuspend=-1` + `pcie_aspm=off`, and spreading the xHCI MSI interrupts across distinct Zen 4 cores prevents `100–300 µs` CPPC frequency-ramp penalties and dual-controller IRQ collisions.

### 11.2 Custom `Linux 7.4.0-zen4-allm` Kernel Build
Compiled from upstream `kernel.org` **`Linux 7.4.0`** (`2026-12-20`, containing EEVDF short-slice latency improvements, `7.4-rc7` single-LLC `SIS_UTIL` fix, and `usbnet_skb_return()` `EVENT_RX_PAUSED` race fix `67ae1b80cf73`) + **Ubuntu `v7.4` mainline patches** + **Linux 7.5 `x86/mm: Remove the zapped-entry checks`** ([`patches/linux-7.5-x86-mm-remove-zapped-entry-checks.patch`](../patches/linux-7.5-x86-mm-remove-zapped-entry-checks.patch), `commit 909bdfd52e61`, 67 lines removed) with **`KCFLAGS="-O2 -march=znver4 -mtune=znver4"`**, `CONFIG_HZ=1000`, and built-in `CONFIG_TCP_CONG_BBR=y` / `CONFIG_NET_SCH_FQ=y`.

### 11.3 End-to-End Live HTTP Comparison Across All 6-Node Pools (`128K` + `Q8_0` KV)

| Pool & Hardware | Model | `7.0.0-48` Pre-Sysctl (`64K f16`) | `7.0.0-56` + `busy_poll` (`128K Q8_0`) | `7.0.0-56` + Full `tune-host.sh` | **`7.4.0-zen4-allm` (`-march=znver4`)** | Net Improvement |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Pool 1** (`3× SM8750`, 48 GB) | **`qwen4-35b-tw-ud35-vl-64k`** `pp2029` | `35.01 tok/s` | `40.42 tok/s` | `39.79 tok/s` | **`40.13 tok/s`** | **+14.6% to +15.5% prefill**, `128K` ctx |
| **Pool 1** (`3× SM8750`, 48 GB) | **`qwen4-35b-tw-ud35-vl-64k`** `tg128` / Turn-2 | `7.38 tok/s` | `7.66` / `8.34 tok/s` | **`7.96`** / `7.79 tok/s` | **`7.53` / `7.90 tok/s`** | **+4% to +8% decode** (`14.0–14.2s` Turn-2 TTFT, **3.6×**) |
| **Pool 1 Alt** (`2× SM8750`, 32 GB) | **`gemma-4-26b-a4b-it`** `pp2167` / `tg128` | `73.7` (`pp256`) / `10.41` | `62.33` / `10.71 tok/s` | — | **`63.54` / `10.73 tok/s`** (`8.54` @ 2.2K) | **New peak `10.73 tok/s`**, **14.5–15×** Turn-2 TTFT (`2.36s`) |
| **Pool 2** (`1× MT6991Z`, 12 GB) | **`qwen4b-tw-dpo-v2-q4_k_m`** `pp73` / `tg128` | `11.49 tok/s` (`tg32`) | `47.94` / `12.17 tok/s` | `42.88` / `11.65 tok/s` | **`47.79` / `12.30 tok/s`** | **+7.0% sustained decode (`12.30 tok/s`)** |
| **Pool 3** (`1× SM8550`, 12 GB) | **`qwen4b-tw-dpo-v2-q8_0`** `pp73` / `tg128` | — | `46.72` / `7.91 tok/s` | — | **`44.93` / `7.64 tok/s`** | Resident `Q8_0` utility pool |
| **Pool 4** (`1× SM8250`, 8 GB) | **`gemma-4-e2b-it`** `pp69` / `tg128` | `8.10 tok/s` (`tg32`) | `51.73` / `7.97 tok/s` | — | **`46.73` / `7.24 tok/s`** | Resident multimodal edge pool |

**Conclusion**: Host TCP/RNDIS & CPU governor tuning (`tune-host.sh`) contributes a measurable **+4% to +8%** gain on multi-phone RPC streaming, while the custom `-march=znver4` **`Linux 7.4.0-zen4-allm`** kernel edges `Gemma-4-26B` (`62.33 → 63.54 tok/s` prefill, `10.71 → 10.73 tok/s` decode, `8.30 → 8.54 tok/s` @ 2.2K) and `MT6991Z` (`12.17 → 12.30 tok/s`) slightly higher (+1%–3%) with rock-solid `mmap`/`munmap` stability — confirming that >95% of end-to-end throughput is now cleanly saturated by the Android devices' ARMv9 KleidiAI cores and LPDDR5X memory bandwidth.

---

## 12. Phone-Side Persistent `ggml_threadpool`, Userspace `TCP_QUICKACK`, Oryon-1 ThinLTO & Samsung Governor Tuning

Inspecting `/proc/<pid>/status` on the live Android nodes revealed `Threads: 1` between RPC calls and uncovered four untouched phone-side bottlenecks:

### 12.1 Four Phone-Side Bottlenecks & Fixes ([`patches/rpc-threadpool-quickack.patch`](../patches/rpc-threadpool-quickack.patch))
1. **Upstream `ggml-rpc-server` Disposable Threadpool Bug**: `ggml_backend_rpc_start_server()` called `ggml_backend_set_n_threads()` without creating or attaching a persistent `ggml_threadpool`. Consequently, `ggml_graph_compute()` hit `disposable_threadpool = true` on **every single `RPC_CMD_GRAPH_COMPUTE`**, calling `pthread_create()` and `pthread_join()` `N - 1` times per subgraph hop (~15–30 OS threads spawned and destroyed per token across 3 phones) and resetting Android EAS/WALT per-thread utilization (`util_avg = 0`, causing cores to drop to `614–1017 MHz` between hops). Attaching a persistent `ggml_threadpool` (`poll = 50` hybrid ARM `yield` spin-wait before `pthread_cond_wait` sleep) keeps worker threads hot across RPC hops while dropping to `0%` CPU within ~20 ms when idle.
   - *Qualcomm `core_ctl` caveat*: Querying `sched_getaffinity(0)` at idle startup on Qualcomm `SM8550`/`SM8250` observes temporarily `core_ctl`-paused big cores (`cpu5` or `cpu6,7`) as masked out; pinning `N` spin-barrier threads to a `core_ctl`-truncated mask causes Android EAS to stack two spin-barrier threads on `cpu7` instead of a low-capacity `A510` little core, creating 4 ms CFS timeslice barrier stalls. Leaving `GGML_RPC_CPUMASK=off` by default lets Android EAS dynamically place the persistent high-`util_avg` threads 1-per-core across all big/Prime cores (`MT6991Z`, which lacks Qualcomm `core_ctl`, also supports `GGML_RPC_CPUMASK=0xfc` for `13.06 tok/s`).
2. **Phone-Side Userspace `TCP_QUICKACK` (No Root Required)**: Stock non-rooted Android cannot run `ip route change ... quickack 1` on `rndis0`. Re-arming `setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, 1)` inside `socket_t::impl::recv_data()` plus `SO_BUSY_POLL=50` and `4 MiB` `SO_RCVBUF`/`SO_SNDBUF` flushes phone → host ACKs immediately without Android's 40 ms `TCP_DELACK_MIN` delay.
3. **NDK r29 Clang 21 `-mtune=oryon-1` + ThinLTO (`-flto=thin`)**: Cross-compiling `phone-bundle-vk` with `-O3 -mtune=oryon-1 -flto=thin` (and `phone-bundle-vk-v82` with `-O3 -mtune=cortex-a77 -flto=thin`) optimizes instruction scheduling for Oryon's 8-wide pipeline and enables cross-TU inlining across `libggml-cpu.so` and `libggml-rpc.so`.
4. **Non-Root Samsung One UI Performance Settings**: Enabling `settings put global sem_enhanced_cpu_responsiveness 1`, `restricted_device_performance "0, 0"`, and `ram_expand_size 0` via `adb shell` in `optimize-phone.sh` / `cluster.sh` accelerates Prime-core frequency ramp-up without root.

### 12.2 Measured Phone-Side Optimization Results (Live HTTP on `Linux 7.4.0-zen4-allm`, `128K` + `Q8_0` KV)

| Pool & Device(s) | Model | Before Phone Patch (`7.4.0-zen4-allm`) | **After Phone Patch (`Persistent Pool + QuickAck + ThinLTO`)** | Phone-Side Speedup |
| :--- | :--- | :---: | :---: | :--- |
| **Pool 1 Alt** (`2× SM8750`) | **`gemma-4-26b-a4b-it`** (`tg128` / `2.8K`-ctx `tg`) | `10.73 tok/s` (`8.54` @ 2.2K) | **`12.72–12.90 tok/s`** (`9.19–9.39` @ 2.8K) | **+18.5% to +20.2% decode** (+8–10% long-ctx) |
| **Pool 4** (`1× SM8250` S865+) | **`gemma-4-e2b-it`** (`tg128`) | `7.24–8.10 tok/s` | **`8.88–9.14 tok/s`** | **+12.8% to +26.2% decode** |
| **Pool 2** (`1× MT6991Z` D9400+) | **`qwen4b-tw-dpo-v2-q4_k_m`** (`tg128`) | `12.30 tok/s` | **`12.72–13.06 tok/s`** (`13.24` peak) | **+3.4% to +6.2% decode** |
| **Pool 3** (`1× SM8550` S8G2) | **`qwen4b-tw-dpo-v2-q8_0`** (`tg128`) | `7.64–7.91 tok/s` | **`7.96–8.02 tok/s`** | **+1.4% to +5.0% decode** |
| **Pool 1** (`3× SM8750`) | **`qwen4-35b-tw-ud35-vl-64k`** (`pp2348` / `tg128`) | `40.13` / `7.53–7.90 tok/s` | **`40.48` (`45.5` chunk) / `7.73–8.04 tok/s`** | **Sustained `>8.0 tok/s` decode, faster 2.3K prefill** |

---

## 13. Three-Pillar Architecture Optimization & Qualcomm Hexagon NPU / Adreno OpenCL Over `ggml-rpc`

Building on the persistent RPC threadpool, three structural optimizations ([`patches/rpc-iov-moe-npu.patch`](../patches/rpc-iov-moe-npu.patch), [`scripts/cluster.sh`](../scripts/cluster.sh), [`scripts/ollama-proxy.py`](../scripts/ollama-proxy.py)) plus full `ggml-rpc` enablement for Qualcomm's Hexagon v79 HMX NPU (`HTP0`) and Adreno 830 OpenCL (`GPUOpenCL`) were implemented and benchmarked.

### 13.1 Pillar 1 — Dynamic Heterogeneous Scheduler (`cluster.sh` + `ollama-proxy.py`)
1. **Host USB/PCIe Topology & SoC Bandwidth Device Ranking (`rank_heterogeneous_devices`)**:
   - Sorting solely by raw `MemTotal` placed a `15,102 MiB` `SM8750` plugged into the Renesas card behind a 4-hop Pericom PCIe Gen2 (`5 GT/s`) switch at `RPC0`, ahead of two `15,101` / `15,090 MiB` `SM8750` nodes plugged into the native AMD B650 `20 Gbps` USB 3.2 root hub (`0c:00.0`).
   - Scoring each ADB node by `(RAM_Tier_GiB, SoC_Compute_BW_Score, Host_USB32_Topology_Score, MemTotal_MiB)` places both native AMD `20 Gbps` USB 3.2 `SM8750` nodes at `RPC0, RPC1` (so 2-phone `gemma-4-26b-a4b-it` executes with **zero packets crossing the PCIe Gen2 switch**) and deterministically ranks `MT6991Z` (`ARMv9.2 I8MM`, `~13 tok/s`) ahead of `SM8550` (`ARMv9.0`, `~8 tok/s`) within the `12 GB` tier.
2. **Pagecache-Immune `fit-target` Calculation (`calc_device_fit_target`)**:
   - `ggml-rpc-server -c` populates ~5 GiB of clean file pagecache (`Inactive(file)`), causing Android's `MemAvailable` watermark heuristic to under-report reclaimable memory by ~1.6 GiB (`fit-target` inflating from `3800` to `4397–5457 MiB` and spilling MoE layers to host CPU). Measuring true non-evictable RAM (`MemTotal - (MemFree + Buffers + Cached + SReclaimable - Shmem) + 1100`, floored at `3800 MiB`) keeps all 548 repacked tensors of `qwen4-35b-tw-ud35-vl-64k` 100% resident on the 3 `SM8750` phones (`3.3–4.4 GiB` `MemAvailable` headroom per phone).
3. **Runtime Complexity + ETA Load-Aware Proxy Router (`model="auto"` / `"fast"`, `/_proxy/scheduler`)**:
   - Atomically tracks per-pool `inflight` leases and live EWMA `tok/s` across all 4 resident model pools. `auto` routes long-context, tool-calling, code/architecture, and flagship vision tasks to Pool 1 (`3× SM8750`), while `fast` and short bursts fan out across idle resident pools (`Pool 2` → `Pool 4` → `Pool 3`) in sub-millisecond atomic leases.
   - **Measured 4-Pool Concurrent Throughput**: Submitting 4 simultaneous requests (`1× auto` code + `3× fast` text) executes across all 6 Android devices in parallel (`8.13 + 12.74 + 9.04 + 7.98 =` **`37.89 tok/s` aggregate decode throughput**, **4.7×** single-pool decode and **1.77×** lower tail latency).

### 13.2 Pillar 2 — RPC Latency Reduction (`transport.cpp`, `ggml-rpc.cpp`, Host Zen 4 `libggml-rpc.so`)
1. **Scatter-Gather `sendmsg` / `recvmsg` Coalescing (`send_iov` / `recv_iov`, Zero Wire-Protocol Change)**:
   - With `TCP_NODELAY=1`, upstream `send_rpc_cmd_payload` issued 3–4 separate `send()` syscalls (`1 B` cmd + `8 B` size + header + payload) and `send_msg` / `recv_msg` issued 2 separate syscalls, fragmenting every RPC op into 2–4 separate TCP segments and USB RNDIS URBs. Coalescing via `::sendmsg` / `::recvmsg` `struct iovec` transmits each command or response in **1 single TCP/RNDIS frame** and halves `TCP_QUICKACK` syscalls.
2. **Lock-Free `message_queue::try_pop` + Adaptive Host `rpc_dispatcher` Spin (`-march=znver4 -flto`)**:
   - Upstream only enabled `busy_spin_users` in `-sm tensor`, forcing all 6 host `rpc_dispatcher` threads into `futex` sleep/wake on every `-sm layer` RPC hop, and used `std::this_thread::yield()` syscall instead of x86 `PAUSE` (`__builtin_ia32_pause()`). Adding an atomic `approx_size` fast-path + 100 ms active-window `PAUSE` spin (`GGML_RPC_HOST_SPIN=1`, dropping to `0.0%` CPU after 100 ms idle) eliminates host dispatcher wakeup jitter.

### 13.3 Pillar 3 — MoE Expert Optimization (`ggml-cpu/repack.cpp::forward_mul_mat_id` & `ggml-cpu.c`)
1. **Block-Parallel `src1` Quantization in Decode**: Upstream `for (i11 = ith; i11 < ne11; i11 += nth)` ran single-threaded (`ith == 0` only) whenever `ne11 == 1` (`ffn_gate_exps` / `ffn_up_exps`), leaving 5 of 6 cores idle before `ggml_barrier`. Splitting `ne10` blocks (`qk = 32` / `256`) across all `nth` threads parallelizes `from_float` 6×.
2. **Compact Sorted `active_experts` + Flattened 64B-Aligned Dynamic Heterogeneous Work-Stealing**: Instead of scanning all 256 experts and statically splitting `ne01 = 512` into `512 / 6 = 85`-float unaligned slices (causing mid-cache-line false sharing and forcing `4.47 GHz` Oryon Prime cores to wait for `3.53 GHz` cores on every expert), `ith == 0` builds a sorted `active_experts[0..n_active-1]` (`<= 8`) list and flattens `(expert_idx, 32/64-row tile)` across `ggml_threadpool_chunk_add`, with next-expert `__builtin_prefetch`.
3. **4-Token ARM `I8MM` `GEMM` in MoE Prefill**: When an active expert receives `>= 4` tokens during prefill, threads pack groups of 4 routed `src1` rows via NEON `ggml_quantize_mat_t` and execute `gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>` into an L1-resident `float tile_dst[4 * 64]` stack buffer before scattering to `dst`, cutting weight memory reads by **4×**.
   - **Measured Impact on `gemma-4-26b-a4b-it` (`2× Native USB 3.2 SM8750`)**: `2.9K`-token MoE prefill jumped **`61.58 → 70.42 tok/s` (+14.4%)**, `2.9K`-context decode rose **`9.19–9.39 → 9.99 tok/s` (+6.4% to +8.7%)**, and short decode reached **`12.91 tok/s`**.

### 13.4 Qualcomm Hexagon v79 HMX NPU (`HTP0`) & Adreno 830 OpenCL (`GPUOpenCL`) Over `ggml-rpc`

#### Why Upstream `ggml-rpc` Failed on `OpenCL` & `Hexagon` — And the `ggml-rpc.cpp` Fix
1. **Ephemeral `tensor->extra` Destruction (`rpc_server::init_tensor` line 2505)**: Upstream `rpc_server` explicitly rejected backends populating `tensor->extra` and recreated fresh `ggml_tensor` structs (`extra = nullptr`) on every RPC command, losing OpenCL's `ggml_tensor_extra_cl*` SOA sub-buffers (`GGML_ASSERT(extra)` crash) and Hexagon's `HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_LOWERED_F16` bitflags.
2. **Chunked `16 MiB` `set_tensor` & Skipped `get_alloc_size` (`ne[0] % 512 == 0`)**: OpenCL `GGML_OPENCL_SOA_Q` requires `+4 * alignment` carve slack on **all** quantized tensors and asserts single-shot `offset == 0 && size == ggml_nbytes(tensor)` uploads; Hexagon `opt_rt_repack` pads tiled weights to `32×32` and requires `GGML_BACKEND_BUFFER_USAGE_COMPUTE` vs `WEIGHTS` tagging.
3. **Fix in [`patches/rpc-iov-moe-npu.patch`](../patches/rpc-iov-moe-npu.patch)**: Added server-side `persisted_extras` & `post_compute_extras` maps, automatic `WEIGHTS`/`COMPUTE` buffer usage inference, single-shot non-CPU `set_tensor` buffering, and layout-cached `get_alloc_size` queries for all static/quantized tensors — compiled as a drop-in `libggml-rpc.so` compatible with upstream `llama-b13743-bin-android-arm64-snapdragon.tar.gz` (`libggml-hexagon.so` + signed `libggml-htp-v79.so` + `libggml-opencl.so` + `libadreno-opencl-kernels.so`, **no root and no Hexagon SDK required**).

#### Empirical `SM8750` Benchmarks: Native On-Device vs. Over USB RNDIS `ggml-rpc`

| Model (`SM8750` Galaxy Z TriFold) | Backend & Execution Path | Prefill `pp128` | Decode `tg64` / Live HTTP | Usable Memory Limit & Production Fit |
| :--- | :--- | :---: | :---: | :--- |
| **`gemma-4-e2b-it` (`2.63 GiB` `Q4_0`)** | **Hexagon v79 HMX NPU (`HTP0`) — Native On-Device** | **`3,842.55 tok/s`** | **`40.23 tok/s`** (`tg32`) | 32-bit cDSP `DMA64=off` `vmem ≈ 3.18 GiB` (`~2.8 GiB` model max) |
| **`gemma-4-e2b-it` (`2.63 GiB` `Q4_0`)** | **Hexagon v79 HMX NPU (`HTP0`) — Over USB RNDIS `ggml-rpc`** | **`1,311.95 tok/s`** | **`27.71 tok/s`** (`26.98` HTTP) | **5.1× faster prefill & +11% decode** vs Oryon CPU RPC; verified coherent `繁體中文` |
| **`gemma-4-e2b-it` (`2.63 GiB` `Q4_0`)** | **Adreno 830 `GPUOpenCL` (`SOA_Q`) — Native On-Device** | **`1,017.54 tok/s`** | **`31.22 tok/s`** (`tg32`) | `6,527 MiB` usable OpenCL VRAM/phone (`1,024 MiB` max single buffer) |
| **`gemma-4-e2b-it` (`2.63 GiB` `Q4_0`)** | **Adreno 830 `GPUOpenCL` (`SOA_Q`) — Over USB RNDIS `ggml-rpc`** | **`740.37 tok/s`** | **`20.17–21.62 tok/s`** (`19.50` HTTP) | **3.0× faster prefill** than Oryon CPU RPC & **3.5× faster** than Adreno Vulkan |
| **`gemma-4-e2b-it` (`2.63 GiB` `Q4_0`)** | Oryon CPU `KleidiAI I8MM` (`-t 6`) — Over USB RNDIS `ggml-rpc` | `244.0–274.8 tok/s` | `24.87 tok/s` | Full **`15.1 GiB` RAM/phone** (`45.3 GiB` across 3 phones) |
| **`qwen4b-tw-dpo-v2-q4_k_m` (`2.54 GiB`)** | **Hexagon v79 HMX NPU (`HTP0`) — Over USB RNDIS `ggml-rpc`** | **`974.18 tok/s`** | **`17.26 tok/s`** | **12.0× faster prefill** (`81.39 → 974.18`) & faster decode than Oryon CPU (`16.97`) |

**When to Use `HTP0` / `GPUOpenCL` vs. `Oryon CPU KleidiAI`**:
- **For `≤ 2.8 GiB` single-phone models (`Gemma-4-E2B`, `Qwen-4B Q4_K_M`) on `SM8750`/`SM8550`**: **`RPC_DEVICE=HTP0`** is a massive win (**5×–12× faster prefill** up to `1,312 tok/s` over RPC and **+2% to +11% faster decode** up to `27.7 tok/s` while leaving the ARM CPU completely idle).
- **For `≤ 6.5 GiB/phone` models**: **`RPC_DEVICE=GPUOpenCL`** completely outperforms Vulkan (`3.5×` faster) and delivers `3×` faster prefill than CPU, though Oryon `KleidiAI I8MM` slightly edges OpenCL on single-token decode (`24.87` vs `21.62 tok/s`) over RPC.
- **For large `13.6–35+ GB` flagship models (`Qwen4-35B-TW-UD35-VL` at `34.1 GiB` + `128K` KV)**: Because Hexagon v79 uses a 32-bit cDSP address space (`DMA64 disabled`, `max_vmem = 3.18 GiB` per phone = `~8.4 GiB` max across 3 phones) and Android's OpenCL driver caps global memory at `6.5 GiB/phone` (`19.5 GiB` across 3 phones), `34.1 GiB` `Qwen4-35B` cannot fit purely inside `HTP0` or `GPUOpenCL`; **`Oryon CPU KleidiAI + MoE Work-Stealing` (`45.3 GiB` across 3 phones)** remains the optimal default production backend for the `3 + 1 + 1 + 1` 4-model resident cluster.

---

## 14. Five-Stage Profiler & Optimization Roadmap (`7.84 → 9.60–10.60 tok/s` on `Qwen4-35B-TW-UD35-VL`)

To push 3-phone `Qwen4-35B-TW-UD35-VL` (`34.1 GiB` `UD-Q4_K_XL`, `0` host CPU layers) decisively beyond `8 tok/s` in sustained long-context decode, we built an env-gated zero-overhead instrumentation patch ([`patches/rpc-moe-trace-profiler.patch`](../patches/rpc-moe-trace-profiler.patch)) and automated 5-stage benchmark harness ([`bench/allm_profiler.py`](../bench/allm_profiler.py)).

### 14.1 Stage 1 — Micro-RPC Trace Profiler (`GGML_RPC_PROFILE=1`)

Instrumenting both host `rpc_dispatcher` (`[RPC-PROF-HOST]`) and phone `rpc_serve_client` (`[RPC-PROF-SRV]`) across a steady-state 40-token decode window (`109.4 ms/token` = `9.14 tok/s` pure 1-token decode) decomposed every micro-RPC per generated token:

| Endpoint & USB Topology | Assigned Layers (`fit 3800`) | `SET_TENSOR` / tok | `GRAPH_RECOMPUTE` / tok | `GET_TENSOR` / tok (Bytes) | Phone Compute (`exec_us`/tok) | Host Blocking `wire_us`/tok | Pure USB RNDIS Wire Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RPC0`** (Native AMD `20G` USB 3.2) | `blk.0 .. blk.14` (`15× Q5_K`) | `13.0` (`21.8 KB`) | `1.0` (`12 B`) | `1.0` (`32,768 B` hidden) | **`31.18 ms`** | `32.56 ms` | **`1.21 ms`** (`0.17 ms` copy) |
| **`RPC1`** (Native AMD `20G` USB 3.2) | `blk.15 .. blk.27` (`1×Q5_K + 12×Q6_K`) | `12.0` (`37.9 KB`) | `1.0` (`12 B`) | `1.0` (`32,768 B` hidden) | **`27.12 ms`** | `28.27 ms` | **`0.97 ms`** (`0.18 ms` copy) |
| **`RPC2`** (4-Hop PCIe-Switch USB) | `blk.28 .. blk.39` (`12× Q6_K`) + `output` | `13.0` (`38.2 KB`) | `1.0` (`12 B`) | `1.0` (**`993,280 B` logits**) | **`31.19 ms`** | **`45.29 ms`** | **`13.04 ms`** (`1.06 ms` copy) |
| **Cluster Total / Token** | **40 Layers + `248,320` Vocab Head** | **`38.0` async calls** | **`3.0` async calls** | **`3.0` sync calls (`1.06 MB`)** | **`89.49 ms` (81.8%)** | **`106.12 ms`** | **`15.22 ms` (13.9%)** |

**Key Stage 1 Findings**:
1. **Exactly `44` Micro-RPCs (+ `26` queue syncs) per Token in Pure Decode**: `38× SET_TENSOR` + `3× GRAPH_RECOMPUTE` (`12 B` each, 100% cached graph hit rate!) are pipelined asynchronously (`< 80 µs/tok` host enqueue overhead), and `sendmsg`/`recvmsg` scatter-gather + `TCP_QUICKACK` reduced inter-phone `32 KB` hidden-state hops to **`0.97–1.21 ms`**.
2. **Why `draft-mtp` Regressed (`7.47–7.84 tok/s` vs `9.14–9.39 tok/s` Without MTP)**:
   - Under `draft-mtp`, the MTP draft subgraph builds transient `cgraph` instances (`uid == 0`) and frees buffers (`FREE_BUFFER`), triggering **87 uncached `GRAPH_COMPUTE` uploads (`4.25 MB` graph serialization + `175` `SUPPORTS_OP` round-trips)**, **~105 micro-RPCs/step**, and **`2× 993 KB = 1.99 MB` of `248K`-vocab FP32 logits pulled across `RPC2`'s PCIe-switch USB link on every step**.
   - Simultaneously, 2-token verify doubles dense `MUL_MAT` time (`19.64 → 31.65 ms` on `RPC0`, `15.03 → 24.98 ms` on `RPC1`) and activates `10.3–11.4` distinct MoE experts instead of `8.0` (`2× gemv`), making a 2-token MTP step cost **`2.15×`** a 1-token step for only `1.68–1.80×` accepted tokens. Disabling `draft-mtp` immediately boosted decode by **+19.8%** (`7.84 → 9.39 tok/s`), boosted short prefill by **+147.7%** (`9.19 → 22.76 tok/s`), and freed **`590 MiB`** of unused `blk.40` (`nextn`) weights on `RPC2`.

### 14.2 Stage 2 — MoE Expert, Thread-Barrier & 40-Layer Profiler (`GGML_MOE_PROFILE=1`)

Instrumenting `repack.cpp::forward_mul_mat_id` and `ggml-cpu.c::ggml_graph_compute_thread` across all 40 layers (`blk.0 .. blk.39` + `output.weight` head) revealed three critical microarchitectural behaviors:

1. **MoE `MUL_MAT_ID` Internal Phase Efficiency (`0.00` Fallbacks)**:
   - Across `120` `MUL_MAT_ID` calls/token (`3` MoE matrices × `40` layers, `8.00` active experts out of `256`), **100% hit the KleidiAI/`I8MM` repacked fastpath** (`fallback = 0.00`).
   - Per-phone MoE breakdown per token (`RPC0` 15 layers / `RPC1` 13 layers / `RPC2` 12 layers):
     - Block-parallel `src1` quantization (`quant_ms`): **`0.011–0.026 ms`** (`< 0.5%` of MoE time!)
     - Expert routing + `ggml_barrier` (`route_bar_ms`): **`0.071–0.112 ms`** (`1.5%` of MoE time)
     - Dynamic work-stealing expert `GEMV` (`gemv_ms`): **`4.50–5.15 ms`** (`98.0%` pure weight streaming compute — **`~0.285 ms` per `Q5_K` layer** and **`~0.345 ms` per `Q6_K` layer**!)
2. **Per-Thread Work vs. `ggml_barrier` Spin-Wait (`T0..T5`)**:
   - In pure 1-token decode, thread barrier spin-wait accounts for **`9.6%–15.1%` (`2.96–4.38 ms`)** on `RPC0`, **`10.4%–19.7%` (`2.73–4.83 ms`)** on `RPC1` (where the two `4.47 GHz` Oryon-L Prime cores `T4, T5` finish compute in `19.7 ms` vs `22.3–23.5 ms` on the `3.53 GHz` Oryon-M cores), and **`4.4%–8.1%` (`1.30–2.40 ms`)** on `RPC2`. (Under `draft-mtp`, staggered wakeup across 2-token batches inflated barrier stall to **`30.1%–35.8%`**.)
3. **Smoking Gun #1 — Inter-Token C-State / DVFS Frequency Collapse on the First 3–4 Layers of Every Phone**:
   - Once warmed up mid-graph, steady-state layers take **`1.32 ms/layer`** (`blk.8..14`, `Q5_K`), **`1.45 ms/layer`** (`blk.24..27`, `Q6_K`), and **`1.34 ms/layer`** (`blk.33..39`, `Q6_K`).
   - However, the **first layers executed right after each phone's ~78 ms inter-token wait** suffered a **3×–4.8× latency spike** while Android `walt`/`schedutil` and LPDDR5X `bwmon` ramped back up from `1.017 GHz` idle clocks (`poll=50` only spun for `~3.8 ms` before `futex` sleep!):
     - `RPC0`: `blk.0 = 3.41 ms`, `blk.1 = 6.32 ms`, `blk.2 = 2.08 ms`, `blk.3 = 1.84 ms` (vs `1.32 ms` steady → **`+8.25 ms` lost/tok**)
     - `RPC1`: `blk.15 = 5.09 ms`, `blk.16 = 2.82 ms`, `blk.17 = 2.22 ms`, `blk.18 = 2.06 ms` (vs `1.45 ms` steady → **`+6.27 ms` lost/tok**)
     - `RPC2`: `blk.28 = 5.97 ms`, `blk.29 = 2.12 ms`, `blk.30 = 1.76 ms` (vs `1.34 ms` steady → **`+5.80 ms` lost/tok**)
     - **Total DVFS/Wakeup Penalty**: **`+20.32 ms / token` (`23%` of total phone compute!)**.
4. **Smoking Gun #2 — `RPC2` Tail Imbalance (`output.weight` + PCIe-Switch Logits Transfer)**:
   - `head` (`output.weight`, dense `248,320 × 2,048` vocab projection = `~415 MiB` read every token) takes **`7.66 ms`** on `RPC2` (equivalent to **5.7 full MoE Transformer layers**), plus **`13.04 ms`** to send `993 KB` of FP32 logits across the PCIe-switch USB link — leaving `RPC2` at **`45.29 ms/tok`** while native-USB3.2 `RPC1` spent only **`28.09 ms/tok`**.

### 14.3 Stage 3 — Topology-Aware Layer Placement Optimizer (`3× SM8750`)

Benchmarking 8 candidate placements (`temperature=0`, zero profiling overhead, 2 deterministic mixed C++20 + kernel-engineering prompts × 140 tokens each, **0 host CPU layers** verified on all runs):

| Placement Configuration | Layer Split (`RPC0 / RPC1 / RPC2`) | MTP | Avg Decode (`tg`) | Mixed / Tech `tg` | Avg Prefill (`pp100`) | Free `MemAvailable` (`RPC0 / RPC1 / RPC2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_mtp_on_fit_3800_3800_3800` | `15 / 13 / 12 + blk.40 + head` | ON | `7.84 tok/s` | `7.86` / `7.82` | `9.19 tok/s` | `4296 / 4514 / 3667 MiB` |
| `mtp_on_fit_native_2700_2500_4700` | Asymmetric `fit` | ON | `8.01 tok/s` | `7.89` / `8.13` | `7.44 tok/s` | `4402 / 4657 / 3681 MiB` |
| `no_mtp_fit_3800_3800_3800` | `15 / 13 / 12 + head` | OFF | `9.39 tok/s` | `9.34` / `9.43` | **`22.76 tok/s`** | `4451 / 4661 / 4545 MiB` |
| `no_mtp_fit_native_2500_2300_5100` | Asymmetric `fit` | OFF | `9.36 tok/s` | **`9.52`** / `9.21` | `18.94 tok/s` | `4463 / 4647 / 4557 MiB` |
| **`no_mtp_split_15_15_10` (Winner)** | **`15 / 15 / 10 + head`** | **OFF** | **`9.44 tok/s`** (`9.61` `tg_3s`) | **`9.50` / `9.39`** | `17.55 tok/s` | **`3899 / 2809 / 7099 MiB`** |
| `no_mtp_split_16_15_9` | `16 / 15 / 9 + head` | OFF | `9.30 tok/s` | `9.38` / `9.21` | `18.46 tok/s` | `3332 / 2798 / 7735 MiB` |
| `no_mtp_split_16_16_8` | `16 / 16 / 8 + head` | OFF | `9.31 tok/s` | `9.41` / `9.20` | `16.80 tok/s` | `3343 / 2199 / 8326 MiB` |

Shifting 2 `Q6_K` layers from `RPC2` (`12 → 10` layers + `output.weight` head) onto underloaded native-USB3.2 `RPC1` (`13 → 15` layers, matching `RPC0`'s `15` layers) equalizes per-phone decode compute across the 3 nodes while leaving `2.4–7.1 GiB` free physical RAM per phone even at `128K` context.
- **Decode vs. Short-Prefill Trade-off**: Note that while disabling MTP raises short-prompt prefill (`pp100`) by **+147.7%** (`9.19 → 22.76 tok/s` on `15/13/12`), shifting 2 `Q6_K` layers onto `RPC1` (`15/15/10`) trades `-22.9%` short-prefill speed (`22.76 → 17.55 tok/s`, still **+91%** faster than the `9.19 tok/s` MTP-on baseline) in exchange for higher steady-state decode (`9.39 → 9.44–9.53 tok/s`), because during compute-bound prefill `output.weight` is evaluated only on the final token (`n_outputs = 1`) rather than all 100 prompt tokens, making `15/15/10` slightly heavier on `RPC1` during `pp` in order to balance `RPC2`'s `7.66 ms` `output.weight` during `tg`.

### 14.4 Stage 4 — Threadpool Polling, Active Spin-Window (`GGML_RPC_SPIN_MS`) & Oryon CPU Scheduling

To eliminate the `+20.32 ms/token` inter-token C-state/DVFS ramp penalty discovered in Stage 2 without burning idle battery power, we added `GGML_RPC_SPIN_MS` in `ggml_graph_compute_poll_for_work()`: worker threads keep polling via ARM `yield` (`ggml_thread_cpu_relax()`) for up to `SPIN_MS` (`110 ms`, bridging the `~75 ms` 2-peer pipeline window) after each completed subgraph, then drop cleanly into `pthread_cond_wait` (`0.0%` CPU, `1017 MHz` idle clocks) `110 ms` after generation ends.

Sweeping 10 threadpool configurations on the winning `15,15,10` placement (`64K` ctx):

| Threadpool Configuration | Threads (`-t`) | `GGML_RPC_POLL` | `GGML_RPC_SPIN_MS` | `GGML_RPC_CPUMASK` | Avg Decode (`tg`) | Mixed / Tech `tg` | Post-Run SoC Temp (`RPC0/1/2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t6_poll0_spin0_off` | `6` | `0` | `0 ms` | `off` | `8.60 tok/s` | `8.63` / `8.56` | `51°C / 37°C / 39°C` |
| `t6_poll100_spin0_off` | `6` | `100` (~7.5 ms) | `0 ms` | `off` | `9.03 tok/s` | `9.10` / `8.97` | `48°C / 40°C / 42°C` |
| `t6_poll50_spin0_auto_strict` | `6` | `50` (~3.8 ms) | `0 ms` | `auto` + `strict=1,prio=1` | `8.94 tok/s` | `8.94` / `8.94` | `47°C / 41°C / 44°C` |
| `t6_poll50_spin0_off` (Stage 3 base) | `6` | `50` (~3.8 ms) | `0 ms` | `off` | `9.53 tok/s` | `9.50` / `9.56` | `50°C / 38°C / 41°C` |
| `t7_poll50_spin0_mask0xfe` | `7` | `50` | `0 ms` | `0xfe` (`cpu1..7`) | `5.08 tok/s` | `4.93` / `5.22` | `49°C / 41°C / 43°C` (`core_ctl` stall) |
| `t8_poll50_spin0_off` | `8` | `50` | `0 ms` | `off` (`cpu0..7`) | `6.34 tok/s` | `5.82` / `6.85` | `46°C / 42°C / 43°C` (`core_ctl` stall) |
| `t8_poll50_spin110_off` | `8` | `50` | **`110 ms`** | `off` (`cpu0..7`) | `9.80 tok/s` | `9.69` / `9.91` | `59°C / 45°C / 46°C` (RNDIS IRQ contention) |
| `t6_poll50_spin110_off` | `6` | `50` | **`110 ms`** | `off` | `10.16 tok/s` | `10.36` / `9.97` | `56°C / 45°C / 46°C` |
| `t7_poll50_spin110_mask0xfe` | `7` | `50` | **`110 ms`** | `0xfe` (`cpu1..7`) | `10.40 tok/s` | `10.57` / `10.23` | `58°C / 44°C / 47°C` |
| **`t6_poll50_spin110_auto_mask` (Winner)** | **`6`** | **`50`** | **`110 ms`** | **`auto` (`0xfc` = `cpu2..7`)** | **`10.43 tok/s`** | **`10.60` / `10.26`** | **`56°C / 46°C / 45°C`** |

**Why `-t 6` + `SPIN_MS=110` + `CPUMASK=auto` (`0xfc`) Wins (+33.0% Over `7.84 tok/s` Baseline)**:
- Keeping the 6 worker threads warm across the `~75 ms` inter-phone gap prevents both Android `schedutil` frequency collapse and Qualcomm `core_ctl` big-core parking (`t7` jumped **`5.08 → 10.40 tok/s` (+104.7%)** once `SPIN_MS=110` prevented `core_ctl` parking!).
- Binding the 6 compute threads to `cpu2..7` (`4× 3.53 GHz Oryon-M + 2× 4.47 GHz Oryon-L`) dedicates `cpu0..1` (`2× 3.53 GHz`) exclusively to **USB RNDIS softirqs and `ggml-rpc-server` TCP socket I/O**, beating `-t 8` (`9.80 tok/s`, `59°C`) while running `3°C` cooler (`56°C`).

### 14.5 Stage 5 — Full-Cluster Production End-to-End Regression (`1,536` Continuous Tokens @ `128K` + Vision)

Deploying the winning defaults into [`scripts/cluster.sh`](../scripts/cluster.sh) (`tensor-split = 15,15,10`, `GGML_RPC_SPIN_MS=110` on Pool 1, `GGML_RPC_CPUMASK=auto` on 8-big-core `SM8750`/`MT6991Z`, profiling disabled `0` overhead, **all 4 resident models loaded simultaneously** at `131,072` context + `mmproj-F16.gguf` Vision encoder, **0 host CPU layers**):

| Continuous Turn (`:11434` Production Proxy) | Generated Tokens | Sustained Decode (`tg`) | SoC Temperatures (`RPC0 / RPC1 / RPC2`) | Free `MemAvailable` (`RPC0 / RPC1 / RPC2`) |
| :--- | :---: | :---: | :---: | :---: |
| **Turn 1** (Linux Kernel & USB RNDIS C Guide) | `512` | **`9.85 tok/s`** | `55°C / 44°C / 45°C` | `2,535 / 2,431 / 6,766 MiB` |
| **Turn 2** (Heterogeneous Work-Stealing Python) | `512` (`1,024` cum.) | **`9.70 tok/s`** | `58°C / 45°C / 47°C` | `2,528 / 2,399 / 6,737 MiB` |
| **Turn 3** (ARMv9.2 KleidiAI I8MM Quant Analysis) | `512` (`1,536` cum.) | **`9.21 tok/s`** | `56°C / 45°C / 47°C` | `2,491 / 2,418 / 6,729 MiB` |
| **1,536-Token Continuous Total (`PASS > 8.0`)** | **`1,536 tokens`** | **`9.60 tok/s` sustained** | **Stabilized `56°C / 45°C / 47°C` (no throttle)** | **`2.4–6.6 GiB` free per phone** |

---

## 15. Closing the Remaining Profile Bottlenecks: On-Device Top-K Logits, Canonical Content-Hash MTP Graph Cache, Dense Work-Stealing / Adaptive Spin & `35B Q4_0` Requantize (`10.31–13.39 tok/s`)

Guided directly by the §14 profiler breakdown, we targeted the four largest remaining bottlenecks in priority order inside [`patches/rpc-moe-trace-profiler.patch`](../patches/rpc-moe-trace-profiler.patch) and [`scripts/cluster.sh`](../scripts/cluster.sh), measuring each step isolatedly (`temperature=0`, SHA256 output verification):

### 15.1 Priority #1 — On-Device Exact Top-K Logits (`RPC_CMD_GET_TENSOR_TOPK`, `993 KB → 8.2 KB/token`)
- **Problem**: Stage 1 showed `RPC2` transferred `993,280 bytes/token` (`248,320 × FP32` `"result_output"` vocab logits) over its 4-hop PCIe-switch USB RNDIS link (`13.04 ms/token` pure wire latency + server `993 KB` zero-fill/`memcpy`).
- **Implementation**: Added `RPC_CMD_GET_TENSOR_TOPK` (`GGML_RPC_LOGITS_TOPK=1024` default, `0` = off) transparently inside `libggml-rpc.so` (both `get_tensor` and `get_tensor_async`, zero changes required in `llama-server`). For `result_output` FP32 tensors (`ne[0] >= 16384`), `rpc_server::get_tensor_topk` reads CPU buffers directly in-place (zero `993 KB` copy), filters via a 64-stride quantile cutoff + `std::nth_element` to extract the **mathematically exact Top-1024 IEEE-754 FP32 `(uint32_t idx, float val)` pairs** (`8,200 bytes/row`, **121.1× wire reduction**, single-syscall `recv_iov`), and unpacks on the host `rpc_dispatcher` thread with `fill_val = min_top - 20.0f`.
- **Measured Isolated Impact (`A0 → A1/A3`)**:
  - Steady-state 40-token `[RPC-PROF-HOST]` trace on `RPC2`: `GET_TENSOR` (`39.73 MB` / `40` tokens, `45.29 ms/tok` blocking wire) was 100% replaced by **`GET_TENSOR_TOPK` (`328 KB` / `40` tokens = `8.2 KB/tok`, `24.63 ms/tok` blocking wire — `-20.66 ms/tok` / `-45.6%` on `RPC2`!)**.
  - The 3-phone steady-state 40-token window completed in **`3,327.6 ms` (`83.19 ms/token` = `12.02 tok/s`)**, raising end-to-end HTTP decode from **`10.56 → 10.99 tok/s` (`p1 = 10.87`, `p2 = 11.11 tok/s`)** with **100% bit-identical SHA256 output** (`0ea124b4e16076a6` / `b752f9e6f4c56b04`).

### 15.2 Priority #2 — Canonical Content-Hash MTP Graph Cache + `VIEW`-Agnostic `SUPPORTS_OP` Cache
- **Root Cause of Uncached MTP Graphs**: In `ggml-backend.cpp:1554`, `ggml_backend_sched_split_graph` calls `ggml_graph_next_uid()` every time a shared `ggml_backend_sched` alternates between `batch=2` (main verify) and `batch=1` (MTP draft), assigning fresh monotonic `uid`s to byte-identical subgraphs; simultaneously, `op_layout_key` hashed `GGML_OP_VIEW`'s dynamic KV byte offset (`op_params[0]`), causing per-token `supports_op_cache` misses.
- **Implementation**: Added a 64-bit canonical topological + remote-address content hash (`GGML_RPC_GRAPH_HASH_CACHE=1`) in `serialize_graph` / `rpc_dispatcher::graph_compute` (with O(1) `uid_alias` fastpath), selective buffer-scoped eviction in `free_buffer` (`used_buffers`), and `VIEW`/`RESHAPE`-offset-agnostic `supports_op_layout_key`.
- **Measured Impact on MTP (`MTP_cached_topk`)**:
  - Steady-state `[RPC-PROF-HOST]` confirmed **`GRAPH_COMPUTE = 0` (`100% GRAPH_RECOMPUTE`)** and **`SUPPORTS_OP = 0`** during MTP decode.
  - MTP decode jumped from **`7.84 tok/s` → `9.65 tok/s` (`p2 = 10.30 tok/s` at `81.6%` `62/76` acceptance, +23.1% to +31.4% faster MTP, bit-exact SHA256)**.
  - **Architectural Conclusion (`MTP=off` `10.99 tok/s` vs. Fully-Cached `MTP=on` `9.65 tok/s`)**: Even with 0 uncached RPC graphs and `8.2 KB` Top-K logits, ARM CPU `batch=2` verify (`ne11 = 2 < 4`, so `I8MM` `GEMM` cannot fire) executes `2× GEMV` across all dense projections + `~11` distinct MoE experts (`~1.88×` compute) plus `blk.40` MTP draft (`~0.24×` = `2.12×` total compute) for `1.75–1.82×` accepted tokens (`1.82 / 2.12 = 0.86×` ≈ `9.65 / 10.99 = 0.88×`). Thus **`MTP=off` remains the fastest default (`+13.9%` decode, `+125%` prefill, `-590 MiB` RAM)**, while `ENABLE_MTP=1` now benefits automatically from 100% cached MTP graphs.

### 15.3 Priority #3 — Dense `MUL_MAT` Block-Parallel Quantization, `8×` 64B Work-Stealing & Adaptive Spin
- **Dense `MUL_MAT` (`70%` of Decode Compute)**: Upstream `repack.cpp::forward_mul_mat` quantized `src1` single-threaded on `ith == 0` whenever `ne11 < 4` (explaining Stage 2's `+3–4 ms` excess `work_ms` on `T0` across 555 dense `MUL_MAT`s/token) and aligned chunks to `NB_COLS = 8` floats (`32 B` half-cache-line) with `4×` chunks/thread. Parallelizing `from_float` across `ne10` blocks (`ne11 < 4`) and switching both `repack.cpp` and `kleidiai.cpp` to **`8×` dynamic chunks + `64 B` (`16`-float) alignment** lets the `4.47 GHz` Oryon-L Prime cores steal ~27% more tiles without false sharing.
- **Adaptive Inter-Token Spin (`GGML_RPC_SPIN_ADAPTIVE=1`)**: Tracks an asymmetric EMA of observed inter-graph pipeline gaps (`2..250 ms`) and bounds spin to `min(SPIN_MS, 1.25 × ema_gap + 10 ms)` (`~72 ms` instead of fixed `110 ms`), trimming post-turn idle spin by ~35% and keeping `RPC0/RPC2` `1–2°C` cooler while raising `A0` (pre-Top-K) from `10.43 → 10.56 tok/s`.

### 15.4 Priority #4 — `35B Q4_0` Requantization (`34.9 GiB → 30.3 GiB`, `13.36 tok/s` Ceiling)
- Inspecting `qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf` (`34,910 MiB`, `5.19 BPW`) revealed `output.weight` was **`Q8_0` (`515.31 MiB`)**, `blk.0..15` experts were `Q5_K`, `blk.16..39` experts were `Q6_K`, and `per_layer_token_embd.weight` (`PLE`) occupied `~10 GiB`.
- Requantizing on the Zen 4 host (`llama-quantize --allow-requantize --output-tensor-type q4_0 ... Q4_0 12`, `33.9 s`) produced `qwen4-35b-tw-ud35-Q4_0.gguf` (**`30,339 MiB`, `4.51 BPW`**, shrinking `output.weight` `-47.1%` to `272.81 MiB` `Q4_0` and routing all 2D projections into native ARM `CPU_KLEIDIAI` `I8MM` `Q4_0` + 3D MoE experts into `144 MiB` `Q4_0` `CPU_REPACK`).
- **Measured `Q4_0` Performance (`3× SM8750`, `15,15,10` + Top-1024 Logits + Adaptive Spin)**:
  - **Average Decode (`tg140`)**: **`13.36 tok/s` (`p1 = 13.34`, `p2 = 13.39 tok/s`, quality sample `13.29 tok/s`)** — **+70.4% faster than the `7.84 tok/s` baseline** and **+21.6% faster than lossless `UD-Q4_K_XL` (`10.99 tok/s`)**, with `4,373 / 4,428 / 7,928 MiB` free RAM (`56°C / 45°C / 45°C`) and coherent Traditional Chinese technical prose. Exposed in `cluster.sh` as `[qwen4-35b-tw-ud35-vl-q4_0]` (`PREFER_35B_Q4_0=1` to preload as default).

### 15.5 Updated Summary Table & `1,536`-Token Sustained Production Regression (`128K` + Vision)

| Configuration (`3× SM8750`, Host `0` AI Layers) | `64K` Benchmark `tg` (Mixed / Tech) | `128K` + Vision `1,536`-Tok Sustained | Gain vs. `7.84` Base | Output Equivalence |
| :--- | :---: | :---: | :---: | :--- |
| §13 Baseline (`UD-Q4_K_XL`, MTP on, `fit 3800`, `spin=0`) | `7.84 tok/s` (`7.86 / 7.82`) | `~7.75 tok/s` | — | Reference |
| §14 Winner (`UD-Q4_K_XL`, MTP off, `15/15/10`, `spin=110`, `0xfc`) | `10.43 tok/s` (`10.60 / 10.26`) | `9.60 tok/s` (`9.85 / 9.70 / 9.21`) | **+33.0%** | Bit-exact |
| + Dense `8×` 64B Work-Stealing + Adaptive Spin (`A0`) | `10.56 tok/s` (`10.66 / 10.46`) | — | **+34.7%** | Bit-exact (`0ea124b4...`) |
| + Cached-Graph MTP + Top-1024 Logits (`ENABLE_MTP=1`) | `9.65 tok/s` (`9.01 / 10.30`) | — | **+23.1%** (`+31%` peak) | Bit-exact (`0ea124b4...`) |
| **+ On-Device Top-1024 FP32 Logits (`UD-Q4_K_XL` Prod Default)** | **`10.99 tok/s` (`10.87 / 11.11`, `12.02` win)** | **`10.31 tok/s` (`10.66 / 10.14 / 10.09`)** | **+40.2% (`+33%` @ `128K`)** | **100% Bit-exact (`0ea124b4...`)** |
| **`qwen4-35b-tw-ud35-vl-q4_0` (`Q4_0` Requant + Top-1024)** | **`13.36 tok/s` (`13.34 / 13.39`)** | On-demand / `PREFER_35B_Q4_0=1` | **+70.4%** | Requantized `4.51 BPW` |

In the updated `1,536`-token continuous `:11434` production regression (`131,072` ctx + `mmproj-F16.gguf` + all 4 resident models loaded), **every single 512-token turn remained above `10.0 tok/s`** (**Turn 1 `10.66` → Turn 2 `10.14` → Turn 3 `10.09 tok/s` = `10.31 tok/s` sustained**, temperatures `55–57°C / 44–45°C / 45–47°C`), eliminating the earlier Turn 3 thermal dip (`9.21 → 10.09 tok/s`).

---

## 16. Gufo-Inspired 5-Pillar Cross-Architecture Optimizations: Host RAM/NVMe Prompt Cache, ARM64 NEON Row-Fused Gated DeltaNet, Zero-Copy Socket/UFS I/O & Adaptive Code Lookup (`11.79–12.07 tok/s` `35B`, `20.88 tok/s` `Gemma-26B` Code Edits)

Cross-referencing lessons from the open-source [`gufo-org/gufo`](https://github.com/gufo-org/gufo) engine against our ARMv9 USB RNDIS RPC cluster yielded five concrete improvements implemented in [`patches/gufo-rpc-gdn-lookup-ufs.patch`](../patches/gufo-rpc-gdn-lookup-ufs.patch) and [`scripts/cluster.sh`](../scripts/cluster.sh) (strictly maintaining **0 AI compute layers** on the AMD Zen 4 host):

### 16.1 Host `24 GiB` RAM + `64 GiB` NVMe `--cache-disk` Continuation Checkpoints & `2,048`-Token Spacing
- **Host RAM + Persistent NVMe Prompt Cache**: Enabled `--cache-ram 24576` (`24 GiB` for flagship `35B`, `4 GiB` per fast pool) and `--cache-disk ~/llama-rpc/prompt-cache` (`64 GiB` LRU, `--cache-disk-min-tokens 512`), letting the Zen 4 host store KV + Gated DeltaNet recurrent checkpoints in its `50+ GiB` unused RAM and NVMe SSD.
  - **Measured Multi-Turn Restart Speedup**: On a `~1,000`-token 3-topic technical conversation, cold Turn 1 prefill + 24-token generation took **`33.85 s`** (`prompt_ms = 31.40 s`), slot-evicted Host RAM cache restore completed in **`12.13 s` (`2.8×` faster)**, and **resuming Turn 2 after a complete `llama-server` restart from NVMe `--cache-disk` completed in `6.77 s` (`5.0×` faster, evaluating only the `4` new turn tokens; saves >99% of prefill on `50K+` Codex sessions)**.
- **Eliminating Periodic Mid-Decode USB RNDIS Stalls (`checkpoint-min-step`: `256 → 2048`)**: Profiler analysis of multi-thousand-token Codex runs uncovered `3s` decode dips (`7.33 → 5.81 tok/s`) every `256` tokens caused by downloading `~60–265 MiB` of Gated DeltaNet recurrent checkpoints over USB RNDIS. Raising `checkpoint-min-step` to Gufo's `2,048`-token chunk boundary cuts mid-decode USB checkpoint transfers by **`8×`**.

### 16.2 Zero-Copy Pipelined Socket `SET_TENSOR` vs. Coalesced Fixed-Bucket Batching (`RPC_CMD_COALESCED_BATCH`)
- **Zero-Copy Server Socket Receive**: Eliminated `rpc_server::set_tensor`'s `16 MiB` `set_tensor_buf` bounce `memcpy` for CPU tensors, streaming TCP payload bytes straight into `(char *) tensor->data + offset`.
- **Empirical A/B of Deferred Batch Coalescing (`GGML_RPC_BATCH_COALESCE=1` vs. `0`)**: We implemented `RPC_CMD_COALESCED_BATCH` + `4 KiB` monotonic high-water bucket padding (reducing steady-state RPC commands from `44` down to `6` per token: `3× COALESCED_BATCH + 2× GET_TENSOR + 1× GET_TENSOR_TOPK`). However, isolated A/B measurement on `3× SM8750` over USB 3.2 SuperSpeed RNDIS revealed **`GGML_RPC_BATCH_COALESCE=0` (`11.79 tok/s`) outperforms `GGML_RPC_BATCH_COALESCE=1` (`10.28 tok/s`) by `+14.7%`**:
  - Because `SET_TENSOR` has no response, sending each input tensor immediately lets USB 3.2 DMA transfer `inp_tokens`, `inp_pos`, `KQ_mask`, and `s_copy` **ahead of `graph_compute`**, leaving only `21` bytes (`GRAPH_RECOMPUTE`) on the critical path; deferring them until `graph_compute` (and zero-padding up to the `40,960 B` prefill high-water mark) shifts `40 KiB × 3` onto the critical path. `GGML_RPC_BATCH_COALESCE` therefore defaults to `0` for USB 3.x RNDIS and remains opt-in (`=1`) for high-RTT Wi-Fi/WAN RPC.

### 16.3 ARM64 NEON Row-Fused + 32-Row L1-Tiled Gated DeltaNet, NEON `SSM_CONV` & `blk.39` Prefill Pruning
- **Gated DeltaNet (`30 / 40` layers of `Qwen4-35B-A3B`)**: Upstream `ggml_compute_forward_gated_delta_net` had no ARM NEON specialization, split work into `16` 2-head chunks (`16 % 6 = 4`, leaving 2 of 6 phone threads idle at the tail), and swept the `64 KiB` (`128 × 128` FP32) per-head state matrix **5 separate times per token** (`memcpy` → `scale` → `dot_k` → `mad_k` → `dot_q` = `512 KiB/head` L1/L2 thrash).
  - Exploiting strict row-independence of transposed `S[i][j]`, we fused `decay * state + dot(state, k)` into Pass 1 and `state += d_j * k + dot(state, q)` into Pass 2 in 4-way unrolled ARM64 NEON (`vfmaq_f32`) on a single `512 B` row (`4×` state traffic cut on decode, `32×` via `T_BLK = 8` token-blocking on prefill, zero `64 KiB` initial `memcpy`) and partitioned across **`128` fine-grained 32-row (`16 KiB` L1-resident) work-stealing tiles** per layer.
- **ARM64 NEON Work-Stealing `SSM_CONV` & `qwen4exp` `blk.39` `wo` Pruning**: Replaced static thread slicing in `ggml_compute_forward_ssm_conv` with `64`-channel work-stealing + 4-channel/4-token `d_conv=4` NEON vectorization, and cropped `blk.39` activations by `inp_out_ids` *before* `wo` / `ssm_out` GEMM during prefill.
- **Measured Decode Jump**: Raised `qwen4-35b-tw-ud35-vl-64k` (`UD-Q4_K_XL`) decode from **`10.99 → 11.79 tok/s` (`p1 = 12.07`, `p2 = 11.50 tok/s`, +7.3% over Top-K and +50.4% to +54.0% over `7.84` baseline)**.

### 16.4 MoE-Safe Adaptive `ngram-mod` Code-Copy Lookup (Transformer vs. Hybrid Recurrent Divergence)
- Added Gufo-inspired conservative MoE copy-width gating (`4 → 8 → 12` widening only after `2` consecutive 100%-accepted drafts, `6`-step cooldown on `0`-accept rejection, and EOG/control-token turn-boundary guards) in `common/speculative.cpp`.
- **Crucial USB RNDIS Discovery**:
  - **Pure-Transformer MoE (`gemma-4-26b-a4b-it`, 0-byte O(1) KV pointer rollback)**: Agentic Python class-refactoring decode surged **`13.72 → 20.88 tok/s` (+52.2%, `134 / 137 = 97.8%` draft acceptance)** — enabled by default on Transformer presets (`ENABLE_AGENTIC_LOOKUP=1`).
  - **Hybrid Recurrent Gated DeltaNet (`Qwen4-35B-A3B`)**: Even at `155 / 155` (`100%`) acceptance, speculative verification forces `llama-server` to snapshot `~60+ MiB` of non-rewindable GDN recurrent state over USB RNDIS before drafts (`760 MB` `GET_TENSOR` over 40 steps → `4.98 tok/s`). Disabled by default on recurrent models (`ENABLE_RECURRENT_LOOKUP=0`).

### 16.5 Phone UFS `1 MiB` Direct `pread` Cache I/O & Keep-Warm (`>140 s → 51.7 s` Model Load)
- Replaced `rpc_server::set_tensor_hash`'s `400+ MiB` temporary `std::vector<uint8_t>` allocation + `std::ifstream` + `memcpy` with **`1 MiB`-aligned direct `pread()` + `posix_fadvise(POSIX_FADV_SEQUENTIAL)` straight into `tensor->data`** (plus atomic `.tmp` `1 MiB` `write()` + `rename()` on cache populate and opt-in `GGML_RPC_UFS_KEEPWARM_MS` `4 KiB` active-window pread).
- **Measured Startup Gain**: `35B Q4_0` (`30.3 GiB`) cold-server startup from phone UFS cache dropped from **`>140 s` to `51.67 s` (`2.7×` faster, `13.64 tok/s` peak decode)**, and `35B UD-Q4_K_XL` (`34.9 GiB`) loaded in **`73.9–76.3 s`**, while shaving `~400–600 MiB` off peak phone RAM spikes during loading.


---

## 17. ARM64 NEON 4-Stream Hyper-Connections, Gated RMSNorm & 548-Barrier In-Loop Fusion + Default KleidiAI `Q4_0` (`patches/neon-hc-gated-norm-fusion.patch`)

### 17.1 Bottleneck Analysis of `qwen4exp` Non-Matmul Ops & Dense `Q8_0` Bandwidth
1. **Unvectorized Scalar `DSV4_HC_PRE` / `DSV4_HC_POST` & ~548 Extra Threadpool Barriers/Token**:
   - `Qwen4-35B-A3B` executes **81 4-Stream Hyper-Connection modules (`hc = 4`, `n_embd = 2048`)**, **30 Gated DeltaNet blocks**, **10 QSA blocks**, and **40 MoE + Shared-Expert blocks** per token.
   - Upstream `ggml-cpu` ran scalar loops with per-element 64-bit integer `%` and `/` divisions and `655,360` scalar `libm` `expf()` calls/token inside `ggml_compute_forward_dsv4_hc_pre_t` and `ggml_compute_forward_dsv4_hc_post_t`, left `head_mix` (`il == -1`) unfused (`8` separate nodes), parallelized `RMS_NORM` and `L2_NORM` only over `ne01` (leaving `33%–83%` of Oryon cores idle when `ne01 ∈ {1, 2, 4}`), and woke all 6 cores across full `ggml_barrier`s for tiny `1`–`68`-float gate nodes (`SIGMOID(inject) -> SCALE(2.0) -> DSV4_HC_POST`, `SCALE(1/hc) -> VIEW -> SILU`, `RMS_NORM -> MUL -> [VIEWs] -> SIGMOID -> MUL`, `SSM_CONV -> SILU`, dual `L2_NORM + L2_NORM`, `SIGMOID(shared_gate) -> MUL -> ADD`, and `ADD -> SOFTPLUS -> MUL`).
2. **Dense `Q8_0` Weight Bandwidth Dominated `UD-Q4_K_XL` Decode**:
   - Auditing all 912 GGUF tensors revealed that while active routed MoE experts (`8/256` per layer) stream `~669 MiB/tok`, `UD-Q4_K_XL` stored **100% of dense trunk projections** (`30× attn_qkv_gate` `765 MiB`, `output.weight` `515 MiB`, `30× ssm_out` `255 MiB`, `10× attn_q` `170 MiB`, `10× attn_output` `85 MiB`, `81× hc_*` `345 MiB`, `40× ffn_*_shexp` `127.5 MiB`) in **`Q8_0` (`2,262 MiB/tok` streamed every single token — `77%` of per-token DRAM traffic!)**. Converting all heavy 2D dense and 3D MoE matrices to KleidiAI-aligned `Q4_0` cuts per-token DRAM reads by **`>1.18 GiB/token`** while keeping `ffn_gate_inp` (`F32`) and `indexer.{q,k}_proj` (`BF16`) untouched.

### 17.2 Implementation (`patches/neon-hc-gated-norm-fusion.patch`)
- **High-Accuracy (`< 1.5 ULP`) ARM64 NEON `expf` / `sigmoid` / `silu`** (`ops.cpp`): Vectorized Cody-Waite range-reduced degree-5 polynomial + split-$2^n$ exponent reconstruction + hardware `vdivq_f32`.
- **ARM64 NEON `DSV4_HC_PRE` & `DSV4_HC_POST` + `qwen4exp` `head_mix` Fusion**: Division-free SIMD chunk partitioning with 4-stream register accumulation (`hc == 4` fastpath) and enabled `DSV4_HC_PRE` on `il == -1` (`head_mix`).
- **Flattened Multi-Row ARM64 NEON `RMS_NORM`, `RMS_NORM_MUL`, `RMS_NORM_GATED` & `L2_NORM`**: Flattened `(ne01 × ne02 × ne03)` across all `nth` threads with 4-accumulator NEON dot products.
- **Byte-Span Alias-Checked In-Loop Graph Fusions (`ggml_cpu_try_fuse_ops` in `ggml-cpu.c`)**:
  1. `RMS_NORM -> MUL(w) -> [empty VIEWs] -> UNARY(SIGMOID)(gate) -> MUL` (`30` GDN `build_norm_gated` blocks, `-90` barriers/tok)
  2. `UNARY(SIGMOID)(inject) -> SCALE(2.0f) -> DSV4_HC_POST` (`80` `hc_combine` blocks, `-160` barriers/tok)
  3. `SCALE(1/hc) -> [optional VIEW(lo) + sibling inject writeback] -> UNARY(SILU)` (`81` `hc_mix` blocks, `-81` barriers/tok)
  4. `SSM_CONV -> UNARY(SILU)` (`30` GDN blocks, `-30` barriers/tok & `-50%` conv activation DRAM traffic)
  5. Dual independent `L2_NORM + L2_NORM` (`30` GDN `q_conv`/`k_conv` pairs, `-30` barriers/tok)
  6. `UNARY(SIGMOID)(gate) -> MUL [-> optional ADD]` (`40` MoE shared-expert gates + `10` QSA output gates, `-90` barriers/tok)
  7. `ADD(alpha, ssm_dt) -> UNARY(SOFTPLUS) -> MUL(..., ssm_a)` (`30` GDN decay gates, `-60` barriers/tok)

### 17.3 Controlled 3-Way A/B Benchmark & Quality Results (`3× SM8750`, `15,15,10`, 0 Host Compute Layers)

| Variant (`allm_profiler.py --mode round4-hc-q4`) | UFS Load | Short Prefill (`avg_pp`) | Code Prefill (`pp328`) | Avg Decode (`tg140`) | Peak Decode | Code Decode (`tg200`) | Code SHA256 (`temp=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q4_0` Pre-HC-Fusion (`commit 6c08e32` ref)** | `51.67 s` | `16.85 tok/s` | — | `13.36 tok/s` | `13.64 tok/s` | — | — |
| **`R4_C`: Surgical Hybrid `UD-Q4_0` + NEON HC/Norm Fusion** *(kept `BF16` `ple_key/value` + `IQ4_NL` PLE)* | **`49.86 s`** | `13.83 tok/s` | `31.94 tok/s` | **`13.51 tok/s`** | `13.55 tok/s` | `12.82 tok/s` | **`462b26e2731cb1c2`** |
| **`R4_B`: Pure KleidiAI `Q4_0` + NEON HC/Norm Fusion (`PREFER_35B_Q4_0=1` Default)** | **`50.45 s`** | **`20.35 tok/s` (+20.8%)** | **`39.81 tok/s` (+37.4%)** | **`14.50 tok/s` (+8.5% vs pre-fusion `Q4_0`, +84.9% vs `7.84`)** | **`14.88 tok/s` (+89.8% vs `7.84`)** | **`13.80 tok/s` (+32.0% vs `UD-Q4_K_XL`)** | **`462b26e2731cb1c2` (bit-exact vs `UD-Q4_K_XL`)** |

- **Why Pure KleidiAI `Q4_0` (`R4_B`, `14.50–14.88 tok/s`) Beat Hybrid `UD-Q4_0` (`R4_C`, `13.51 tok/s`)**: Keeping `ple_key.weight` (`32 MiB`) and `ple_value.weight` (`8 MiB`) in `BF16` on `RPC0` bypassed ARM `CPU_KLEIDIAI` `I8MM` repacking (falling back to generic `BF16` `MUL_MAT`) and `IQ4_NL` non-linear lookup slowed host lazy `PLE` gather, whereas `qwen4-35b-tw-ud35-Q4_0.gguf` repacks 100% of static projections into `CPU_KLEIDIAI` / `CPU_REPACK` while preserving `F32` MoE routers (`ffn_gate_inp`), `BF16` QSA indexers (`indexer.{q,k}_proj`), bit-exact deterministic Python code output (`462b26e2731cb1c2`), neutral Traditional Chinese Taiwan alignment, and `4.1–7.8 GiB` free physical RAM per phone.

---

## 18. Upgrading to an 88 GB 100%-ARMv9 `KleidiAI + I8MM` Cluster (`vivo V2330` `SM8650` 16 GB Findings)

Replacing the 8 GB ARMv8.2-A tablet (`SM8250`) with a 16 GB **vivo `V2330`** (`vivo X Fold3 Pro`, **Snapdragon 8 Gen 3 `SM8650`**, LPDDR5X-8533, Android 15) upgraded the 6-device cluster to **`88 GB` marketed LPDDR5X RAM (`81.0 GiB` physical)** with **100% ARMv9 `KleidiAI + I8MM`** across all 4 resident pools (`~61.38 tok/s` concurrent decode across `Pool 1..4`, with `30.2 GiB` physical RAM still free) and surfaced three vendor-specific Android RPC lessons:

1. **Vendor `ip_local_reserved_ports` Collision on `50052` (`EPERM` on `bind()`)**: Vivo's kernel reserves ports `50010–50061` in `/proc/sys/net/ipv4/ip_local_reserved_ports` for IMS/VoLTE services, causing unprivileged `shell` (`uid=2000`) `bind(0.0.0.0:50052)` to fail with `Operation not permitted`. Moving `BASE_RPC_PORT` to **`25052`** avoids both Linux `ip_local_port_range` (`32768–60999`) and OEM IMS reservations across Samsung, Vivo, Xiaomi, and Pixel kernels.
2. **Vivo `vivo-vperf-hal` / `com.vivo.pem` Screen-Sleep CPU Frequency Cap (`480 MHz` X4 / `1.28 GHz` A720)**: When a Vivo foldable sleeps with the screen off, `vivo-vperf-hal` clamps `cpu7` (`3.30 GHz` Cortex-X4) `scaling_max_freq` to **`480 MHz`** and `cpu2..6` (`3.15/2.96 GHz` Cortex-A720) to **`1.286 GHz`**, throttling `4B Q4_K_M` RPC from `12.63 → 8.36 tok/s` (`pp64`: `61.03 → 31.39 tok/s`). Setting standard Android `svc power stayon usb` with `screen_brightness=1` (`<0.1 W` on black OLED lockscreen) unlocks full `3.30 / 3.15 / 2.96 GHz` clocks (**+51% decode, +95% prefill**).
3. **`2.35 GHz` Big-Core Threshold (`1+5+2` `SM8650` & `1+4+3` `SM8550`)**: `SM8650`'s two in-order Cortex-A520 efficiency cores run at `2.265 GHz` (above `2.20 GHz`). Raising `cluster.sh`'s big-core threshold to **`2.35 GHz`** + `GGML_RPC_CPUMASK=auto` pins `-t 6` on `SM8650` to `cpus=2..7` (`0xfc`) and `-t 5` on `SM8550` to `cpus=3..7` (`0xf8`), keeping little cores dedicated to USB RNDIS softirqs (`+26%` prefill vs `cpumask=off`).
