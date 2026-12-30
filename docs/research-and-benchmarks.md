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

## 6. Further Optimization Ideas (Future Work)

1. **Speculative Decoding**: Tested in §7. Built-in MTP with 1 draft token gives +11% and is enabled; larger drafts and a separate 4B draft model were slower.
2. **Host iGPU (`Radeon 760M` on Phoenix1)**: Installing `mesa-vulkan-drivers` + `libvulkan1` on the AMD host enables zero-latency host iGPU offload for hybrid 80B–120B MoE models.
3. **Data-Parallel Multi-Instance Mode**: For high concurrency with ≤10 GB models, run independent native `llama-server` instances on each phone (using native Adreno OpenCL + Hexagon HTP0 NPU without RPC) behind a load balancer on port `11434`.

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
- **Applied**: `cluster.sh` now sets `spec-type = draft-mtp` + `spec-draft-n-max = 1` for the 35B preset only.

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
