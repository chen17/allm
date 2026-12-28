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
- **ARM KleidiAI (`-DGGML_CPU_KLEIDIAI=ON`)**: Compiled cleanly with NDK r29, but triggered `free(): invalid next size` on `qwen4exp` 35B over RPC due to repack buffer size mismatch. Disabled (`-DGGML_CPU_KLEIDIAI=OFF`) while retaining full `-march=armv8.7-a+fp16+fp16fml+dotprod+i8mm+bf16`.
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
