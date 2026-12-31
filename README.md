# allm — Android Phone Cluster for Local LLM Inference

Turn USB-connected Android phones and tablets (**no root required**) into a heterogeneous distributed memory & compute cluster for a Linux host running `llama.cpp` (`llama-server`), exposed over LAN as a drop-in **Ollama + OpenAI + Codex + MCP + Web UI** endpoint on port `11434`.

## Architecture (`3 + 1 + 1 + 1` Resident Multi-Pool + 6-Node Full Cluster)

```text
   LAN Clients (Codex CLI / Antigravity MCP / Page Assist / Open WebUI / Browser)
                                        │
                                        ▼
                            http://<HOST_IP>:11434
              ┌────────────────────────────────────────────────────┐
              │  ollama-proxy.py (0.0.0.0:11434) + dashboard.py    │
              │  Ollama (/api/*) + OpenAI (/v1/*) + SSE Keepalive  │
              └─────────────────────────┬──────────────────────────┘
                                        │ 127.0.0.1:11435
              ┌─────────────────────────▼──────────────────────────┐
              │  llama-server Router (--models-preset, max=4)      │
              │  Host: AMD Ryzen 5 8600G (routing only, 0 AI ops)  │
              └──┬─────────┬─────────┬─────────┬─────────┬─────────┘
                 │         │         │         │         │   6× Dedicated 5 Gbps
                 ▼         ▼         ▼         ▼         ▼   USB 3.0 RNDIS TCP
             ┌───────────────────────────┐ ┌───────┐ ┌───────┐ ┌───────┐
             │   Pool 1 (RPC0..RPC2)     │ │Pool 2 │ │Pool 3 │ │Pool 4 │
             │  3× SM-F9680 / SM-F968B   │ │ RPC3  │ │ RPC4  │ │ RPC5  │
             │  Snapdragon 8 Elite 16GB  │ │MT6991Z│ │SM8550 │ │SM8250 │
             │  48 GB LPDDR5X (35B+VL)   │ │ 12 GB │ │ 12 GB │ │ 8 GB  │
             │  Resident: 35B / Gemma26B │ │4B Q4KM│ │4B Q8_0│ │Gemma2B│
             └───────────────────────────┘ └───────┘ └───────┘ └───────┘
```

## Hardware & Memory Bandwidth Specifications

### 1. Android Compute Nodes (80 GB Total RAM / ~54.5 GiB Usable)

All nodes run stock retail Android (`user/release-keys`, locked bootloader, **no root**) with `ggml-rpc-server -d CPU -c` over dedicated USB 3.0 SuperSpeed (`5000M`) RNDIS links:

| Node / Pool | Device | SoC & CPU Microarchitecture | ISA & RPC Kernel Path | Memory Config (64-bit, 4×16-bit) | Peak Memory BW | Effective LLM BW* | Single-Node 4B `Q4_K_M` (`pp64` / `tg32`) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`RPC0–RPC2` (×3)**<br>Pool 1 (35B + VL) | Samsung `SM-F9680` ×2, `SM-F968B` ×1 | **Snapdragon 8 Elite (`SM8750`)**<br>2× Oryon-L @ 4.47 GHz + 6× Oryon-M @ 3.53 GHz | ARMv8.7-A<br>`KleidiAI` + `I8MM` (`-t 6`) | **16 GB** each (48 GB)<br>LPDDR5X-9600 / 10667 (`4800–5333 MHz`) | **`76.8–85.3 GB/s`**<br>(per phone) | **`46.3 GB/s`**<br>(54–60% peak) | **`81.39` / `16.97 tok/s`** |
| **`RPC3` (×1)**<br>Pool 2 (Fast 4B) | Samsung `SM-X936B` | **Dimensity 9400+ (`MT6991Z`)**<br>1× X925 @ 3.73 GHz + 3× X4 @ 3.30 GHz + 4× A720 @ 2.40 GHz | ARMv9.2-A (128b SVE2)<br>`KleidiAI` + `I8MM` (`-t 6`) | **12 GB**<br>LPDDR5X-9600 / 10667 (`4800–5333 MHz`) | **`76.8–85.3 GB/s`** | **`31.4 GB/s`**<br>(37–41% peak) | **`54.59` / `11.49 tok/s`** |
| **`RPC4` (×1)**<br>Pool 3 (4B `Q8_0`) | Samsung `SM-X910` | **Snapdragon 8 Gen 2 (`SM8550`)**<br>1× X3 @ 3.36 GHz + 4× A715/A710 @ 2.80 GHz + 3× A510 @ 2.02 GHz | ARMv9.0-A<br>`KleidiAI` + `I8MM` (`-t 5`) | **12 GB**<br>LPDDR5X-8533 (`4266 MHz`) | **`68.3 GB/s`** | **`23.5 GB/s`**<br>(34% peak) | **`43.14` / `8.60 tok/s`** |
| **`RPC5` (×1)**<br>Pool 4 / 6-Node | Samsung `SM-T970` | **Snapdragon 865+ (`SM8250`)**<br>1× A77 @ 3.09 GHz + 3× A77 @ 2.42 GHz + 4× A55 @ 1.80 GHz | ARMv8.2-A<br>`DotProd` `SDOT` (`-t 4`) | **8 GB**<br>LPDDR5-5500 (`2750 MHz`) | **`44.0 GB/s`** | **`14.4 GB/s`**<br>(33% peak) | **`24.71` / `5.28 tok/s`** |
| **6-Node Total** | **3 Phones + 3 Tablets** | **48 ARM64 Cores** (33 Big/Prime threads active) | Auto-dispatched (`I8MM` / `DotProd`) | **80 GB Marketed**<br>(`73.6 GiB` physical, **`~54.5 GiB` free**) | **`~419–453 GB/s`**<br>(aggregate) | **`~208 GB/s`**<br>(aggregate) | **Up to 4 Concurrent Resident Models** |

*\*Effective LLM BW = `2.73 GB` (`2.54 GiB` `qwen4b-tw-dpo-v2-q4_k_m` weights streamed per token) × sustained single-device `tg32` `tok/s` over USB RNDIS RPC.*

### 2. Host Coordinator & Dedicated PCIe USB 3.x Interconnect

- **Host System**: AMD Ryzen 5 8600G (6C/12T Zen 4), 64 GB (`59 GiB`) DDR5 RAM, Ubuntu 26.04 LTS running custom **`Linux 7.4.0-zen4-allm`** (`-march=znver4`, `1000 Hz`, built-in `BBR + fq`, `QuickAck`, `busy_poll=50`, Linux 7.5 `x86/mm` zapped-entry patch) — **strictly system orchestration & HTTP/RPC routing (0 AI layers run on host CPU/iGPU)**.
- **USB 3.x Controllers (6× Independent `5000M` SuperSpeed Links)**:
  - **4× Independent Renesas `uPD720202` PCIe xHCI Controllers** (`03:00.0`–`06:00.0` behind PCIe switch): 4 dedicated `5 Gbps` USB 3.0 root hubs (1 device per controller, zero hub contention).
  - **2× Native AMD 600-Series / Phoenix USB 3.2 Ports** (`20 Gbps` xHCI root hub): 2 dedicated `5 Gbps` USB 3.0 links.
  - **Transport Performance**: Kernel USB RNDIS (`rndis_host`), **`145–456 MB/s`** bulk push throughput, **`~1.4 ms`** ping RTT.
- **Power & GPU Equivalence**: Roughly **A100 (80 GB) / 2× RTX 5090 (64 GB)** total memory capacity (or **RTX 5090 32 GB** on the fast 3× `SM8750` pool alone) at **Jetson Orin Nano** per-stream throughput (`7–17 tok/s`) and **~20–35 W** total Android cluster power.

---

## Speed Progression Summary

All measurements collected end-to-end against `llama-server` (`b13743`) across the cluster:

### 1. Backend & Transport Evolution

| Model | Stage / Configuration | Prompt Eval (`pp`) | Generation (`tg`) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`qwen4-35b-tw-dpo-v2`** (33 GB MoE, 3B active) | 2 phones, `adb forward`, Vulkan (`FIT_TARGET=9500`, 37/41 GPU) | `0.87 tok/s` | `1.19 tok/s` | 4 MoE layers overflowed to host CPU |
| **`qwen4-35b-tw-dpo-v2`** | 2 phones, `adb forward`, Vulkan + debloat (`FIT_TARGET=8200`, 41/41 GPU) | `1.17 tok/s` | `3.12 tok/s` | 100% phone offload (**2.6×** gen) |
| **`qwen4-35b-tw-dpo-v2`** | 2 phones, **USB RNDIS TCP**, Vulkan | `2.48 tok/s` | `5.28 tok/s` | Eliminated `adb` userspace hop |
| **`qwen4-35b-tw-dpo-v2`** | 3 phones, USB RNDIS, Vulkan (`32K ctx`) | `2.18 tok/s` | `4.55–6.31 tok/s` | 32K ctx, ~7.5 GB/phone |
| **`qwen4-35b-tw-dpo-v2`** | 3 phones, USB RNDIS, **Oryon CPU `-t 6` + `-fa on`** (`32K ctx`) | **`10.78–35.02 tok/s`** | **`5.84–7.28 tok/s`** | **12–16×** prefill, **5–6×** gen vs initial |
| **`qwen4-35b-tw-dpo-v2`** | Same + **built-in MTP speculative decoding** (`draft-mtp`, `n-max 1`) | `9.77 tok/s` | **`7.27 tok/s`** (live) | +11% vs same config without MTP |
| **`qwen4-35b-tw-dpo-v2`** | Same + **KleidiAI + ARM `I8MM` RPC Weight Repack** | **`47.38 tok/s`** (`pp64`) | **`7.28 tok/s`** | **+37%** prefill, 485 tensors repacked |
| **`qwen4-35b-tw-ud35-vl-64k`** (34.1 GB `UD-Q4_K_XL` + VL) | 3 phones, **KleidiAI + `I8MM` + MTP + `Q8_0` KV + Persistent Pool + IOV/MoE Patch + `7.4-zen4`** (`128K ctx`) | **`38.50–40.48 tok/s`** (`pp2K+`, `45.5` peak) | **`7.10–8.13 tok/s`** (`8.34` peak) | **2× context (`128K`)**, **>8.1 tok/s** on code/MTP, **548 tensors repacked** |
| **`qwen4-35b-tw-ud35-vl-64k`** (34.1 GB `UD-Q4_K_XL` + VL) | **3 phones (`15,15,10` Native-USB3.2 split + `GGML_RPC_SPIN_MS=110` + `CPUMASK=auto` `0xfc`, MTP off, `128K ctx`)** | **`17.97–45.5 tok/s`** (`+96%` short `pp` vs MTP-on; `22.76` on `15/13/12`) | **`9.60–9.85 tok/s` sustained** (**`10.43–10.60` @ `64K`**) | **+33% decode speedup** (`7.84 → 10.43 tok/s`), **1,536-tok continuous `9.60 tok/s`**, `590 MiB` `blk.40` freed |
| **`qwen4-35b-tw-ud35-vl-64k`** (34.1 GB `UD-Q4_K_XL` + VL) | **Same + On-Device Top-1024 FP32 Logits (`993 KB → 8.2 KB`) + Dense `8×` 64B Work-Stealing + Adaptive Spin (`128K ctx`)** | **`16.77–45.5 tok/s`** | **`10.31 tok/s` sustained (`10.09–10.66`)** (**`10.99–11.11` @ `64K`**, `12.02` window) | **+40.2% decode** (`7.84 → 10.99 tok/s`), **all 3×512-tok turns `>10.0 tok/s`**, bit-exact SHA256 |
| **`qwen4-35b-tw-ud35-vl-64k`** (34.1 GB `UD-Q4_K_XL` + VL) | **Same + ARM64 NEON Row-Fused L1-Tiled Gated DeltaNet & SSM Conv + Zero-Copy Socket `SET_TENSOR` + UFS 1 MiB `pread` + Host `24 GiB` RAM / `64 GiB` NVMe `--cache-disk`** | **`15.99–45.5 tok/s`** (**`5.0×–100×+` warm/restart cache**) | **`11.79 tok/s`** (**`11.50–12.07 tok/s`**) | **+50.4% decode** (`7.84 → 11.79`, **`12.07` peak**), **`74 s` UFS load**, **`6.77 s` post-restart cache resume** |
| **`qwen4-35b-tw-ud35-vl-q4_0`** (30.3 GB `Q4_0` Requant + VL) | **3 phones (`15,15,10` + KleidiAI `I8MM` `Q4_0` + NEON GDN + UFS 1 MiB `pread` + Top-1024 Logits)** | **`16.85–48+ tok/s`** | **`13.36 tok/s`** (**`13.09–13.64`**) | **+70.4% decode** (`7.84 → 13.64` peak), **`51.7 s` UFS load** (**2.7× faster** than `>140 s`), `4.3–7.7 GiB` free/phone |
| **`qwen4-35b-tw-ud35-vl-64k` (`Q4_0` Default)** (30.3 GB KleidiAI `Q4_0` + VL) | **Same + ARM64 NEON 4-Stream Hyper-Connections (`DSV4_HC_PRE`/`POST`) & Gated RMSNorm / 548-Barrier In-Loop Fusion** | **`20.35–39.81+ tok/s`** (`+21–41%` short/code `pp`) | **`14.50 tok/s`** (**`14.39–14.88`**; `13.80` code) | **+84.9% avg / +89.8% peak decode** (`7.84 → 14.88`), **`50.5 s` UFS load**, bit-exact code SHA256 (`462b26e2731cb1c2`) |
| **`gemma-4-26b-a4b-it`** (13.6 GB QAT `Q4_0` MoE + VL) | **2 native-USB3.2 phones (`RPC0,RPC1` `SM8750`)**, **MoE 4-Row `GEMM` + Zero-Copy RPC + Adaptive `ngram-mod` Code Lookup** (`128K ctx`) | **`70.42–77.11 tok/s`** (`pp2898`/`pp256`) | **`13.72 tok/s`** (**`20.88 tok/s` on code edits**) | **+52.2% code-edit decode (`13.72 → 20.88 tok/s`, `97.8%` `134/137` accept)** via 0-byte KV rollback |
| **4-Pool Parallel (`auto` + 3× `fast`)** | **All 6 devices active simultaneously** (`Pool 1 35B` + `Pool 2 4B` + `Pool 4 E2B` + `Pool 3 4B Q8_0`) | Concurrent multi-pool | **`37.89 tok/s` aggregate** (`8.13+12.74+9.04+7.98`) | **4.7× cluster decode throughput** via ETA-optimal heterogeneous proxy router |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 phone (`SM8750`)**, **Qualcomm Hexagon v79 HMX NPU (`HTP0`) over patched `ggml-rpc`** | **`1,311.95 tok/s`** (`pp128`) | **`27.71 tok/s`** (`26.98` HTTP) | **5.1× faster RPC prefill & +11% decode** vs Oryon CPU RPC (`3,842.6` / `40.23` native on-device; `<= 2.8 GiB` cDSP vmem) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 phone (`SM8750`)**, **Adreno 830 OpenCL (`GPUOpenCL` SOA) over patched `ggml-rpc`** | **`740.37 tok/s`** (`pp128`) | **`20.17–21.62 tok/s`** | **3.5× faster** than Adreno Vulkan (`6.5 GiB` usable VRAM/phone, `1 GiB` max buffer) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 phone (`RPC0` `SM8750`)**, **KleidiAI `I8MM` Repack** (`-t 6`) | **`244.02–274.82 tok/s`** (`pp256`) | **`24.87 tok/s`** | 100% `CPU_KLEIDIAI` (275 tensors repacked) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 tablet (`RPC5` `SM8250` S865+)**, **KleidiAI `DotProd` + Persistent Pool** (`-t 4`) | **`103.18 tok/s`** (`pp64`) | **`8.88–9.14 tok/s`** | **+13% to +26%** faster with persistent threadpool (Pool 4 resident) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (2.7 GB Dense) | **1 phone (`SM8750`)**, **Qualcomm Hexagon v79 HMX NPU (`HTP0`) over patched `ggml-rpc`** | **`974.18 tok/s`** (`pp128`) | **`17.26 tok/s`** | **12.0× faster RPC prefill** (`81.39 → 974.18 tok/s`) & faster decode while Oryon CPU idles |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (2.7 GB Dense) | 2 phones, `adb forward`, Vulkan | `2.33 tok/s` | `3.44 tok/s` | Cross-phone split overhead |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | 2 phones, USB RNDIS, Vulkan | `3.61 tok/s` | `3.88 tok/s` | |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 phone pinned (`RPC0`)**, USB RNDIS, **Oryon CPU `-t 6`** | **`21.57–54.92 tok/s`** | **`15.86 tok/s`** | **4.6×** gen (faster than host 8600G CPU!) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | Same + **ARM `I8MM` RPC Weight Repack** (`SM8750`, `-t 6`) | **`81.39 tok/s`** (`pp64`) | **`16.97 tok/s`** | **+89%** prefill, **+45%** gen vs un-repacked |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 device (`MT6991` Dimensity 9400+)**, **ARM `I8MM` RPC Repack + Persistent Pool** (`-t 6`, `Q8_0` KV, `7.4-zen4`) | **`54.59 tok/s`** (`pp64`) | **`12.72–13.06 tok/s`** | **4.28×** faster prefill & **+33%** gen vs Mali-G925 Vulkan (`12.75`/`9.80`) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 device (`SM8550` Snapdragon 8 Gen 2)**, **ARM `I8MM` RPC Repack** (`-t 5`) | **`43.14 tok/s`** (`pp64`) | **`8.60 tok/s`** | 5 big cores (`1×X3 + 4×A715/A710`) > `-t 6` (`37.63`/`8.14`) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 device (`SM8250` Snapdragon 865+)**, **ARMv8.2 `DotProd` Repack** (`-t 4`) | **`24.71 tok/s`** (`pp64`) | **`5.28 tok/s`** | 4× Cortex-A77 cores (`phone-bundle-vk-v82`) |
| **`qwen4b-tw-dpo-v2-q8_0`** (4.5 GB Dense) | **1 phone pinned (`RPC0`, `SM8750`)**, **KleidiAI `I8MM` RPC Repack** | **`198.56 tok/s`** (`pp64`) | **`11.57–12.22 tok/s`** | **4.48×** prefill (`44.36 → 198.56 tok/s`) |

### 2. Think ON vs. No-Think (`reasoning = off`) Comparison

Measured warm via streaming `/v1/chat/completions` (`temperature=0`, `max_tokens=256`, identical Traditional Chinese 2-sentence prompt):

| Model | Mode | TTFT (First Visible Answer) | Total Wall Time | Hidden Think Chars | Completion Tokens | Speed (`pp` / `tg`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-35b-tw-dpo-v2`** (3 phones) | Think ON | `29.53 s` | `45.19 s` | `628` | `246` | `9.51` / `5.84 tok/s` |
| **`qwen4-35b-tw-dpo-v2`** (3 phones) | **No-Think** | **`8.18 s` (3.61× faster)** | `45.95 s`* | **`0`** | `256`* | `15.38` / `5.94 tok/s` |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (1 phone) | Think ON | `9.70 s` | `12.42 s` | `182` | `157` | `3.02` / `13.60 tok/s` |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (1 phone) | **No-Think** | **`4.05 s` (2.40× faster)** | **`5.82 s` (2.13× faster)** | **`0`** | `52` | `4.32` / `11.48 tok/s` |

*\*Note: For 35B No-Think, the model emitted a detailed multi-paragraph response up to the `max_tokens=256` cap rather than stopping after 2 sentences, while visible output started **3.61× sooner** (`8.18 s` vs `29.53 s`).*

---

### 3. Speculative Decoding & Tensor Parallelism (Experimental)

| Experiment | Result | Decision |
| :--- | :--- | :--- |
| 35B built-in MTP, 1 draft token (pre-repack/spin baseline) | **+11%** decode (`6.46 → 7.19`, live `7.27–8.13 tok/s`), 67–82% acceptance | Superseded once inter-phone RPC latency dropped to `~1 ms` |
| 35B built-in MTP + **Canonical Content-Hash Graph Cache + Top-1024 Logits** | **`7.84 → 9.65 tok/s` (+23.1%, `10.30` @ 81.6% accept)**, `0` uncached `GRAPH_COMPUTE` | Available via `ENABLE_MTP=1` (still `-12%` vs pure 1-tok `10.99` due to `2.12×` 2-tok GEMV cost) |
| **35B pure 1-token decode (`MTP off`) + KleidiAI `Q4_0` + NEON 4-Stream HC & Gated RMSNorm Fusion + NEON GDN + Zero-Copy RPC + Top-1024 Logits** | **`7.84 → 14.50 tok/s` (`14.88` peak, +84.9% avg / +89.8% peak; `UD-Q4_K_XL` `11.79–12.07 tok/s`)** | **Default** for `qwen4-35b-tw-ud35-vl-64k` (`PREFER_35B_Q4_0=1`; `=0` for `UD-Q4_K_XL`) |
| **Pure-Transformer Adaptive `ngram-mod` Code Lookup (`Gemma-4-26B` / `Gemma-4-E2B`)** | **`13.72 → 20.88 tok/s` (+52.2% on code edits, `97.8%` `134/137` accept)** | **Enabled by default** on Transformer presets (`0`-byte KV rollback); **off** on recurrent GDN (`~60 MiB`/step USB rollback penalty) |
| 35B built-in MTP, 2–3 draft tokens | −8% to −10% (MoE verification cost grows with K) | Off |
| 4B as draft model for 35B | −73% (30% acceptance) | Off |
| `-sm tensor` across 2–3 phones (host-mediated all-reduce) | Decode **8–14× slower** (`9.64 → 1.20`, `8.46 → 0.62 tok/s`) | Keep `-sm layer` |
| `-sm tensor`, 2 phones, direct phone↔phone all-reduce via `adb forward`+`adb reverse` | Prefill 20 → 29 tok/s, decode still unusable | Keep `-sm layer` |

Details: [`docs/research-and-benchmarks.md` §7](docs/research-and-benchmarks.md#7-speculative-decoding--tensor-parallelism-experiments).

---

## Quick Start

### 1. Prepare Host & Phone Binaries
See [`docs/build-android.md`](docs/build-android.md) for downloading host `llama.cpp` (`b13743`) and cross-compiling the Oryon-tuned `libggml-cpu.so` + patched Vulkan `libggml-vulkan.so` with Android NDK r29.

Place scripts in `~/llama-rpc/` on the Linux host:
```bash
mkdir -p ~/llama-rpc/models
cp scripts/*.sh scripts/ollama-proxy.py ~/llama-rpc/
chmod +x ~/llama-rpc/*.sh ~/llama-rpc/ollama-proxy.py
```

Symlink or place `.gguf` models in `~/llama-rpc/models/` (for existing Ollama blobs):
```bash
ln -sf ~/.ollama/models/blobs/sha256-<hash> ~/llama-rpc/models/qwen4-35b-tw-dpo-v2.gguf
```

### 2. Optional: Optimize Dedicated Compute Phones (Reversible, No Root)
Disables non-essential Samsung/Google background packages (`pm disable-user --user 0`), radios, and animations to free ~1.5–2.5 GB of physical RAM per phone:
```bash
~/llama-rpc/optimize-phone.sh
# Restore any phone later:
~/llama-rpc/restore-phone.sh <ADB_SERIAL>
```

### 3. Start / Manage the Cluster
```bash
# Default: ARM CPU (-d CPU, auto big-core threads), USB RNDIS TCP, 128K ctx, Q8_0 KV, No-Think
~/llama-rpc/cluster.sh start

# Check status & connected phones
~/llama-rpc/cluster.sh status

# View logs
~/llama-rpc/cluster.sh logs

# Override options on the fly:
REASONING=on ~/llama-rpc/cluster.sh restart          # Re-enable thinking globally
RPC_DEVICE=HTP0 ~/llama-rpc/cluster.sh restart       # Use Qualcomm Hexagon v79 HMX NPU (for <=2.8 GiB single-node models)
RPC_DEVICE=GPUOpenCL ~/llama-rpc/cluster.sh restart  # Use Adreno 830 OpenCL SOA kernels (for <=6.5 GiB/phone models)
RPC_DEVICE=Vulkan0 ~/llama-rpc/cluster.sh restart    # Switch back to Adreno 830 Vulkan
CTX_SIZE=65536 ~/llama-rpc/cluster.sh restart        # Adjust context window (default: 131072)
KV_CACHE_TYPE=f16 ~/llama-rpc/cluster.sh restart     # Override KV cache type (default: q8_0)
USE_RNDIS=0 ~/llama-rpc/cluster.sh restart           # Force adb forward fallback
```

Virtual dynamic scheduler models exposed on `:11434` (`/v1/chat/completions`, `/api/chat`, `/api/generate`):
- **`model="auto"` (`allm-auto`)**: Complexity + ETA router — sends long-context, code/architecture, tool-calling, and flagship vision prompts to **Pool 1** (`3× SM8750`), while offloading short text/concurrent bursts to the lowest-ETA idle fast pool (`Pool 2` → `Pool 4` → `Pool 3`).
- **`model="fast"` (`allm-fast`)**: Atomic least-loaded balancer fanning concurrent requests out across all resident fast pools in parallel (`GET /_proxy/scheduler` for live per-pool EWMA `tok/s` and routing telemetry).

### 4. Monitoring Dashboard
`cluster.sh start` also launches [`scripts/dashboard.py`](scripts/dashboard.py) (stdlib only, polls every 2 s):
- **URL**: `http://<HOST_IP>:11500/` or `http://<HOST_IP>:11434/dashboard/`
- **Per phone**: RPC role/backend/threads, CPU % (+5-min sparkline), Prime/Perf core clocks, RAM used by the model and free RAM, GPU busy/clock, CPU/GPU/battery temperature, battery level and charging, USB RNDIS throughput (read from the host-side interface).
- **Cluster**: loaded model, in-flight requests, cluster memory, last prefill/decode speed, cumulative generated tokens, MTP draft acceptance per request, recent API calls (client, path, model, status, duration).
- **Host**: CPU/RAM/load of the coordinator, to confirm it is only doing system work.
- Serial numbers are masked (`•••XYZ`); set `DASH_SHOW_SERIAL=1` to show them. Raw data: `GET /stats.json` (dashboard) and `GET /_proxy/stats` (proxy).

**Power saving** (defaults, override via environment before `cluster.sh start`):

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `DASH_VIEWER_TIMEOUT_S` | `30` | No page fetch for 30 s → **phones are not polled at all** (zero adb traffic) |
| `DASH_POLL_IDLE_S` | `15` | Phone poll interval while someone is viewing but nothing is generating |
| `DASH_POLL_ACTIVE_S` | `2` | Phone poll interval while a request is in flight (and `DASH_ACTIVE_HOLD_S`=30 s after) |
| `DASH_SLOW_S` | `60` | Battery (`dumpsys` binder call), temperatures and RNDIS IP refresh interval |
| `DASH_ALWAYS_ON` | `0` | `1` = keep polling phones even with no viewer |

The browser page also stops fetching while its tab is hidden. Measured on 3 phones:

| Scenario | adb calls/min | Host CPU (dashboard) | Phone work per poll |
| :--- | :---: | :---: | :---: |
| Before (fixed 2 s, full script) | 90 | ~690 ms / 40 s | ~1026 ms (68 thermal zones + `dumpsys battery`) |
| No viewer / tab hidden | **0** | ~120 ms / 40 s | none |
| Viewer, cluster idle | **15** | ~320 ms / 40 s | ~94 ms fast tier (slow tier once per 60 s) |
| Viewer, generating | ~20–90 | — | ~94 ms fast tier |

### 5. Client Configuration
- **Browser Web UI**: `http://<HOST_IP>:11434`
- **Page Assist / Ollama Clients**: Ollama URL = `http://<HOST_IP>:11434` (no `/v1`)
- **OpenAI-Compatible Clients**: Base URL = `http://<HOST_IP>:11434/v1`, API Key = `none`
- **Codex CLI (`v0.180.0+`)**: Save `~/.codex/allm.config.toml` and run `codex -p allm`:
  ```toml
  model = "qwen4-35b-tw-ud35-vl-64k"
  model_provider = "allm"
  model_reasoning_effort = "none"
  model_context_window = 131072
  model_auto_compact_token_limit = 100000

  [model_providers.allm]
  name = "Android LLM"
  base_url = "http://<HOST_IP>:11434/v1"
  wire_api = "responses"
  stream_idle_timeout_ms = 900000
  stream_max_retries = 1
  ```
- **Antigravity CLI (`agy`) via MCP**:
  ```bash
  agy mcp add --env ALLM_BASE_URL=http://<HOST_IP>:11434/v1 allm /path/to/allm/scripts/allm-mcp.py
  ```

---

## Repository Contents

- [`scripts/cluster.sh`](scripts/cluster.sh) — Auto-discovers ADB phones, enables direct USB RNDIS networking (with automatic `adb forward` fallback if kernel USB/RTNL locks occur), deploys/starts `ggml-rpc-server`, generates per-model `models-preset.ini` (`parallel=1`, `128K` ctx, `q8_0` KV cache, `checkpoint-min-step=2048`, `cache-ram=24576` + persistent NVMe `cache-disk` prompt checkpoints), and manages `llama-server` + `ollama-proxy.py`.
- [`scripts/ollama-proxy.py`](scripts/ollama-proxy.py) — Zero-dependency dual-protocol reverse proxy translating Ollama native endpoints (`/api/tags`, `/api/chat`, `/api/generate`, `/api/show`, `/api/ps`, `/api/version`) while transparently passing `/v1/*` (with `/v1/responses` system-message normalization, queue-isolated `read1` streaming, and protocol-aware 15 s prefill heartbeats including typed `response.in_progress` events for Codex) and the Web UI to `llama-server`.
- [`scripts/dashboard.py`](scripts/dashboard.py) — Live web dashboard for phones, models, requests and host load.
- [`scripts/allm-mcp.py`](scripts/allm-mcp.py) — Zero-dependency MCP stdio server (`allm_chat`, `allm_models`) for Antigravity CLI and other MCP clients.
- [`scripts/optimize-phone.sh`](scripts/optimize-phone.sh) / [`scripts/restore-phone.sh`](scripts/restore-phone.sh) — Reversible non-root Android debloat & restore scripts.
- [`scripts/tune-host.sh`](scripts/tune-host.sh) — Optional one-time Linux host `systemd-networkd` (`Driver=rndis_host` route/DNS isolation, `RequiredForOnline=no`) and low-latency USB RNDIS TCP `sysctl` setup (`tcp_slow_start_after_idle=0`, `busy_poll=50`).
- [`bench/spec_bench.py`](bench/spec_bench.py) — Starts a temporary `llama-server` per config and measures prefill/decode speed and draft acceptance (used for the speculative decoding experiments).
- [`bench/allm_profiler.py`](bench/allm_profiler.py) — End-to-end 5-stage profiler & optimizer toolkit (`--mode trace | placement | threadpool | regression`): decomposes micro-RPC wire vs. phone compute latency, MoE `MUL_MAT_ID` phases, per-thread barrier stalls, 40-layer timings, asymmetric layer placement, threadpool spin/affinity, and sustained long-decode thermal regressions.
- [`patches/rpc-kleidiai-repack.patch`](patches/rpc-kleidiai-repack.patch) — Server-side lazy weight repacking in `ggml-rpc.cpp` enabling ARM KleidiAI (`I8MM`) and `CPU_REPACK` (`I8MM` 8×8/4×8, including 3D `MUL_MAT_ID` MoE experts) over RPC without heap corruption or wire-protocol changes.
- [`patches/rpc-threadpool-quickack.patch`](patches/rpc-threadpool-quickack.patch) — Persistent `ggml_threadpool` (`poll=50`) in `ggml-rpc-server` plus phone-side userspace `TCP_QUICKACK` re-arming and `SO_BUSY_POLL=50`.
- [`patches/rpc-iov-moe-npu.patch`](patches/rpc-iov-moe-npu.patch) — `sendmsg`/`recvmsg` scatter-gather `rpc_iovec` coalescing, lock-free adaptive host `rpc_dispatcher` spin (`PAUSE`), MoE `MUL_MAT_ID` block-parallel quantization + 64B-aligned dynamic work-stealing + 4-row Prefill `GEMM`, and server-side `tensor->extra` persistence enabling **Qualcomm Hexagon NPU (`HTP0`) & Adreno OpenCL (`GPUOpenCL`) over `ggml-rpc`**.
- [`patches/rpc-moe-trace-profiler.patch`](patches/rpc-moe-trace-profiler.patch) — Zero-overhead env-gated host/server Micro-RPC Trace Profiler (`GGML_RPC_PROFILE=1`), MoE Expert / Thread-Barrier / Per-Layer Profiler (`GGML_MOE_PROFILE=1`), On-Device Exact Top-K FP32 Logits RPC (`RPC_CMD_GET_TENSOR_TOPK`, `993 KB → 8.2 KB`), Canonical Content-Hash Graph Cache (`GGML_RPC_GRAPH_HASH_CACHE=1`), Dense `MUL_MAT` block-parallel quant + `8×` 64B heterogeneous work-stealing, and Adaptive Inter-Token Spin (`GGML_RPC_SPIN_MS`, `GGML_RPC_SPIN_ADAPTIVE=1`).
- [`patches/gufo-rpc-gdn-lookup-ufs.patch`](patches/gufo-rpc-gdn-lookup-ufs.patch) — ARM64 NEON Row-Fused + 32-Row L1-Tiled Work-Stealing Gated DeltaNet (`GGML_OP_GATED_DELTA_NET`) & NEON Work-Stealing `SSM_CONV`, `qwen4exp` `blk.39` prefill `wo`/`ssm_out` non-logit row pruning, Zero-Copy Socket `SET_TENSOR` + Phone UFS `1 MiB` Direct `pread` Cache I/O (+ opt-in `GGML_RPC_UFS_KEEPWARM_MS` & `GGML_RPC_BATCH_COALESCE`), and MoE-safe adaptive `ngram-mod` copy lookup (`4 → 8 → 12` widening + rejection cooldown + control-token boundary guard).
- [`patches/vulkan-qualcomm-mmvq.patch`](patches/vulkan-qualcomm-mmvq.patch) — 1-line `ggml-vulkan.cpp` patch enabling Qualcomm `int dot` MMVQ to avoid Adreno 830 `mul_mat_vec_q4_k` pipeline creation failures.
- [`patches/linux-7.5-x86-mm-remove-zapped-entry-checks.patch`](patches/linux-7.5-x86-mm-remove-zapped-entry-checks.patch) — Upstream Linux 7.5 `x86/mm` patch (`commit 909bdfd52e61`, 67 deletions) eliminating empty `arch_check_zapped_pte*` SafeRET branch mispredictions during `munmap()` / `MADV_DONTNEED` on AMD Zen 1–4 hosts.
- [`docs/research-and-benchmarks.md`](docs/research-and-benchmarks.md) — Full debugging & performance engineering report (OpenCL vs Vulkan vs Oryon CPU profiling, USB/PCIe analysis, Android 16 vs 17 comparison, MoE vs Dense findings).
- [`docs/build-android.md`](docs/build-android.md) — Step-by-step NDK r29 cross-compilation and Ubuntu host setup commands.
