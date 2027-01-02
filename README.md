# allm — Android Phone Cluster for Local LLM Inference

Turn USB-connected retail Android phones and tablets (**no root required**) into a heterogeneous distributed memory & compute cluster (`88 GB` total LPDDR5X RAM, 100% ARMv9 `KleidiAI + I8MM`) for `llama.cpp` (`llama-server`), exposed over LAN as a drop-in **Ollama + OpenAI + Codex + MCP + Web UI** endpoint on port `11434` — with **0 AI layers running on the Linux host**.

---

## Before vs. After Speed Summary (原始速度 vs. 調整後速度)

![ALLM Original vs Tuned Speed Overview](docs/assets/speedup-overview.svg)

| Model / Metric | Original (原始速度) | Tuned (調整後速度) | Gain (加速倍率) | Compute `tok/s/W`* | Key Tuning Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen4-35B-A3B` + VL Decode**<br>*(3× `SM8750`, `128K` ctx)* | `1.19 tok/s` *(initial)*<br>`7.84 tok/s` *(3-phone)* | **`14.50–15.48 tok/s`** | **`13.0×`**<br>*(+97% vs 3-phone)* | **`0.84 tok/s/W`**<br>*(`~18 W` phones)* | USB 3.x RNDIS + Oryon KleidiAI `I8MM` `Q4_0` + ARM64 NEON GDN & 4-Stream HC/RMSNorm Fusion + RPC QSA `KV_ROWS` + Top-1024 Logits |
| **`Qwen4-35B-A3B` Prefill (`pp`)** | `0.87 tok/s` | **`43.0–61.1 tok/s`** *(`43.0` @ `32K`)* | **`~49–70×`** | **`~2.4 tok/s/W`** | 4-Row `I8MM` `GEMM` + RPC QSA `Flash Attention over K/V rows` (`+20%` @ `32K`) + Zero-Copy `SET_TENSOR` + `blk.39` Pruning |
| **`Qwen4-35B` Cold Startup Load** | `> 140 s` | **`50.5 s`** *(resident: `0 s`)* | **`2.8×` faster** | — | Phone UFS `1 MiB` Direct `pread()` Cache I/O + 4-Model Resident Preload |
| **Long-Context Multi-Turn Resume** | `33.85 s` *(1K-tok cold)* | **`6.77 s`** *(saves >99% @ 50K)* | **`5.0×–100×+`** | — | `24 GiB` Host RAM + `64 GiB` NVMe `--cache-disk` (`checkpoint-min-step=2048`) + 15 s Codex SSE Heartbeats |
| **`Gemma-4-26B-A4B` Code Edit**<br>*(2× `SM8750`, `128K` ctx)* | `13.72 tok/s` | **`20.88 tok/s`** *(`77.1 tok/s` `pp`)* | **`+52.2%`** | **`1.67 tok/s/W`**<br>*(`~12.5 W` phones)* | MoE-Safe Adaptive `ngram-mod` Code Lookup (`97.8%` accept, `0`-byte KV rollback) |
| **`Qwen-4B` Single-Phone**<br>*(1× `SM8750`)* | `3.44 tok/s` decode<br>`2.33 tok/s` prefill | **`17.26 tok/s` decode**<br>**`974.2 tok/s` prefill** | **`5.0×` decode**<br>**`418×` prefill** | **`2.88 tok/s/W`**<br>*(`~6.0 W` HTP0)* | Single-Phone Pinning + KleidiAI `I8MM` RPC Repack (`16.97`) / Qualcomm Hexagon v79 HMX NPU RPC (`HTP0`) |
| **`Gemma-4-E2B` + VL Single-Phone**<br>*(1× `SM8750` / `SM8550`)* | `~7.9 tok/s` *(Vulkan)* | **`27.71 tok/s` decode**<br>**`1,312.0 tok/s` prefill** | **`3.5×` decode**<br>**`5.1×` prefill** | **`5.04 tok/s/W`**<br>*(`~5.5 W` HTP0)* | Qualcomm Hexagon v79 HMX NPU (`HTP0`) over patched `ggml-rpc` (**`20.75 tok/s`** resident CPU `I8MM` on `SM8550` Pool 4) |
| **6-Device 4-Pool Aggregate** | `1.19–7.84 tok/s` | **`~61.4 tok/s` concurrent** | **`7.8×–51×`** | **`1.70 tok/s/W`**<br>*(`~36 W` 6 nodes)* | 4 Resident Models Across All 6 ARMv9 Android Devices (`Pool 1..4` ETA-Optimal Router) |

*\*`tok/s/W` (`= tokens / Joule`) above reflects Android compute-device power (screens & radios off; pipeline-parallel `-sm layer` runs 1 phone active at a time = ~33% duty cycle/phone → `~18 W` across 3× `SM8750`). Including the `amd` Zen 4 host coordinator (`21.9 W` measured APU PPT, `~30 W` host board → `~48 W` total wall power), 35B whole-system efficiency is **`0.31 tok/s/W`** (or **`~0.65 tok/s/W`** with a `5 W` SBC host).*

### Energy Efficiency (`tok/s/W` = `tok/J`) vs. GPUs & Unified-Memory Systems (`Qwen4-35B-A3B Q4_0` + `128K` ctx, `~34 GB` Footprint, `Batch = 1`)

| Platform (`Qwen4-35B-A3B`, ~34 GB w/ `128K` KV + VL) | Memory / Bandwidth | Decode (`tok/s`) | Compute Power | **Compute `tok/s/W`** | Whole-System Power | **System `tok/s/W`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALLM: 3× `SM8750` Phones (`48 GB` LPDDR5X)** | `48 GB` · `~240 GB/s` agg | **`14.5–15.1`** | **`~18 W`** *(3 phones)* | **`0.82 tok/s/W`** | **`~48 W`** *(+ `30 W` x86 host)*<br>*(`~23 W` w/ `5 W` SBC)* | **`0.31 tok/s/W`**<br>*(SBC: **`0.65`**)* |
| **RTX 3090 / 4090 24GB** *(standard `llama-server` DDR5 spill)* | `24 GB` VRAM + DDR5 | `13–18` | `~190 W` *(GPU+CPU)* | `0.08 tok/s/W` | `~300 W` | `0.05 tok/s/W` |
| **RTX 5090 Laptop 24GB** *(standard `llama-server` offload)* | `24 GB` VRAM + DDR5 | `12.6–15.8` | `~125 W` *(dGPU+CPU)* | `0.11 tok/s/W` | `~145 W` | `0.10 tok/s/W` |
| **2× RTX 3090 (`48 GB` GDDR6X, 100% in-VRAM)** | `48 GB` · `936 GB/s` | `115–140` | `~450 W` *(2 GPUs)* | `0.28 tok/s/W` | `~580 W` | `0.22 tok/s/W` |
| **NVIDIA RTX A6000 (`48 GB` GDDR6, 100% in-VRAM)** | `48 GB` · `768 GB/s` | `110–130` | `~230 W` *(GPU)* | `0.52 tok/s/W` | `~330 W` | `0.36 tok/s/W` |
| **NVIDIA RTX 5090 (`32 GB` GDDR7, short-ctx in-VRAM)** | `32 GB` · `1,792 GB/s` | `210–250` | `~350 W` *(GPU)* | `0.65 tok/s/W` | `~470 W` | `0.49 tok/s/W` |
| **NVIDIA H100 (`80 GB` HBM3, `Batch = 1` single stream)** | `80 GB` · `3,350 GB/s` | `240–300` | `~320 W` *(GPU)* | `0.84 tok/s/W` | `~480 W` | `0.56 tok/s/W` |
| **AMD Ryzen AI 9 HX 370 (`Radeon 890M`, `64 GB` UMA)** | `64 GB` · `89.6 GB/s` | `14–18` | `~35 W` *(APU)* | `0.46 tok/s/W` | `~50 W` *(Mini-PC)* | `0.32 tok/s/W` |
| **Apple Mac mini / MBP `M2 / M3 / M4` (`32–36 GB` Unified)** | `36 GB` · `100–120 GB/s` | `18–24` | `~18 W` *(SoC)* | **`1.15 tok/s/W`** | `~25 W` *(Mac)* | **`0.84 tok/s/W`** |
| **Apple Mac Studio / MBP `M3 Max / M4 Max` (`48–64 GB`)** | `64 GB` · `400–546 GB/s` | `85–115` | `~65 W` *(SoC)* | **`1.54 tok/s/W`** | `~85 W` *(Mac)* | **`1.18 tok/s/W`** |

> **Why mobile LPDDR5X beats desktop GDDR6X/GDDR7 on `Batch = 1` `tok/s/W`**: Single-user MoE decode is pure memory-bandwidth streaming (`~1.9 GB/token`). On-package mobile LPDDR5X consumes **`~3.5 pJ/bit`**, whereas PCB-routed discrete GDDR6X/GDDR7 consumes **`~12–15 pJ/bit` (`3–4×` more energy/byte)** plus `40–80 W` static board idle power. Only single-package Unified-Memory SoCs (Apple M-series) exceed ALLM's whole-system `tok/s/W` because they eliminate the external `~30 W` host coordinator.

---

## Quick Start

### 1. Build / Install Binaries & Scripts
See [`docs/build-android.md`](docs/build-android.md) to apply the 8 `patches/*.patch` files onto `llama.cpp` (`b13743`) and build the Zen 4 host libraries + Android NDK r29 ARM64 RPC bundles.

```bash
mkdir -p ~/llama-rpc/models
cp scripts/*.sh scripts/ollama-proxy.py scripts/dashboard.py ~/llama-rpc/
chmod +x ~/llama-rpc/*.sh ~/llama-rpc/*.py

# Optional: reversible non-root Android debloat (+1.5–2.5 GB free RAM/phone)
~/llama-rpc/optimize-phone.sh          # Restore anytime: ~/llama-rpc/restore-phone.sh <ADB_SERIAL>

# Start all 6 RPC devices + 4 resident models + :11434 API/WebUI + :11500 Dashboard
~/llama-rpc/cluster.sh start
~/llama-rpc/cluster.sh status
```

### 2. Connect Clients (`http://<HOST_IP>:11434`)
- **Web UI**: `http://<HOST_IP>:11434` · **Live Dashboard**: `http://<HOST_IP>:11500/` (or `:11434/dashboard/`)
- **Ollama / OpenAI Clients**: Ollama URL = `http://<HOST_IP>:11434` · OpenAI Base URL = `http://<HOST_IP>:11434/v1` (`API Key = none`)
- **Dynamic Multi-Pool Virtual Models**: `model="auto"` (routes complex/code/VL/long-ctx to 35B Pool 1 and short bursts to lowest-ETA fast pool) · `model="fast"` (parallel load-balancer across Pools 2–4).
- **Codex CLI (`v0.180.0+`)** (`~/.codex/allm.config.toml` → `codex -p allm`):
  ```toml
  model = "qwen4-35b-tw-ud35-vl-64k"
  model_provider = "allm"
  model_reasoning_effort = "none"
  model_reasoning_summary = "none"
  hide_agent_reasoning = true
  model_context_window = 65536
  model_auto_compact_token_limit = 20000
  tool_output_token_limit = 2500
  web_search = "disabled"

  [model_providers.allm]
  name = "Android LLM"
  base_url = "http://<HOST_IP>:11434/v1"
  wire_api = "responses"
  stream_idle_timeout_ms = 900000
  stream_max_retries = 1

  # Disable cloud/desktop-only features & bundled plugins to cut ~5K–8K unused tool-schema tokens
  [features]
  apps = false
  browser_use = false
  browser_use_external = false
  computer_use = false
  tool_suggest = false
  ```
- **Antigravity CLI (`agy`) via MCP**:
  ```bash
  agy mcp add --env ALLM_BASE_URL=http://<HOST_IP>:11434/v1 allm /path/to/allm/scripts/allm-mcp.py
  ```

---

## Architecture & Hardware Specifications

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
             │  Snapdragon 8 Elite 16GB  │ │SM8650 │ │MT6991Z│ │SM8550 │
             │  48 GB LPDDR5X (35B+VL)   │ │ 16 GB │ │ 12 GB │ │ 12 GB │
             │  Resident: 35B / Gemma26B │ │4B Q4KM│ │4B Q8_0│ │Gemma2B│
             └───────────────────────────┘ └───────┘ └───────┘ └───────┘
```

### 1. Android Compute Nodes (88 GB Total LPDDR5X RAM / ~60.5 GiB Usable)

All 6 nodes run stock retail Android (`user/release-keys`, locked bootloader, **no root**) with 100% ARMv9 `KleidiAI + I8MM` `ggml-rpc-server -p 25052 -d CPU -c` over dedicated USB 3.0 SuperSpeed (`5000M`) RNDIS links:

| Node / Pool | Device | SoC & CPU Microarchitecture | ISA & RPC Kernel Path | Memory Config (64-bit, 4×16-bit) | Peak Memory BW | Effective LLM BW* | Single-Node 4B `Q4_K_M` (`pp64` / `tg32`) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`RPC0–RPC2` (×3)**<br>Pool 1 (35B + VL) | Samsung `SM-F9680` ×2, `SM-F968B` ×1 | **Snapdragon 8 Elite (`SM8750`)**<br>2× Oryon-L @ 4.47 GHz + 6× Oryon-M @ 3.53 GHz | ARMv8.7-A<br>`KleidiAI` + `I8MM` (`-t 6`) | **16 GB** each (48 GB)<br>LPDDR5X-9600 / 10667 (`4800–5333 MHz`) | **`76.8–85.3 GB/s`**<br>(per phone) | **`46.3 GB/s`**<br>(54–60% peak) | **`81.39` / `16.97 tok/s`** |
| **`RPC3` (×1)**<br>Pool 2 (4B `64K`) | vivo `V2330`<br>*(X Fold3 Pro)* | **Snapdragon 8 Gen 3 (`SM8650`)**<br>1× X4 @ 3.30 GHz + 3× A720 @ 3.15 GHz + 2× A720 @ 2.96 GHz + 2× A520 @ 2.27 GHz | ARMv9.0-A<br>`KleidiAI` + `I8MM` (`-t 6`, `0xfc`) | **16 GB**<br>LPDDR5X-8533 (`4266 MHz`) | **`68.3 GB/s`** | **`34.5 GB/s`**<br>(51% peak) | **`61.03` / `12.63 tok/s`**<br>*(`12.86` resident)* |
| **`RPC4` (×1)**<br>Pool 3 (4B `Q8_0` `32K`) | Samsung `SM-X936B` | **Dimensity 9400+ (`MT6991Z`)**<br>1× X925 @ 3.73 GHz + 3× X4 @ 3.30 GHz + 4× A720 @ 2.40 GHz | ARMv9.2-A (128b SVE2)<br>`KleidiAI` + `I8MM` (`-t 6`) | **12 GB**<br>LPDDR5X-9600 / 10667 (`4800–5333 MHz`) | **`76.8–85.3 GB/s`** | **`31.4 GB/s`**<br>(37–41% peak) | **`54.59` / `11.49 tok/s`**<br>*(`10.77` `Q8_0` res.)* |
| **`RPC5` (×1)**<br>Pool 4 (`E2B` `32K`) | Samsung `SM-X910` | **Snapdragon 8 Gen 2 (`SM8550`)**<br>1× X3 @ 3.36 GHz + 4× A715/A710 @ 2.80 GHz + 3× A510 @ 2.02 GHz | ARMv9.0-A<br>`KleidiAI` + `I8MM` (`-t 5`, `0xf8`) | **12 GB**<br>LPDDR5X-8533 (`4266 MHz`) | **`68.3 GB/s`** | **`23.5 GB/s`**<br>(34% peak) | **`43.14` / `8.60 tok/s`**<br>*(`20.75` `E2B` res.)* |
| **6-Node Total** | **4 Phones + 2 Tablets** | **48 ARM64 Cores** (35 Big/Prime threads active) | **100% ARMv9 `KleidiAI + I8MM`** | **88 GB Marketed**<br>(`81.0 GiB` physical, **`~60.5 GiB` free**) | **`~443–478 GB/s`**<br>(aggregate) | **`~228 GB/s`**<br>(aggregate) | **4 Concurrent Resident Models (`~61.4 tok/s`)** |

*\*Effective LLM BW = `2.73 GB` (`2.54 GiB` `qwen4b-tw-dpo-v2-q4_k_m` weights streamed per token) × sustained single-device `tg32` `tok/s` over USB RNDIS RPC.*

### 2. Host Coordinator & Dedicated PCIe USB 3.x Interconnect
- **Host System**: AMD Ryzen 5 8600G (6C/12T Zen 4), 64 GB (`59 GiB`) DDR5 RAM, Ubuntu 26.04 LTS running custom **`Linux 7.4.0-zen4-allm`** (`-march=znver4`, `1000 Hz`, built-in `BBR + fq`, `QuickAck`, `busy_poll=50`, Linux 7.5 `x86/mm` zapped-entry patch) — **strictly system orchestration, NVMe prompt-checkpoint storage & HTTP/RPC routing (0 AI layers run on host CPU/iGPU)**.
- **USB 3.x Controllers (6× Independent `5000M` SuperSpeed Links)**:
  - **2× Native AMD 600-Series / Phoenix USB 3.2 Ports** (`20 Gbps` root hub) → wired to `RPC0` & `RPC1` (`15 + 15` heavy trunk layers).
  - **4× Independent Renesas `uPD720202` PCIe xHCI Controllers** (`03:00.0`–`06:00.0` behind PCIe switch, 1 device/controller) → wired to `RPC2` (`10` layers + Top-1024 Logits head) and `RPC3..RPC5`.
  - **Transport Performance**: Kernel USB RNDIS (`rndis_host`), **`145–456 MB/s`** bulk throughput, **`~1.4 ms`** ping RTT, **~20–35 W** total Android cluster power.

---

## Detailed Stage-by-Stage Progression & Experiments (詳細調校歷程與實驗數據)

Full engineering deep-dive: [`docs/research-and-benchmarks.md`](docs/research-and-benchmarks.md).

### 1. Full Backend, Kernel & Transport Evolution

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
| **`qwen4-35b-tw-ud35-vl-64k` (`Q4_0` Default)** (30.3 GB KleidiAI `Q4_0` + VL) | **Same + ARM64 NEON 4-Stream Hyper-Connections (`DSV4_HC_PRE`/`POST`) & Gated RMSNorm / 548-Barrier In-Loop Fusion** | **`20.35–39.81+ tok/s`** (`+21–41%` short/code `pp`) | **`14.50 tok/s`** (**`14.39–14.88`**; **`15.06` live**) | **+84.9% avg / +92.1% live decode** (`7.84 → 15.06`), **`50.5 s` UFS load**, bit-exact code SHA256 (`462b26e2731cb1c2`) |
| **`gemma-4-26b-a4b-it`** (13.6 GB QAT `Q4_0` MoE + VL) | **2 native-USB3.2 phones (`RPC0,RPC1` `SM8750`)**, **MoE 4-Row `GEMM` + Zero-Copy RPC + Adaptive `ngram-mod` Code Lookup** (`128K ctx`) | **`70.42–77.11 tok/s`** (`pp2898`/`pp256`) | **`13.72 tok/s`** (**`20.88 tok/s` on code edits**) | **+52.2% code-edit decode (`13.72 → 20.88 tok/s`, `97.8%` `134/137` accept)** via 0-byte KV rollback |
| **`muse-glimmer-1.5-chips-tw-dpo`** (27.9B Dense: `14.6 GiB` `UD-Q4_K_XL` / `14.9 GiB` `Q4_0` / `20.3 GiB` `UD-Q5_K_XL`) | **3 phones (`19,19,14` `SM8750` split)**, **KleidiAI `I8MM` (`:q4_0`) + Adaptive `ngram-mod` Code Lookup** (`128K ctx`, `3:1` SWA) | **`18.21–25.00 tok/s`** (`:q4_0`)<br>`14.11` (`UD-Q4_K_XL`) / `10.14` (`:q5_k_xl`) | **`2.88–2.98 tok/s` AR**<br>**`4.26 tok/s` code (`:q4_0`)** | **+48.9% code-edit decode (`2.86 → 4.26 tok/s`, `88–97%` accept)**; ~99% single-stream LPDDR5X BW (`15.7 GB / 46.3 GB/s`) |
| **4-Pool Parallel (`auto` + 3× `fast`)** | **All 6 ARMv9 devices active simultaneously** (`Pool 1 35B` `17.14` + `Pool 2 SM8650 4B` `12.76` + `Pool 3 MT6991Z 4B Q8_0` `10.75` + `Pool 4 SM8550 E2B` `20.73`) | Concurrent multi-pool | **`61.38 tok/s` aggregate** | **7.8× cluster decode throughput** (`+37%` vs `44.8` on `80 GB` cluster; `30.2 GiB` RAM still free!) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 phone (`SM8750`)**, **Qualcomm Hexagon v79 HMX NPU (`HTP0`) over patched `ggml-rpc`** | **`1,311.95 tok/s`** (`pp128`) | **`27.71 tok/s`** (`26.98` HTTP) | **5.1× faster RPC prefill & +11% decode** vs Oryon CPU RPC (`3,842.6` / `40.23` native on-device; `<= 2.8 GiB` cDSP vmem) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 phone (`SM8750`)**, **Adreno 830 OpenCL (`GPUOpenCL` SOA) over patched `ggml-rpc`** | **`740.37 tok/s`** (`pp128`) | **`20.17–21.62 tok/s`** | **3.5× faster** than Adreno Vulkan (`6.5 GiB` usable VRAM/phone, `1 GiB` max buffer) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 phone (`RPC0` `SM8750`)**, **KleidiAI `I8MM` Repack** (`-t 6`) | **`244.02–274.82 tok/s`** (`pp256`) | **`24.87 tok/s`** | 100% `CPU_KLEIDIAI` (275 tensors repacked) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | **1 tablet (`RPC5` `SM8550` S8 Gen 2)**, **KleidiAI `I8MM` + `ngram-mod`** (`-t 5`, `0xf8`, `32K ctx`) | **`58.76–160+ tok/s`** | **`20.75 tok/s`** | **+127% faster** than old `SM8250` Pool 4 (`9.14 tok/s`; `195.5` / `16.79` raw `llama-bench` on `SM8650`) |
| **`gemma-4-e2b-it`** (2.65 GB QAT `Q4_0` + VL) | *Historical*: 1 tablet (`SM8250` S865+ 8 GB), KleidiAI `DotProd` (`-t 4`) | `103.18 tok/s` (`pp64`) | `8.88–9.14 tok/s` | Replaced by `vivo V2330` (`SM8650` 16 GB) + `SM8550` (`12 GB`) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (2.7 GB Dense) | 2 phones, `adb forward`, Vulkan | `2.33 tok/s` | `3.44 tok/s` | Cross-phone split overhead |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | 2 phones, USB RNDIS, Vulkan | `3.61 tok/s` | `3.88 tok/s` | |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 phone pinned (`RPC0`)**, USB RNDIS, **Oryon CPU `-t 6`** | **`21.57–54.92 tok/s`** | **`15.86 tok/s`** | **4.6×** gen (faster than host 8600G CPU!) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | Same + **ARM `I8MM` RPC Weight Repack** (`SM8750`, `-t 6`) | **`81.39 tok/s`** (`pp64`) | **`16.97 tok/s`** | **+89%** prefill, **+45%** gen vs un-repacked |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 phone (`SM8750`)**, **Qualcomm Hexagon v79 HMX NPU (`HTP0`) over patched `ggml-rpc`** | **`974.18 tok/s`** (`pp128`) | **`17.26 tok/s`** | **12.0× faster RPC prefill** (`81.39 → 974.18 tok/s`) & faster decode while Oryon CPU idles |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 phone (`RPC3` `vivo V2330` `SM8650` S8 Gen 3, 16 GB)**, **ARM `I8MM` RPC Repack** (`-t 6`, `0xfc`, `64K ctx`) | **`61.03–61.36 tok/s`** (`pp64`) | **`12.63–12.86 tok/s`** | **+51% decode & +95% prefill** after unlocking Vivo `vivo-vperf-hal` `480 MHz` screen-sleep cap (`svc power stayon usb`) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 device (`MT6991` Dimensity 9400+)**, **ARM `I8MM` RPC Repack + Persistent Pool** (`-t 6`, `Q8_0` KV, `7.4-zen4`) | **`54.59 tok/s`** (`pp64`) | **`12.72–13.06 tok/s`** | **4.28×** faster prefill & **+33%** gen vs Mali-G925 Vulkan (`12.75`/`9.80`) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | **1 device (`SM8550` Snapdragon 8 Gen 2)**, **ARM `I8MM` RPC Repack** (`-t 5`) | **`43.14 tok/s`** (`pp64`) | **`8.60 tok/s`** | 5 big cores (`1×X3 + 4×A715/A710`) > `-t 6` (`37.63`/`8.14`) |
| **`qwen4b-tw-dpo-v2-q4_k_m`** | *Historical*: 1 device (`SM8250` Snapdragon 865+ 8 GB), ARMv8.2 `DotProd` (`-t 4`) | `24.71 tok/s` (`pp64`) | `5.28 tok/s` | 4× Cortex-A77 cores (`phone-bundle-vk-v82`) |
| **`qwen4b-tw-dpo-v2-q8_0`** (4.5 GB Dense) | **1 phone pinned (`RPC0`, `SM8750`)**, **KleidiAI `I8MM` RPC Repack** | **`198.56 tok/s`** (`pp64`) | **`11.57–12.22 tok/s`** | **4.48×** prefill (`44.36 → 198.56 tok/s`; **`155.4` / `9.06` on `SM8650`, `10.77` resident on `MT6991Z` Pool 3**) |

### 2. Think ON vs. No-Think (`reasoning = off`) Comparison

Measured warm via streaming `/v1/chat/completions` (`temperature=0`, `max_tokens=256`, identical Traditional Chinese 2-sentence prompt):

| Model | Mode | TTFT (First Visible Answer) | Total Wall Time | Hidden Think Chars | Completion Tokens | Speed (`pp` / `tg`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-35b-tw-dpo-v2`** (3 phones) | Think ON | `29.53 s` | `45.19 s` | `628` | `246` | `9.51` / `5.84 tok/s` |
| **`qwen4-35b-tw-dpo-v2`** (3 phones) | **No-Think** | **`8.18 s` (3.61× faster)** | `45.95 s`* | **`0`** | `256`* | `15.38` / `5.94 tok/s` |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (1 phone) | Think ON | `9.70 s` | `12.42 s` | `182` | `157` | `3.02` / `13.60 tok/s` |
| **`qwen4b-tw-dpo-v2-q4_k_m`** (1 phone) | **No-Think** | **`4.05 s` (2.40× faster)** | **`5.82 s` (2.13× faster)** | **`0`** | `52` | `4.32` / `11.48 tok/s` |

*\*Note: For 35B No-Think, the model emitted a detailed multi-paragraph response up to the `max_tokens=256` cap rather than stopping after 2 sentences, while visible output started **3.61× sooner** (`8.18 s` vs `29.53 s`).*

### 3. Speculative Decoding & Tensor Parallelism (Experimental)

| Experiment | Result | Decision |
| :--- | :--- | :--- |
| **35B pure 1-token decode (`MTP off`) + KleidiAI `Q4_0` + NEON 4-Stream HC & Gated RMSNorm Fusion + NEON GDN + Zero-Copy RPC + Top-1024 Logits** | **`7.84 → 14.50 tok/s` (`14.88` bench / `15.06` live, +84.9% to +92.1%; `UD-Q4_K_XL` `11.79–12.07 tok/s`)** | **Default** for `qwen4-35b-tw-ud35-vl-64k` (`PREFER_35B_Q4_0=1`; `=0` for `UD-Q4_K_XL`) |
| **Pure-Transformer Adaptive `ngram-mod` Code Lookup (`Gemma-4-26B` / `Gemma-4-E2B`)** | **`13.72 → 20.88 tok/s` (+52.2% on code edits, `97.8%` `134/137` accept)** | **Enabled by default** on Transformer presets (`0`-byte KV rollback); **off** on recurrent GDN (`~60 MiB`/step USB rollback penalty) |
| 35B built-in MTP + **Canonical Content-Hash Graph Cache + Top-1024 Logits** | **`7.84 → 9.65 tok/s` (+23.1%, `10.30` @ 81.6% accept)**, `0` uncached `GRAPH_COMPUTE` | Available via `ENABLE_MTP=1` (slower than 1-tok `Q4_0` due to `2.12×` 2-tok CPU GEMV cost) |
| 35B built-in MTP, 1 draft token (pre-repack/spin baseline) | **+11%** decode (`6.46 → 7.19`, live `7.27–8.13 tok/s`), 67–82% acceptance | Superseded once inter-phone RPC latency dropped to `~1 ms` |
| 35B built-in MTP, 2–3 draft tokens | −8% to −10% (MoE verification cost grows with K) | Off |
| 4B as draft model for 35B | −73% (30% acceptance) | Off |
| `-sm tensor` across 2–3 phones (host-mediated or phone↔phone all-reduce) | Decode **8–14× slower** (`9.64 → 1.20`, `8.46 → 0.62 tok/s`) | Keep `-sm layer` |

### 4. Runtime Overrides & Dashboard Power Saving

```bash
REASONING=on ~/llama-rpc/cluster.sh restart          # Re-enable thinking globally
PREFER_35B_Q4_0=0 ~/llama-rpc/cluster.sh restart     # Preload 34.1 GB UD-Q4_K_XL instead of Q4_0
RPC_DEVICE=HTP0 ~/llama-rpc/cluster.sh restart       # Use Qualcomm Hexagon v79 HMX NPU (<=2.8 GiB single-node models)
RPC_DEVICE=GPUOpenCL ~/llama-rpc/cluster.sh restart  # Use Adreno 830 OpenCL SOA kernels (<=6.5 GiB/phone models)
RPC_DEVICE=Vulkan0 ~/llama-rpc/cluster.sh restart    # Switch back to Adreno 830 Vulkan
CTX_SIZE=65536 ~/llama-rpc/cluster.sh restart        # Override context window (default: 131072)
```

[`scripts/dashboard.py`](scripts/dashboard.py) automatically idles ADB polling to **0 calls/min** when no browser tab is viewing for `DASH_VIEWER_TIMEOUT_S=30` s (`15`/min when viewing idle, `2` s fast tier during active generation; `DASH_SLOW_S=60` s for battery/thermal binder calls).

---

## Repository Contents

- [`scripts/cluster.sh`](scripts/cluster.sh) — Auto-discovers ADB devices, configures USB RNDIS TCP, deploys/starts `ggml-rpc-server`, writes `models-preset.ini` (`128K` ctx, `q8_0` KV, `24 GiB` RAM + `64 GiB` NVMe `--cache-disk`, `PREFER_35B_Q4_0=1`), and manages `llama-server` + `ollama-proxy.py` + `dashboard.py`.
- [`scripts/ollama-proxy.py`](scripts/ollama-proxy.py) — Zero-dependency Ollama (`/api/*`) + OpenAI (`/v1/*`, `/v1/responses`) reverse proxy with ETA-optimal multi-pool routing (`auto` / `fast`), automatic Codex `/v1/responses` payload slimming (strips unsupported cloud tools, echoed historical `reasoning` items, oversized tool outputs & bounds `reasoning.effort` budgets), and 15 s prefill keepalive heartbeats (`response.in_progress` for Codex).
- [`scripts/dashboard.py`](scripts/dashboard.py) — Real-time cluster telemetry dashboard (`:11500` / `:11434/dashboard/`) with live streaming `tok/s`, `tok/s/W` efficiency KPI, Y-axis speed chart, per-phone CPU/RAM/temp/USB metrics, and zero-poll idle power saving.
- [`scripts/allm-mcp.py`](scripts/allm-mcp.py) — Zero-dependency MCP stdio server (`allm_chat`, `allm_models`).
- [`scripts/optimize-phone.sh`](scripts/optimize-phone.sh) / [`scripts/restore-phone.sh`](scripts/restore-phone.sh) — Reversible non-root Android background package debloat & restore.
- [`scripts/tune-host.sh`](scripts/tune-host.sh) — Linux host `systemd-networkd` USB RNDIS isolation & low-latency TCP `sysctl` setup.
- [`bench/allm_profiler.py`](bench/allm_profiler.py) / [`bench/spec_bench.py`](bench/spec_bench.py) — 5-stage Micro-RPC / MoE / barrier / placement / thermal A/B benchmark suite.
- [`patches/rpc-qsa-flash-attn-kv-rows.patch`](patches/rpc-qsa-flash-attn-kv-rows.patch) — Cross-arch wire serialization for pure-device internal `GGML_OP_CUSTOM` ops (`ggml_internal_top_k_rows`, `ggml_internal_saxpy`) over `ggml-rpc`, enabling true `O(2048)` QSA `Flash Attention over K/V rows` on RPC devices (`+20.2%` 32K prefill `35.8 → 43.0 tok/s`, `10.84–11.24 tok/s` @ 32K decode, `15.48 tok/s` `/v1/responses`).
- [`patches/neon-hc-gated-norm-fusion.patch`](patches/neon-hc-gated-norm-fusion.patch) — ARM64 NEON `<1.5 ULP` `expf`/`sigmoid`/`silu`, division-free 4-stream `DSV4_HC_PRE`/`POST`, flattened NEON `RMS_NORM`/`L2_NORM`, and 7 alias-checked in-loop op fusions (`~548` threadpool barriers eliminated/token).
- [`patches/gufo-rpc-gdn-lookup-ufs.patch`](patches/gufo-rpc-gdn-lookup-ufs.patch) — ARM64 NEON Row-Fused 32-Row L1-Tiled Work-Stealing Gated DeltaNet & `SSM_CONV`, `blk.39` prefill row pruning, Zero-Copy Socket `SET_TENSOR`, Phone UFS `1 MiB` Direct `pread` Cache I/O, and adaptive `ngram-mod` code lookup.
- [`patches/rpc-moe-trace-profiler.patch`](patches/rpc-moe-trace-profiler.patch) — Micro-RPC & MoE/Barrier Profilers, On-Device Exact Top-1024 FP32 Logits RPC (`993 KB → 8.2 KB`), Content-Hash MTP Graph Cache, Dense `8×` 64B Work-Stealing, and Adaptive Spin.
- [`patches/rpc-iov-moe-npu.patch`](patches/rpc-iov-moe-npu.patch) — Scatter-gather `sendmsg`/`recvmsg`, MoE `MUL_MAT_ID` work-stealing & 4-row `GEMM`, and Qualcomm Hexagon NPU (`HTP0`) & Adreno OpenCL (`GPUOpenCL`) over `ggml-rpc`.
- [`patches/rpc-kleidiai-repack.patch`](patches/rpc-kleidiai-repack.patch) — Server-side ARM KleidiAI (`I8MM`) & `CPU_REPACK` weight repacking over RPC.
- [`patches/rpc-threadpool-quickack.patch`](patches/rpc-threadpool-quickack.patch) — Persistent `ggml_threadpool` (`poll=50`), `TCP_QUICKACK` re-arming, and `SO_BUSY_POLL=50`.
- [`patches/vulkan-qualcomm-mmvq.patch`](patches/vulkan-qualcomm-mmvq.patch) & [`patches/linux-7.5-x86-mm-remove-zapped-entry-checks.patch`](patches/linux-7.5-x86-mm-remove-zapped-entry-checks.patch) — Adreno 830 Vulkan MMVQ fix & Linux 7.5 Zen 4 `x86/mm` patch.
- [`docs/research-and-benchmarks.md`](docs/research-and-benchmarks.md) & [`docs/build-android.md`](docs/build-android.md) — Complete engineering report & build guide.
