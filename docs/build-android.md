# Build & Host Setup Guide

## 1. Host Setup (Ubuntu x86_64)

### Expand Default Ubuntu LVM Root Partition (if 100 GB cap is hit)
Ubuntu Server installers often allocate only 100 GB of an NVMe LVM volume group by default:
```bash
sudo lvextend -l +100%FREE -r /dev/ubuntu-vg/ubuntu-lv
df -h /
```

### Download Prebuilt `llama.cpp` Host Binaries (`b13743`)
```bash
mkdir -p ~/llama-rpc/host ~/llama-rpc/models
curl -L --fail -o /tmp/llama-ubuntu-x64.tar.gz \
  "https://github.com/ggml-org/llama.cpp/releases/download/b13743/llama-b13743-bin-ubuntu-x64.tar.gz"
tar -xzf /tmp/llama-ubuntu-x64.tar.gz -C ~/llama-rpc/host --strip-components=1
rm -f /tmp/llama-ubuntu-x64.tar.gz
```

If `libgomp.so.1` is missing on a minimal server (no `sudo` required):
```bash
mkdir -p /tmp/debs && cd /tmp/debs
apt-get download libgomp1
dpkg-deb -x libgomp1*.deb extracted
cp -a extracted/usr/lib/x86_64-linux-gnu/libgomp.so.1* ~/llama-rpc/host/
rm -rf /tmp/debs
```

Verify host binary:
```bash
LD_LIBRARY_PATH=~/llama-rpc/host ~/llama-rpc/host/llama-server --version
```

Stop Ollama if it occupies port `11434`:
```bash
systemctl --user stop ollama.service
```

---

## 2. Cross-Compile Android `arm64-v8a` RPC Bundle (Oryon CPU + Patched Vulkan)

Run on a Linux build machine with `cmake`, `ninja`, `gcc`, `g++`, `git`, `curl`, `unzip`:

### Fetch Dependencies (`llama.cpp` `b13743`, Android NDK r29, Vulkan-Headers)
```bash
mkdir -p llama-android-build && cd llama-android-build
git clone --depth 1 --branch b13743 https://github.com/ggml-org/llama.cpp.git
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git
curl -L --fail -o android-ndk-r29-linux.zip \
  "https://dl.google.com/android/repository/android-ndk-r29-linux.zip"
unzip -q android-ndk-r29-linux.zip
```

### Apply Patches (Qualcomm Adreno 830 Vulkan MMVQ + Server-Side RPC KleidiAI/`I8MM` Repack + Persistent Threadpool/`TCP_QUICKACK` + Scatter-Gather IOV / MoE Work-Stealing / Hexagon-OpenCL RPC + Micro-RPC & MoE Trace Profiler / Active Spin-Window + Gufo-Inspired ARM64 NEON Gated DeltaNet / UFS 1 MiB Direct Cache / Adaptive Code Lookup + ARM64 NEON 4-Stream Hyper-Connections & Gated RMSNorm Fusion + RPC QSA `Flash Attention over K/V rows`)
```bash
git -C llama.cpp apply /path/to/allm/patches/vulkan-qualcomm-mmvq.patch
git -C llama.cpp apply /path/to/allm/patches/rpc-kleidiai-repack.patch
git -C llama.cpp apply /path/to/allm/patches/rpc-threadpool-quickack.patch
git -C llama.cpp apply /path/to/allm/patches/rpc-iov-moe-npu.patch
git -C llama.cpp apply /path/to/allm/patches/rpc-moe-trace-profiler.patch
git -C llama.cpp apply /path/to/allm/patches/gufo-rpc-gdn-lookup-ufs.patch
git -C llama.cpp apply /path/to/allm/patches/neon-hc-gated-norm-fusion.patch
git -C llama.cpp apply /path/to/allm/patches/rpc-qsa-flash-attn-kv-rows.patch
```

### Build Host Zen 4 Libraries (`libggml-rpc.so`, `libllama.so.1.2.0`, `libllama-common.so.1.2.0`)
Replace the stock prebuilt `~/llama-rpc/host/libggml-rpc.so`, `libllama.so.1.2.0` (`qwen4exp` `blk.39` prefill `wo`/`ssm_out` row pruning), and `libllama-common.so.1.2.0` (MoE-safe adaptive `ngram-mod` copy lookup) with AMD Zen 4 (`-march=znver4 -flto`) builds:
```bash
cmake -S llama.cpp -B build-host-zen4 \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_BACKEND_DL=ON \
  -DGGML_RPC=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_COMMON=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DCMAKE_BUILD_RPATH="\$ORIGIN" \
  -DCMAKE_C_FLAGS="-O3 -DNDEBUG -march=znver4 -mtune=znver4 -flto" \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver4 -mtune=znver4 -flto"

cmake --build build-host-zen4 --target ggml-rpc llama llama-common -j "$(nproc)"
scp build-host-zen4/bin/libggml-rpc.so \
    build-host-zen4/bin/libllama.so.1.2.0 \
    build-host-zen4/bin/libllama-common.so.1.2.0 \
    <user>@<host>:~/llama-rpc/host/
```

### Build KleidiAI + `I8MM` Repack + Oryon-1 ThinLTO + RPC Server (`ggml-rpc-server`, `libggml-cpu.so`, `libggml-rpc.so`, `libggml-vulkan.so`)
```bash
NDK="$PWD/android-ndk-r29"
VK_INC="$PWD/Vulkan-Headers/include"
VK_LIB="$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/31/libvulkan.so"

cmake -S llama.cpp -B build-android-vk -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-31 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mtune=oryon-1 -flto=thin" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mtune=oryon-1 -flto=thin" \
  -DCMAKE_SHARED_LINKER_FLAGS_RELEASE="-flto=thin" \
  -DCMAKE_EXE_LINKER_FLAGS_RELEASE="-flto=thin" \
  -DGGML_VULKAN=ON \
  -DGGML_RPC=ON \
  -DGGML_OPENMP=OFF \
  -DGGML_NATIVE=OFF \
  -DGGML_BACKEND_DL=ON \
  -DGGML_CPU_KLEIDIAI=ON \
  -DGGML_CPU_REPACK=ON \
  -DGGML_CPU_ARM_ARCH="armv8.7-a+fp16+fp16fml+dotprod+i8mm+bf16" \
  -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DVulkan_INCLUDE_DIR="$VK_INC" \
  -DVulkan_LIBRARY="$VK_LIB" \
  -DVulkan_GLSLC_EXECUTABLE="$NDK/shader-tools/linux-x86_64/glslc"

cmake --build build-android-vk \
  --target ggml-rpc-server ggml ggml-vulkan ggml-cpu ggml-rpc -j "$(nproc)"
```

*(Optional — for older ARMv8.2-A devices such as `SM8250` Snapdragon 865+ that lack `i8mm`, build a companion `phone-bundle-vk-v82/libggml-cpu.so` with `-DGGML_CPU_ARM_ARCH="armv8.2-a+fp16+dotprod"`; `cluster.sh` auto-detects `i8mm` in `/proc/cpuinfo` and pushes `phone-bundle-vk-v82` automatically.)*

### Package & Strip Phone Bundle (~14 MB Total)
```bash
mkdir -p phone-bundle-vk
cp build-android-vk/bin/ggml-rpc-server \
   build-android-vk/bin/libggml.so \
   build-android-vk/bin/libggml-base.so \
   build-android-vk/bin/libggml-cpu.so \
   build-android-vk/bin/libggml-rpc.so \
   build-android-vk/bin/libggml-vulkan.so \
   phone-bundle-vk/

STRIP="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
"$STRIP" --strip-unneeded phone-bundle-vk/*.so
"$STRIP" phone-bundle-vk/ggml-rpc-server

# Copy to host
scp -r phone-bundle-vk <user>@<host>:~/llama-rpc/
```

### Optional: Qualcomm Hexagon NPU (`HTP0`) & Adreno OpenCL (`GPUOpenCL`) RPC Bundle (`phone-bundle-snapdragon`)
Upstream `llama.cpp` releases provide prebuilt signed Hexagon cDSP v73/v75/v79/v81 skeletons (`libggml-hexagon.so`, `libggml-htp-v79.so`) and Adreno OpenCL kernels (`libggml-opencl.so`, `libadreno-opencl-kernels.so`) in `llama-b13743-bin-android-arm64-snapdragon.tar.gz`, which link `libggml-rpc.so` directly (`GGML_BACKEND_DL=OFF`). Build a drop-in patched `libggml-rpc.so` (which persists `tensor->extra` across RPC calls and buffers SOA `set_tensor` uploads) without needing the proprietary Hexagon SDK:
```bash
cmake -S llama.cpp -B build-android-snapdragon-rpc \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-31 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_BACKEND_DL=OFF \
  -DGGML_RPC=ON \
  -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DCMAKE_C_FLAGS="-O3 -DNDEBUG -march=armv8.7-a+fp16+fp16fml+dotprod+i8mm -mtune=oryon-1 -flto=thin" \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=armv8.7-a+fp16+fp16fml+dotprod+i8mm -mtune=oryon-1 -flto=thin"

cmake --build build-android-snapdragon-rpc --target ggml-rpc -j "$(nproc)"
"$STRIP" --strip-unneeded build-android-snapdragon-rpc/bin/libggml-rpc.so
```
Extract `ggml-rpc-server`, `libggml*.so`, and `libadreno-opencl-kernels.so` from `llama-b13743-bin-android-arm64-snapdragon.tar.gz` into `~/llama-rpc/phone-bundle-snapdragon/`, overwrite `libggml-rpc.so` with `build-android-snapdragon-rpc/bin/libggml-rpc.so`, and run `RPC_DEVICE=HTP0 ~/llama-rpc/cluster.sh restart` (for `<= 2.8 GiB` single-node NPU models) or `RPC_DEVICE=GPUOpenCL ~/llama-rpc/cluster.sh restart` (for `<= 6.5 GiB/phone` OpenCL models).

---

## 3. Useful Profiling & Diagnostic Commands

```bash
# Inspect connected USB speeds & PCIe controller mapping
for d in /sys/bus/usb/devices/*; do
  [ -f "$d/product" ] && grep -qi android "$d/product" 2>/dev/null || continue
  echo "DEV=$(basename "$d") SPEED=$(cat "$d/speed")M PATH=$(readlink -f "$d")"
done

# Check per-phone RAM & GPU memory usage
adb -s <SERIAL> shell "cat /proc/meminfo | grep -E 'MemTotal|MemAvailable|SwapFree|KgslShmemUsage'"

# Check Adreno driver & kernel version
adb -s <SERIAL> shell "uname -r; dumpsys SurfaceFlinger | grep -i Adreno | head -n 1"

# Profile per-op Vulkan timings on a phone RPC node
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=10 \
  ./ggml-rpc-server -H 0.0.0.0 -p 50052 -d Vulkan0 -c

# Run 5-stage Micro-RPC Trace, MoE Expert/Layer/Barrier Profiler, Layer Placement, Threadpool, Round-2 A/B & Regression Suite
python3 /path/to/allm/bench/allm_profiler.py --mode trace --out /tmp/allm_trace.json
python3 /path/to/allm/bench/allm_profiler.py --mode placement --out /tmp/allm_placement.json
python3 /path/to/allm/bench/allm_profiler.py --mode threadpool --out /tmp/allm_threadpool.json
python3 /path/to/allm/bench/allm_profiler.py --mode round2-ab --out /tmp/allm_round2_ab.json
python3 /path/to/allm/bench/allm_profiler.py --mode regression --max-tokens 512 --out /tmp/allm_regression.json

# Optional: Requantize Qwen4-35B UD-Q4_K_XL (Q5_K/Q6_K/Q8_0, 5.19 BPW) -> pure KleidiAI Q4_0 (4.51 BPW, 13.36 tok/s)
LD_LIBRARY_PATH=~/llama-rpc/host ~/llama-rpc/host/llama-quantize \
  --allow-requantize --output-tensor-type q4_0 \
  ~/llama-rpc/models/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf \
  ~/llama-rpc/models/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-Q4_0.gguf Q4_0 "$(nproc)"

# Benchmark host vs RPC directly
LD_LIBRARY_PATH=~/llama-rpc/host ~/llama-rpc/host/llama-bench \
  -m ~/llama-rpc/models/qwen4-35b-tw-dpo-v2.gguf \
  --rpc <PHONE1_IP>:50052,<PHONE2_IP>:50052,<PHONE3_IP>:50052 \
  -ngl 99 -fa 1 -p 64 -n 32 -r 1
```
