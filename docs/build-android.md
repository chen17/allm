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

### Apply Patches (Qualcomm Adreno 830 Vulkan MMVQ + Server-Side RPC KleidiAI/`I8MM` Repack + Persistent Threadpool & `TCP_QUICKACK`)
```bash
git -C llama.cpp apply /path/to/allm/patches/vulkan-qualcomm-mmvq.patch
git -C llama.cpp apply /path/to/allm/patches/rpc-kleidiai-repack.patch
git -C llama.cpp apply /path/to/allm/patches/rpc-threadpool-quickack.patch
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

# Benchmark host vs RPC directly
LD_LIBRARY_PATH=~/llama-rpc/host ~/llama-rpc/host/llama-bench \
  -m ~/llama-rpc/models/qwen4-35b-tw-dpo-v2.gguf \
  --rpc <PHONE1_IP>:50052,<PHONE2_IP>:50052,<PHONE3_IP>:50052 \
  -ngl 99 -fa 1 -p 64 -n 32 -r 1
```
