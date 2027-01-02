#!/usr/bin/env bash
# Host kernel, TCP/RNDIS, CPU governor & xHCI IRQ tuning for Android USB RNDIS LLM clusters.
# Run with sudo on the Linux coordinator host:
#   sudo ./scripts/tune-host.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Usage: sudo $0" >&2
  exit 1
fi

echo "[tune-host] 1/4 Installing /etc/systemd/network/50-android-rndis.network (QuickAck + route/DNS isolation)..."
rm -f /etc/systemd/network/10-android-rndis.network
cat << 'EOF' > /etc/systemd/network/50-android-rndis.network
[Match]
Driver=rndis_host cdc_ether cdc_ncm

[Link]
RequiredForOnline=no

[Network]
DHCP=ipv4
IPv6AcceptRA=no
LinkLocalAddressing=no

[DHCPv4]
ClientIdentifier=mac
UseDNS=false
UseDomains=false
UseRoutes=false
UseGateway=false
RouteMetric=2048
QuickAck=true
InitialCongestionWindow=64
InitialAdvertisedReceiveWindow=64
EOF

echo "[tune-host] 2/4 Enabling TCP BBR + fq qdisc modules & /etc/sysctl.d/99-allm-rpc.conf..."
cat << 'EOF' > /etc/modules-load.d/allm-rpc.conf
tcp_bbr
sch_fq
EOF
modprobe tcp_bbr 2>/dev/null || true
modprobe sch_fq 2>/dev/null || true

CONG_LINE=""
if sysctl -n net.ipv4.tcp_available_congestion_control 2>/dev/null | grep -qw bbr; then
  CONG_LINE=$'net.core.default_qdisc = fq\nnet.ipv4.tcp_congestion_control = bbr'
fi

cat << EOF > /etc/sysctl.d/99-allm-rpc.conf
# Keep full TCP congestion window across idle periods between LLM turns & flush SSE/RPC tokens immediately
net.ipv4.tcp_slow_start_after_idle = 0
net.ipv4.tcp_autocorking = 0
net.ipv4.tcp_thin_linear_timeouts = 1
${CONG_LINE}

# Short socket busy-polling (50 us) to trim USB RNDIS RPC round-trip wakeup latency
net.core.busy_poll = 50
net.core.busy_read = 50

# Match 32 MiB socket buffers for multi-megabyte tensor / KV transfers
net.core.rmem_max = 33554432
net.core.wmem_max = 33554432
net.ipv4.tcp_rmem = 4096 262144 33554432
net.ipv4.tcp_wmem = 4096 262144 33554432
net.core.netdev_max_backlog = 16384

# Avoid swapping out llama-server coordinator pages & remove TTY autogroup penalty
vm.swappiness = 1
kernel.sched_autogroup_enabled = 0
EOF
sysctl --system >/dev/null

echo "[tune-host] 3/4 Setting CPU governor/EPP to performance & disabling runtime USB autosuspend..."
for g in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
  [ -w "$g" ] && echo performance > "$g" 2>/dev/null || true
done
for e in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/energy_performance_preference; do
  [ -w "$e" ] && echo performance > "$e" 2>/dev/null || true
done
if [ -w /sys/module/usbcore/parameters/autosuspend ]; then
  echo -1 > /sys/module/usbcore/parameters/autosuspend 2>/dev/null || true
fi
if [ -w /sys/module/usbcore/parameters/usbfs_memory_mb ]; then
  echo 256 > /sys/module/usbcore/parameters/usbfs_memory_mb 2>/dev/null || true
fi

echo "[tune-host] 4/4 Spreading xHCI USB host controller MSI IRQs across distinct CPU cores..."
ncpu=$(nproc)
idx=1
for irq in $(awk '/xhci_hcd/ {gsub(":", "", $1); print $1}' /proc/interrupts); do
  cpu=$((idx % ncpu))
  idx=$((idx + 1))
  if [ -w "/proc/irq/$irq/smp_affinity_list" ]; then
    echo "$cpu" > "/proc/irq/$irq/smp_affinity_list" 2>/dev/null || true
  fi
done

systemctl restart systemd-networkd systemd-resolved
# Apply quickack 1 immediately to already-mounted USB RNDIS subnet routes
while read -r subnet _ dev rest; do
  ip route change "$subnet" dev "$dev" $rest quickack 1 initcwnd 64 initrwnd 64 2>/dev/null || true
done < <(ip route show | awk '/ dev (enx|usb)/ && $1 ~ /\/24$/ {print}')

echo "[tune-host] Done. Active settings:"
sysctl net.ipv4.tcp_congestion_control net.core.default_qdisc net.ipv4.tcp_slow_start_after_idle net.core.busy_poll vm.swappiness
