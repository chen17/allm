#!/usr/bin/env bash
# Host kernel & systemd-networkd tuning for Android USB RNDIS LLM clusters.
# Run once with sudo on the Linux coordinator host:
#   sudo ./scripts/tune-host.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Usage: sudo $0" >&2
  exit 1
fi

echo "[tune-host] 1/2 Installing /etc/systemd/network/50-android-rndis.network (Driver=rndis_host cdc_ether)..."
rm -f /etc/systemd/network/10-android-rndis.network
cat << 'EOF' > /etc/systemd/network/50-android-rndis.network
[Match]
Driver=rndis_host cdc_ether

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
EOF

echo "[tune-host] 2/2 Installing /etc/sysctl.d/99-allm-rpc.conf (USB RNDIS / TCP low-latency tuning)..."
cat << 'EOF' > /etc/sysctl.d/99-allm-rpc.conf
# Keep full TCP congestion window across idle periods between LLM turns
net.ipv4.tcp_slow_start_after_idle = 0

# Short socket busy-polling (50 us) to trim USB RNDIS RPC round-trip wakeup latency
net.core.busy_poll = 50
net.core.busy_read = 50

# Match 32 MiB socket buffers for multi-megabyte tensor / KV transfers
net.core.rmem_max = 33554432
net.core.wmem_max = 33554432
net.ipv4.tcp_rmem = 4096 262144 33554432
net.ipv4.tcp_wmem = 4096 262144 33554432
net.core.netdev_max_backlog = 16384

# Avoid swapping out llama-server coordinator pages
vm.swappiness = 1
EOF

sysctl --system >/dev/null
systemctl restart systemd-networkd systemd-resolved
echo "[tune-host] Done. Active RPC sysctl values:"
sysctl net.ipv4.tcp_slow_start_after_idle net.core.busy_poll net.core.busy_read net.core.wmem_max vm.swappiness
