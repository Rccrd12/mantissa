#!/bin/bash
# Makes a rented Linux machine the GPU runner that .github/workflows/gpu-run.yml and gpu-ab.yml wait for.  On it, as root:
#
#     curl -fsSL https://raw.githubusercontent.com/Rccrd12/mantissa/main/.github/gpu-runner.sh | bash -s TOKEN
#
# TOKEN: from the repository's Settings > Actions > Runners > New self-hosted runner, the word after --token.  It works for
# one hour and only registers a runner.  The runner goes on in the background once the terminal is closed, and starts again
# with the machine (Vast.ai's /root/onstart.sh).  If it is off, the same line without TOKEN starts it.  Destroy the machine
# when the work is done, then take the runner off the same page.
set -euo pipefail
main() {                     # (read whole before it runs: piped into bash, a command that reads its input would eat the rest)
TOKEN=${1:-}
URL=https://github.com/Rccrd12/mantissa
DIR=$HOME/actions-runner
fail() { echo; echo "NOT CONNECTED: $*"; exit 1; }
[ -n "$TOKEN" ] || [ -f "$DIR/.runner" ] || fail "it needs the token from Settings > Actions > Runners > New self-hosted runner"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1) || true
[ -n "$GPU" ] || fail "nvidia-smi finds no NVIDIA GPU here"
RAM=$(awk '/^MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
CAP=$(cat /sys/fs/cgroup/memory.max 2> /dev/null || echo max)      # (a container's share of the machine's RAM)
if [[ $CAP =~ ^[0-9]+$ ]] && [ $((CAP >> 30)) -lt "$RAM" ]; then RAM=$((CAP >> 30)); fi
DISK=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
echo "$GPU, $RAM GB of RAM, $DISK GB free"
[ "$RAM" -ge 30 ] || echo "WARNING: 32 GB of RAM are needed, the larger models will not fit"
[ "$DISK" -ge 120 ] || echo "WARNING: 150 GB of disk are needed, the models and the builds will not fit"

export DEBIAN_FRONTEND=noninteractive RUNNER_ALLOW_RUNASROOT=1
if [ "$(id -u)" = 0 ]; then
  echo "What it needs ..."
  timeout 300 bash -c 'apt-get update -qq && apt-get install -y -qq curl git tar ca-certificates' > /tmp/gpu-runner-apt.log 2>&1 || fail "apt-get, see /tmp/gpu-runner-apt.log"
fi
mkdir -p "$DIR"
cd "$DIR"
if [ ! -f .unpacked ]; then
  V=$(curl -fsSIL -m 60 --retry 3 -o /dev/null -w '%{url_effective}' https://github.com/actions/runner/releases/latest | sed 's#.*/v##')
  [[ $V =~ ^[0-9.]+$ ]] || fail "GitHub did not say which runner is the latest"
  echo "GitHub's runner $V, about 200 MB:"
  # (a download under 100 KB/s for 20 s is started again)
  curl -fL --progress-bar --connect-timeout 20 --speed-limit 100000 --speed-time 20 --retry 5 --retry-all-errors -o runner.tar.gz \
    "https://github.com/actions/runner/releases/download/v$V/actions-runner-linux-x64-$V.tar.gz" || fail "the runner did not download"
  tar xzf runner.tar.gz || fail "the runner's archive is broken"
  rm runner.tar.gz
  touch .unpacked
fi
if [ ! -f .runner ] && [ "$(id -u)" = 0 ]; then
  echo "Its libraries ..."
  timeout 300 ./bin/installdependencies.sh > /tmp/gpu-runner-deps.log 2>&1 ||
    { tail -5 /tmp/gpu-runner-deps.log; echo "WARNING: its libraries did not install, trying without"; }
fi
NAME=$(echo "$GPU" | sed 's/NVIDIA //; s/GeForce //' | tr -c 'A-Za-z0-9\n' '-')-$(hostname | cut -c1-12)
[ -f .runner ] || ./config.sh --unattended --replace --url "$URL" --token "$TOKEN" --name "$NAME" --labels gpu ||
  fail "GitHub refused the token: it lasts an hour, take a new one from the same page"
if [ "$(id -u)" = 0 ] && { [ -n "${CONTAINER_ID:-}" ] || [ -f /root/onstart.sh ]; }; then      # (Vast.ai: what it runs each time the machine starts)
  [ -f /root/onstart.sh ] || printf '#!/bin/bash\n' > /root/onstart.sh
  grep -q "mantissa runner" /root/onstart.sh || cat >> /root/onstart.sh <<EOF

# mantissa runner (.github/gpu-runner.sh)
pgrep -f "$DIR/bin/Runner.Listener" > /dev/null || ( cd "$DIR" && export HOME="$HOME" RUNNER_ALLOW_RUNASROOT=1 && setsid nohup ./run.sh > runner.log 2>&1 < /dev/null & )
EOF
  chmod +x /root/onstart.sh
fi
if [ -z "$TOKEN" ] && ! pgrep -f "$DIR/bin/Runner.Worker" > /dev/null; then      # (asked to start it again: one that hangs goes)
  pkill -f "$DIR/bin/Runner.Listener" && sleep 5 || true
fi
if ! pgrep -f "$DIR/bin/Runner.Listener" > /dev/null; then
  rm -f runner.log
  setsid nohup ./run.sh > runner.log 2>&1 < /dev/null &
fi
for _ in $(seq 30); do
  if grep -q "Listening for Jobs" runner.log 2> /dev/null; then
    echo
    echo "CONNECTED: $NAME. You can close this page."
    exit 0
  fi
  sleep 2
done
tail -5 runner.log
fail "the runner did not start, its last lines are above"
}
main "$@" < /dev/null
