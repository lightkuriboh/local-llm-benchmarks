#!/usr/bin/env bash
# Installs a user-level systemd timer + oneshot service to launch the offline
# RTX 3090 benchmark suite automatically at a specified local calendar time
# (default: tomorrow 07:30:00) without requiring internet connectivity.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${1:-rtx3090-20261215}"
if [ -n "${2:-}" ]; then
  ON_CALENDAR="$2"
else
  NOW_HHMM="$(date '+%H%M')"
  if [ "$NOW_HHMM" -lt 730 ]; then
    ON_CALENDAR="$(date '+%Y-%m-%d 07:30:00')"
  else
    ON_CALENDAR="$(date -d 'tomorrow 07:30:00' '+%Y-%m-%d 07:30:00')"
  fi
fi
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
SERVICE_NAME="llm-bench-rtx3090.service"
TIMER_NAME="llm-bench-rtx3090.timer"

mkdir -p "$UNIT_DIR"

# Capture current PATH (including node/nvm, ~/.llama.cpp/bin, cargo, etc.)
EFFECTIVE_PATH="$PATH"
if [ -d "$HOME/.llama.cpp/bin" ] && [[ ":$EFFECTIVE_PATH:" != *":$HOME/.llama.cpp/bin:"* ]]; then
  EFFECTIVE_PATH="$HOME/.llama.cpp/bin:$EFFECTIVE_PATH"
fi

cat > "$UNIT_DIR/$SERVICE_NAME" <<EOF
[Unit]
Description=Offline Single-GPU (RTX 3090) Local LLM Benchmark Suite ($RUN_ID)
After=default.target

[Service]
Type=oneshot
WorkingDirectory=$REPO_ROOT
Environment="PATH=$EFFECTIVE_PATH"
Environment="NO_PROXY=127.0.0.1,localhost"
Environment="OPENCODE_DISABLE_AUTOCOMPACT=1"
Environment="OPENCODE_DISABLE_AUTOUPDATE=1"
Environment="OPENCODE_DISABLE_MODELS_FETCH=1"
Environment="OPENCODE_DISABLE_LSP_DOWNLOAD=1"
Environment="OPENCODE_DISABLE_DEFAULT_PLUGINS=1"
Environment="OPENCODE_DISABLE_SHARE=1"
Environment="OPENCODE_DISABLE_CLAUDE_CODE=1"
Environment="OPENCODE_DISABLE_EXTERNAL_SKILLS=1"
Environment="HF_HUB_OFFLINE=1"
Environment="TRANSFORMERS_OFFLINE=1"
ExecStart=/usr/bin/env python3 $REPO_ROOT/scripts/run_offline_rtx3090_suite.py --run-id $RUN_ID
TimeoutStartSec=0
StandardOutput=journal
StandardError=journal
EOF

cat > "$UNIT_DIR/$TIMER_NAME" <<EOF
[Unit]
Description=Scheduled Launch for Offline RTX 3090 Local LLM Benchmark Suite ($RUN_ID)

[Timer]
OnCalendar=$ON_CALENDAR
AccuracySec=15s
Persistent=false
Unit=$SERVICE_NAME

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now "$TIMER_NAME"

echo "Installed and armed offline systemd user timer:"
echo "  Run ID:     $RUN_ID"
echo "  Trigger:    $ON_CALENDAR"
echo "  Service:    $UNIT_DIR/$SERVICE_NAME"
echo "  Timer:      $UNIT_DIR/$TIMER_NAME"
echo ""
systemctl --user list-timers "$TIMER_NAME" --no-pager
echo ""
echo "Useful commands:"
echo "  Start right now (skip waiting):  systemctl --user start $SERVICE_NAME"
echo "  Follow live offline progress:    tail -f $REPO_ROOT/benchmark-outputs/LATEST/master.log"
echo "  Resume manually after any stop:  python3 $REPO_ROOT/scripts/run_offline_rtx3090_suite.py --run-id $RUN_ID"
echo "  Disable/cancel scheduled timer:  systemctl --user disable --now $TIMER_NAME"
