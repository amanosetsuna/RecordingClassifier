#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# On Wayland, pip-installed PySide6 often lacks third-party QT_IM_MODULE plugins
# (e.g. fcitx/ibus). Unsetting QT_IM_MODULE lets Qt6 Wayland use native text-input-v3.
if [ -n "${WAYLAND_DISPLAY:-}" ] && [ -n "${QT_IM_MODULE:-}" ] && [ "${QT_IM_MODULE}" != "wayland" ]; then
  PLUGIN_DIR="$SCRIPT_DIR/.venv/lib"/python*/site-packages/PySide6/Qt/plugins/platforminputcontexts
  if ! ls $PLUGIN_DIR/*"${QT_IM_MODULE}"*.so* >/dev/null 2>&1; then
    unset QT_IM_MODULE
  fi
fi

exec "$SCRIPT_DIR/.venv/bin/recording-classifier" gui "$@"
