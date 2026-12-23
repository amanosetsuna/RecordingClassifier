#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ICON_SRC="$PROJECT_DIR/src/recording_classifier/gui/assets/app_icon.png"
ICON_DST="$HOME/.local/share/icons/hicolor/512x512/apps/recording-classifier.png"
DESKTOP_DST="$HOME/.local/share/applications/recording-classifier.desktop"

if [ ! -f "$ICON_SRC" ]; then
  echo "Icon asset not found: $ICON_SRC" >&2
  exit 1
fi

mkdir -p "$(dirname "$ICON_DST")" "$(dirname "$DESKTOP_DST")"
cp "$ICON_SRC" "$ICON_DST"

cat > "$DESKTOP_DST" <<EOF
[Desktop Entry]
Type=Application
Name=RecordingClassifier
Comment=Local unsupervised clustering tool for audio practice recordings
Exec=$PROJECT_DIR/start-gui.sh
Icon=recording-classifier
Terminal=false
Categories=AudioVideo;Audio;Utility;
StartupWMClass=recording-classifier
EOF

chmod 644 "$DESKTOP_DST"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$HOME/.local/share/applications" >/dev/null 2>&1 || true
fi

echo "Installed icon to: $ICON_DST"
echo "Installed desktop entry to: $DESKTOP_DST"
