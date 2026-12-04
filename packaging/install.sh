#!/usr/bin/env sh
# Cipanion Cross-Platform Installer (Linux x86_64/aarch64 & macOS arm64/x86_64)
# Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
# Usage: curl -fsSL https://tapirusdb.com/cipanion/install.sh | sh

set -eu

VERSION="${CIPANION_VERSION:-0.3.10}"
BASE_URL="${CIPANION_BASE_URL:-https://tapirusdb.com/downloads/cipanion/v${VERSION}}"
INSTALL_DIR="${CIPANION_INSTALL_DIR:-$HOME/.local/bin}"

detect_target() {
  OS="$(uname -s)"
  ARCH="$(uname -m)"

  case "$OS" in
    Linux)
      case "$ARCH" in
        x86_64|amd64)   echo "x86_64-unknown-linux-gnu" ;;
        aarch64|arm64)  echo "aarch64-unknown-linux-gnu" ;;
        *) echo "Unsupported Linux architecture: $ARCH" >&2; exit 1 ;;
      esac
      ;;
    Darwin)
      case "$ARCH" in
        arm64|aarch64)  echo "aarch64-apple-darwin" ;;
        x86_64|amd64)   echo "x86_64-apple-darwin" ;;
        *) echo "Unsupported macOS architecture: $ARCH" >&2; exit 1 ;;
      esac
      ;;
    MINGW*|MSYS*|CYGWIN*)
      echo "On Windows, run PowerShell: irm https://tapirusdb.com/cipanion/install.ps1 | iex" >&2
      exit 1
      ;;
    *)
      echo "Unsupported OS: $OS" >&2
      exit 1
      ;;
  esac
}

verify_sha256() {
  FILE="$1"
  EXPECTED="$2"
  if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL="$(sha256sum "$FILE" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    ACTUAL="$(shasum -a 256 "$FILE" | awk '{print $1}')"
  else
    echo "Warning: sha256sum/shasum not found; skipping checksum verification." >&2
    return 0
  fi
  if [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "Checksum mismatch! expected=$EXPECTED actual=$ACTUAL" >&2
    exit 1
  fi
}

register_desktop_integration() {
  OS_NAME="$(uname -s)"
  BIN_PATH="${INSTALL_DIR}/cipanion"

  if [ "${CIPANION_NO_SHORTCUT:-0}" = "1" ]; then
    return 0
  fi

  case "$OS_NAME" in
    Linux)
      APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
      if mkdir -p "$APPS_DIR" 2>/dev/null; then
        cat > "${APPS_DIR}/cipanion-studio.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Cipanion Studio
Comment=Local AI Studio and 3-Tier NVMe Engine
Exec=${BIN_PATH} ui
Terminal=false
Categories=Development;Utility;
EOF
        cat > "${APPS_DIR}/cipanion-handler.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Cipanion Local Engine
Exec=${BIN_PATH} serve --port 11434
Terminal=false
NoDisplay=true
MimeType=x-scheme-handler/cipanion;
EOF
        if command -v xdg-mime >/dev/null 2>&1; then
          xdg-mime default cipanion-handler.desktop x-scheme-handler/cipanion >/dev/null 2>&1 || true
        fi
        if command -v update-desktop-database >/dev/null 2>&1; then
          update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
        fi
        echo "Registered Cipanion Studio launcher & cipanion:// handler in ${APPS_DIR}."
      fi
      ;;
    Darwin)
      APP_DIR="$HOME/Applications/Cipanion.app"
      if mkdir -p "${APP_DIR}/Contents/MacOS" 2>/dev/null; then
        cat > "${APP_DIR}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Cipanion</string>
  <key>CFBundleDisplayName</key>
  <string>Cipanion Studio</string>
  <key>CFBundleIdentifier</key>
  <string>com.tapirusdb.cipanion.launcher</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleExecutable</key>
  <string>cipanion-launcher</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSUIElement</key>
  <true/>
  <key>CFBundleURLTypes</key>
  <array>
    <dict>
      <key>CFBundleURLName</key>
      <string>Cipanion Local Engine Protocol</string>
      <key>CFBundleURLSchemes</key>
      <array>
        <string>cipanion</string>
      </array>
    </dict>
  </array>
</dict>
</plist>
EOF
        cat > "${APP_DIR}/Contents/MacOS/cipanion-launcher" <<EOF
#!/usr/bin/env sh
nohup "${BIN_PATH}" serve --port 11434 >/dev/null 2>&1 &
EOF
        chmod 0755 "${APP_DIR}/Contents/MacOS/cipanion-launcher"
        LSREG="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
        if [ -x "$LSREG" ]; then
          "$LSREG" -f "$APP_DIR" >/dev/null 2>&1 || true
        fi
        echo "Registered Cipanion launcher & cipanion:// handler at ${APP_DIR}."
      fi
      ;;
  esac
}

TARGET="$(detect_target)"
ASSET="cipanion-${TARGET}.tar.gz"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading Cipanion v${VERSION} (${TARGET})..."
curl -fsSL --retry 3 --retry-delay 1 "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"

if [ "${CIPANION_SKIP_VERIFY:-0}" != "1" ]; then
  curl -fsSL --retry 3 --retry-delay 1 "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"
  EXPECTED="$(grep " ${ASSET}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print $1}' | head -n 1 || true)"
  if [ -z "$EXPECTED" ]; then
    echo "Checksum entry for ${ASSET} not found in SHA256SUMS.txt" >&2
    exit 1
  fi
  verify_sha256 "${TMP_DIR}/${ASSET}" "$EXPECTED"
  echo "SHA-256 checksum verified (${EXPECTED})."
fi

WAS_RUNNING=0
if curl -fsS --max-time 1 "http://127.0.0.1:11434/health" >/dev/null 2>&1; then
  WAS_RUNNING=1
  echo "Stopping running Cipanion engine before upgrading..."
  if command -v pkill >/dev/null 2>&1; then
    pkill -f "${INSTALL_DIR}/cipanion" >/dev/null 2>&1 || pkill -x cipanion >/dev/null 2>&1 || true
    sleep 1
  fi
fi

mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${ASSET}" -C "$TMP_DIR"
install -m 0755 "${TMP_DIR}/cipanion" "${INSTALL_DIR}/cipanion"

register_desktop_integration

if [ "$WAS_RUNNING" = "1" ] && [ "${CIPANION_NO_RESTART:-0}" != "1" ]; then
  nohup "${INSTALL_DIR}/cipanion" serve --port 11434 >/dev/null 2>&1 &
  echo "Restarted Cipanion local engine (v${VERSION}) on http://127.0.0.1:11434."
fi

echo ""
echo "Cipanion v${VERSION} installed to ${INSTALL_DIR}/cipanion"
case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "Add this to your shell profile (~/.bashrc or ~/.zshrc):"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
echo ""
echo "Quick start:"
echo "  cipanion hw"
echo "  cipanion ui                        # Open Cipanion Studio Web UI & Model Hub"
echo "  cipanion update                    # Check and install newer Cipanion releases"
echo "  cipanion launch claude             # Connect Claude Code to local Cipanion"
echo "  cipanion launch codex              # Connect Codex CLI to local Cipanion"
echo "  cipanion launch opencode           # Connect OpenCode to local Cipanion"
