#!/usr/bin/env sh
# Cipanion Cross-Platform Installer (Linux x86_64/aarch64 & macOS arm64/x86_64)
# Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
# Usage: curl -fsSL https://raw.githubusercontent.com/tapiruslab/cipanion/main/packaging/install.sh | sh

set -eu

REPO="${CIPANION_REPO:-tapiruslab/cipanion}"
VERSION="${CIPANION_VERSION:-latest}"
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
    *)
      echo "Unsupported OS: $OS (on Windows, use the Inno Setup .exe installer)" >&2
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

TARGET="$(detect_target)"
ASSET="cipanion-${TARGET}.tar.gz"

if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading Cipanion (${TARGET}) from ${BASE_URL}/${ASSET} ..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"

if curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null; then
  EXPECTED="$(grep " ${ASSET}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print $1}' | head -n 1 || true)"
  if [ -n "$EXPECTED" ]; then
    verify_sha256 "${TMP_DIR}/${ASSET}" "$EXPECTED"
    echo "SHA-256 checksum verified."
  fi
fi

mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${ASSET}" -C "$TMP_DIR"
install -m 0755 "${TMP_DIR}/cipanion" "${INSTALL_DIR}/cipanion"

echo ""
echo "Cipanion installed to ${INSTALL_DIR}/cipanion"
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
echo "  cipanion ui /path/to/model.gguf --profile eco     # Low-RAM PC (4-8 GB)"
echo "  cipanion serve /path/to/model.gguf --profile hpc  # Workstation / Server"
