#!/usr/bin/env sh
# Cipanion Cross-Platform Installer (Linux x86_64/aarch64 & macOS arm64/x86_64)
# Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
# Usage: curl -fsSL https://tapirusdb.com/cipanion/install.sh | sh

set -eu

REPO="${CIPANION_REPO:-tapiruslab/cipanion}"
VERSION="${CIPANION_VERSION:-latest}"
INSTALL_DIR="${CIPANION_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE="${CIPANION_FROM_SOURCE:-0}"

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

build_from_source() {
  if ! command -v git >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
    echo "No prebuilt archive found for ${TARGET} yet, and git/cargo are not installed." >&2
    echo "Install Rust (https://rustup.rs) then re-run this installer, or build manually:" >&2
    echo "  git clone https://github.com/${REPO}.git && cd cipanion && cargo build --release --locked -p cipanion-cli" >&2
    exit 1
  fi
  echo "Building Cipanion CLI from source (${REPO})..."
  git clone --depth 1 "https://github.com/${REPO}.git" "${TMP_DIR}/src"
  (
    cd "${TMP_DIR}/src"
    CARGO_INCREMENTAL=0 cargo build --release --locked -p cipanion-cli
  )
  mkdir -p "$INSTALL_DIR"
  install -m 0755 "${TMP_DIR}/src/target/release/cipanion" "${INSTALL_DIR}/cipanion"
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

if [ "$FROM_SOURCE" != "1" ] && curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}" 2>/dev/null; then
  echo "Downloaded Cipanion (${TARGET}) from ${BASE_URL}/${ASSET}"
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
else
  echo "Prebuilt archive for ${TARGET} unavailable on GitHub Releases; falling back to source build..."
  build_from_source
fi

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
echo "  cipanion ui                        # Open Cipanion Studio Web UI & Model Hub"
echo "  cipanion launch claude             # Connect Claude Code to local Cipanion"
echo "  cipanion launch codex              # Connect Codex CLI to local Cipanion"
echo "  cipanion launch opencode           # Connect OpenCode to local Cipanion"
