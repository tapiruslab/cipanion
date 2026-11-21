# Cipanion Minimal Multi-Stage Container Image (~5 MiB static runtime)
# Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
#
# Build:
#   docker build -t tapiruslab/cipanion:latest .
# Run (mount your local GGUF models folder):
#   docker run --rm -p 11434:11434 -v /path/to/models:/models:ro \
#     tapiruslab/cipanion:latest serve /models/model.gguf --host 0.0.0.0 --port 11434 --profile hpc

FROM rust:1.85-alpine AS builder
WORKDIR /src

RUN apk add --no-cache musl-dev

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN CARGO_INCREMENTAL=0 cargo build --release --locked --target x86_64-unknown-linux-musl -p cipanion-cli \
    && strip /src/target/x86_64-unknown-linux-musl/release/cipanion

FROM scratch AS runtime
LABEL org.opencontainers.image.title="Cipanion" \
      org.opencontainers.image.description="Zero-dependency pure-Rust LLM inference engine with 3-tier NVMe streaming, OpenAI SSE API, Prometheus metrics, and embedded Studio Web UI." \
      org.opencontainers.image.authors="Ahmad Faiz <faiz@tapirusdb.com>" \
      org.opencontainers.image.url="https://tapirusdb.com/cipanion" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY --from=builder /src/target/x86_64-unknown-linux-musl/release/cipanion /cipanion

EXPOSE 11434
ENTRYPOINT ["/cipanion"]
CMD ["hw"]
