/*
 * Cipanion Edge & Embedded C99 ABI Header
 * Copyright (c) 2026 Ahmad Faiz <faiz@tapirusdb.com>
 * Licensed under the Apache License, Version 2.0
 */

#ifndef CIPANION_H
#define CIPANION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a loaded Cipanion inference runtime. */
typedef struct CipanionHandle CipanionHandle;

/**
 * Callback invoked for each generated UTF-8 token fragment.
 * Return non-zero to continue generation, or 0 to stop early.
 */
typedef int32_t (*cipanion_token_cb)(
    const char *token_utf8,
    size_t token_len,
    void *user_data
);

/** Returns the static NUL-terminated Cipanion engine version string. */
const char *cipanion_version(void);

/** Returns a thread-local NUL-terminated error string from the last failed call. */
const char *cipanion_last_error(void);

/**
 * Opens a GGUF model on disk.
 * @param model_path UTF-8 path to `.gguf` file.
 * @param profile    Optional profile name ("edge", "eco", "balanced", "hpc"); NULL defaults to "edge".
 * @param ctx_len    Optional context window override; 0 uses the profile default.
 * @param use_gpu    Non-zero to enable CUDA/Vulkan GPU offload when present; 0 for CPU-only.
 * @return Live handle on success, or NULL on error (inspect `cipanion_last_error()`).
 */
CipanionHandle *cipanion_open(
    const char *model_path,
    const char *profile,
    uint32_t ctx_len,
    int32_t use_gpu
);

/** Frees a handle returned by `cipanion_open`. Safe to pass NULL. */
void cipanion_free(CipanionHandle *handle);

/** Cooperatively cancels an active `cipanion_generate_stream` call from another thread. */
void cipanion_cancel(const CipanionHandle *handle);

/**
 * Generates up to `max_tokens` tokens from `prompt`, streaming each piece to `callback`.
 * Pass `temperature <= 0.0f` for deterministic greedy decoding.
 * @return Generated token count (>= 0) on success, or -1 on error.
 */
int32_t cipanion_generate_stream(
    CipanionHandle *handle,
    const char *prompt,
    uint32_t max_tokens,
    float temperature,
    cipanion_token_cb callback,
    void *user_data
);

/**
 * Computes an L2-normalized embedding vector into `out_buf`.
 * @return Number of floats written (>= 0) on success, or -1 on error.
 */
int32_t cipanion_embed(
    CipanionHandle *handle,
    const char *text,
    float *out_buf,
    size_t max_dims
);

#ifdef __cplusplus
}
#endif

#endif /* CIPANION_H */
