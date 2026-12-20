#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(DUPLEX_KV_SHIM_BUILD)
#    define DUPLEX_KV_API __declspec(dllexport)
#  else
#    define DUPLEX_KV_API __declspec(dllimport)
#  endif
#else
#  define DUPLEX_KV_API __attribute__((visibility("default")))
#endif

#define DUPLEX_KV_SHIM_API_VERSION 1

typedef enum duplex_kv_input_mode {
    DUPLEX_KV_INPUT_TEXT_ONLY    = 0,
    DUPLEX_KV_INPUT_AUDIO_BATCH  = 1,
    DUPLEX_KV_INPUT_AUDIO_STREAM = 2
} duplex_kv_input_mode;

typedef struct duplex_kv_handle duplex_kv_handle;

/* ABI version check */
DUPLEX_KV_API int32_t duplex_kv_api_version(void);

/* Lifecycle */
DUPLEX_KV_API duplex_kv_handle * duplex_kv_create(
    const char * model_path,
    const char * mmproj_path,
    const char * backend_dir,
    int32_t n_ctx,
    int32_t n_seq_max,
    int32_t n_gpu_layers,
    int32_t swa_full,
    int32_t verbose,
    char * err_buf,
    int32_t err_buf_len);

DUPLEX_KV_API void duplex_kv_destroy(duplex_kv_handle * h);

/* Capabilities & GGUF metadata */
DUPLEX_KV_API int32_t duplex_kv_get_input_mode(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_sample_rate(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_supports_audio_stream(duplex_kv_handle * h);
/* Independent of input mode, including TEXT_ONLY with a vision-only mmproj. */
DUPLEX_KV_API int32_t duplex_kv_supports_vision(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_supports_seq_remove(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_supports_partial_rollback(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_supports_state_snapshot(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_n_vocab(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_n_embd(duplex_kv_handle * h);

/* Returns length written (excluding NUL), or negative if missing/error */
DUPLEX_KV_API int32_t duplex_kv_get_meta_str(
    duplex_kv_handle * h,
    const char * key,
    char * out_buf,
    int32_t out_len);

DUPLEX_KV_API int32_t duplex_kv_get_default_media_marker(
    duplex_kv_handle * h,
    char * out_buf,
    int32_t out_len);

/* Tokenization */
DUPLEX_KV_API int32_t duplex_kv_tokenize(
    duplex_kv_handle * h,
    const char * text,
    int32_t text_len,
    int32_t * out_tokens,
    int32_t max_tokens,
    int32_t add_special,
    int32_t parse_special);

DUPLEX_KV_API int32_t duplex_kv_token_to_piece(
    duplex_kv_handle * h,
    int32_t token_id,
    char * out_buf,
    int32_t out_len);

DUPLEX_KV_API int32_t duplex_kv_is_eog(duplex_kv_handle * h, int32_t token_id);

/* KV Cache / Memory & future SSM snapshot extension points */
DUPLEX_KV_API void duplex_kv_memory_clear(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_seq_rm(duplex_kv_handle * h, int32_t seq_id, int32_t p0, int32_t p1);

DUPLEX_KV_API size_t duplex_kv_state_seq_size(duplex_kv_handle * h, int32_t seq_id);
DUPLEX_KV_API size_t duplex_kv_state_seq_save(duplex_kv_handle * h, int32_t seq_id, uint8_t * dst, size_t size);
DUPLEX_KV_API size_t duplex_kv_state_seq_load(duplex_kv_handle * h, int32_t seq_id, const uint8_t * src, size_t size);

/* Decode, Logit Probe & Native Sampling */
DUPLEX_KV_API int32_t duplex_kv_decode_tokens(
    duplex_kv_handle * h,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t start_pos,
    int32_t seq_id,
    int32_t need_last_logit);

DUPLEX_KV_API int32_t duplex_kv_get_logits_subset(
    duplex_kv_handle * h,
    const int32_t * token_ids,
    int32_t n_ids,
    float * out_logits);

DUPLEX_KV_API int32_t duplex_kv_sample_next(
    duplex_kv_handle * h,
    float temperature,
    int32_t top_k,
    uint32_t seed);

/*
 * Append one image at the next free position, outside an active audio/text turn.
 * Supply width * height * 3 bytes of packed RGB24, top row first, no padding.
 * Each dimension must be in [1, 4096]. mtmd supplies the image markers.
 * Returns the next position (no logits), or a negative error:
 *   -1 invalid argument or active turn, -2 vision unavailable, -3 invalid size,
 *   -4 media setup failed, -5 tokenization failed, -6 context/batch limit,
 *   -7 evaluation failed or exception (restore or clear the sequence).
 */
DUPLEX_KV_API int32_t duplex_kv_image_rgb(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t current_pos,
    const uint8_t * rgb,
    int32_t width,
    int32_t height);

/*
 * Unified 2-mode Audio Turn API:
 *   - If mtmd_support_audio_stream() == true:
 *       incremental stateful streaming via mtmd_audio_stream_*
 *   - If mtmd_support_audio_stream() == false:
 *       accumulates PCM per seq_id, rolls back KV to audio_start_pos,
 *       and re-encodes via mtmd_tokenize + mtmd_helper_eval_chunks.
 */
DUPLEX_KV_API int32_t duplex_kv_audio_begin(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t start_pos,
    int32_t step_ms,
    const char * audio_open_prefix);

DUPLEX_KV_API int32_t duplex_kv_audio_push_and_sync(
    duplex_kv_handle * h,
    int32_t seq_id,
    const float * pcm_f32,
    int32_t n_samples,
    int32_t current_pos,
    int32_t * out_n_rows);

DUPLEX_KV_API void duplex_kv_audio_end(duplex_kv_handle * h, int32_t seq_id);

/*
 * Incremental Text Turn API (for TEXT_ONLY mode / Streaming ASR -> Text KV):
 *   - duplex_kv_text_begin: writes text_open_prefix at start_pos and marks body_start_pos
 *   - duplex_kv_text_sync : tokenizes latest partial/final ASR text (parse_special=false),
 *                           computes Longest Common Prefix (LCP) against prior tokens,
 *                           rolls back only the diverged suffix via seq_rm, and decodes
 *                           only the new suffix tokens.
 *   - duplex_kv_text_end  : releases per-seq text tracking state.
 */
DUPLEX_KV_API int32_t duplex_kv_text_begin(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t start_pos,
    const char * text_open_prefix);

DUPLEX_KV_API int32_t duplex_kv_text_sync(
    duplex_kv_handle * h,
    int32_t seq_id,
    const char * utf8_text,
    int32_t text_len,
    int32_t current_pos,
    int32_t * out_n_reused,
    int32_t * out_n_decoded);

DUPLEX_KV_API void duplex_kv_text_end(duplex_kv_handle * h, int32_t seq_id);

#ifdef __cplusplus
}
#endif
