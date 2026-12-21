#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(DUPLEX_KV_SHIM_STATIC)
#    define DUPLEX_KV_API
#  elif defined(DUPLEX_KV_SHIM_BUILD)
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

/*
 * Unified error codes reported via duplex_kv_get_last_error().
 * Existing function return conventions (ABI v1) are preserved for backwards
 * compatibility; callers can inspect duplex_kv_get_last_error() and
 * duplex_kv_get_last_error_message() after any API call (including void and
 * size_t functions).
 */
typedef enum duplex_kv_error {
    DUPLEX_KV_OK                  = 0,
    DUPLEX_KV_ERR_INVALID_ARG     = -1,
    DUPLEX_KV_ERR_INVALID_STATE   = -2,
    DUPLEX_KV_ERR_UNSUPPORTED     = -3,
    DUPLEX_KV_ERR_NO_LOGITS       = -4,
    DUPLEX_KV_ERR_KV_CAPACITY     = -5,
    DUPLEX_KV_ERR_ROLLBACK_FAILED = -6,
    DUPLEX_KV_ERR_DECODE_FAILED   = -7,
    DUPLEX_KV_ERR_MEDIA_FAILED    = -8,
    DUPLEX_KV_ERR_TOKENIZE_FAILED = -9,
    DUPLEX_KV_ERR_INTERNAL        = -10
} duplex_kv_error;

/*
 * Per-sequence turn state model (query via duplex_kv_get_seq_state):
 *   - DUPLEX_KV_SEQ_IDLE:
 *       Allows decode_tokens, image_rgb, audio_begin (-> AUDIO_ACTIVE),
 *       text_begin (-> TEXT_ACTIVE), seq_rm, state_seq_save/load.
 *   - DUPLEX_KV_SEQ_AUDIO_ACTIVE:
 *       Allows audio_push_and_sync, audio_flush, audio_end (-> IDLE),
 *       decode_tokens (e.g. probe), seq_rm, audio_begin (restarts audio turn).
 *       Rejects text_begin and image_rgb with DUPLEX_KV_ERR_INVALID_STATE.
 *       Note: after audio_flush(..., end_stream=1, ...), further audio_push_and_sync
 *       or audio_flush calls are rejected with DUPLEX_KV_ERR_INVALID_STATE until
 *       audio_end or audio_begin is called.
 *   - DUPLEX_KV_SEQ_TEXT_ACTIVE:
 *       Allows text_sync, text_end (-> IDLE), decode_tokens (e.g. probe),
 *       seq_rm, text_begin (restarts text turn).
 *       Rejects audio_begin and image_rgb with DUPLEX_KV_ERR_INVALID_STATE.
 *   - memory_clear / state_seq_load (on success) / seq_rm removing the turn prefix
 *     automatically return the affected sequence(s) to DUPLEX_KV_SEQ_IDLE.
 */
typedef enum duplex_kv_seq_state {
    DUPLEX_KV_SEQ_INVALID      = -1,
    DUPLEX_KV_SEQ_IDLE         = 0,
    DUPLEX_KV_SEQ_AUDIO_ACTIVE = 1,
    DUPLEX_KV_SEQ_TEXT_ACTIVE  = 2
} duplex_kv_seq_state;

/*
 * Thread-safety:
 *   A single duplex_kv_handle is NOT thread-safe for concurrent calls; callers
 *   must serialize operations on the same handle with an external mutex/lock.
 */
typedef struct duplex_kv_handle duplex_kv_handle;

typedef struct duplex_kv_create_params {
    const char * model_path;
    const char * mmproj_path;
    const char * backend_dir;
    int32_t n_ctx;               /* <= 0 defaults to 6144 */
    int32_t n_batch;             /* <= 0 defaults to min(n_ctx, 1024) */
    int32_t n_ubatch;            /* <= 0 defaults to n_batch (with mmproj) or min(512, n_batch) */
    int32_t n_seq_max;           /* <= 0 defaults to 2 */
    int32_t n_gpu_layers;
    int32_t swa_full;            /* non-zero required on SWA models for arbitrary KV rollback */
    int32_t kv_unified;          /* non-zero shares one n_ctx KV pool across all sequences */
    int32_t image_max_tokens;    /* <= 0 uses model default */
    int32_t max_audio_batch_sec; /* <= 0 defaults to 60s cap for AUDIO_BATCH pcm accumulation */
    int32_t verbose;             /* Kept for ABI compatibility; does NOT mutate global log callbacks. Use duplex_kv_set_global_log_enabled() explicitly. */
} duplex_kv_create_params;

/* ABI version check */
DUPLEX_KV_API int32_t duplex_kv_api_version(void);

/*
 * Explicit process-wide llama.cpp / mtmd log control.
 * Unlike earlier versions, duplex_kv_create_ex() never mutates global log
 * callbacks automatically so multiple handles or co-resident llama.cpp users
 * in the same process are unaffected. Call this explicitly during process
 * initialization if you wish to silence (0) or restore default (non-zero) logs.
 */
DUPLEX_KV_API void duplex_kv_set_global_log_enabled(int32_t enabled);

/* Unified per-handle error inspection (safe to call after any API, including void functions) */
DUPLEX_KV_API int32_t duplex_kv_get_last_error(duplex_kv_handle * h);
DUPLEX_KV_API const char * duplex_kv_get_last_error_message(duplex_kv_handle * h);
DUPLEX_KV_API void duplex_kv_clear_last_error(duplex_kv_handle * h);

/* Lifecycle */
DUPLEX_KV_API duplex_kv_create_params duplex_kv_create_params_default(void);

DUPLEX_KV_API duplex_kv_handle * duplex_kv_create_ex(
    const duplex_kv_create_params * params,
    char * err_buf,
    int32_t err_buf_len);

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
DUPLEX_KV_API int32_t duplex_kv_get_n_ctx(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_n_ctx_seq(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_n_batch(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_n_ubatch(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_n_seq_max(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_get_kv_unified(duplex_kv_handle * h);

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

/*
 * Converts one token ID to its raw UTF-8 byte piece.
 * NOTE: out_buf is NOT NUL-terminated. Returns the number of bytes written,
 * or negative (-required_bytes) if out_len is too small or arguments are invalid.
 */
DUPLEX_KV_API int32_t duplex_kv_token_to_piece(
    duplex_kv_handle * h,
    int32_t token_id,
    char * out_buf,
    int32_t out_len);

DUPLEX_KV_API int32_t duplex_kv_is_eog(duplex_kv_handle * h, int32_t token_id);

/* KV Cache / Memory & future SSM snapshot extension points */
DUPLEX_KV_API void duplex_kv_memory_clear(duplex_kv_handle * h);
DUPLEX_KV_API int32_t duplex_kv_seq_rm(duplex_kv_handle * h, int32_t seq_id, int32_t p0, int32_t p1);
DUPLEX_KV_API int32_t duplex_kv_get_seq_pos_min(duplex_kv_handle * h, int32_t seq_id);
DUPLEX_KV_API int32_t duplex_kv_get_seq_pos_max(duplex_kv_handle * h, int32_t seq_id);
/*
 * Returns the next free position for seq_id (0 if empty, else pos_max + 1),
 * or -1 on invalid handle/seq_id.
 */
DUPLEX_KV_API int32_t duplex_kv_get_seq_next_pos(duplex_kv_handle * h, int32_t seq_id);
/*
 * Returns the current turn state of seq_id (duplex_kv_seq_state):
 * DUPLEX_KV_SEQ_IDLE (0), DUPLEX_KV_SEQ_AUDIO_ACTIVE (1),
 * DUPLEX_KV_SEQ_TEXT_ACTIVE (2), or DUPLEX_KV_SEQ_INVALID (-1).
 */
DUPLEX_KV_API int32_t duplex_kv_get_seq_state(duplex_kv_handle * h, int32_t seq_id);
/*
 * Returns estimated remaining KV slots for seq_id at current_pos, accounting for
 * M-RoPE extra slots (where n_tokens > n_pos) and kv_unified shared-pool occupancy.
 * Returns negative on invalid arguments.
 */
DUPLEX_KV_API int32_t duplex_kv_get_seq_remaining(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t current_pos);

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

/*
 * Sample next token from the last computed logit row (uses default seq_id = 0 sampler).
 * Returns sampled token ID (>= 0), or negative on error (-1 invalid handle, -2 no logits available).
 */
DUPLEX_KV_API int32_t duplex_kv_sample_next(
    duplex_kv_handle * h,
    float temperature,
    int32_t top_k,
    uint32_t seed);

/*
 * Per-sequence sampling with independent RNG/sampler state per seq_id.
 * Verifies that the latest computed logit row belongs to seq_id; returns -2
 * (DUPLEX_KV_ERR_NO_LOGITS) if no logits are available or if the last decode
 * with logits belonged to another sequence.
 */
DUPLEX_KV_API int32_t duplex_kv_sample_next_seq(
    duplex_kv_handle * h,
    int32_t seq_id,
    float temperature,
    int32_t top_k,
    uint32_t seed);

/*
 * Sample next token with additive logit biases (uses default seq_id = 0 sampler).
 * bias_values[i] is added directly to logits[bias_token_ids[i]] before top-k / temperature sampling.
 */
DUPLEX_KV_API int32_t duplex_kv_sample_next_biased(
    duplex_kv_handle * h,
    float temperature,
    int32_t top_k,
    uint32_t seed,
    const int32_t * bias_token_ids,
    const float * bias_values,
    int32_t n_biases);

/*
 * Per-sequence biased sampling with independent RNG/sampler state per seq_id.
 */
DUPLEX_KV_API int32_t duplex_kv_sample_next_biased_seq(
    duplex_kv_handle * h,
    int32_t seq_id,
    float temperature,
    int32_t top_k,
    uint32_t seed,
    const int32_t * bias_token_ids,
    const float * bias_values,
    int32_t n_biases);

/*
 * Reset/free sampler state for seq_id (or all sequences if seq_id < 0).
 * Returns 0 on success, or negative on invalid handle/seq_id.
 */
DUPLEX_KV_API int32_t duplex_kv_sampler_reset(duplex_kv_handle * h, int32_t seq_id);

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
 *       incremental stateful streaming via mtmd_audio_stream_*.
 *       Note: mtmd_audio_stream emits the model's audio-begin marker automatically
 *       on the first emitted step; if audio_open_prefix already ends with that marker,
 *       duplex_kv_audio_begin deduplicates it automatically.
 *   - If mtmd_support_audio_stream() == false:
 *       accumulates PCM per seq_id (up to max_audio_batch_sec), validates remaining
 *       KV/batch budget, rolls back KV to audio_start_pos, and re-encodes via
 *       mtmd_tokenize + mtmd_helper_eval_chunks.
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

/*
 * Flush any buffered trailing audio (< step_ms) into KV.
 *   - AUDIO_STREAM: calls mtmd_audio_stream_flush(stream, end_stream != 0) and steps/decodes
 *     pending rows (end_stream=0 keeps stream open without audio-end marker; end_stream=1 pads
 *     final frames, emits audio-end marker, and closes the stream).
 *   - AUDIO_BATCH : forces re-encode if unencoded trailing PCM samples remain.
 */
DUPLEX_KV_API int32_t duplex_kv_audio_flush(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t end_stream,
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
