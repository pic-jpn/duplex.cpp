#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mock_engine_config {
    int32_t support_audio;
    int32_t support_audio_stream;
    int32_t support_vision;
    int32_t n_swa;
    int32_t sample_rate;
    int32_t n_vocab;
    int32_t n_embd;
    int32_t image_mrope_tokens;    /* total KV slots consumed by one image (>= image_mrope_positions) */
    int32_t image_mrope_positions; /* temporal positions advanced by one image */
    int32_t image_non_causal;
    int32_t audio_batch_non_causal;
    int32_t stream_aud_beg_token;  /* token id emitted for "<|audio>" when parse_special=true */
} mock_engine_config;

void mock_engine_reset(void);
mock_engine_config mock_engine_default_config(void);
void mock_engine_set_config(const mock_engine_config * cfg);

/* Fault injection controls (-1 = disabled, 0 = fail immediately on next call, N > 0 = fail after N succeeding calls) */
void mock_engine_fail_decode_after(int32_t succeeding_calls);
void mock_engine_fail_seq_rm_next(int32_t fail);
void mock_engine_fail_eval_chunks_next(int32_t fail);
void mock_engine_fail_audio_stream_step_next(int32_t fail);

/* Global log callback mutation counters */
int32_t mock_engine_get_llama_log_set_count(void);
int32_t mock_engine_get_mtmd_log_set_count(void);
void mock_engine_reset_log_set_counts(void);

/* Direct KV state observation (for verifying duplex.cpp invariants) */
int32_t mock_engine_get_seq_cell_count(int32_t seq_id);
int32_t mock_engine_get_seq_cell_value(int32_t seq_id, int32_t pos);
int32_t mock_engine_seq_is_contiguous(int32_t seq_id);
int32_t mock_engine_get_seq_pos_min(int32_t seq_id);
int32_t mock_engine_get_seq_pos_max(int32_t seq_id);
int32_t mock_engine_get_total_occupied_cells(void);
int32_t mock_engine_get_decode_call_count(void);
int32_t mock_engine_get_seq_rm_call_count(void);
void mock_engine_reset_call_counters(void);
int32_t mock_engine_get_active_context_count(void);
int32_t mock_engine_get_active_sampler_count(void);
int32_t mock_engine_get_active_audio_stream_count(void);

#ifdef __cplusplus
}
#endif
