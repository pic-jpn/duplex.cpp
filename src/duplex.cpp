#define DUPLEX_KV_SHIM_BUILD
#include "duplex.h"

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void set_err(char * err_buf, int32_t err_buf_len, const std::string & msg) {
    if (!err_buf || err_buf_len <= 0) {
        return;
    }
    const size_t n = std::min<size_t>(msg.size(), static_cast<size_t>(err_buf_len - 1));
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

void noop_log_cb(enum ggml_log_level /*level*/, const char * /*text*/, void * /*user_data*/) {
}

struct AudioSeqState {
    bool active = false;
    int32_t start_pos = 0;
    int32_t step_ms = 400;
    std::string open_prefix;

    // Mode 1: stateful streaming audio encoder (e.g. Gemma 4)
    mtmd_audio_stream * stream = nullptr;

    // Mode 2: re-encode fallback for non-causal audio encoders (e.g. Qwen-Omni, Ultravox)
    std::vector<float> pcm_accum;
    size_t last_encoded_samples = 0;
};

struct TextSeqState {
    bool active = false;
    int32_t start_pos = 0;
    int32_t body_start_pos = 0;
    std::vector<int32_t> tokens;
};

} // namespace

struct duplex_kv_handle {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_context * ctx = nullptr;
    llama_memory_t mem = nullptr;
    mtmd_context * mctx = nullptr;

    int32_t input_mode = DUPLEX_KV_INPUT_TEXT_ONLY;
    int32_t sample_rate = 16000;
    bool support_stream = false;
    bool support_seq_remove = false;
    bool support_partial_rollback = false;
    bool support_state_snapshot = false;
    int32_t n_batch = 1024;

    llama_sampler * sampler = nullptr;
    float sampler_temp = -1.0f;
    int32_t sampler_top_k = -1;
    uint32_t sampler_seed = 0;

    std::unordered_map<int32_t, AudioSeqState> audio_states;
    std::unordered_map<int32_t, TextSeqState> text_states;
};

static int32_t decode_tokens_internal(
    duplex_kv_handle * h,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t start_pos,
    int32_t seq_id,
    bool need_last_logit) {
    if (n_tokens <= 0) {
        return start_pos;
    }
    std::vector<llama_token> tok_vec(tokens, tokens + n_tokens);
    std::vector<llama_pos> pos_vec(n_tokens);
    std::vector<int32_t> n_seq_vec(n_tokens, 1);
    llama_seq_id seq_val = static_cast<llama_seq_id>(seq_id);
    std::vector<llama_seq_id *> seq_ptr_vec(n_tokens, &seq_val);
    std::vector<int8_t> logits_vec(n_tokens, 0);
    for (int32_t i = 0; i < n_tokens; ++i) {
        pos_vec[i] = static_cast<llama_pos>(start_pos + i);
    }
    if (need_last_logit) {
        logits_vec[n_tokens - 1] = 1;
    }

    llama_batch batch = {};
    batch.n_tokens = n_tokens;
    batch.token = tok_vec.data();
    batch.embd = nullptr;
    batch.pos = pos_vec.data();
    batch.n_seq_id = n_seq_vec.data();
    batch.seq_id = seq_ptr_vec.data();
    batch.logits = logits_vec.data();

    const int32_t rc = llama_decode(h->ctx, batch);
    if (rc != 0) {
        return -1;
    }
    return start_pos + n_tokens;
}

static int32_t decode_embd_internal(
    duplex_kv_handle * h,
    float * embd_ptr,
    int32_t n_rows,
    int32_t start_pos,
    int32_t seq_id,
    bool need_last_logit) {
    if (n_rows <= 0) {
        return start_pos;
    }
    std::vector<llama_pos> pos_vec(n_rows);
    std::vector<int32_t> n_seq_vec(n_rows, 1);
    llama_seq_id seq_val = static_cast<llama_seq_id>(seq_id);
    std::vector<llama_seq_id *> seq_ptr_vec(n_rows, &seq_val);
    std::vector<int8_t> logits_vec(n_rows, 0);
    for (int32_t i = 0; i < n_rows; ++i) {
        pos_vec[i] = static_cast<llama_pos>(start_pos + i);
    }
    if (need_last_logit) {
        logits_vec[n_rows - 1] = 1;
    }

    llama_batch batch = {};
    batch.n_tokens = n_rows;
    batch.token = nullptr;
    batch.embd = embd_ptr;
    batch.pos = pos_vec.data();
    batch.n_seq_id = n_seq_vec.data();
    batch.seq_id = seq_ptr_vec.data();
    batch.logits = logits_vec.data();

    const int32_t rc = llama_decode(h->ctx, batch);
    if (rc != 0) {
        return -1;
    }
    return start_pos + n_rows;
}

static void free_audio_seq(AudioSeqState & st) {
    if (st.stream) {
        mtmd_audio_stream_free(st.stream);
        st.stream = nullptr;
    }
    st.pcm_accum.clear();
    st.last_encoded_samples = 0;
    st.active = false;
}

extern "C" {

DUPLEX_KV_API int32_t duplex_kv_api_version(void) {
    return DUPLEX_KV_SHIM_API_VERSION;
}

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
    int32_t err_buf_len) {
    if (!model_path || model_path[0] == '\0') {
        set_err(err_buf, err_buf_len, "model_path is required");
        return nullptr;
    }

    if (!verbose) {
        llama_log_set(noop_log_cb, nullptr);
        mtmd_log_set(noop_log_cb, nullptr);
    }

    if (backend_dir && backend_dir[0] != '\0') {
        ggml_backend_load_all_from_path(backend_dir);
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();

    auto * h = new duplex_kv_handle();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    h->model = llama_model_load_from_file(model_path, mparams);
    if (!h->model) {
        set_err(err_buf, err_buf_len, std::string("Failed to load GGUF model: ") + model_path);
        duplex_kv_destroy(h);
        return nullptr;
    }
    h->vocab = llama_model_get_vocab(h->model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx > 0 ? n_ctx : 6144);
    cparams.n_batch = 1024;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = static_cast<uint32_t>(n_seq_max > 0 ? n_seq_max : 2);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.offload_kqv = true;
    cparams.swa_full = (swa_full != 0);
    h->n_batch = static_cast<int32_t>(cparams.n_batch);

    h->ctx = llama_init_from_model(h->model, cparams);
    if (!h->ctx) {
        set_err(err_buf, err_buf_len, "Failed to create llama_context");
        duplex_kv_destroy(h);
        return nullptr;
    }
    h->mem = llama_get_memory(h->ctx);

    // Probe real KV rollback & snapshot capabilities using a 2-token decode
    {
        llama_token probe_tok = llama_vocab_bos(h->vocab);
        if (probe_tok == LLAMA_TOKEN_NULL || probe_tok < 0) {
            probe_tok = 0;
        }
        const int32_t probe_tokens[2] = {
            static_cast<int32_t>(probe_tok),
            static_cast<int32_t>(probe_tok),
        };
        const int32_t next_pos = decode_tokens_internal(h, probe_tokens, 2, 0, 0, false);
        if (next_pos == 2) {
            h->support_state_snapshot = (llama_state_seq_get_size(h->ctx, 0) > 0);
            h->support_partial_rollback = llama_memory_seq_rm(h->mem, 0, 1, -1);
            h->support_seq_remove = llama_memory_seq_rm(h->mem, 0, 0, -1);
        } else {
            h->support_state_snapshot = false;
            h->support_partial_rollback = false;
            h->support_seq_remove = false;
        }
        llama_memory_clear(h->mem, true);
    }

    if (mmproj_path && mmproj_path[0] != '\0') {
        mtmd_context_params mcparams = mtmd_context_params_default();
        mcparams.use_gpu = true;
        mcparams.warmup = true;
        mcparams.print_timings = false;
        h->mctx = mtmd_init_from_file(mmproj_path, h->model, mcparams);
        if (!h->mctx) {
            set_err(err_buf, err_buf_len, std::string("Failed to load mmproj: ") + mmproj_path);
            duplex_kv_destroy(h);
            return nullptr;
        }

        if (mtmd_support_audio(h->mctx)) {
            h->sample_rate = mtmd_get_audio_sample_rate(h->mctx);
            if (h->sample_rate <= 0) {
                h->sample_rate = 16000;
            }
            h->support_stream = mtmd_support_audio_stream(h->mctx);
            h->input_mode = h->support_stream ? DUPLEX_KV_INPUT_AUDIO_STREAM : DUPLEX_KV_INPUT_AUDIO_BATCH;
        } else {
            // Vision-only or non-audio mmproj: fall back cleanly to TEXT_ONLY mode
            h->sample_rate = 16000;
            h->support_stream = false;
            h->input_mode = DUPLEX_KV_INPUT_TEXT_ONLY;
        }
    } else {
        h->mctx = nullptr;
        h->sample_rate = 16000;
        h->support_stream = false;
        h->input_mode = DUPLEX_KV_INPUT_TEXT_ONLY;
    }

    return h;
}

DUPLEX_KV_API void duplex_kv_destroy(duplex_kv_handle * h) {
    if (!h) {
        return;
    }
    for (auto & kv : h->audio_states) {
        free_audio_seq(kv.second);
    }
    h->audio_states.clear();
    h->text_states.clear();
    if (h->sampler) {
        llama_sampler_free(h->sampler);
        h->sampler = nullptr;
    }
    if (h->mctx) {
        mtmd_free(h->mctx);
        h->mctx = nullptr;
    }
    if (h->ctx) {
        llama_free(h->ctx);
        h->ctx = nullptr;
    }
    if (h->model) {
        llama_model_free(h->model);
        h->model = nullptr;
    }
    delete h;
}

DUPLEX_KV_API int32_t duplex_kv_get_input_mode(duplex_kv_handle * h) {
    return h ? h->input_mode : DUPLEX_KV_INPUT_TEXT_ONLY;
}

DUPLEX_KV_API int32_t duplex_kv_get_sample_rate(duplex_kv_handle * h) {
    return h ? h->sample_rate : 0;
}

DUPLEX_KV_API int32_t duplex_kv_supports_audio_stream(duplex_kv_handle * h) {
    return (h && h->support_stream) ? 1 : 0;
}

DUPLEX_KV_API int32_t duplex_kv_supports_vision(duplex_kv_handle * h) {
    return (h && h->mctx && mtmd_support_vision(h->mctx)) ? 1 : 0;
}

DUPLEX_KV_API int32_t duplex_kv_supports_seq_remove(duplex_kv_handle * h) {
    return (h && h->support_seq_remove) ? 1 : 0;
}

DUPLEX_KV_API int32_t duplex_kv_supports_partial_rollback(duplex_kv_handle * h) {
    return (h && h->support_partial_rollback) ? 1 : 0;
}

DUPLEX_KV_API int32_t duplex_kv_supports_state_snapshot(duplex_kv_handle * h) {
    return (h && h->support_state_snapshot) ? 1 : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_n_vocab(duplex_kv_handle * h) {
    return (h && h->vocab) ? llama_vocab_n_tokens(h->vocab) : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_n_embd(duplex_kv_handle * h) {
    return (h && h->model) ? llama_model_n_embd_inp(h->model) : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_meta_str(
    duplex_kv_handle * h,
    const char * key,
    char * out_buf,
    int32_t out_len) {
    if (!h || !h->model || !key || !out_buf || out_len <= 0) {
        return -1;
    }
    return llama_model_meta_val_str(h->model, key, out_buf, static_cast<size_t>(out_len));
}

DUPLEX_KV_API int32_t duplex_kv_get_default_media_marker(
    duplex_kv_handle * h,
    char * out_buf,
    int32_t out_len) {
    if (!h || !out_buf || out_len <= 0) {
        return -1;
    }
    const char * marker = mtmd_default_marker();
    if (!marker) {
        return -1;
    }
    const size_t n = std::min<size_t>(std::strlen(marker), static_cast<size_t>(out_len - 1));
    std::memcpy(out_buf, marker, n);
    out_buf[n] = '\0';
    return static_cast<int32_t>(n);
}

DUPLEX_KV_API int32_t duplex_kv_tokenize(
    duplex_kv_handle * h,
    const char * text,
    int32_t text_len,
    int32_t * out_tokens,
    int32_t max_tokens,
    int32_t add_special,
    int32_t parse_special) {
    if (!h || !h->vocab || !text) {
        return -1;
    }
    return llama_tokenize(
        h->vocab,
        text,
        text_len,
        reinterpret_cast<llama_token *>(out_tokens),
        max_tokens,
        add_special != 0,
        parse_special != 0);
}

DUPLEX_KV_API int32_t duplex_kv_token_to_piece(
    duplex_kv_handle * h,
    int32_t token_id,
    char * out_buf,
    int32_t out_len) {
    if (!h || !h->vocab || !out_buf || out_len <= 0) {
        return -1;
    }
    return llama_token_to_piece(h->vocab, static_cast<llama_token>(token_id), out_buf, out_len, 0, true);
}

DUPLEX_KV_API int32_t duplex_kv_is_eog(duplex_kv_handle * h, int32_t token_id) {
    if (!h || !h->vocab) {
        return 0;
    }
    return llama_vocab_is_eog(h->vocab, static_cast<llama_token>(token_id)) ? 1 : 0;
}

DUPLEX_KV_API void duplex_kv_memory_clear(duplex_kv_handle * h) {
    if (h && h->mem) {
        llama_memory_clear(h->mem, true);
    }
}

DUPLEX_KV_API int32_t duplex_kv_seq_rm(duplex_kv_handle * h, int32_t seq_id, int32_t p0, int32_t p1) {
    if (!h || !h->mem) {
        return 0;
    }
    return llama_memory_seq_rm(h->mem, static_cast<llama_seq_id>(seq_id), p0, p1) ? 1 : 0;
}

DUPLEX_KV_API size_t duplex_kv_state_seq_size(duplex_kv_handle * h, int32_t seq_id) {
    if (!h || !h->ctx) {
        return 0;
    }
    return llama_state_seq_get_size(h->ctx, static_cast<llama_seq_id>(seq_id));
}

DUPLEX_KV_API size_t duplex_kv_state_seq_save(duplex_kv_handle * h, int32_t seq_id, uint8_t * dst, size_t size) {
    if (!h || !h->ctx || !dst) {
        return 0;
    }
    return llama_state_seq_get_data(h->ctx, dst, size, static_cast<llama_seq_id>(seq_id));
}

DUPLEX_KV_API size_t duplex_kv_state_seq_load(duplex_kv_handle * h, int32_t seq_id, const uint8_t * src, size_t size) {
    if (!h || !h->ctx || !src) {
        return 0;
    }
    return llama_state_seq_set_data(h->ctx, src, size, static_cast<llama_seq_id>(seq_id));
}

DUPLEX_KV_API int32_t duplex_kv_decode_tokens(
    duplex_kv_handle * h,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t start_pos,
    int32_t seq_id,
    int32_t need_last_logit) {
    if (!h || !h->ctx) {
        return -1;
    }
    return decode_tokens_internal(h, tokens, n_tokens, start_pos, seq_id, need_last_logit != 0);
}

DUPLEX_KV_API int32_t duplex_kv_get_logits_subset(
    duplex_kv_handle * h,
    const int32_t * token_ids,
    int32_t n_ids,
    float * out_logits) {
    if (!h || !h->ctx || !h->vocab || !token_ids || !out_logits || n_ids <= 0) {
        return -1;
    }
    const float * logits = llama_get_logits_ith(h->ctx, -1);
    if (!logits) {
        return -2;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(h->vocab);
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t tid = token_ids[i];
        if (tid < 0 || tid >= n_vocab) {
            return -3;
        }
        out_logits[i] = logits[tid];
    }
    return 0;
}

DUPLEX_KV_API int32_t duplex_kv_sample_next(
    duplex_kv_handle * h,
    float temperature,
    int32_t top_k,
    uint32_t seed) {
    if (!h || !h->ctx) {
        return -1;
    }
    const float temp_q = (temperature <= 0.05f) ? 0.0f : std::round(temperature * 1000.0f) / 1000.0f;
    const int32_t k_q = std::max<int32_t>(1, top_k);
    const bool seed_changed = (seed != 0 && seed != h->sampler_seed);

    if (!h->sampler || h->sampler_temp != temp_q || h->sampler_top_k != k_q || seed_changed) {
        if (h->sampler) {
            llama_sampler_free(h->sampler);
            h->sampler = nullptr;
        }
        const uint32_t eff_seed = (seed != 0) ? seed : LLAMA_DEFAULT_SEED;
        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        h->sampler = llama_sampler_chain_init(sparams);
        if (temp_q <= 0.0f) {
            llama_sampler_chain_add(h->sampler, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(h->sampler, llama_sampler_init_top_k(k_q));
            llama_sampler_chain_add(h->sampler, llama_sampler_init_temp(temp_q));
            llama_sampler_chain_add(h->sampler, llama_sampler_init_dist(eff_seed));
        }
        h->sampler_temp = temp_q;
        h->sampler_top_k = k_q;
        h->sampler_seed = seed;
    }

    return static_cast<int32_t>(llama_sampler_sample(h->sampler, h->ctx, -1));
}

DUPLEX_KV_API int32_t duplex_kv_image_rgb(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t current_pos,
    const uint8_t * rgb,
    int32_t width,
    int32_t height) {
    if (!h || !h->ctx || !rgb || seq_id < 0 || current_pos < 0 ||
        static_cast<uint32_t>(seq_id) >= llama_n_seq_max(h->ctx) ||
        static_cast<uint32_t>(current_pos) >= llama_n_ctx_seq(h->ctx)) {
        return -1;
    }
    if (!duplex_kv_supports_vision(h)) {
        return -2;
    }
    constexpr int32_t max_dim = 4096;
    if (width <= 0 || height <= 0 || width > max_dim || height > max_dim) {
        return -3;
    }
    // A later sync could roll back the image along with the tracked suffix.
    const auto audio = h->audio_states.find(seq_id);
    const auto text = h->text_states.find(seq_id);
    if ((audio != h->audio_states.end() && audio->second.active) ||
        (text != h->text_states.end() && text->second.active)) {
        return -1;
    }

    try {
        mtmd_input_text input = {};
        input.text = mtmd_get_marker(h->mctx);
        if (!input.text || !*input.text) {
            return -4;
        }
        input.text_len = std::strlen(input.text);
        input.parse_special = true;
        mtmd::bitmap_ptr bitmap(mtmd_bitmap_init(width, height, rgb));
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        if (!bitmap || !chunks) {
            return -4;
        }
        const mtmd_bitmap * bitmaps[] = {bitmap.get()};
        if (mtmd_tokenize(h->mctx, chunks.get(), &input, bitmaps, 1) != 0) {
            return -5;
        }
        bitmap.reset();

        // M-RoPE can consume more KV slots than temporal positions.
        const size_t remaining = llama_n_ctx_seq(h->ctx) - current_pos;
        const size_t tokens = mtmd_helper_get_n_tokens(chunks.get());
        const llama_pos positions = mtmd_helper_get_n_pos(chunks.get());
        if (!tokens || tokens > remaining || positions <= 0 || static_cast<size_t>(positions) > remaining) {
            return -6;
        }
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_decode_use_non_causal(h->mctx, chunk) &&
                mtmd_input_chunk_get_n_tokens(chunk) > llama_n_ubatch(h->ctx)) {
                return -6;
            }
        }

        llama_pos next = current_pos;
        if (mtmd_helper_eval_chunks(h->mctx, h->ctx, chunks.get(), current_pos,
                                    seq_id, llama_n_batch(h->ctx), false, &next) != 0 ||
            next <= current_pos) {
            return -7;
        }
        return next;
    } catch (...) {
        return -7;
    }
}

DUPLEX_KV_API int32_t duplex_kv_audio_begin(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t start_pos,
    int32_t step_ms,
    const char * audio_open_prefix) {
    if (!h || !h->mctx) {
        return -1;
    }
    AudioSeqState & st = h->audio_states[seq_id];
    free_audio_seq(st);

    st.active = true;
    st.start_pos = start_pos;
    st.step_ms = std::max<int32_t>(160, step_ms);
    st.open_prefix = audio_open_prefix ? audio_open_prefix : "";

    if (h->support_stream) {
        int32_t cur_pos = start_pos;
        if (!st.open_prefix.empty()) {
            std::vector<int32_t> toks(st.open_prefix.size() + 16);
            int32_t n = duplex_kv_tokenize(
                h,
                st.open_prefix.c_str(),
                static_cast<int32_t>(st.open_prefix.size()),
                toks.data(),
                static_cast<int32_t>(toks.size()),
                0,
                1);
            if (n < 0) {
                toks.resize(static_cast<size_t>(-n + 4));
                n = duplex_kv_tokenize(
                    h,
                    st.open_prefix.c_str(),
                    static_cast<int32_t>(st.open_prefix.size()),
                    toks.data(),
                    static_cast<int32_t>(toks.size()),
                    0,
                    1);
            }
            if (n > 0) {
                cur_pos = decode_tokens_internal(h, toks.data(), n, cur_pos, seq_id, false);
                if (cur_pos < 0) {
                    return -2;
                }
            }
        }
        mtmd_audio_stream_params sparams = mtmd_audio_stream_params_default();
        sparams.step_ms = st.step_ms;
        st.stream = mtmd_audio_stream_init(h->mctx, sparams);
        if (!st.stream) {
            st.active = false;
            return -3;
        }
        return cur_pos;
    }

    // Re-encode mode: audio_open_prefix + media marker will be evaluated together on sync
    st.pcm_accum.reserve(static_cast<size_t>(h->sample_rate * 8));
    return start_pos;
}

DUPLEX_KV_API int32_t duplex_kv_audio_push_and_sync(
    duplex_kv_handle * h,
    int32_t seq_id,
    const float * pcm_f32,
    int32_t n_samples,
    int32_t current_pos,
    int32_t * out_n_rows) {
    if (out_n_rows) {
        *out_n_rows = 0;
    }
    if (!h || !h->mctx) {
        return -1;
    }
    auto it = h->audio_states.find(seq_id);
    if (it == h->audio_states.end() || !it->second.active) {
        return -2;
    }
    AudioSeqState & st = it->second;

    if (h->support_stream) {
        if (!st.stream) {
            return -3;
        }
        if (pcm_f32 && n_samples > 0) {
            mtmd_audio_stream_push(st.stream, pcm_f32, static_cast<size_t>(n_samples));
        }
        const int32_t n_rows = mtmd_audio_stream_step(st.stream, LLAMA_TOKEN_NULL);
        if (out_n_rows) {
            *out_n_rows = n_rows;
        }
        if (n_rows <= 0) {
            return current_pos;
        }
        const float * embd_ptr = mtmd_audio_stream_get_output_embd(st.stream);
        return decode_embd_internal(h, const_cast<float *>(embd_ptr), n_rows, current_pos, seq_id, false);
    }

    // Mode 2: Non-causal re-encode fallback (rollback to st.start_pos + mtmd_tokenize + eval)
    if (pcm_f32 && n_samples > 0) {
        st.pcm_accum.insert(st.pcm_accum.end(), pcm_f32, pcm_f32 + n_samples);
    }
    const size_t min_delta = static_cast<size_t>((static_cast<int64_t>(h->sample_rate) * st.step_ms) / 1000);
    if (st.pcm_accum.size() - st.last_encoded_samples < min_delta) {
        return current_pos;
    }

    if (!llama_memory_seq_rm(h->mem, static_cast<llama_seq_id>(seq_id), st.start_pos, -1)) {
        return -4;
    }

    mtmd_bitmap * bmp = mtmd_bitmap_init_from_audio(st.pcm_accum.size(), st.pcm_accum.data());
    if (!bmp) {
        return -5;
    }
    const mtmd_bitmap * bitmaps[1] = {bmp};
    std::string prompt_with_marker = st.open_prefix + mtmd_default_marker();

    mtmd_input_text inp = {};
    inp.text = prompt_with_marker.c_str();
    inp.text_len = prompt_with_marker.size();
    inp.add_special = false;
    inp.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const int32_t tok_rc = mtmd_tokenize(h->mctx, chunks, &inp, bitmaps, 1);
    mtmd_bitmap_free(bmp);
    if (tok_rc != 0) {
        mtmd_input_chunks_free(chunks);
        return -6;
    }

    llama_pos new_n_past = static_cast<llama_pos>(st.start_pos);
    const int32_t eval_rc = mtmd_helper_eval_chunks(
        h->mctx,
        h->ctx,
        chunks,
        static_cast<llama_pos>(st.start_pos),
        static_cast<llama_seq_id>(seq_id),
        h->n_batch,
        false,
        &new_n_past);
    mtmd_input_chunks_free(chunks);
    if (eval_rc != 0) {
        return -7;
    }

    st.last_encoded_samples = st.pcm_accum.size();
    const int32_t new_pos = static_cast<int32_t>(new_n_past);
    if (out_n_rows) {
        *out_n_rows = std::max<int32_t>(1, new_pos - st.start_pos);
    }
    return new_pos;
}

DUPLEX_KV_API void duplex_kv_audio_end(duplex_kv_handle * h, int32_t seq_id) {
    if (!h) {
        return;
    }
    auto it = h->audio_states.find(seq_id);
    if (it != h->audio_states.end()) {
        free_audio_seq(it->second);
    }
}

DUPLEX_KV_API int32_t duplex_kv_text_begin(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t start_pos,
    const char * text_open_prefix) {
    if (!h || !h->ctx || !h->vocab) {
        return -1;
    }
    TextSeqState & st = h->text_states[seq_id];
    st.active = true;
    st.start_pos = start_pos;
    st.body_start_pos = start_pos;
    st.tokens.clear();

    int32_t cur_pos = start_pos;
    if (text_open_prefix && text_open_prefix[0] != '\0') {
        const size_t plen = std::strlen(text_open_prefix);
        std::vector<int32_t> toks(plen + 16);
        int32_t n = duplex_kv_tokenize(
            h,
            text_open_prefix,
            static_cast<int32_t>(plen),
            toks.data(),
            static_cast<int32_t>(toks.size()),
            0,
            1);
        if (n < 0) {
            toks.resize(static_cast<size_t>(-n + 4));
            n = duplex_kv_tokenize(
                h,
                text_open_prefix,
                static_cast<int32_t>(plen),
                toks.data(),
                static_cast<int32_t>(toks.size()),
                0,
                1);
        }
        if (n > 0) {
            cur_pos = decode_tokens_internal(h, toks.data(), n, cur_pos, seq_id, false);
            if (cur_pos < 0) {
                st.active = false;
                return -2;
            }
        }
    }
    st.body_start_pos = cur_pos;
    return cur_pos;
}

DUPLEX_KV_API int32_t duplex_kv_text_sync(
    duplex_kv_handle * h,
    int32_t seq_id,
    const char * utf8_text,
    int32_t text_len,
    int32_t current_pos,
    int32_t * out_n_reused,
    int32_t * out_n_decoded) {
    if (out_n_reused) {
        *out_n_reused = 0;
    }
    if (out_n_decoded) {
        *out_n_decoded = 0;
    }
    if (!h || !h->ctx || !h->vocab || !h->mem) {
        return -1;
    }
    auto it = h->text_states.find(seq_id);
    if (it == h->text_states.end() || !it->second.active) {
        return -2;
    }
    TextSeqState & st = it->second;

    std::vector<int32_t> new_tokens;
    if (utf8_text && text_len != 0) {
        const int32_t actual_len = (text_len > 0) ? text_len : static_cast<int32_t>(std::strlen(utf8_text));
        if (actual_len > 0) {
            new_tokens.resize(static_cast<size_t>(actual_len) + 16);
            int32_t n = duplex_kv_tokenize(
                h,
                utf8_text,
                actual_len,
                new_tokens.data(),
                static_cast<int32_t>(new_tokens.size()),
                0,
                0); // parse_special=false so user ASR text never injects control tokens
            if (n < 0) {
                new_tokens.resize(static_cast<size_t>(-n + 4));
                n = duplex_kv_tokenize(
                    h,
                    utf8_text,
                    actual_len,
                    new_tokens.data(),
                    static_cast<int32_t>(new_tokens.size()),
                    0,
                    0);
            }
            if (n < 0) {
                return -3;
            }
            new_tokens.resize(static_cast<size_t>(n));
        }
    }

    // Compute Longest Common Prefix (LCP) between previously decoded tokens and new_tokens
    const size_t max_common = std::min(st.tokens.size(), new_tokens.size());
    size_t lcp = 0;
    while (lcp < max_common && st.tokens[lcp] == new_tokens[lcp]) {
        ++lcp;
    }

    const int32_t keep_end_pos = st.body_start_pos + static_cast<int32_t>(lcp);
    if (out_n_reused) {
        *out_n_reused = static_cast<int32_t>(lcp);
    }

    // Fast path: nothing changed and KV position already matches
    if (lcp == st.tokens.size() && lcp == new_tokens.size() && current_pos == keep_end_pos) {
        return current_pos;
    }

    // Roll back only the diverged suffix (or any trailing probe tokens beyond keep_end_pos)
    if (current_pos > keep_end_pos) {
        if (!llama_memory_seq_rm(h->mem, static_cast<llama_seq_id>(seq_id), keep_end_pos, -1)) {
            return -4;
        }
    }

    int32_t new_pos = keep_end_pos;
    const int32_t n_tail = static_cast<int32_t>(new_tokens.size() - lcp);
    if (n_tail > 0) {
        new_pos = decode_tokens_internal(
            h,
            new_tokens.data() + lcp,
            n_tail,
            keep_end_pos,
            seq_id,
            false);
        if (new_pos < 0) {
            return -5;
        }
    }

    st.tokens = std::move(new_tokens);
    if (out_n_decoded) {
        *out_n_decoded = n_tail;
    }
    return new_pos;
}

DUPLEX_KV_API void duplex_kv_text_end(duplex_kv_handle * h, int32_t seq_id) {
    if (!h) {
        return;
    }
    auto it = h->text_states.find(seq_id);
    if (it != h->text_states.end()) {
        it->second.tokens.clear();
        it->second.active = false;
    }
}

} // extern "C"
