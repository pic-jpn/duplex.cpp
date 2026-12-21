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
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static_assert(sizeof(llama_token) == sizeof(int32_t), "llama_token must match int32_t ABI");

namespace {

std::mutex g_backend_mutex;
bool g_backend_initialized = false;
std::unordered_set<std::string> g_loaded_backend_dirs;

void ensure_backends_loaded(const char * backend_dir) {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    const std::string dir = (backend_dir && backend_dir[0] != '\0') ? backend_dir : "";
    if (!g_backend_initialized) {
        if (!dir.empty()) {
            ggml_backend_load_all_from_path(dir.c_str());
            g_loaded_backend_dirs.insert(dir);
        } else {
            ggml_backend_load_all();
        }
        llama_backend_init();
        g_backend_initialized = true;
        return;
    }
    if (!dir.empty() && g_loaded_backend_dirs.find(dir) == g_loaded_backend_dirs.end()) {
        ggml_backend_load_all_from_path(dir.c_str());
        g_loaded_backend_dirs.insert(dir);
    }
}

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

struct ExtraSlotSpan {
    int32_t start_pos = 0;
    int32_t end_pos = 0;
    size_t extra_slots = 0;
};

struct AudioSeqState {
    bool active = false;
    bool stream_closed = false;
    int32_t start_pos = 0;
    int32_t stream_start_pos = 0;
    int32_t last_kv_pos = 0;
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

struct SeqSamplerState {
    llama_sampler * sampler = nullptr;
    float temp = -1.0f;
    int32_t top_k = -1;
    uint32_t seed = 0;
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
    bool kv_unified = false;
    int32_t n_batch = 1024;
    int32_t n_ubatch = 512;
    size_t max_audio_batch_samples = 16000 * 60;

    // Auto-detected audio-begin marker tokens emitted automatically by mtmd_audio_stream
    std::vector<int32_t> stream_aud_beg_tokens;

    // Independent per-sequence sampler states & owner of the latest ctx logit row
    std::unordered_map<int32_t, SeqSamplerState> samplers;
    int32_t last_logit_seq_id = -1;

    // Unified per-handle last error state
    int32_t last_error = DUPLEX_KV_OK;
    std::string last_error_msg;

    std::unordered_map<int32_t, AudioSeqState> audio_states;
    std::unordered_map<int32_t, TextSeqState> text_states;
    std::unordered_map<int32_t, std::vector<ExtraSlotSpan>> extra_slot_spans;
};

static void clear_last_error(duplex_kv_handle * h) {
    if (!h) {
        return;
    }
    h->last_error = DUPLEX_KV_OK;
    h->last_error_msg.clear();
}

static void set_last_error(duplex_kv_handle * h, duplex_kv_error code, const std::string & msg) {
    if (!h) {
        return;
    }
    h->last_error = static_cast<int32_t>(code);
    h->last_error_msg = msg;
}

static void free_seq_sampler(duplex_kv_handle * h, int32_t seq_id) {
    if (!h) {
        return;
    }
    auto it = h->samplers.find(seq_id);
    if (it != h->samplers.end()) {
        if (it->second.sampler) {
            llama_sampler_free(it->second.sampler);
            it->second.sampler = nullptr;
        }
        h->samplers.erase(it);
    }
}

static void free_all_samplers(duplex_kv_handle * h) {
    if (!h) {
        return;
    }
    for (auto & kv : h->samplers) {
        if (kv.second.sampler) {
            llama_sampler_free(kv.second.sampler);
            kv.second.sampler = nullptr;
        }
    }
    h->samplers.clear();
}

static bool is_valid_seq_id(const duplex_kv_handle * h, int32_t seq_id) {
    return h && h->ctx && seq_id >= 0 &&
           static_cast<uint32_t>(seq_id) < llama_n_seq_max(h->ctx);
}

static void free_audio_seq(AudioSeqState & st) {
    if (st.stream) {
        mtmd_audio_stream_free(st.stream);
        st.stream = nullptr;
    }
    st.pcm_accum.clear();
    st.last_encoded_samples = 0;
    st.last_kv_pos = st.start_pos;
    st.stream_closed = false;
    st.active = false;
}

static void clear_all_seq_tracking(duplex_kv_handle * h) {
    if (!h) {
        return;
    }
    for (auto & kv : h->audio_states) {
        free_audio_seq(kv.second);
    }
    h->audio_states.clear();
    h->text_states.clear();
    h->extra_slot_spans.clear();
    h->last_logit_seq_id = -1;
}

static void prune_extra_spans_for_seq(
    std::vector<ExtraSlotSpan> & spans,
    int32_t eff_p0,
    int32_t p1) {
    spans.erase(
        std::remove_if(
            spans.begin(),
            spans.end(),
            [eff_p0, p1](ExtraSlotSpan & sp) {
                if (p1 < 0) {
                    if (sp.start_pos >= eff_p0) {
                        return true;
                    }
                    if (sp.end_pos > eff_p0) {
                        const int32_t orig_len = std::max<int32_t>(1, sp.end_pos - sp.start_pos);
                        const int32_t kept_len = std::max<int32_t>(0, eff_p0 - sp.start_pos);
                        sp.extra_slots = (sp.extra_slots * static_cast<size_t>(kept_len)) /
                                         static_cast<size_t>(orig_len);
                        sp.end_pos = eff_p0;
                        return sp.extra_slots == 0;
                    }
                    return false;
                }
                return sp.start_pos < p1 && sp.end_pos > eff_p0;
            }),
        spans.end());
}

static void sync_tracking_after_seq_rm(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t p0,
    int32_t p1,
    bool sync_active_turns) {
    if (!h || !h->ctx) {
        return;
    }
    const int32_t eff_p0 = (p0 < 0) ? 0 : p0;
    const int32_t n_seq = static_cast<int32_t>(llama_n_seq_max(h->ctx));
    const int32_t s_begin = (seq_id < 0) ? 0 : seq_id;
    const int32_t s_end = (seq_id < 0) ? n_seq : (seq_id + 1);

    for (int32_t s = s_begin; s < s_end; ++s) {
        auto sp_it = h->extra_slot_spans.find(s);
        if (sp_it != h->extra_slot_spans.end()) {
            prune_extra_spans_for_seq(sp_it->second, eff_p0, p1);
        }
        if (!sync_active_turns) {
            continue;
        }
        auto txt_it = h->text_states.find(s);
        if (txt_it != h->text_states.end() && txt_it->second.active) {
            TextSeqState & ts = txt_it->second;
            const int32_t body_end = ts.body_start_pos + static_cast<int32_t>(ts.tokens.size());
            if (eff_p0 < ts.body_start_pos) {
                ts.tokens.clear();
                ts.active = false;
            } else if ((p1 < 0 || p1 > ts.body_start_pos) && eff_p0 < body_end) {
                const size_t keep = static_cast<size_t>(std::max<int32_t>(0, eff_p0 - ts.body_start_pos));
                ts.tokens.resize(keep);
            }
        }
        auto aud_it = h->audio_states.find(s);
        if (aud_it != h->audio_states.end() && aud_it->second.active) {
            AudioSeqState & as = aud_it->second;
            if (eff_p0 < as.stream_start_pos ||
                (as.last_kv_pos > as.stream_start_pos && eff_p0 <= as.start_pos && (p1 < 0 || p1 >= as.last_kv_pos))) {
                free_audio_seq(as);
            }
        }
    }
}

static bool seq_rm_internal(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t p0,
    int32_t p1,
    bool sync_active_turns) {
    if (!h || !h->mem) {
        return false;
    }
    const bool ok = llama_memory_seq_rm(h->mem, static_cast<llama_seq_id>(seq_id), p0, p1);
    if (ok) {
        if (seq_id < 0 || h->last_logit_seq_id == seq_id) {
            h->last_logit_seq_id = -1;
        }
        sync_tracking_after_seq_rm(h, seq_id, p0, p1, sync_active_turns);
    }
    return ok;
}

static size_t extra_slots_for_seq(
    const duplex_kv_handle * h,
    int32_t seq_id,
    int32_t min_pos_incl,
    int32_t end_pos_excl) {
    auto it = h->extra_slot_spans.find(seq_id);
    if (it == h->extra_slot_spans.end()) {
        return 0;
    }
    size_t total = 0;
    for (const ExtraSlotSpan & sp : it->second) {
        if (sp.start_pos < end_pos_excl && sp.end_pos > min_pos_incl) {
            total += sp.extra_slots;
        }
    }
    return total;
}

static size_t occupied_slots_other_seq(const duplex_kv_handle * h, int32_t seq_id) {
    const llama_pos pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
    if (pmax < 0) {
        return 0;
    }
    const llama_pos pmin = std::max<llama_pos>(0, llama_memory_seq_pos_min(h->mem, static_cast<llama_seq_id>(seq_id)));
    const size_t base = (pmax >= pmin) ? static_cast<size_t>(pmax - pmin + 1) : 0;
    return base + extra_slots_for_seq(h, seq_id, static_cast<int32_t>(pmin), static_cast<int32_t>(pmax) + 1);
}

static size_t get_remaining_kv_slots(
    const duplex_kv_handle * h,
    int32_t seq_id,
    int32_t current_pos) {
    if (!is_valid_seq_id(h, seq_id) || !h->mem || current_pos < 0) {
        return 0;
    }
    const uint32_t ctx_seq = llama_n_ctx_seq(h->ctx);
    if (static_cast<uint32_t>(current_pos) >= ctx_seq) {
        return 0;
    }
    const size_t temporal_rem = static_cast<size_t>(ctx_seq - static_cast<uint32_t>(current_pos));

    const llama_pos pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
    const llama_pos pmin_raw = llama_memory_seq_pos_min(h->mem, static_cast<llama_seq_id>(seq_id));
    const int32_t eff_min = (pmax >= 0 && pmin_raw > 0)
                                ? std::min<int32_t>(static_cast<int32_t>(pmin_raw), current_pos)
                                : 0;
    const int32_t eff_end = (pmax >= 0)
                                ? std::max<int32_t>(current_pos, static_cast<int32_t>(pmax) + 1)
                                : current_pos;
    const size_t used_this = static_cast<size_t>(std::max<int32_t>(0, eff_end - eff_min)) +
                             extra_slots_for_seq(h, seq_id, eff_min, eff_end);

    size_t pool_cap = static_cast<size_t>(ctx_seq);
    size_t used_total = used_this;
    if (h->kv_unified) {
        pool_cap = static_cast<size_t>(llama_n_ctx(h->ctx));
        const int32_t n_seq = static_cast<int32_t>(llama_n_seq_max(h->ctx));
        for (int32_t s = 0; s < n_seq; ++s) {
            if (s != seq_id) {
                used_total += occupied_slots_other_seq(h, s);
            }
        }
    }

    const size_t slot_rem = (used_total < pool_cap) ? (pool_cap - used_total) : 0;
    return std::min<size_t>(temporal_rem, slot_rem);
}

static bool has_kv_budget(
    const duplex_kv_handle * h,
    int32_t seq_id,
    int32_t start_pos,
    size_t n_tokens,
    size_t n_pos) {
    if (!is_valid_seq_id(h, seq_id) || start_pos < 0) {
        return false;
    }
    const uint64_t ctx_seq = static_cast<uint64_t>(llama_n_ctx_seq(h->ctx));
    if (static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(n_pos) > ctx_seq) {
        return false;
    }
    // Check raw slot pool separately because M-RoPE can have n_tokens > n_pos while n_pos <= temporal_rem.
    const llama_pos pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
    const llama_pos pmin_raw = llama_memory_seq_pos_min(h->mem, static_cast<llama_seq_id>(seq_id));
    const int32_t eff_min = (pmax >= 0 && pmin_raw > 0)
                                ? std::min<int32_t>(static_cast<int32_t>(pmin_raw), start_pos)
                                : 0;
    const int32_t eff_end = (pmax >= 0)
                                ? std::max<int32_t>(start_pos, static_cast<int32_t>(pmax) + 1)
                                : start_pos;
    size_t used_total = static_cast<size_t>(std::max<int32_t>(0, eff_end - eff_min)) +
                        extra_slots_for_seq(h, seq_id, eff_min, eff_end);
    size_t pool_cap = static_cast<size_t>(ctx_seq);
    if (h->kv_unified) {
        pool_cap = static_cast<size_t>(llama_n_ctx(h->ctx));
        const int32_t n_seq = static_cast<int32_t>(llama_n_seq_max(h->ctx));
        for (int32_t s = 0; s < n_seq; ++s) {
            if (s != seq_id) {
                used_total += occupied_slots_other_seq(h, s);
            }
        }
    }
    return used_total <= pool_cap && n_tokens <= (pool_cap - used_total);
}

static bool has_kv_budget_after_rollback(
    const duplex_kv_handle * h,
    int32_t seq_id,
    int32_t rollback_pos,
    size_t n_tokens,
    size_t n_pos) {
    if (!is_valid_seq_id(h, seq_id) || rollback_pos < 0) {
        return false;
    }
    const uint64_t ctx_seq = static_cast<uint64_t>(llama_n_ctx_seq(h->ctx));
    if (static_cast<uint64_t>(rollback_pos) + static_cast<uint64_t>(n_pos) > ctx_seq) {
        return false;
    }
    const llama_pos pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
    const llama_pos pmin_raw = llama_memory_seq_pos_min(h->mem, static_cast<llama_seq_id>(seq_id));
    const int32_t eff_min = (pmax >= 0 && pmin_raw > 0)
                                ? std::min<int32_t>(static_cast<int32_t>(pmin_raw), rollback_pos)
                                : 0;
    size_t used_before = static_cast<size_t>(std::max<int32_t>(0, rollback_pos - eff_min)) +
                         extra_slots_for_seq(h, seq_id, eff_min, rollback_pos);
    size_t pool_cap = static_cast<size_t>(ctx_seq);
    if (h->kv_unified) {
        pool_cap = static_cast<size_t>(llama_n_ctx(h->ctx));
        const int32_t n_seq = static_cast<int32_t>(llama_n_seq_max(h->ctx));
        for (int32_t s = 0; s < n_seq; ++s) {
            if (s != seq_id) {
                used_before += occupied_slots_other_seq(h, s);
            }
        }
    }
    return used_before <= pool_cap && n_tokens <= (pool_cap - used_before);
}

static bool tokenize_to_vec(
    duplex_kv_handle * h,
    const char * text,
    int32_t text_len,
    bool add_special,
    bool parse_special,
    std::vector<int32_t> & out) {
    out.clear();
    if (!h || !h->vocab || !text) {
        return false;
    }
    const int32_t actual_len = (text_len >= 0) ? text_len : static_cast<int32_t>(std::strlen(text));
    if (actual_len <= 0) {
        return true;
    }
    out.resize(static_cast<size_t>(actual_len) + 16);
    int32_t n = llama_tokenize(
        h->vocab,
        text,
        actual_len,
        reinterpret_cast<llama_token *>(out.data()),
        static_cast<int32_t>(out.size()),
        add_special,
        parse_special);
    if (n < 0) {
        const int64_t needed = -static_cast<int64_t>(n) + 4;
        if (needed <= 0 || needed > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            out.clear();
            return false;
        }
        out.resize(static_cast<size_t>(needed));
        n = llama_tokenize(
            h->vocab,
            text,
            actual_len,
            reinterpret_cast<llama_token *>(out.data()),
            static_cast<int32_t>(out.size()),
            add_special,
            parse_special);
    }
    if (n < 0) {
        out.clear();
        return false;
    }
    out.resize(static_cast<size_t>(n));
    return true;
}

static int32_t decode_tokens_internal(
    duplex_kv_handle * h,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t start_pos,
    int32_t seq_id,
    bool need_last_logit) {
    if (!is_valid_seq_id(h, seq_id) || start_pos < 0) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "decode_tokens: invalid seq_id or negative start_pos");
        return -1;
    }
    if (n_tokens <= 0) {
        return start_pos;
    }
    if (!tokens) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "decode_tokens: tokens pointer is null");
        return -1;
    }
    if (!has_kv_budget(h, seq_id, start_pos, static_cast<size_t>(n_tokens), static_cast<size_t>(n_tokens))) {
        set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "decode_tokens: insufficient KV cache capacity");
        return -1;
    }

    const llama_pos prev_pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
    const int32_t max_chunk = std::max<int32_t>(1, static_cast<int32_t>(llama_n_batch(h->ctx)));
    int32_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = std::min<int32_t>(max_chunk, n_tokens - offset);
        const bool is_last_chunk = (offset + chunk >= n_tokens);
        std::vector<llama_token> tok_vec(tokens + offset, tokens + offset + chunk);
        std::vector<llama_pos> pos_vec(chunk);
        std::vector<int32_t> n_seq_vec(chunk, 1);
        llama_seq_id seq_val = static_cast<llama_seq_id>(seq_id);
        std::vector<llama_seq_id *> seq_ptr_vec(chunk, &seq_val);
        std::vector<int8_t> logits_vec(chunk, 0);
        for (int32_t i = 0; i < chunk; ++i) {
            pos_vec[i] = static_cast<llama_pos>(start_pos + offset + i);
        }
        if (need_last_logit && is_last_chunk) {
            logits_vec[chunk - 1] = 1;
        }

        llama_batch batch = {};
        batch.n_tokens = chunk;
        batch.token = tok_vec.data();
        batch.embd = nullptr;
        batch.pos = pos_vec.data();
        batch.n_seq_id = n_seq_vec.data();
        batch.seq_id = seq_ptr_vec.data();
        batch.logits = logits_vec.data();

        const int32_t rc = llama_decode(h->ctx, batch);
        if (rc != 0) {
            h->last_logit_seq_id = -1;
            bool rb_ok = true;
            if (prev_pmax < static_cast<llama_pos>(start_pos) || offset > 0) {
                rb_ok = seq_rm_internal(h, seq_id, start_pos, -1, false);
            }
            if (!rb_ok) {
                set_last_error(h, DUPLEX_KV_ERR_ROLLBACK_FAILED,
                               "decode_tokens: llama_decode failed and partial rollback failed");
            } else {
                set_last_error(h, DUPLEX_KV_ERR_DECODE_FAILED, "decode_tokens: llama_decode failed");
            }
            return -1;
        }
        offset += chunk;
    }
    h->last_logit_seq_id = need_last_logit ? seq_id : -1;
    return start_pos + n_tokens;
}

static int32_t decode_embd_internal(
    duplex_kv_handle * h,
    float * embd_ptr,
    int32_t n_rows,
    int32_t start_pos,
    int32_t seq_id,
    bool need_last_logit) {
    if (!is_valid_seq_id(h, seq_id) || start_pos < 0) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "decode_embd: invalid seq_id or negative start_pos");
        return -1;
    }
    if (n_rows <= 0) {
        return start_pos;
    }
    if (!embd_ptr) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "decode_embd: embedding pointer is null");
        return -1;
    }
    if (!has_kv_budget(h, seq_id, start_pos, static_cast<size_t>(n_rows), static_cast<size_t>(n_rows))) {
        set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "decode_embd: insufficient KV cache capacity");
        return -1;
    }

    const llama_pos prev_pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
    const int32_t n_embd = llama_model_n_embd_inp(h->model);
    const int32_t max_chunk = std::max<int32_t>(1, static_cast<int32_t>(llama_n_batch(h->ctx)));
    int32_t offset = 0;
    while (offset < n_rows) {
        const int32_t chunk = std::min<int32_t>(max_chunk, n_rows - offset);
        const bool is_last_chunk = (offset + chunk >= n_rows);
        std::vector<llama_pos> pos_vec(chunk);
        std::vector<int32_t> n_seq_vec(chunk, 1);
        llama_seq_id seq_val = static_cast<llama_seq_id>(seq_id);
        std::vector<llama_seq_id *> seq_ptr_vec(chunk, &seq_val);
        std::vector<int8_t> logits_vec(chunk, 0);
        for (int32_t i = 0; i < chunk; ++i) {
            pos_vec[i] = static_cast<llama_pos>(start_pos + offset + i);
        }
        if (need_last_logit && is_last_chunk) {
            logits_vec[chunk - 1] = 1;
        }

        llama_batch batch = {};
        batch.n_tokens = chunk;
        batch.token = nullptr;
        batch.embd = embd_ptr + static_cast<size_t>(offset) * static_cast<size_t>(n_embd);
        batch.pos = pos_vec.data();
        batch.n_seq_id = n_seq_vec.data();
        batch.seq_id = seq_ptr_vec.data();
        batch.logits = logits_vec.data();

        const int32_t rc = llama_decode(h->ctx, batch);
        if (rc != 0) {
            h->last_logit_seq_id = -1;
            bool rb_ok = true;
            if (prev_pmax < static_cast<llama_pos>(start_pos) || offset > 0) {
                rb_ok = seq_rm_internal(h, seq_id, start_pos, -1, false);
            }
            if (!rb_ok) {
                set_last_error(h, DUPLEX_KV_ERR_ROLLBACK_FAILED,
                               "decode_embd: llama_decode failed and partial rollback failed");
            } else {
                set_last_error(h, DUPLEX_KV_ERR_DECODE_FAILED, "decode_embd: llama_decode failed");
            }
            return -1;
        }
        offset += chunk;
    }
    h->last_logit_seq_id = need_last_logit ? seq_id : -1;
    return start_pos + n_rows;
}

static int32_t eval_audio_batch_reencode(
    duplex_kv_handle * h,
    int32_t seq_id,
    AudioSeqState & st,
    int32_t * out_n_rows) {
    if (st.pcm_accum.empty()) {
        return st.start_pos;
    }
    mtmd::bitmap_ptr bmp(mtmd_bitmap_init_from_audio(st.pcm_accum.size(), st.pcm_accum.data()));
    if (!bmp) {
        set_last_error(h, DUPLEX_KV_ERR_MEDIA_FAILED, "audio_batch: failed to create audio bitmap");
        return -5;
    }
    const char * marker = mtmd_get_marker(h->mctx);
    if (!marker || !*marker) {
        marker = mtmd_default_marker();
    }
    if (!marker || !*marker) {
        set_last_error(h, DUPLEX_KV_ERR_MEDIA_FAILED, "audio_batch: media marker unavailable");
        return -5;
    }
    std::string prompt_with_marker = st.open_prefix;
    if (prompt_with_marker.find(marker) == std::string::npos) {
        prompt_with_marker += marker;
    }

    mtmd_input_text inp = {};
    inp.text = prompt_with_marker.c_str();
    inp.text_len = prompt_with_marker.size();
    inp.add_special = false;
    inp.parse_special = true;

    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    if (!chunks) {
        set_last_error(h, DUPLEX_KV_ERR_MEDIA_FAILED, "audio_batch: failed to allocate input chunks");
        return -5;
    }
    const mtmd_bitmap * bitmaps[1] = {bmp.get()};
    const int32_t tok_rc = mtmd_tokenize(h->mctx, chunks.get(), &inp, bitmaps, 1);
    bmp.reset();
    if (tok_rc != 0) {
        set_last_error(h, DUPLEX_KV_ERR_TOKENIZE_FAILED, "audio_batch: mtmd_tokenize failed");
        return -6;
    }

    // Validate KV capacity and non-causal ubatch fit BEFORE wiping prior audio KV at st.start_pos.
    const size_t tokens = mtmd_helper_get_n_tokens(chunks.get());
    const llama_pos positions = mtmd_helper_get_n_pos(chunks.get());
    if (!tokens || positions <= 0) {
        set_last_error(h, DUPLEX_KV_ERR_TOKENIZE_FAILED, "audio_batch: empty tokenized chunks");
        return -6;
    }
    if (!has_kv_budget_after_rollback(h, seq_id, st.start_pos, tokens, static_cast<size_t>(positions))) {
        set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "audio_batch: insufficient KV capacity");
        return -9;
    }
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_decode_use_non_causal(h->mctx, chunk) &&
            mtmd_input_chunk_get_n_tokens(chunk) > llama_n_ubatch(h->ctx)) {
            set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "audio_batch: non-causal chunk exceeds n_ubatch");
            return -9;
        }
    }

    if (!seq_rm_internal(h, seq_id, st.start_pos, -1, false)) {
        set_last_error(h, DUPLEX_KV_ERR_ROLLBACK_FAILED, "audio_batch: failed to rollback prior audio KV");
        return -4;
    }

    llama_pos new_n_past = static_cast<llama_pos>(st.start_pos);
    h->last_logit_seq_id = -1;
    const int32_t eval_rc = mtmd_helper_eval_chunks(
        h->mctx,
        h->ctx,
        chunks.get(),
        static_cast<llama_pos>(st.start_pos),
        static_cast<llama_seq_id>(seq_id),
        static_cast<int32_t>(llama_n_batch(h->ctx)),
        false,
        &new_n_past);
    if (eval_rc != 0 || new_n_past <= static_cast<llama_pos>(st.start_pos)) {
        const bool rb_ok = seq_rm_internal(h, seq_id, st.start_pos, -1, false);
        st.last_encoded_samples = 0;
        st.last_kv_pos = st.start_pos;
        set_last_error(h,
                       rb_ok ? DUPLEX_KV_ERR_DECODE_FAILED : DUPLEX_KV_ERR_ROLLBACK_FAILED,
                       rb_ok ? "audio_batch: mtmd_helper_eval_chunks failed"
                             : "audio_batch: eval failed and rollback failed");
        return -7;
    }

    const int32_t new_pos = static_cast<int32_t>(new_n_past);
    if (tokens > static_cast<size_t>(positions)) {
        h->extra_slot_spans[seq_id].push_back(
            ExtraSlotSpan{st.start_pos, new_pos, tokens - static_cast<size_t>(positions)});
    }
    st.last_encoded_samples = st.pcm_accum.size();
    st.last_kv_pos = new_pos;
    if (out_n_rows) {
        *out_n_rows = std::max<int32_t>(1, new_pos - st.start_pos);
    }
    return new_pos;
}

extern "C" {

DUPLEX_KV_API int32_t duplex_kv_api_version(void) {
    return DUPLEX_KV_SHIM_API_VERSION;
}

DUPLEX_KV_API void duplex_kv_set_global_log_enabled(int32_t enabled) {
    try {
        if (enabled != 0) {
            llama_log_set(nullptr, nullptr);
            mtmd_log_set(nullptr, nullptr);
        } else {
            llama_log_set(noop_log_cb, nullptr);
            mtmd_log_set(noop_log_cb, nullptr);
        }
    } catch (...) {
    }
}

DUPLEX_KV_API int32_t duplex_kv_get_last_error(duplex_kv_handle * h) {
    if (!h) {
        return static_cast<int32_t>(DUPLEX_KV_ERR_INVALID_ARG);
    }
    return h->last_error;
}

DUPLEX_KV_API const char * duplex_kv_get_last_error_message(duplex_kv_handle * h) {
    if (!h) {
        return "invalid handle";
    }
    return h->last_error_msg.c_str();
}

DUPLEX_KV_API void duplex_kv_clear_last_error(duplex_kv_handle * h) {
    clear_last_error(h);
}

DUPLEX_KV_API duplex_kv_create_params duplex_kv_create_params_default(void) {
    duplex_kv_create_params p = {};
    p.model_path = nullptr;
    p.mmproj_path = nullptr;
    p.backend_dir = nullptr;
    p.n_ctx = 6144;
    p.n_batch = 0;
    p.n_ubatch = 0;
    p.n_seq_max = 2;
    p.n_gpu_layers = 99;
    p.swa_full = 1;
    p.kv_unified = 0;
    p.image_max_tokens = 0;
    p.max_audio_batch_sec = 60;
    p.verbose = 0;
    return p;
}

DUPLEX_KV_API duplex_kv_handle * duplex_kv_create_ex(
    const duplex_kv_create_params * params,
    char * err_buf,
    int32_t err_buf_len) {
    if (!params || !params->model_path || params->model_path[0] == '\0') {
        set_err(err_buf, err_buf_len, "model_path is required");
        return nullptr;
    }

    duplex_kv_handle * h = nullptr;
    try {
        ensure_backends_loaded(params->backend_dir);

        h = new duplex_kv_handle();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = params->n_gpu_layers;
        h->model = llama_model_load_from_file(params->model_path, mparams);
        if (!h->model) {
            set_err(err_buf, err_buf_len, std::string("Failed to load GGUF model: ") + params->model_path);
            duplex_kv_destroy(h);
            return nullptr;
        }
        h->vocab = llama_model_get_vocab(h->model);

        const bool has_mmproj = (params->mmproj_path && params->mmproj_path[0] != '\0');
        const uint32_t req_ctx = static_cast<uint32_t>(params->n_ctx > 0 ? params->n_ctx : 6144);
        const uint32_t req_batch = (params->n_batch > 0)
                                       ? std::min<uint32_t>(req_ctx, static_cast<uint32_t>(params->n_batch))
                                       : std::min<uint32_t>(req_ctx, 1024u);
        const uint32_t default_ubatch = has_mmproj ? req_batch : std::min<uint32_t>(512u, req_batch);
        const uint32_t req_ubatch = (params->n_ubatch > 0)
                                        ? std::min<uint32_t>(req_batch, static_cast<uint32_t>(params->n_ubatch))
                                        : default_ubatch;

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = req_ctx;
        cparams.n_batch = std::max<uint32_t>(1u, req_batch);
        cparams.n_ubatch = std::max<uint32_t>(1u, req_ubatch);
        cparams.n_seq_max = static_cast<uint32_t>(params->n_seq_max > 0 ? params->n_seq_max : 2);
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.offload_kqv = true;
        cparams.swa_full = (params->swa_full != 0);
        cparams.kv_unified = (params->kv_unified != 0);
        h->kv_unified = cparams.kv_unified;

        h->ctx = llama_init_from_model(h->model, cparams);
        if (!h->ctx) {
            set_err(err_buf, err_buf_len, "Failed to create llama_context");
            duplex_kv_destroy(h);
            return nullptr;
        }
        h->mem = llama_get_memory(h->ctx);
        h->n_batch = static_cast<int32_t>(llama_n_batch(h->ctx));
        h->n_ubatch = static_cast<int32_t>(llama_n_ubatch(h->ctx));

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
                const bool probe_partial = llama_memory_seq_rm(h->mem, 0, 1, -1);
                h->support_seq_remove = llama_memory_seq_rm(h->mem, 0, 0, -1);
                // SWA models without swa_full cannot roll back past the sliding window horizon in long runs.
                const bool swa_unbounded_ok = (llama_model_n_swa(h->model) <= 0) || cparams.swa_full;
                h->support_partial_rollback = probe_partial && swa_unbounded_ok;
            } else {
                h->support_state_snapshot = false;
                h->support_partial_rollback = false;
                h->support_seq_remove = false;
            }
            llama_memory_clear(h->mem, true);
        }

        if (has_mmproj) {
            mtmd_context_params mcparams = mtmd_context_params_default();
            mcparams.use_gpu = true;
            mcparams.warmup = true;
            mcparams.print_timings = false;
            if (params->image_max_tokens > 0) {
                mcparams.image_max_tokens = params->image_max_tokens;
            }
            h->mctx = mtmd_init_from_file(params->mmproj_path, h->model, mcparams);
            if (!h->mctx) {
                set_err(err_buf, err_buf_len, std::string("Failed to load mmproj: ") + params->mmproj_path);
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

                // Discover the model's native audio-begin marker tokens so streaming turns
                // never duplicate <aud_beg> if audio_open_prefix already ends with it.
                if (h->support_stream) {
                    const char * marker = mtmd_get_marker(h->mctx);
                    if (!marker || !*marker) {
                        marker = mtmd_default_marker();
                    }
                    if (marker && *marker) {
                        mtmd::bitmap_ptr placeholder(mtmd_bitmap_init_from_audio(
                            static_cast<size_t>(std::max<int32_t>(1600, h->sample_rate / 2)),
                            nullptr));
                        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
                        if (placeholder && chunks) {
                            mtmd_input_text inp = {};
                            inp.text = marker;
                            inp.text_len = std::strlen(marker);
                            inp.add_special = false;
                            inp.parse_special = true;
                            const mtmd_bitmap * bmps[1] = {placeholder.get()};
                            if (mtmd_tokenize(h->mctx, chunks.get(), &inp, bmps, 1) == 0 &&
                                mtmd_input_chunks_size(chunks.get()) >= 2) {
                                const mtmd_input_chunk * first = mtmd_input_chunks_get(chunks.get(), 0);
                                if (first && mtmd_input_chunk_get_type(first) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                                    size_t n_tok = 0;
                                    const llama_token * tptr = mtmd_input_chunk_get_tokens_text(first, &n_tok);
                                    if (tptr && n_tok > 0) {
                                        h->stream_aud_beg_tokens.assign(tptr, tptr + n_tok);
                                    }
                                }
                            }
                        }
                    }
                }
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

        const int32_t max_sec = (params->max_audio_batch_sec > 0) ? params->max_audio_batch_sec : 60;
        h->max_audio_batch_samples = static_cast<size_t>(h->sample_rate) * static_cast<size_t>(max_sec);
        clear_last_error(h);
        return h;
    } catch (const std::exception & e) {
        set_err(err_buf, err_buf_len, std::string("Exception in duplex_kv_create: ") + e.what());
        duplex_kv_destroy(h);
        return nullptr;
    } catch (...) {
        set_err(err_buf, err_buf_len, "Unknown exception in duplex_kv_create");
        duplex_kv_destroy(h);
        return nullptr;
    }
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
    duplex_kv_create_params p = duplex_kv_create_params_default();
    p.model_path = model_path;
    p.mmproj_path = mmproj_path;
    p.backend_dir = backend_dir;
    p.n_ctx = n_ctx;
    p.n_seq_max = n_seq_max;
    p.n_gpu_layers = n_gpu_layers;
    p.swa_full = swa_full;
    p.verbose = verbose;
    return duplex_kv_create_ex(&p, err_buf, err_buf_len);
}

DUPLEX_KV_API void duplex_kv_destroy(duplex_kv_handle * h) {
    if (!h) {
        return;
    }
    try {
        clear_all_seq_tracking(h);
        free_all_samplers(h);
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
    } catch (...) {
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

DUPLEX_KV_API int32_t duplex_kv_get_n_ctx(duplex_kv_handle * h) {
    return (h && h->ctx) ? static_cast<int32_t>(llama_n_ctx(h->ctx)) : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_n_ctx_seq(duplex_kv_handle * h) {
    return (h && h->ctx) ? static_cast<int32_t>(llama_n_ctx_seq(h->ctx)) : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_n_batch(duplex_kv_handle * h) {
    return (h && h->ctx) ? static_cast<int32_t>(llama_n_batch(h->ctx)) : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_n_ubatch(duplex_kv_handle * h) {
    return (h && h->ctx) ? static_cast<int32_t>(llama_n_ubatch(h->ctx)) : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_n_seq_max(duplex_kv_handle * h) {
    return (h && h->ctx) ? static_cast<int32_t>(llama_n_seq_max(h->ctx)) : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_kv_unified(duplex_kv_handle * h) {
    return (h && h->kv_unified) ? 1 : 0;
}

DUPLEX_KV_API int32_t duplex_kv_get_meta_str(
    duplex_kv_handle * h,
    const char * key,
    char * out_buf,
    int32_t out_len) {
    if (!h || !h->model || !key || !out_buf || out_len <= 0) {
        return -1;
    }
    try {
        return llama_model_meta_val_str(h->model, key, out_buf, static_cast<size_t>(out_len));
    } catch (...) {
        return -1;
    }
}

DUPLEX_KV_API int32_t duplex_kv_get_default_media_marker(
    duplex_kv_handle * h,
    char * out_buf,
    int32_t out_len) {
    if (!h || !out_buf || out_len <= 0) {
        return -1;
    }
    const char * marker = (h->mctx && mtmd_get_marker(h->mctx)) ? mtmd_get_marker(h->mctx) : mtmd_default_marker();
    if (!marker) {
        return -1;
    }
    const size_t full_len = std::strlen(marker);
    if (full_len + 1 > static_cast<size_t>(out_len)) {
        out_buf[0] = '\0';
        return -1;
    }
    std::memcpy(out_buf, marker, full_len);
    out_buf[full_len] = '\0';
    return static_cast<int32_t>(full_len);
}

DUPLEX_KV_API int32_t duplex_kv_tokenize(
    duplex_kv_handle * h,
    const char * text,
    int32_t text_len,
    int32_t * out_tokens,
    int32_t max_tokens,
    int32_t add_special,
    int32_t parse_special) {
    if (!h || !h->vocab || !text || max_tokens < 0 || (max_tokens > 0 && !out_tokens)) {
        return -1;
    }
    try {
        return llama_tokenize(
            h->vocab,
            text,
            text_len,
            reinterpret_cast<llama_token *>(out_tokens),
            max_tokens,
            add_special != 0,
            parse_special != 0);
    } catch (...) {
        return -1;
    }
}

DUPLEX_KV_API int32_t duplex_kv_token_to_piece(
    duplex_kv_handle * h,
    int32_t token_id,
    char * out_buf,
    int32_t out_len) {
    if (!h || !h->vocab || !out_buf || out_len <= 0) {
        return -1;
    }
    try {
        return llama_token_to_piece(h->vocab, static_cast<llama_token>(token_id), out_buf, out_len, 0, true);
    } catch (...) {
        return -1;
    }
}

DUPLEX_KV_API int32_t duplex_kv_is_eog(duplex_kv_handle * h, int32_t token_id) {
    if (!h || !h->vocab) {
        return 0;
    }
    return llama_vocab_is_eog(h->vocab, static_cast<llama_token>(token_id)) ? 1 : 0;
}

DUPLEX_KV_API void duplex_kv_memory_clear(duplex_kv_handle * h) {
    if (!h || !h->mem) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "memory_clear: context memory unavailable");
        }
        return;
    }
    clear_last_error(h);
    try {
        clear_all_seq_tracking(h);
        free_all_samplers(h);
        llama_memory_clear(h->mem, true);
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "memory_clear: exception caught");
    }
}

DUPLEX_KV_API int32_t duplex_kv_seq_rm(duplex_kv_handle * h, int32_t seq_id, int32_t p0, int32_t p1) {
    if (!h || !h->mem) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "seq_rm: invalid handle or memory");
        }
        return 0;
    }
    clear_last_error(h);
    if (seq_id >= 0 && !is_valid_seq_id(h, seq_id)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "seq_rm: invalid seq_id");
        return 0;
    }
    try {
        const bool ok = seq_rm_internal(h, seq_id, p0, p1, true);
        if (!ok) {
            set_last_error(h, DUPLEX_KV_ERR_ROLLBACK_FAILED, "seq_rm: llama_memory_seq_rm returned false");
        }
        return ok ? 1 : 0;
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "seq_rm: exception caught");
        return 0;
    }
}

DUPLEX_KV_API int32_t duplex_kv_get_seq_pos_min(duplex_kv_handle * h, int32_t seq_id) {
    if (!is_valid_seq_id(h, seq_id) || !h->mem) {
        return -1;
    }
    return static_cast<int32_t>(llama_memory_seq_pos_min(h->mem, static_cast<llama_seq_id>(seq_id)));
}

DUPLEX_KV_API int32_t duplex_kv_get_seq_pos_max(duplex_kv_handle * h, int32_t seq_id) {
    if (!is_valid_seq_id(h, seq_id) || !h->mem) {
        return -1;
    }
    return static_cast<int32_t>(llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id)));
}

DUPLEX_KV_API int32_t duplex_kv_get_seq_next_pos(duplex_kv_handle * h, int32_t seq_id) {
    if (!is_valid_seq_id(h, seq_id) || !h->mem) {
        return -1;
    }
    const llama_pos pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
    return (pmax < 0) ? 0 : (static_cast<int32_t>(pmax) + 1);
}

DUPLEX_KV_API int32_t duplex_kv_get_seq_state(duplex_kv_handle * h, int32_t seq_id) {
    if (!is_valid_seq_id(h, seq_id)) {
        return static_cast<int32_t>(DUPLEX_KV_SEQ_INVALID);
    }
    const auto aud_it = h->audio_states.find(seq_id);
    if (aud_it != h->audio_states.end() && aud_it->second.active) {
        return static_cast<int32_t>(DUPLEX_KV_SEQ_AUDIO_ACTIVE);
    }
    const auto txt_it = h->text_states.find(seq_id);
    if (txt_it != h->text_states.end() && txt_it->second.active) {
        return static_cast<int32_t>(DUPLEX_KV_SEQ_TEXT_ACTIVE);
    }
    return static_cast<int32_t>(DUPLEX_KV_SEQ_IDLE);
}

DUPLEX_KV_API int32_t duplex_kv_get_seq_remaining(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t current_pos) {
    if (!is_valid_seq_id(h, seq_id) || !h->mem || current_pos < 0) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "get_seq_remaining: invalid seq_id or current_pos");
        }
        return -1;
    }
    clear_last_error(h);
    try {
        const size_t rem = get_remaining_kv_slots(h, seq_id, current_pos);
        return static_cast<int32_t>(std::min<size_t>(rem, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "get_seq_remaining: exception caught");
        return -1;
    }
}

namespace {
constexpr uint32_t kSnapMagic   = 0x53585044u; // "DPXS"
constexpr uint32_t kSnapVersion = 1u;
constexpr size_t   kSnapHeaderFixedBytes = sizeof(uint32_t) * 3 + sizeof(uint64_t); // magic + ver + n_spans + raw_len
constexpr size_t   kSnapSpanBytes        = sizeof(int32_t) * 2 + sizeof(uint64_t);  // start_pos + end_pos + extra_slots
} // namespace

DUPLEX_KV_API size_t duplex_kv_state_seq_size(duplex_kv_handle * h, int32_t seq_id) {
    if (!is_valid_seq_id(h, seq_id)) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "state_seq_size: invalid seq_id");
        }
        return 0;
    }
    clear_last_error(h);
    try {
        const size_t raw_size = llama_state_seq_get_size(h->ctx, static_cast<llama_seq_id>(seq_id));
        if (raw_size == 0) {
            return 0;
        }
        size_t n_spans = 0;
        auto sp_it = h->extra_slot_spans.find(seq_id);
        if (sp_it != h->extra_slot_spans.end()) {
            n_spans = sp_it->second.size();
        }
        return kSnapHeaderFixedBytes + n_spans * kSnapSpanBytes + raw_size;
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "state_seq_size: exception caught");
        return 0;
    }
}

DUPLEX_KV_API size_t duplex_kv_state_seq_save(duplex_kv_handle * h, int32_t seq_id, uint8_t * dst, size_t size) {
    if (!is_valid_seq_id(h, seq_id) || !dst || size == 0) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "state_seq_save: invalid argument");
        }
        return 0;
    }
    clear_last_error(h);
    try {
        const std::vector<ExtraSlotSpan> * spans_ptr = nullptr;
        auto sp_it = h->extra_slot_spans.find(seq_id);
        if (sp_it != h->extra_slot_spans.end()) {
            spans_ptr = &sp_it->second;
        }
        const uint32_t n_spans = spans_ptr ? static_cast<uint32_t>(spans_ptr->size()) : 0u;
        const size_t header_bytes = kSnapHeaderFixedBytes + static_cast<size_t>(n_spans) * kSnapSpanBytes;
        const size_t raw_req = llama_state_seq_get_size(h->ctx, static_cast<llama_seq_id>(seq_id));
        if (raw_req == 0 || size < header_bytes + raw_req) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "state_seq_save: destination buffer too small or state unavailable");
            return 0;
        }
        const size_t written = llama_state_seq_get_data(
            h->ctx, dst + header_bytes, size - header_bytes, static_cast<llama_seq_id>(seq_id));
        if (written == 0) {
            set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "state_seq_save: failed to serialize sequence state");
            return 0;
        }
        size_t off = 0;
        const uint32_t magic = kSnapMagic;
        const uint32_t ver = kSnapVersion;
        const uint64_t raw_len = static_cast<uint64_t>(written);
        std::memcpy(dst + off, &magic, sizeof(magic));
        off += sizeof(magic);
        std::memcpy(dst + off, &ver, sizeof(ver));
        off += sizeof(ver);
        std::memcpy(dst + off, &n_spans, sizeof(n_spans));
        off += sizeof(n_spans);
        std::memcpy(dst + off, &raw_len, sizeof(raw_len));
        off += sizeof(raw_len);
        if (spans_ptr) {
            for (const ExtraSlotSpan & sp : *spans_ptr) {
                const uint64_t ex = static_cast<uint64_t>(sp.extra_slots);
                std::memcpy(dst + off, &sp.start_pos, sizeof(sp.start_pos));
                off += sizeof(sp.start_pos);
                std::memcpy(dst + off, &sp.end_pos, sizeof(sp.end_pos));
                off += sizeof(sp.end_pos);
                std::memcpy(dst + off, &ex, sizeof(ex));
                off += sizeof(ex);
            }
        }
        return header_bytes + written;
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "state_seq_save: exception caught");
        return 0;
    }
}

DUPLEX_KV_API size_t duplex_kv_state_seq_load(duplex_kv_handle * h, int32_t seq_id, const uint8_t * src, size_t size) {
    if (!is_valid_seq_id(h, seq_id) || !src || size == 0) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "state_seq_load: invalid argument");
        }
        return 0;
    }
    clear_last_error(h);
    try {
        bool has_envelope = false;
        std::vector<ExtraSlotSpan> restored_spans;
        const uint8_t * raw_src = src;
        size_t raw_size = size;
        size_t header_bytes = 0;

        if (size >= kSnapHeaderFixedBytes) {
            uint32_t magic = 0;
            uint32_t ver = 0;
            std::memcpy(&magic, src, sizeof(magic));
            std::memcpy(&ver, src + sizeof(uint32_t), sizeof(ver));
            if (magic == kSnapMagic && ver == kSnapVersion) {
                uint32_t n_spans = 0;
                uint64_t raw_len = 0;
                std::memcpy(&n_spans, src + sizeof(uint32_t) * 2, sizeof(n_spans));
                std::memcpy(&raw_len, src + sizeof(uint32_t) * 3, sizeof(raw_len));
                const uint64_t spans_bytes = static_cast<uint64_t>(n_spans) * static_cast<uint64_t>(kSnapSpanBytes);
                if (spans_bytes > static_cast<uint64_t>(size - kSnapHeaderFixedBytes)) {
                    set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "state_seq_load: corrupt snapshot span header");
                    return 0;
                }
                header_bytes = kSnapHeaderFixedBytes + static_cast<size_t>(spans_bytes);
                if (raw_len == 0 || raw_len > static_cast<uint64_t>(size - header_bytes)) {
                    set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "state_seq_load: corrupt snapshot payload length");
                    return 0;
                }
                restored_spans.reserve(n_spans);
                size_t off = kSnapHeaderFixedBytes;
                for (uint32_t i = 0; i < n_spans; ++i) {
                    ExtraSlotSpan sp;
                    uint64_t ex = 0;
                    std::memcpy(&sp.start_pos, src + off, sizeof(sp.start_pos));
                    off += sizeof(sp.start_pos);
                    std::memcpy(&sp.end_pos, src + off, sizeof(sp.end_pos));
                    off += sizeof(sp.end_pos);
                    std::memcpy(&ex, src + off, sizeof(ex));
                    off += sizeof(ex);
                    sp.extra_slots = static_cast<size_t>(ex);
                    restored_spans.push_back(sp);
                }
                raw_src = src + header_bytes;
                raw_size = static_cast<size_t>(raw_len);
                has_envelope = true;
            }
        }

        const size_t loaded = llama_state_seq_set_data(h->ctx, raw_src, raw_size, static_cast<llama_seq_id>(seq_id));
        if (loaded > 0) {
            auto aud_it = h->audio_states.find(seq_id);
            if (aud_it != h->audio_states.end()) {
                free_audio_seq(aud_it->second);
            }
            auto txt_it = h->text_states.find(seq_id);
            if (txt_it != h->text_states.end()) {
                txt_it->second.tokens.clear();
                txt_it->second.active = false;
            }
            if (has_envelope && !restored_spans.empty()) {
                h->extra_slot_spans[seq_id] = std::move(restored_spans);
            } else {
                h->extra_slot_spans.erase(seq_id);
            }
            if (h->last_logit_seq_id == seq_id) {
                h->last_logit_seq_id = -1;
            }
            return has_envelope ? (header_bytes + loaded) : loaded;
        } else {
            set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "state_seq_load: failed to restore sequence state");
            return 0;
        }
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "state_seq_load: exception caught");
        return 0;
    }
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
    clear_last_error(h);
    try {
        return decode_tokens_internal(h, tokens, n_tokens, start_pos, seq_id, need_last_logit != 0);
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "decode_tokens: exception caught");
        return -1;
    }
}

DUPLEX_KV_API int32_t duplex_kv_get_logits_subset(
    duplex_kv_handle * h,
    const int32_t * token_ids,
    int32_t n_ids,
    float * out_logits) {
    if (!h || !h->ctx || !h->vocab || !token_ids || !out_logits || n_ids <= 0) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "get_logits_subset: invalid argument");
        }
        return -1;
    }
    clear_last_error(h);
    const float * logits = llama_get_logits_ith(h->ctx, -1);
    if (!logits) {
        set_last_error(h, DUPLEX_KV_ERR_NO_LOGITS, "get_logits_subset: no logits available");
        return -2;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(h->vocab);
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t tid = token_ids[i];
        if (tid < 0 || tid >= n_vocab) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "get_logits_subset: token_id out of vocab range");
            return -3;
        }
        out_logits[i] = logits[tid];
    }
    return 0;
}

DUPLEX_KV_API int32_t duplex_kv_sample_next_seq(
    duplex_kv_handle * h,
    int32_t seq_id,
    float temperature,
    int32_t top_k,
    uint32_t seed) {
    if (!is_valid_seq_id(h, seq_id)) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "sample_next_seq: invalid handle or seq_id");
        }
        return -1;
    }
    clear_last_error(h);
    if (!llama_get_logits_ith(h->ctx, -1)) {
        set_last_error(h, DUPLEX_KV_ERR_NO_LOGITS, "sample_next_seq: no logits available");
        return -2;
    }
    if (h->last_logit_seq_id != seq_id) {
        set_last_error(h, DUPLEX_KV_ERR_NO_LOGITS,
                       "sample_next_seq: last decoded logits do not belong to requested seq_id");
        return -2;
    }
    try {
        const float temp_q = (temperature <= 0.05f) ? 0.0f : std::round(temperature * 1000.0f) / 1000.0f;
        const int32_t k_q = std::max<int32_t>(1, top_k);
        SeqSamplerState & ss = h->samplers[seq_id];
        const bool seed_changed = (seed != ss.seed);

        if (!ss.sampler || ss.temp != temp_q || ss.top_k != k_q || seed_changed) {
            if (ss.sampler) {
                llama_sampler_free(ss.sampler);
                ss.sampler = nullptr;
            }
            const uint32_t eff_seed = (seed != 0) ? seed : LLAMA_DEFAULT_SEED;
            llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
            sparams.no_perf = true;
            ss.sampler = llama_sampler_chain_init(sparams);
            if (!ss.sampler) {
                set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "sample_next_seq: failed to initialize sampler chain");
                return -1;
            }
            if (temp_q <= 0.0f) {
                llama_sampler_chain_add(ss.sampler, llama_sampler_init_greedy());
            } else {
                llama_sampler_chain_add(ss.sampler, llama_sampler_init_top_k(k_q));
                llama_sampler_chain_add(ss.sampler, llama_sampler_init_temp(temp_q));
                llama_sampler_chain_add(ss.sampler, llama_sampler_init_dist(eff_seed));
            }
            ss.temp = temp_q;
            ss.top_k = k_q;
            ss.seed = seed;
        }

        return static_cast<int32_t>(llama_sampler_sample(ss.sampler, h->ctx, -1));
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "sample_next_seq: exception caught");
        return -1;
    }
}

DUPLEX_KV_API int32_t duplex_kv_sample_next(
    duplex_kv_handle * h,
    float temperature,
    int32_t top_k,
    uint32_t seed) {
    const int32_t target_seq = (h && h->last_logit_seq_id >= 0) ? h->last_logit_seq_id : 0;
    return duplex_kv_sample_next_seq(h, target_seq, temperature, top_k, seed);
}

DUPLEX_KV_API int32_t duplex_kv_sample_next_biased_seq(
    duplex_kv_handle * h,
    int32_t seq_id,
    float temperature,
    int32_t top_k,
    uint32_t seed,
    const int32_t * bias_token_ids,
    const float * bias_values,
    int32_t n_biases) {
    if (!is_valid_seq_id(h, seq_id) || !h->vocab) {
        if (h) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "sample_next_biased_seq: invalid handle or seq_id");
        }
        return -1;
    }
    clear_last_error(h);
    if (n_biases < 0 || (n_biases > 0 && (!bias_token_ids || !bias_values))) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "sample_next_biased_seq: invalid bias arrays");
        return -1;
    }
    if (n_biases == 0) {
        return duplex_kv_sample_next_seq(h, seq_id, temperature, top_k, seed);
    }
    if (!llama_get_logits_ith(h->ctx, -1)) {
        set_last_error(h, DUPLEX_KV_ERR_NO_LOGITS, "sample_next_biased_seq: no logits available");
        return -2;
    }
    if (h->last_logit_seq_id != seq_id) {
        set_last_error(h, DUPLEX_KV_ERR_NO_LOGITS,
                       "sample_next_biased_seq: last decoded logits do not belong to requested seq_id");
        return -2;
    }
    try {
        const int32_t n_vocab = llama_vocab_n_tokens(h->vocab);
        std::vector<llama_logit_bias> biases;
        biases.reserve(static_cast<size_t>(n_biases));
        for (int32_t i = 0; i < n_biases; ++i) {
            const int32_t tid = bias_token_ids[i];
            if (tid >= 0 && tid < n_vocab) {
                biases.push_back(llama_logit_bias{static_cast<llama_token>(tid), bias_values[i]});
            }
        }
        if (biases.empty()) {
            return duplex_kv_sample_next_seq(h, seq_id, temperature, top_k, seed);
        }

        const float temp_q = (temperature <= 0.05f) ? 0.0f : std::round(temperature * 1000.0f) / 1000.0f;
        const int32_t k_q = std::max<int32_t>(1, top_k);
        const uint32_t eff_seed = (seed != 0) ? seed : LLAMA_DEFAULT_SEED;

        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        llama_sampler * chain = llama_sampler_chain_init(sparams);
        if (!chain) {
            set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "sample_next_biased_seq: failed to init sampler chain");
            return -1;
        }
        llama_sampler_chain_add(
            chain,
            llama_sampler_init_logit_bias(n_vocab, static_cast<int32_t>(biases.size()), biases.data()));
        if (temp_q <= 0.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(k_q));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temp_q));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(eff_seed));
        }
        const int32_t sampled = static_cast<int32_t>(llama_sampler_sample(chain, h->ctx, -1));
        llama_sampler_free(chain);
        return sampled;
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "sample_next_biased_seq: exception caught");
        return -1;
    }
}

DUPLEX_KV_API int32_t duplex_kv_sample_next_biased(
    duplex_kv_handle * h,
    float temperature,
    int32_t top_k,
    uint32_t seed,
    const int32_t * bias_token_ids,
    const float * bias_values,
    int32_t n_biases) {
    const int32_t target_seq = (h && h->last_logit_seq_id >= 0) ? h->last_logit_seq_id : 0;
    return duplex_kv_sample_next_biased_seq(
        h, target_seq, temperature, top_k, seed, bias_token_ids, bias_values, n_biases);
}

DUPLEX_KV_API int32_t duplex_kv_sampler_reset(duplex_kv_handle * h, int32_t seq_id) {
    if (!h || !h->ctx) {
        return -1;
    }
    clear_last_error(h);
    if (seq_id < 0) {
        free_all_samplers(h);
        return 0;
    }
    if (!is_valid_seq_id(h, seq_id)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "sampler_reset: invalid seq_id");
        return -1;
    }
    free_seq_sampler(h, seq_id);
    return 0;
}

DUPLEX_KV_API int32_t duplex_kv_image_rgb(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t current_pos,
    const uint8_t * rgb,
    int32_t width,
    int32_t height) {
    if (!h) {
        return -1;
    }
    clear_last_error(h);
    if (!is_valid_seq_id(h, seq_id) || !rgb || current_pos < 0 ||
        static_cast<uint32_t>(current_pos) >= llama_n_ctx_seq(h->ctx)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "image_rgb: invalid seq_id, buffer, or current_pos");
        return -1;
    }
    if (!duplex_kv_supports_vision(h)) {
        set_last_error(h, DUPLEX_KV_ERR_UNSUPPORTED, "image_rgb: vision is not supported");
        return -2;
    }
    constexpr int32_t max_dim = 4096;
    if (width <= 0 || height <= 0 || width > max_dim || height > max_dim) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "image_rgb: width/height out of [1, 4096]");
        return -3;
    }
    // A later sync could roll back the image along with the tracked suffix.
    const auto audio = h->audio_states.find(seq_id);
    const auto text = h->text_states.find(seq_id);
    if ((audio != h->audio_states.end() && audio->second.active) ||
        (text != h->text_states.end() && text->second.active)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "image_rgb: cannot append image during active audio/text turn");
        return -1;
    }

    try {
        mtmd_input_text input = {};
        input.text = mtmd_get_marker(h->mctx);
        if (!input.text || !*input.text) {
            set_last_error(h, DUPLEX_KV_ERR_MEDIA_FAILED, "image_rgb: media marker unavailable");
            return -4;
        }
        input.text_len = std::strlen(input.text);
        input.parse_special = true;
        mtmd::bitmap_ptr bitmap(mtmd_bitmap_init(width, height, rgb));
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        if (!bitmap || !chunks) {
            set_last_error(h, DUPLEX_KV_ERR_MEDIA_FAILED, "image_rgb: failed to allocate bitmap or chunks");
            return -4;
        }
        const mtmd_bitmap * bitmaps[] = {bitmap.get()};
        if (mtmd_tokenize(h->mctx, chunks.get(), &input, bitmaps, 1) != 0) {
            set_last_error(h, DUPLEX_KV_ERR_TOKENIZE_FAILED, "image_rgb: mtmd_tokenize failed");
            return -5;
        }
        bitmap.reset();

        // M-RoPE can consume more KV slots than temporal positions.
        const size_t tokens = mtmd_helper_get_n_tokens(chunks.get());
        const llama_pos positions = mtmd_helper_get_n_pos(chunks.get());
        if (!tokens || positions <= 0 ||
            !has_kv_budget(h, seq_id, current_pos, tokens, static_cast<size_t>(positions))) {
            set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "image_rgb: insufficient KV capacity");
            return -6;
        }
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_decode_use_non_causal(h->mctx, chunk) &&
                mtmd_input_chunk_get_n_tokens(chunk) > llama_n_ubatch(h->ctx)) {
                set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "image_rgb: non-causal image chunk exceeds n_ubatch");
                return -6;
            }
        }

        llama_pos next = current_pos;
        h->last_logit_seq_id = -1;
        if (mtmd_helper_eval_chunks(h->mctx, h->ctx, chunks.get(), current_pos,
                                    seq_id, llama_n_batch(h->ctx), false, &next) != 0 ||
            next <= current_pos) {
            const bool rb_ok = seq_rm_internal(h, seq_id, current_pos, -1, false);
            set_last_error(h,
                           rb_ok ? DUPLEX_KV_ERR_DECODE_FAILED : DUPLEX_KV_ERR_ROLLBACK_FAILED,
                           rb_ok ? "image_rgb: mtmd_helper_eval_chunks failed"
                                 : "image_rgb: eval failed and rollback failed");
            return -7;
        }
        if (tokens > static_cast<size_t>(positions)) {
            h->extra_slot_spans[seq_id].push_back(
                ExtraSlotSpan{current_pos, static_cast<int32_t>(next), tokens - static_cast<size_t>(positions)});
        }
        return static_cast<int32_t>(next);
    } catch (...) {
        const bool rb_ok = seq_rm_internal(h, seq_id, current_pos, -1, false);
        set_last_error(h,
                       rb_ok ? DUPLEX_KV_ERR_INTERNAL : DUPLEX_KV_ERR_ROLLBACK_FAILED,
                       rb_ok ? "image_rgb: exception caught"
                             : "image_rgb: exception caught and rollback failed");
        return -7;
    }
}

DUPLEX_KV_API int32_t duplex_kv_audio_begin(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t start_pos,
    int32_t step_ms,
    const char * audio_open_prefix) {
    if (!h) {
        return -1;
    }
    clear_last_error(h);
    if (!h->mctx || !mtmd_support_audio(h->mctx)) {
        set_last_error(h, DUPLEX_KV_ERR_UNSUPPORTED, "audio_begin: audio input is not supported");
        return -1;
    }
    if (!is_valid_seq_id(h, seq_id) ||
        start_pos < 0 || static_cast<uint32_t>(start_pos) >= llama_n_ctx_seq(h->ctx)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_begin: invalid seq_id or start_pos");
        return -1;
    }
    const auto txt_it = h->text_states.find(seq_id);
    if (txt_it != h->text_states.end() && txt_it->second.active) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "audio_begin: text turn is already active on seq_id");
        return -1;
    }

    try {
        AudioSeqState & st = h->audio_states[seq_id];
        free_audio_seq(st);

        st.start_pos = start_pos;
        st.stream_start_pos = start_pos;
        st.last_kv_pos = start_pos;
        st.step_ms = std::max<int32_t>(160, step_ms);
        st.open_prefix = audio_open_prefix ? audio_open_prefix : "";

        if (h->support_stream) {
            int32_t cur_pos = start_pos;
            if (!st.open_prefix.empty()) {
                std::vector<int32_t> toks;
                if (!tokenize_to_vec(h, st.open_prefix.c_str(), static_cast<int32_t>(st.open_prefix.size()), false, true, toks)) {
                    set_last_error(h, DUPLEX_KV_ERR_TOKENIZE_FAILED, "audio_begin: failed to tokenize open prefix");
                    return -2;
                }
                // Deduplicate trailing audio-begin marker if caller included it in audio_open_prefix,
                // because mtmd_audio_stream prepends aud_beg automatically on the first emitted step.
                const size_t beg_len = h->stream_aud_beg_tokens.size();
                if (beg_len > 0 && toks.size() >= beg_len &&
                    std::equal(h->stream_aud_beg_tokens.begin(),
                               h->stream_aud_beg_tokens.end(),
                               toks.end() - static_cast<std::ptrdiff_t>(beg_len))) {
                    toks.resize(toks.size() - beg_len);
                }
                if (!toks.empty()) {
                    cur_pos = decode_tokens_internal(h, toks.data(), static_cast<int32_t>(toks.size()), cur_pos, seq_id, false);
                    if (cur_pos < 0) {
                        return -2;
                    }
                }
            }
            mtmd_audio_stream_params sparams = mtmd_audio_stream_params_default();
            sparams.step_ms = st.step_ms;
            st.stream = mtmd_audio_stream_init(h->mctx, sparams);
            if (!st.stream) {
                bool rb_ok = true;
                if (cur_pos > start_pos) {
                    rb_ok = seq_rm_internal(h, seq_id, start_pos, -1, false);
                }
                set_last_error(h,
                               rb_ok ? DUPLEX_KV_ERR_MEDIA_FAILED : DUPLEX_KV_ERR_ROLLBACK_FAILED,
                               rb_ok ? "audio_begin: mtmd_audio_stream_init failed"
                                     : "audio_begin: stream init failed and prefix rollback failed");
                return -3;
            }
            st.stream_start_pos = cur_pos;
            st.last_kv_pos = cur_pos;
            st.stream_closed = false;
            st.active = true;
            return cur_pos;
        }

        // Re-encode mode: audio_open_prefix + media marker will be evaluated together on sync
        st.pcm_accum.reserve(static_cast<size_t>(h->sample_rate * 8));
        st.stream_closed = false;
        st.active = true;
        return start_pos;
    } catch (...) {
        auto it = h->audio_states.find(seq_id);
        if (it != h->audio_states.end()) {
            free_audio_seq(it->second);
        }
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "audio_begin: exception caught");
        return -3;
    }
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
    if (!h) {
        return -1;
    }
    clear_last_error(h);
    if (!h->mctx || !is_valid_seq_id(h, seq_id) || current_pos < 0 ||
        static_cast<uint32_t>(current_pos) > llama_n_ctx_seq(h->ctx) ||
        n_samples < 0 || (n_samples > 0 && !pcm_f32)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_push_and_sync: invalid argument or current_pos");
        return -1;
    }
    auto it = h->audio_states.find(seq_id);
    if (it == h->audio_states.end() || !it->second.active) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "audio_push_and_sync: audio turn is not active");
        return -2;
    }
    AudioSeqState & st = it->second;
    if (st.stream_closed) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "audio_push_and_sync: audio stream already closed by end_stream flush");
        return -2;
    }

    try {
        if (h->support_stream) {
            if (!st.stream) {
                set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "audio_push_and_sync: stream handle is null");
                return -3;
            }
            if (current_pos < st.stream_start_pos) {
                set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_push_and_sync: current_pos precedes stream_start_pos");
                return -1;
            }
            if (pcm_f32 && n_samples > 0) {
                mtmd_audio_stream_push(st.stream, pcm_f32, static_cast<size_t>(n_samples));
            }
            const int32_t n_rows = mtmd_audio_stream_step(st.stream, LLAMA_TOKEN_NULL);
            if (n_rows < -1) {
                set_last_error(h, DUPLEX_KV_ERR_MEDIA_FAILED, "audio_push_and_sync: mtmd_audio_stream_step failed");
                return -8;
            }
            if (n_rows <= 0) {
                return current_pos;
            }
            int32_t decode_pos = current_pos;
            if (mtmd_audio_stream_is_seq_start(st.stream) && decode_pos > st.stream_start_pos) {
                if (!seq_rm_internal(h, seq_id, st.stream_start_pos, -1, false)) {
                    set_last_error(h, DUPLEX_KV_ERR_ROLLBACK_FAILED, "audio_push_and_sync: failed to rollback to stream_start_pos");
                    return -4;
                }
                decode_pos = st.stream_start_pos;
            }
            const float * embd_ptr = mtmd_audio_stream_get_output_embd(st.stream);
            const int32_t new_pos =
                decode_embd_internal(h, const_cast<float *>(embd_ptr), n_rows, decode_pos, seq_id, false);
            if (new_pos < 0) {
                return -9;
            }
            st.last_kv_pos = new_pos;
            if (out_n_rows) {
                *out_n_rows = n_rows;
            }
            return new_pos;
        }

        // Mode 2: Non-causal re-encode fallback (validate capacity -> rollback to st.start_pos -> eval)
        if (current_pos < st.start_pos) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_push_and_sync: current_pos precedes audio start_pos");
            return -1;
        }
        if (pcm_f32 && n_samples > 0) {
            if (st.pcm_accum.size() + static_cast<size_t>(n_samples) > h->max_audio_batch_samples) {
                set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "audio_push_and_sync: max_audio_batch_sec cap exceeded");
                return -8;
            }
            st.pcm_accum.insert(st.pcm_accum.end(), pcm_f32, pcm_f32 + n_samples);
        }
        const size_t min_delta =
            static_cast<size_t>((static_cast<int64_t>(h->sample_rate) * st.step_ms) / 1000);
        if (st.pcm_accum.size() - st.last_encoded_samples < min_delta) {
            return current_pos;
        }
        return eval_audio_batch_reencode(h, seq_id, st, out_n_rows);
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "audio_push_and_sync: exception caught");
        return -7;
    }
}

DUPLEX_KV_API int32_t duplex_kv_audio_flush(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t end_stream,
    int32_t current_pos,
    int32_t * out_n_rows) {
    if (out_n_rows) {
        *out_n_rows = 0;
    }
    if (!h) {
        return -1;
    }
    clear_last_error(h);
    if (!h->mctx || !is_valid_seq_id(h, seq_id) || current_pos < 0 ||
        static_cast<uint32_t>(current_pos) > llama_n_ctx_seq(h->ctx)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_flush: invalid argument or current_pos");
        return -1;
    }
    auto it = h->audio_states.find(seq_id);
    if (it == h->audio_states.end() || !it->second.active) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "audio_flush: audio turn is not active");
        return -2;
    }
    AudioSeqState & st = it->second;
    if (st.stream_closed) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "audio_flush: audio stream already closed");
        return -2;
    }

    try {
        if (h->support_stream) {
            if (!st.stream) {
                set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "audio_flush: stream handle is null");
                return -3;
            }
            if (current_pos < st.stream_start_pos) {
                set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_flush: current_pos precedes stream_start_pos");
                return -1;
            }
            if (mtmd_audio_stream_flush(st.stream, end_stream != 0) == 1) {
                if (end_stream != 0) {
                    st.stream_closed = true;
                }
                return current_pos;
            }
            int32_t cur = current_pos;
            int32_t total_rows = 0;
            while (true) {
                const int32_t n_rows = mtmd_audio_stream_step(st.stream, LLAMA_TOKEN_NULL);
                if (n_rows < -1) {
                    set_last_error(h, DUPLEX_KV_ERR_MEDIA_FAILED, "audio_flush: mtmd_audio_stream_step failed");
                    return -8;
                }
                if (n_rows <= 0) {
                    break;
                }
                if (mtmd_audio_stream_is_seq_start(st.stream) && cur > st.stream_start_pos) {
                    if (!seq_rm_internal(h, seq_id, st.stream_start_pos, -1, false)) {
                        set_last_error(h, DUPLEX_KV_ERR_ROLLBACK_FAILED, "audio_flush: failed to rollback to stream_start_pos");
                        return -4;
                    }
                    cur = st.stream_start_pos;
                }
                const float * embd_ptr = mtmd_audio_stream_get_output_embd(st.stream);
                const int32_t next =
                    decode_embd_internal(h, const_cast<float *>(embd_ptr), n_rows, cur, seq_id, false);
                if (next < 0) {
                    return -9;
                }
                cur = next;
                total_rows += n_rows;
            }
            st.last_kv_pos = cur;
            if (end_stream != 0) {
                st.stream_closed = true;
            }
            if (out_n_rows) {
                *out_n_rows = total_rows;
            }
            return cur;
        }

        if (current_pos < st.start_pos) {
            set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_flush: current_pos precedes audio start_pos");
            return -1;
        }
        if (st.pcm_accum.size() <= st.last_encoded_samples) {
            if (end_stream != 0) {
                st.stream_closed = true;
            }
            return current_pos;
        }
        const int32_t res = eval_audio_batch_reencode(h, seq_id, st, out_n_rows);
        if (res >= 0 && end_stream != 0) {
            st.stream_closed = true;
        }
        return res;
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "audio_flush: exception caught");
        return -7;
    }
}

DUPLEX_KV_API void duplex_kv_audio_end(duplex_kv_handle * h, int32_t seq_id) {
    if (!h) {
        return;
    }
    clear_last_error(h);
    if (!is_valid_seq_id(h, seq_id)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "audio_end: invalid seq_id");
        return;
    }
    try {
        auto it = h->audio_states.find(seq_id);
        if (it != h->audio_states.end()) {
            free_audio_seq(it->second);
        }
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "audio_end: exception caught");
    }
}

DUPLEX_KV_API int32_t duplex_kv_text_begin(
    duplex_kv_handle * h,
    int32_t seq_id,
    int32_t start_pos,
    const char * text_open_prefix) {
    if (!h) {
        return -1;
    }
    clear_last_error(h);
    if (!h->ctx || !h->vocab || !is_valid_seq_id(h, seq_id) ||
        start_pos < 0 || static_cast<uint32_t>(start_pos) >= llama_n_ctx_seq(h->ctx)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "text_begin: invalid seq_id or start_pos");
        return -1;
    }
    const auto aud_it = h->audio_states.find(seq_id);
    if (aud_it != h->audio_states.end() && aud_it->second.active) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "text_begin: audio turn is already active on seq_id");
        return -1;
    }

    try {
        TextSeqState & st = h->text_states[seq_id];
        st.active = false;
        st.start_pos = start_pos;
        st.body_start_pos = start_pos;
        st.tokens.clear();

        int32_t cur_pos = start_pos;
        if (text_open_prefix && text_open_prefix[0] != '\0') {
            std::vector<int32_t> toks;
            if (!tokenize_to_vec(h, text_open_prefix, -1, false, true, toks)) {
                set_last_error(h, DUPLEX_KV_ERR_TOKENIZE_FAILED, "text_begin: failed to tokenize open prefix");
                return -2;
            }
            if (!toks.empty()) {
                cur_pos = decode_tokens_internal(h, toks.data(), static_cast<int32_t>(toks.size()), cur_pos, seq_id, false);
                if (cur_pos < 0) {
                    return -2;
                }
            }
        }
        st.body_start_pos = cur_pos;
        st.active = true;
        return cur_pos;
    } catch (...) {
        auto it = h->text_states.find(seq_id);
        if (it != h->text_states.end()) {
            it->second.tokens.clear();
            it->second.active = false;
        }
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "text_begin: exception caught");
        return -2;
    }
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
    if (!h) {
        return -1;
    }
    clear_last_error(h);
    if (!h->ctx || !h->vocab || !h->mem || !is_valid_seq_id(h, seq_id) ||
        current_pos < 0 || static_cast<uint32_t>(current_pos) > llama_n_ctx_seq(h->ctx)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "text_sync: invalid seq_id or current_pos");
        return -1;
    }
    auto it = h->text_states.find(seq_id);
    if (it == h->text_states.end() || !it->second.active) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_STATE, "text_sync: text turn is not active");
        return -2;
    }
    TextSeqState & st = it->second;
    if (current_pos < st.body_start_pos) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "text_sync: current_pos precedes text body_start_pos");
        return -1;
    }

    try {
        std::vector<int32_t> new_tokens;
        if (utf8_text && text_len != 0) {
            // parse_special=false so user ASR text never injects control tokens
            if (!tokenize_to_vec(h, utf8_text, text_len, false, false, new_tokens)) {
                set_last_error(h, DUPLEX_KV_ERR_TOKENIZE_FAILED, "text_sync: failed to tokenize text");
                return -3;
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

        const llama_pos pmax = llama_memory_seq_pos_max(h->mem, static_cast<llama_seq_id>(seq_id));
        const bool kv_has_tail = (pmax >= static_cast<llama_pos>(keep_end_pos));

        // Fast path: nothing changed and KV position already matches
        if (lcp == st.tokens.size() && lcp == new_tokens.size() &&
            current_pos == keep_end_pos && !kv_has_tail) {
            return current_pos;
        }

        const int32_t n_tail = static_cast<int32_t>(new_tokens.size() - lcp);

        // Pre-validate full KV budget (including kv_unified cross-sequence & M-RoPE slots)
        // BEFORE rolling back the diverged suffix so overflow never destroys prior KV.
        if (!has_kv_budget_after_rollback(
                h, seq_id, keep_end_pos, static_cast<size_t>(n_tail), static_cast<size_t>(n_tail))) {
            set_last_error(h, DUPLEX_KV_ERR_KV_CAPACITY, "text_sync: insufficient KV capacity");
            return -5;
        }

        // Roll back only the diverged suffix (or any trailing probe tokens beyond keep_end_pos)
        if (current_pos > keep_end_pos || st.tokens.size() > lcp || kv_has_tail) {
            if (!seq_rm_internal(h, seq_id, keep_end_pos, -1, false)) {
                set_last_error(h, DUPLEX_KV_ERR_ROLLBACK_FAILED, "text_sync: failed to rollback diverged suffix");
                return -4;
            }
            // Keep st.tokens synchronized with KV immediately in case tail decode fails below
            st.tokens.resize(lcp);
        }

        int32_t new_pos = keep_end_pos;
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
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "text_sync: exception caught");
        return -5;
    }
}

DUPLEX_KV_API void duplex_kv_text_end(duplex_kv_handle * h, int32_t seq_id) {
    if (!h) {
        return;
    }
    clear_last_error(h);
    if (!is_valid_seq_id(h, seq_id)) {
        set_last_error(h, DUPLEX_KV_ERR_INVALID_ARG, "text_end: invalid seq_id");
        return;
    }
    try {
        auto it = h->text_states.find(seq_id);
        if (it != h->text_states.end()) {
            it->second.tokens.clear();
            it->second.active = false;
        }
    } catch (...) {
        set_last_error(h, DUPLEX_KV_ERR_INTERNAL, "text_end: exception caught");
    }
}

} // extern "C"
