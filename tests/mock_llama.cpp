#include "mock_llama.h"

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct MockGlobals {
    mock_engine_config cfg = {
        /* support_audio */          1,
        /* support_audio_stream */   1,
        /* support_vision */         1,
        /* n_swa */                  0,
        /* sample_rate */            16000,
        /* n_vocab */                256,
        /* n_embd */                 8,
        /* image_mrope_tokens */     16,
        /* image_mrope_positions */  4,
        /* image_non_causal */       0,
        /* audio_batch_non_causal */ 0,
        /* stream_aud_beg_token */   250,
    };
    int32_t fail_decode_countdown = -1;
    bool fail_seq_rm_next = false;
    bool fail_eval_chunks_next = false;
    bool fail_audio_stream_step_next = false;

    int32_t llama_log_set_count = 0;
    int32_t mtmd_log_set_count = 0;
    int32_t decode_call_count = 0;
    int32_t seq_rm_call_count = 0;

    int32_t active_contexts = 0;
    int32_t active_samplers = 0;
    int32_t active_audio_streams = 0;

    llama_context * latest_ctx = nullptr;
};

MockGlobals g_mock;

uint32_t xorshift32(uint32_t & state) {
    uint32_t x = state ? state : 0x9e3779b9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

} // namespace

struct llama_vocab {
    int32_t n_vocab = 256;
    llama_token bos = 1;
    llama_token eos = 2;
};

struct llama_model {
    llama_vocab vocab;
    int32_t n_embd = 8;
    int32_t n_swa = 0;
};

struct llama_memory_i {
    uint32_t n_ctx = 512;
    uint32_t n_ctx_seq = 256;
    uint32_t n_seq_max = 2;
    bool kv_unified = false;
    std::vector<std::map<llama_pos, int32_t>> seq_cells;
    std::vector<std::map<llama_pos, int32_t>> seq_extra_cells;
};

struct llama_context {
    const llama_model * model = nullptr;
    llama_memory_i mem;
    uint32_t n_batch = 512;
    uint32_t n_ubatch = 512;
    bool has_logits = false;
    std::vector<float> logits;
};

struct MockSamplerData {
    enum Kind { CHAIN, GREEDY, TOP_K, TEMP, DIST, LOGIT_BIAS } kind = CHAIN;
    int32_t top_k = 1;
    float temp = 0.0f;
    uint32_t rng_state = 1;
    std::vector<llama_logit_bias> biases;
    std::vector<llama_sampler *> children;
};

static llama_sampler * make_mock_sampler(MockSamplerData::Kind kind) {
    auto * data = new MockSamplerData();
    data->kind = kind;
    auto * s = new llama_sampler();
    s->iface = nullptr;
    s->ctx = data;
    ++g_mock.active_samplers;
    return s;
}

struct mtmd_context {
    bool support_audio = true;
    bool support_stream = true;
    bool support_vision = true;
    int32_t sample_rate = 16000;
    int32_t n_embd = 8;
};

struct mtmd_bitmap {
    bool is_audio = false;
    uint32_t nx = 0;
    uint32_t ny = 0;
    size_t n_samples = 0;
};

struct mtmd_input_chunk {
    mtmd_input_chunk_type type = MTMD_INPUT_CHUNK_TYPE_TEXT;
    std::vector<llama_token> text_tokens;
    size_t n_tokens = 0;
    llama_pos n_pos = 0;
    bool non_causal = false;
};

struct mtmd_input_chunks {
    std::vector<mtmd_input_chunk> chunks;
};

struct mtmd_audio_stream {
    int32_t sample_rate = 16000;
    int32_t n_embd = 8;
    int32_t step_ms = 240;
    size_t buffered_samples = 0;
    size_t flushed_pending_rows = 0;
    bool first_emit_done = false;
    bool last_was_seq_start = false;
    bool ended = false;
    std::vector<float> embd_buf;
};

// ---------------------------------------------------------------------------
// Mock control & observation API
// ---------------------------------------------------------------------------
extern "C" {

void mock_engine_reset(void) {
    g_mock = MockGlobals{};
}

mock_engine_config mock_engine_default_config(void) {
    MockGlobals def;
    return def.cfg;
}

void mock_engine_set_config(const mock_engine_config * cfg) {
    if (cfg) {
        g_mock.cfg = *cfg;
    }
}

void mock_engine_fail_decode_after(int32_t succeeding_calls) {
    g_mock.fail_decode_countdown = succeeding_calls;
}

void mock_engine_fail_seq_rm_next(int32_t fail) {
    g_mock.fail_seq_rm_next = (fail != 0);
}

void mock_engine_fail_eval_chunks_next(int32_t fail) {
    g_mock.fail_eval_chunks_next = (fail != 0);
}

void mock_engine_fail_audio_stream_step_next(int32_t fail) {
    g_mock.fail_audio_stream_step_next = (fail != 0);
}

int32_t mock_engine_get_llama_log_set_count(void) {
    return g_mock.llama_log_set_count;
}

int32_t mock_engine_get_mtmd_log_set_count(void) {
    return g_mock.mtmd_log_set_count;
}

void mock_engine_reset_log_set_counts(void) {
    g_mock.llama_log_set_count = 0;
    g_mock.mtmd_log_set_count = 0;
}

int32_t mock_engine_get_seq_cell_count(int32_t seq_id) {
    if (!g_mock.latest_ctx || seq_id < 0 ||
        static_cast<uint32_t>(seq_id) >= g_mock.latest_ctx->mem.n_seq_max) {
        return -1;
    }
    const auto & cells = g_mock.latest_ctx->mem.seq_cells[seq_id];
    int32_t extra = 0;
    for (const auto & kv : g_mock.latest_ctx->mem.seq_extra_cells[seq_id]) {
        extra += kv.second;
    }
    return static_cast<int32_t>(cells.size()) + extra;
}

int32_t mock_engine_get_seq_cell_value(int32_t seq_id, int32_t pos) {
    if (!g_mock.latest_ctx || seq_id < 0 ||
        static_cast<uint32_t>(seq_id) >= g_mock.latest_ctx->mem.n_seq_max) {
        return -1;
    }
    const auto & cells = g_mock.latest_ctx->mem.seq_cells[seq_id];
    auto it = cells.find(static_cast<llama_pos>(pos));
    return (it == cells.end()) ? -1 : it->second;
}

int32_t mock_engine_get_decode_call_count(void) {
    return g_mock.decode_call_count;
}

int32_t mock_engine_get_seq_rm_call_count(void) {
    return g_mock.seq_rm_call_count;
}

void mock_engine_reset_call_counters(void) {
    g_mock.decode_call_count = 0;
    g_mock.seq_rm_call_count = 0;
}

int32_t mock_engine_seq_is_contiguous(int32_t seq_id) {
    if (!g_mock.latest_ctx || seq_id < 0 ||
        static_cast<uint32_t>(seq_id) >= g_mock.latest_ctx->mem.n_seq_max) {
        return 0;
    }
    const auto & cells = g_mock.latest_ctx->mem.seq_cells[seq_id];
    if (cells.empty()) {
        return 1;
    }
    const llama_pos pmin = cells.begin()->first;
    const llama_pos pmax = cells.rbegin()->first;
    return (static_cast<size_t>(pmax - pmin + 1) == cells.size()) ? 1 : 0;
}

int32_t mock_engine_get_seq_pos_min(int32_t seq_id) {
    if (!g_mock.latest_ctx || seq_id < 0 ||
        static_cast<uint32_t>(seq_id) >= g_mock.latest_ctx->mem.n_seq_max) {
        return -1;
    }
    const auto & cells = g_mock.latest_ctx->mem.seq_cells[seq_id];
    return cells.empty() ? -1 : static_cast<int32_t>(cells.begin()->first);
}

int32_t mock_engine_get_seq_pos_max(int32_t seq_id) {
    if (!g_mock.latest_ctx || seq_id < 0 ||
        static_cast<uint32_t>(seq_id) >= g_mock.latest_ctx->mem.n_seq_max) {
        return -1;
    }
    const auto & cells = g_mock.latest_ctx->mem.seq_cells[seq_id];
    return cells.empty() ? -1 : static_cast<int32_t>(cells.rbegin()->first);
}

int32_t mock_engine_get_total_occupied_cells(void) {
    if (!g_mock.latest_ctx) {
        return 0;
    }
    int32_t total = 0;
    for (uint32_t s = 0; s < g_mock.latest_ctx->mem.n_seq_max; ++s) {
        total += mock_engine_get_seq_cell_count(static_cast<int32_t>(s));
    }
    return total;
}

int32_t mock_engine_get_active_context_count(void) {
    return g_mock.active_contexts;
}

int32_t mock_engine_get_active_sampler_count(void) {
    return g_mock.active_samplers;
}

int32_t mock_engine_get_active_audio_stream_count(void) {
    return g_mock.active_audio_streams;
}

// ---------------------------------------------------------------------------
// Fake ggml-backend & llama.cpp C API
// ---------------------------------------------------------------------------
void ggml_backend_load_all(void) {}
void ggml_backend_load_all_from_path(const char * /*dir_path*/) {}
void llama_backend_init(void) {}

void llama_log_set(ggml_log_callback /*log_callback*/, void * /*user_data*/) {
    ++g_mock.llama_log_set_count;
}

struct llama_model_params llama_model_default_params(void) {
    struct llama_model_params p = {};
    return p;
}

struct llama_context_params llama_context_default_params(void) {
    struct llama_context_params p = {};
    p.n_ctx = 512;
    p.n_batch = 512;
    p.n_ubatch = 512;
    p.n_seq_max = 1;
    return p;
}

struct llama_model * llama_model_load_from_file(const char * path_model, struct llama_model_params /*params*/) {
    if (!path_model || path_model[0] == '\0' || std::strcmp(path_model, "FAIL_MODEL") == 0) {
        return nullptr;
    }
    auto * m = new llama_model();
    m->vocab.n_vocab = g_mock.cfg.n_vocab;
    m->n_embd = g_mock.cfg.n_embd;
    m->n_swa = g_mock.cfg.n_swa;
    return m;
}

void llama_model_free(struct llama_model * model) {
    delete model;
}

const struct llama_vocab * llama_model_get_vocab(const struct llama_model * model) {
    return model ? &model->vocab : nullptr;
}

int32_t llama_model_n_embd_inp(const struct llama_model * model) {
    return model ? model->n_embd : 0;
}

int32_t llama_model_n_swa(const struct llama_model * model) {
    return model ? model->n_swa : 0;
}

int32_t llama_model_meta_val_str(const struct llama_model * model, const char * key, char * buf, size_t buf_size) {
    if (!model || !key || !buf || buf_size == 0) {
        return -1;
    }
    const char * val = nullptr;
    if (std::strcmp(key, "general.architecture") == 0) {
        val = "mock-arch";
    } else if (std::strcmp(key, "general.name") == 0) {
        val = "mock-model";
    } else {
        return -1;
    }
    const size_t n = std::min(std::strlen(val), buf_size - 1);
    std::memcpy(buf, val, n);
    buf[n] = '\0';
    return static_cast<int32_t>(n);
}

struct llama_context * llama_init_from_model(struct llama_model * model, struct llama_context_params params) {
    if (!model) {
        return nullptr;
    }
    auto * ctx = new llama_context();
    ctx->model = model;
    ctx->mem.n_ctx = params.n_ctx > 0 ? params.n_ctx : 512;
    ctx->mem.n_seq_max = params.n_seq_max > 0 ? params.n_seq_max : 1;
    ctx->mem.kv_unified = params.kv_unified;
    ctx->mem.n_ctx_seq = params.kv_unified
                             ? ctx->mem.n_ctx
                             : std::max<uint32_t>(1u, ctx->mem.n_ctx / ctx->mem.n_seq_max);
    ctx->mem.seq_cells.resize(ctx->mem.n_seq_max);
    ctx->mem.seq_extra_cells.resize(ctx->mem.n_seq_max);
    ctx->n_batch = params.n_batch > 0 ? params.n_batch : 512;
    ctx->n_ubatch = params.n_ubatch > 0 ? params.n_ubatch : ctx->n_batch;
    ctx->logits.assign(static_cast<size_t>(model->vocab.n_vocab), 0.0f);
    ++g_mock.active_contexts;
    g_mock.latest_ctx = ctx;
    return ctx;
}

void llama_free(struct llama_context * ctx) {
    if (!ctx) {
        return;
    }
    if (g_mock.latest_ctx == ctx) {
        g_mock.latest_ctx = nullptr;
    }
    --g_mock.active_contexts;
    delete ctx;
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    return ctx ? const_cast<llama_memory_t>(&ctx->mem) : nullptr;
}

uint32_t llama_n_ctx(const struct llama_context * ctx) { return ctx ? ctx->mem.n_ctx : 0; }
uint32_t llama_n_ctx_seq(const struct llama_context * ctx) { return ctx ? ctx->mem.n_ctx_seq : 0; }
uint32_t llama_n_batch(const struct llama_context * ctx) { return ctx ? ctx->n_batch : 0; }
uint32_t llama_n_ubatch(const struct llama_context * ctx) { return ctx ? ctx->n_ubatch : 0; }
uint32_t llama_n_seq_max(const struct llama_context * ctx) { return ctx ? ctx->mem.n_seq_max : 0; }

int32_t llama_vocab_n_tokens(const struct llama_vocab * vocab) { return vocab ? vocab->n_vocab : 0; }
llama_token llama_vocab_bos(const struct llama_vocab * vocab) { return vocab ? vocab->bos : LLAMA_TOKEN_NULL; }
bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token) {
    return vocab && token == vocab->eos;
}

int32_t llama_tokenize(
    const struct llama_vocab * vocab,
    const char * text,
    int32_t text_len,
    llama_token * tokens,
    int32_t n_tokens_max,
    bool add_special,
    bool parse_special) {
    if (!vocab || !text || text_len < 0) {
        return -1;
    }
    std::vector<llama_token> out;
    if (add_special) {
        out.push_back(vocab->bos);
    }
    const std::string s(text, static_cast<size_t>(text_len));
    const std::string aud_tag = "<|audio>";
    size_t i = 0;
    while (i < s.size()) {
        if (parse_special && s.compare(i, aud_tag.size(), aud_tag) == 0) {
            out.push_back(static_cast<llama_token>(g_mock.cfg.stream_aud_beg_token));
            i += aud_tag.size();
            continue;
        }
        const unsigned char c = static_cast<unsigned char>(s[i]);
        // Map printable ASCII / UTF-8 bytes deterministically into [10, n_vocab - 10)
        const int32_t span = std::max<int32_t>(1, vocab->n_vocab - 20);
        out.push_back(static_cast<llama_token>(10 + (static_cast<int32_t>(c) % span)));
        ++i;
    }
    if (static_cast<int32_t>(out.size()) > n_tokens_max) {
        return -static_cast<int32_t>(out.size());
    }
    if (!out.empty() && tokens) {
        std::memcpy(tokens, out.data(), out.size() * sizeof(llama_token));
    }
    return static_cast<int32_t>(out.size());
}

int32_t llama_token_to_piece(
    const struct llama_vocab * vocab,
    llama_token token,
    char * buf,
    int32_t length,
    int32_t /*lstrip*/,
    bool /*special*/) {
    if (!vocab || !buf || length <= 0 || token < 0 || token >= vocab->n_vocab) {
        return -1;
    }
    buf[0] = static_cast<char>('a' + (token % 26));
    return 1;
}

void llama_memory_clear(llama_memory_t mem, bool /*data*/) {
    if (!mem) {
        return;
    }
    for (auto & m : mem->seq_cells) {
        m.clear();
    }
    for (auto & m : mem->seq_extra_cells) {
        m.clear();
    }
}

bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    ++g_mock.seq_rm_call_count;
    if (!mem) {
        return false;
    }
    if (g_mock.fail_seq_rm_next) {
        g_mock.fail_seq_rm_next = false;
        return false;
    }
    const llama_pos eff_p0 = (p0 < 0) ? 0 : p0;
    const int32_t s_begin = (seq_id < 0) ? 0 : static_cast<int32_t>(seq_id);
    const int32_t s_end = (seq_id < 0) ? static_cast<int32_t>(mem->n_seq_max) : (s_begin + 1);
    if (s_begin < 0 || s_end > static_cast<int32_t>(mem->n_seq_max)) {
        return false;
    }
    for (int32_t s = s_begin; s < s_end; ++s) {
        auto & cells = mem->seq_cells[s];
        for (auto it = cells.begin(); it != cells.end();) {
            if (it->first >= eff_p0 && (p1 < 0 || it->first < p1)) {
                it = cells.erase(it);
            } else {
                ++it;
            }
        }
        auto & extra = mem->seq_extra_cells[s];
        for (auto it = extra.begin(); it != extra.end();) {
            if (it->first >= eff_p0 && (p1 < 0 || it->first < p1)) {
                it = extra.erase(it);
            } else {
                ++it;
            }
        }
    }
    return true;
}

llama_pos llama_memory_seq_pos_min(llama_memory_t mem, llama_seq_id seq_id) {
    if (!mem || seq_id < 0 || static_cast<uint32_t>(seq_id) >= mem->n_seq_max) {
        return -1;
    }
    const auto & cells = mem->seq_cells[seq_id];
    return cells.empty() ? -1 : cells.begin()->first;
}

llama_pos llama_memory_seq_pos_max(llama_memory_t mem, llama_seq_id seq_id) {
    if (!mem || seq_id < 0 || static_cast<uint32_t>(seq_id) >= mem->n_seq_max) {
        return -1;
    }
    const auto & cells = mem->seq_cells[seq_id];
    return cells.empty() ? -1 : cells.rbegin()->first;
}

size_t llama_state_seq_get_size(struct llama_context * ctx, llama_seq_id seq_id) {
    if (!ctx || seq_id < 0 || static_cast<uint32_t>(seq_id) >= ctx->mem.n_seq_max) {
        return 0;
    }
    const size_t n = ctx->mem.seq_cells[seq_id].size();
    const size_t n_extra = ctx->mem.seq_extra_cells[seq_id].size();
    return sizeof(uint32_t) * 2 + (n + n_extra) * (sizeof(llama_pos) + sizeof(int32_t));
}

size_t llama_state_seq_get_data(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    const size_t req = llama_state_seq_get_size(ctx, seq_id);
    if (!ctx || !dst || req == 0 || size < req) {
        return 0;
    }
    const auto & cells = ctx->mem.seq_cells[seq_id];
    const auto & extra = ctx->mem.seq_extra_cells[seq_id];
    const uint32_t count = static_cast<uint32_t>(cells.size());
    const uint32_t extra_count = static_cast<uint32_t>(extra.size());
    size_t off = 0;
    std::memcpy(dst + off, &count, sizeof(count));
    off += sizeof(count);
    std::memcpy(dst + off, &extra_count, sizeof(extra_count));
    off += sizeof(extra_count);
    for (const auto & kv : cells) {
        std::memcpy(dst + off, &kv.first, sizeof(kv.first));
        off += sizeof(kv.first);
        std::memcpy(dst + off, &kv.second, sizeof(kv.second));
        off += sizeof(kv.second);
    }
    for (const auto & kv : extra) {
        std::memcpy(dst + off, &kv.first, sizeof(kv.first));
        off += sizeof(kv.first);
        std::memcpy(dst + off, &kv.second, sizeof(kv.second));
        off += sizeof(kv.second);
    }
    return off;
}

size_t llama_state_seq_set_data(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    if (!ctx || !src || size < sizeof(uint32_t) * 2 || seq_id < 0 ||
        static_cast<uint32_t>(seq_id) >= ctx->mem.n_seq_max) {
        return 0;
    }
    uint32_t count = 0;
    uint32_t extra_count = 0;
    size_t off = 0;
    std::memcpy(&count, src + off, sizeof(count));
    off += sizeof(count);
    std::memcpy(&extra_count, src + off, sizeof(extra_count));
    off += sizeof(extra_count);
    const size_t expected =
        sizeof(uint32_t) * 2 + (static_cast<size_t>(count) + static_cast<size_t>(extra_count)) *
                                   (sizeof(llama_pos) + sizeof(int32_t));
    if (size < expected) {
        return 0;
    }
    ctx->mem.seq_cells[seq_id].clear();
    ctx->mem.seq_extra_cells[seq_id].clear();
    for (uint32_t i = 0; i < count; ++i) {
        llama_pos pos = 0;
        int32_t val = 0;
        std::memcpy(&pos, src + off, sizeof(pos));
        off += sizeof(pos);
        std::memcpy(&val, src + off, sizeof(val));
        off += sizeof(val);
        ctx->mem.seq_cells[seq_id][pos] = val;
    }
    for (uint32_t i = 0; i < extra_count; ++i) {
        llama_pos pos = 0;
        int32_t val = 0;
        std::memcpy(&pos, src + off, sizeof(pos));
        off += sizeof(pos);
        std::memcpy(&val, src + off, sizeof(val));
        off += sizeof(val);
        ctx->mem.seq_extra_cells[seq_id][pos] = val;
    }
    return off;
}

int32_t llama_decode(struct llama_context * ctx, struct llama_batch batch) {
    ++g_mock.decode_call_count;
    if (!ctx || batch.n_tokens <= 0) {
        return -1;
    }
    if (g_mock.fail_decode_countdown == 0) {
        g_mock.fail_decode_countdown = -1;
        return 1;
    }
    if (g_mock.fail_decode_countdown > 0) {
        --g_mock.fail_decode_countdown;
    }
    // Enforce unified KV pool capacity strictly so budget bugs in duplex.cpp cannot hide
    if (ctx->mem.kv_unified) {
        int32_t occupied = 0;
        for (uint32_t s = 0; s < ctx->mem.n_seq_max; ++s) {
            occupied += static_cast<int32_t>(ctx->mem.seq_cells[s].size());
            for (const auto & kv : ctx->mem.seq_extra_cells[s]) {
                occupied += kv.second;
            }
        }
        int32_t new_slots = 0;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            const llama_seq_id sid = batch.seq_id[i][0];
            const llama_pos pos = batch.pos[i];
            if (sid >= 0 && static_cast<uint32_t>(sid) < ctx->mem.n_seq_max &&
                ctx->mem.seq_cells[sid].find(pos) == ctx->mem.seq_cells[sid].end()) {
                ++new_slots;
            }
        }
        if (occupied + new_slots > static_cast<int32_t>(ctx->mem.n_ctx)) {
            return -1;
        }
    }
    bool need_logit = false;
    int32_t last_val = 0;
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const llama_seq_id sid = batch.seq_id[i][0];
        const llama_pos pos = batch.pos[i];
        if (sid < 0 || static_cast<uint32_t>(sid) >= ctx->mem.n_seq_max ||
            pos < 0 || static_cast<uint32_t>(pos) >= ctx->mem.n_ctx_seq) {
            return -1;
        }
        // Reject un-rolled-back overwrite of an already-occupied KV cell
        if (ctx->mem.seq_cells[sid].find(pos) != ctx->mem.seq_cells[sid].end()) {
            return -1;
        }
        const int32_t val = batch.token ? static_cast<int32_t>(batch.token[i]) : 1000;
        ctx->mem.seq_cells[sid][pos] = val;
        last_val = val;
        if (batch.logits && batch.logits[i]) {
            need_logit = true;
        }
    }
    ctx->has_logits = need_logit;
    if (need_logit) {
        const int32_t nv = ctx->model->vocab.n_vocab;
        for (int32_t t = 0; t < nv; ++t) {
            ctx->logits[t] = static_cast<float>((t * 17 + last_val * 31) % 97) * 0.1f;
        }
    }
    return 0;
}

float * llama_get_logits_ith(struct llama_context * ctx, int32_t /*i*/) {
    if (!ctx || !ctx->has_logits) {
        return nullptr;
    }
    return ctx->logits.data();
}

struct llama_sampler_chain_params llama_sampler_chain_default_params(void) {
    struct llama_sampler_chain_params p = {};
    return p;
}

struct llama_sampler * llama_sampler_chain_init(struct llama_sampler_chain_params /*params*/) {
    return make_mock_sampler(MockSamplerData::CHAIN);
}

void llama_sampler_chain_add(struct llama_sampler * chain, struct llama_sampler * smpl) {
    if (chain && chain->ctx && smpl) {
        static_cast<MockSamplerData *>(chain->ctx)->children.push_back(smpl);
    }
}

void llama_sampler_free(struct llama_sampler * smpl) {
    if (!smpl) {
        return;
    }
    auto * data = static_cast<MockSamplerData *>(smpl->ctx);
    if (data) {
        for (auto * ch : data->children) {
            llama_sampler_free(ch);
        }
        delete data;
    }
    --g_mock.active_samplers;
    delete smpl;
}

struct llama_sampler * llama_sampler_init_greedy(void) {
    return make_mock_sampler(MockSamplerData::GREEDY);
}

struct llama_sampler * llama_sampler_init_top_k(int32_t k) {
    auto * s = make_mock_sampler(MockSamplerData::TOP_K);
    static_cast<MockSamplerData *>(s->ctx)->top_k = k;
    return s;
}

struct llama_sampler * llama_sampler_init_temp(float t) {
    auto * s = make_mock_sampler(MockSamplerData::TEMP);
    static_cast<MockSamplerData *>(s->ctx)->temp = t;
    return s;
}

struct llama_sampler * llama_sampler_init_dist(uint32_t seed) {
    auto * s = make_mock_sampler(MockSamplerData::DIST);
    static_cast<MockSamplerData *>(s->ctx)->rng_state = seed ? seed : 0x12345678u;
    return s;
}

struct llama_sampler * llama_sampler_init_logit_bias(
    int32_t /*n_vocab*/,
    int32_t n_logit_bias,
    const llama_logit_bias * logit_bias) {
    auto * s = make_mock_sampler(MockSamplerData::LOGIT_BIAS);
    if (logit_bias && n_logit_bias > 0) {
        static_cast<MockSamplerData *>(s->ctx)->biases.assign(logit_bias, logit_bias + n_logit_bias);
    }
    return s;
}

llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t /*idx*/) {
    if (!smpl || !smpl->ctx || !ctx || !ctx->has_logits) {
        return LLAMA_TOKEN_NULL;
    }
    auto * chain_data = static_cast<MockSamplerData *>(smpl->ctx);
    std::vector<float> scores = ctx->logits;
    MockSamplerData * dist_node = nullptr;
    int32_t top_k = static_cast<int32_t>(scores.size());

    for (auto * ch : chain_data->children) {
        auto * cd = ch ? static_cast<MockSamplerData *>(ch->ctx) : nullptr;
        if (!cd) {
            continue;
        }
        if (cd->kind == MockSamplerData::LOGIT_BIAS) {
            for (const auto & b : cd->biases) {
                if (b.token >= 0 && b.token < static_cast<llama_token>(scores.size())) {
                    scores[b.token] += b.bias;
                }
            }
        } else if (cd->kind == MockSamplerData::TOP_K) {
            top_k = std::max<int32_t>(1, std::min<int32_t>(cd->top_k, static_cast<int32_t>(scores.size())));
        } else if (cd->kind == MockSamplerData::DIST) {
            dist_node = cd;
        }
    }

    std::vector<int32_t> order(scores.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<int32_t>(i);
    }
    std::sort(order.begin(), order.end(), [&scores](int32_t a, int32_t b) {
        if (scores[a] != scores[b]) {
            return scores[a] > scores[b];
        }
        return a < b;
    });

    if (!dist_node) {
        return static_cast<llama_token>(order[0]);
    }
    const uint32_t r = xorshift32(dist_node->rng_state);
    return static_cast<llama_token>(order[r % static_cast<uint32_t>(top_k)]);
}

// ---------------------------------------------------------------------------
// Fake mtmd C API
// ---------------------------------------------------------------------------
void mtmd_log_set(ggml_log_callback /*log_callback*/, void * /*user_data*/) {
    ++g_mock.mtmd_log_set_count;
}

struct mtmd_context_params mtmd_context_params_default(void) {
    struct mtmd_context_params p = {};
    return p;
}

mtmd_context * mtmd_init_from_file(
    const char * mmproj_fname,
    const struct llama_model * text_model,
    const struct mtmd_context_params /*ctx_params*/) {
    if (!mmproj_fname || mmproj_fname[0] == '\0' || std::strcmp(mmproj_fname, "FAIL_MMPROJ") == 0) {
        return nullptr;
    }
    auto * mc = new mtmd_context();
    mc->support_audio = (g_mock.cfg.support_audio != 0);
    mc->support_stream = (g_mock.cfg.support_audio_stream != 0);
    mc->support_vision = (g_mock.cfg.support_vision != 0);
    mc->sample_rate = g_mock.cfg.sample_rate;
    mc->n_embd = text_model ? text_model->n_embd : g_mock.cfg.n_embd;
    return mc;
}

void mtmd_free(mtmd_context * ctx) {
    delete ctx;
}

bool mtmd_support_vision(const mtmd_context * ctx) { return ctx && ctx->support_vision; }
bool mtmd_support_audio(const mtmd_context * ctx) { return ctx && ctx->support_audio; }
bool mtmd_support_audio_stream(const mtmd_context * ctx) { return ctx && ctx->support_audio && ctx->support_stream; }
int mtmd_get_audio_sample_rate(const mtmd_context * ctx) { return ctx ? ctx->sample_rate : -1; }
const char * mtmd_default_marker(void) { return "<__media__>"; }
const char * mtmd_get_marker(const mtmd_context * /*ctx*/) { return "<__media__>"; }

mtmd_bitmap * mtmd_bitmap_init(uint32_t nx, uint32_t ny, const unsigned char * data) {
    if (nx == 0 || ny == 0 || !data) {
        return nullptr;
    }
    auto * b = new mtmd_bitmap();
    b->is_audio = false;
    b->nx = nx;
    b->ny = ny;
    return b;
}

mtmd_bitmap * mtmd_bitmap_init_from_audio(size_t n_samples, const float * /*data*/) {
    auto * b = new mtmd_bitmap();
    b->is_audio = true;
    b->n_samples = n_samples;
    return b;
}

void mtmd_bitmap_free(mtmd_bitmap * bitmap) {
    delete bitmap;
}

mtmd_input_chunks * mtmd_input_chunks_init(void) {
    return new mtmd_input_chunks();
}

void mtmd_input_chunks_free(mtmd_input_chunks * chunks) {
    delete chunks;
}

size_t mtmd_input_chunks_size(const mtmd_input_chunks * chunks) {
    return chunks ? chunks->chunks.size() : 0;
}

const mtmd_input_chunk * mtmd_input_chunks_get(const mtmd_input_chunks * chunks, size_t idx) {
    if (!chunks || idx >= chunks->chunks.size()) {
        return nullptr;
    }
    return &chunks->chunks[idx];
}

enum mtmd_input_chunk_type mtmd_input_chunk_get_type(const mtmd_input_chunk * chunk) {
    return chunk ? chunk->type : MTMD_INPUT_CHUNK_TYPE_TEXT;
}

const llama_token * mtmd_input_chunk_get_tokens_text(const mtmd_input_chunk * chunk, size_t * n_tokens_output) {
    if (!chunk || chunk->type != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        if (n_tokens_output) *n_tokens_output = 0;
        return nullptr;
    }
    if (n_tokens_output) *n_tokens_output = chunk->text_tokens.size();
    return chunk->text_tokens.data();
}

size_t mtmd_input_chunk_get_n_tokens(const mtmd_input_chunk * chunk) {
    return chunk ? chunk->n_tokens : 0;
}

bool mtmd_decode_use_non_causal(const mtmd_context * /*ctx*/, const mtmd_input_chunk * chunk) {
    return chunk ? chunk->non_causal : false;
}

int32_t mtmd_tokenize(
    const mtmd_context * /*ctx*/,
    mtmd_input_chunks * output,
    const mtmd_input_text * text,
    const mtmd_bitmap * const * bitmaps,
    size_t n_bitmaps) {
    if (!output || !text || !text->text || n_bitmaps == 0 || !bitmaps || !bitmaps[0]) {
        return 1;
    }
    output->chunks.clear();
    const mtmd_bitmap * bmp = bitmaps[0];
    if (bmp->is_audio) {
        // First chunk: audio-begin marker token (allows duplex.cpp to detect aud_beg)
        mtmd_input_chunk beg;
        beg.type = MTMD_INPUT_CHUNK_TYPE_TEXT;
        beg.text_tokens.push_back(static_cast<llama_token>(g_mock.cfg.stream_aud_beg_token));
        beg.n_tokens = 1;
        beg.n_pos = 1;
        output->chunks.push_back(beg);

        // Second chunk: audio frames (1 token per 1600 samples = 100ms, min 2)
        const size_t n_audio_toks = std::max<size_t>(2, bmp->n_samples / 1600);
        mtmd_input_chunk aud;
        aud.type = MTMD_INPUT_CHUNK_TYPE_AUDIO;
        aud.n_tokens = n_audio_toks;
        aud.n_pos = static_cast<llama_pos>(n_audio_toks);
        aud.non_causal = (g_mock.cfg.audio_batch_non_causal != 0);
        output->chunks.push_back(aud);
    } else {
        mtmd_input_chunk img;
        img.type = MTMD_INPUT_CHUNK_TYPE_IMAGE;
        img.n_tokens = static_cast<size_t>(std::max<int32_t>(1, g_mock.cfg.image_mrope_tokens));
        img.n_pos = static_cast<llama_pos>(std::max<int32_t>(1, g_mock.cfg.image_mrope_positions));
        img.non_causal = (g_mock.cfg.image_non_causal != 0);
        output->chunks.push_back(img);
    }
    return 0;
}

size_t mtmd_helper_get_n_tokens(const mtmd_input_chunks * chunks) {
    if (!chunks) return 0;
    size_t total = 0;
    for (const auto & c : chunks->chunks) {
        total += c.n_tokens;
    }
    return total;
}

llama_pos mtmd_helper_get_n_pos(const mtmd_input_chunks * chunks) {
    if (!chunks) return 0;
    llama_pos total = 0;
    for (const auto & c : chunks->chunks) {
        total += c.n_pos;
    }
    return total;
}

int32_t mtmd_helper_eval_chunks(
    mtmd_context * /*ctx*/,
    struct llama_context * lctx,
    const mtmd_input_chunks * chunks,
    llama_pos n_past,
    llama_seq_id seq_id,
    int32_t /*n_batch*/,
    bool /*logits_last*/,
    llama_pos * new_n_past) {
    if (!lctx || !chunks || seq_id < 0 || static_cast<uint32_t>(seq_id) >= lctx->mem.n_seq_max) {
        return -1;
    }
    if (g_mock.fail_eval_chunks_next) {
        g_mock.fail_eval_chunks_next = false;
        // Simulate partial write before failure so rollback is tested
        lctx->mem.seq_cells[seq_id][n_past] = 9999;
        return -1;
    }
    llama_pos cur = n_past;
    for (const auto & c : chunks->chunks) {
        for (llama_pos i = 0; i < c.n_pos; ++i) {
            if (static_cast<uint32_t>(cur) >= lctx->mem.n_ctx_seq) {
                return -1;
            }
            lctx->mem.seq_cells[seq_id][cur] = 2000 + static_cast<int32_t>(c.type);
            ++cur;
        }
        if (c.n_tokens > static_cast<size_t>(c.n_pos) && c.n_pos > 0) {
            const size_t extra = c.n_tokens - static_cast<size_t>(c.n_pos);
            const size_t base = extra / static_cast<size_t>(c.n_pos);
            const size_t rem = extra % static_cast<size_t>(c.n_pos);
            for (llama_pos i = 0; i < c.n_pos; ++i) {
                const int32_t add = static_cast<int32_t>(base + (static_cast<size_t>(i) < rem ? 1 : 0));
                if (add > 0) {
                    lctx->mem.seq_extra_cells[seq_id][n_past + i] += add;
                }
            }
        }
    }
    lctx->has_logits = false;
    if (new_n_past) {
        *new_n_past = cur;
    }
    return 0;
}

struct mtmd_audio_stream_params mtmd_audio_stream_params_default(void) {
    struct mtmd_audio_stream_params p = {};
    p.step_ms = 240;
    return p;
}

mtmd_audio_stream * mtmd_audio_stream_init(mtmd_context * ctx, struct mtmd_audio_stream_params params) {
    if (!ctx || !ctx->support_audio || !ctx->support_stream) {
        return nullptr;
    }
    auto * st = new mtmd_audio_stream();
    st->sample_rate = ctx->sample_rate;
    st->n_embd = ctx->n_embd;
    st->step_ms = std::max<int32_t>(160, params.step_ms);
    ++g_mock.active_audio_streams;
    return st;
}

void mtmd_audio_stream_free(mtmd_audio_stream * stream) {
    if (!stream) {
        return;
    }
    --g_mock.active_audio_streams;
    delete stream;
}

int32_t mtmd_audio_stream_push(mtmd_audio_stream * stream, const float * /*samples*/, size_t n_samples) {
    if (!stream || stream->ended) {
        return 1;
    }
    stream->buffered_samples += n_samples;
    return 0;
}

int32_t mtmd_audio_stream_step(mtmd_audio_stream * stream, llama_token /*aud_beg*/) {
    if (!stream) {
        return -2;
    }
    if (g_mock.fail_audio_stream_step_next) {
        g_mock.fail_audio_stream_step_next = false;
        return -2;
    }
    int32_t rows = 0;
    if (stream->flushed_pending_rows > 0) {
        rows = static_cast<int32_t>(stream->flushed_pending_rows);
        stream->flushed_pending_rows = 0;
    } else {
        const size_t step_samples = static_cast<size_t>((static_cast<int64_t>(stream->sample_rate) * stream->step_ms) / 1000);
        if (step_samples == 0 || stream->buffered_samples < step_samples) {
            return 0;
        }
        const size_t n_steps = stream->buffered_samples / step_samples;
        stream->buffered_samples -= n_steps * step_samples;
        rows = static_cast<int32_t>(n_steps * 3);
    }
    stream->last_was_seq_start = !stream->first_emit_done;
    stream->first_emit_done = true;
    stream->embd_buf.assign(static_cast<size_t>(rows) * static_cast<size_t>(stream->n_embd), 0.25f);
    return rows;
}

int32_t mtmd_audio_stream_flush(mtmd_audio_stream * stream, bool end_stream) {
    if (!stream) {
        return 1;
    }
    if (end_stream) {
        stream->ended = true;
    }
    if (stream->buffered_samples == 0 && !end_stream) {
        return 1;
    }
    if (stream->buffered_samples > 0 || end_stream) {
        stream->buffered_samples = 0;
        stream->flushed_pending_rows = 2;
        return 0;
    }
    return 1;
}

bool mtmd_audio_stream_is_seq_start(const mtmd_audio_stream * stream) {
    return stream && stream->last_was_seq_start;
}

const float * mtmd_audio_stream_get_output_embd(const mtmd_audio_stream * stream) {
    return (stream && !stream->embd_buf.empty()) ? stream->embd_buf.data() : nullptr;
}

} // extern "C"
