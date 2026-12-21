# duplex.cpp

[English](README.en.md)

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) ![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg) ![CMake](https://img.shields.io/badge/CMake-3.18%2B-064F8C.svg) ![C ABI](https://img.shields.io/badge/ABI-Stable%20C%20API%20v1-brightgreen.svg) ![Powered by llama.cpp](https://img.shields.io/badge/Powered%20by-llama.cpp%20%2B%20mtmd-orange.svg)

**`duplex.cpp`** は、[`llama.cpp`](https://github.com/ggml-org/llama.cpp) + `mtmd`（マルチモーダル拡張）の KV キャッシュをインプロセスで直接制御するための、**全二重（フルデュプレックス）音声対話向け低レベル C/C++ ABI シム**です。

マイク音声の 240ms〜400ms チャンク（または Streaming ASR の仮認識テキスト差分）を KV キャッシュへ逐次書き込みながら、1 ステップの **Logit Probe** で応答・相槌・割り込みを判定し、不要なプローブや訂正分を **KV 部分ロールバック** で即座に巻き戻すためのプリミティブを、OS・言語・`llama.cpp` 内部構造体に依存しない安定した C ABI（`duplex.dll` / `libduplex.so` / `libduplex.dylib`）として提供します。

### 責務の境界（やること / やらないこと）

| `duplex.cpp` が提供するもの（低レベル KV 基盤） | 上位アプリケーション側の責務 |
|---|---|
| 音声・テキスト（LCP 差分）・静止画の逐次 KV 書き込み | マイク入力 / スピーカー出力 / リサンプリング |
| 1 ステップ Logit Probe と特定トークンのロジット抽出 | VAD や発話開始・終了の最終ポリシー判定 |
| KV 部分ロールバック・失敗時自動復旧・残容量管理 | TTS 再生制御と割り込み時の音声キャンセル |
| マルチシーケンス分離・シーケンス単位 Sampler・状態管理 | 再生済み音声と会話履歴テキストの同期 |
| `llama.cpp` 構造体変更を吸収する安定 C ABI | アプリ固有の対話ステートマシン・プロンプト設計 |

---

## 動作のサマリ（30 秒でわかる全体像）

全二重対話の 1 ターンは、以下の 4 ステップを 1 つの KV キャッシュ上で連続実行することで成り立ちます。

1. **逐次追記**: 240ms ごとの音声埋め込み（または外部 Streaming ASR 仮認識テキストの LCP 差分）を KV キャッシュ末尾へ追記します。
2. **1 ステップ仮評価（Logit Probe）**: 判定用プロンプトを 1 ステップだけデコードし、`[WAIT, BACKCHANNEL, SPEAK, INTERRUPT]` など数トークンのロジットだけを読み出します。
3. **即時巻き戻し（Partial Rollback）**: 仮評価トークンや ASR 訂正分を `duplex_kv_seq_rm` で即座に除去し、KV を綺麗な状態に戻します。
4. **ゼロ再プリフィル生成**: 発話確定後、蓄積済み KV の続きからそのまま応答トークン生成を開始します（再プリフィル不要。Gemma 4 E4B / ROCm 実測で Probe 約 50ms/step、TTFT 約 40ms）。

```mermaid
flowchart LR
    A["1. 音声/ASR 逐次追記"] --> B["2. 1-step Logit Probe"]
    B --> C["3. seq_rm で即時ロールバック"]
    C -->|"待機・継続"| A
    C -->|"発話開始"| D["4. 蓄積済み KV から即生成"]
```

### 3 つの入力モード（自動判定）

`duplex_kv_create_ex()` はモデル名をハードコードせず、`mmproj_path` の有無と `mtmd` の実測ケーパビリティからモードを自動決定します。

| モード (`duplex_kv_input_mode`) | 判定条件 | 対象モデル例 | KV 同期方式と計算量 | リアルタイム用途での位置づけ |
|---|---|---|---|---|
| **`DUPLEX_KV_INPUT_AUDIO_STREAM` (2)** | `mmproj` あり ＆ 音声対応 ＆ Streaming 可 | Gemma 4 E4B（Causal Streaming Encoder） | `duplex_kv_audio_*`（新規フレームのみ追記 / $O(1)$） | **推奨（ネイティブ音声）** |
| **`DUPLEX_KV_INPUT_TEXT_ONLY` (0)** | `mmproj` なし、または音声非対応 `mmproj` | 任意のテキスト GGUF LLM（Gemma 4 12B / Qwen3 / Llama 等） | `duplex_kv_text_*`（外部 Streaming ASR 仮認識の LCP 差分更新） | **推奨（テキスト LLM + 外部 ASR）** |
| **`DUPLEX_KV_INPUT_AUDIO_BATCH` (1)** | `mmproj` あり ＆ 音声対応 ＆ 非 Streaming | Qwen-Omni / Ultravox（Non-Causal Encoder） | `duplex_kv_audio_*`（発話頭から蓄積 PCM を再エンコード / $O(T^2)$） | **互換フォールバック**（短発話・大きめの `step_ms` 向け） |

---

## 既存アプローチとの比較（Pros / Cons）

音声対話システムを実現する代表的なアプローチと比較すると、`duplex.cpp` は **「汎用 LLM の知能・エコシステム」と「全二重に近い低遅延・割り込み応答」の中間領域** を埋める位置づけです。

| 観点 | ASR → LLM → TTS カスケード（一般的な HTTP / ターン制） | End-to-End 全二重音声モデル（例: Moshi 等） | **`duplex.cpp`（`llama.cpp` インプロセス KV 制御）** |
|---|---|---|---|
| **モデルの自由度・最新 LLM 追従** | **高い**（任意のテキスト LLM を差し替え可能） | 低い（専用アーキテクチャ・専用モデルに固定） | **高い**（任意の GGUF LLM / 音声対応 `mmproj` を利用可能） |
| **応答遅延（TTFT）・発話中の先読み** | 遅い（VAD 確定後に毎回テキスト送信＋再プリフィル） | **極めて速い**（音声トークンを常時同時生成） | **速い**（発話中に KV へ逐次追記済みのため確定後すぐ生成） |
| **相槌・割り込み判定の柔軟性** | 難しい（ターン途中の状態評価が構造的に困難） | モデル学習に依存（プロンプト制御が難しい） | **高い**（1 ステップ Logit Probe ＋ 即時 KV ロールバック） |
| **声色・韻律の自然な同時発話** | 外部 TTS 依存 | **ネイティブ対応** | 外部 TTS 依存（テキスト生成＋TTS 再生の連携が必要） |
| **ツール呼び出し・長文知識・日本語力** | **強い**（汎用 LLM の能力をそのまま活用） | 汎用 LLM に比べると制約が出やすい | **強い**（汎用 LLM の能力をそのまま活用） |

> **なぜ `llama-server`（HTTP）や `libllama` 直接 FFI ではなく C ABI シムなのか**:
> 240ms ごとの KV 追記 → 1 ステップ Probe → 即時 `seq_rm` ロールバックは HTTP 境界では扱いにくく、一方で Python 等から `libllama` の C 構造体を直接バインドすると `llama.cpp` の更新で即座に ABI が壊れます。`duplex.cpp` は両者の間に入り、不透明ハンドルとプリミティブ型だけの安定 C ABI でインプロセス制御を提供します。

### 正直なトレードオフ（Cons / 向いていないケース）

- **真の End-to-End 音声同時生成ではない**: Moshi のように音声波形を直接同時生成するわけではなく、応答音声の生成・再生キャンセル・再生位置同期は上位アプリ＋外部 TTS 側で担います。
- **上位の全二重制御は別途実装が必要**: VAD、TTS 再生と生成トークンの同期、割り込みキャンセル、会話履歴整合は上位アプリケーション側で実装します。
- **`llama.cpp` のバージョン追従が必要**: 外部 C ABI は安定していますが、内部では `llama.h` / `mtmd.h` に直接リンクするため、`llama.cpp` 更新時は一致するヘッダでの再ビルドが必要です。
- **`AUDIO_BATCH` の計算量**: 非因果型エンコーダではチャンクごとに発話頭から再エンコードするため $O(T^2)$ の計算量になります。長時間リアルタイム対話には `AUDIO_STREAM` または `TEXT_ONLY` を使用してください。
- **通常のターン制チャットや多クライアント配信には過剰**: 複数ユーザー向けの一般的な HTTP API 用途であれば `llama-server` の方がシンプルです。

---

## クイックスタート

> **上位アプリケーションの実装例**: マイク入力・Streaming ASR・Logit Probe によるターンテイキング判定・TTS 再生・割り込み制御まで含めた実装例は [**DuplexKit**](https://github.com/pic-jpn/DuplexKit) を参照してください。

### Python（`ctypes`）からの最小呼び出し例

```python
import ctypes
import os

llama_dir = r"C:\path\to\llama-rocm"
shim_path = r"D:\path\to\duplex.cpp\build\duplex.dll"
if os.name == "nt":
    os.add_dll_directory(llama_dir)
    os.add_dll_directory(os.path.dirname(shim_path))

lib = ctypes.CDLL(shim_path)

# 1. ABI バージョン確認（必要ならプロセス単位のログ抑制を明示呼び出し）
lib.duplex_kv_api_version.restype = ctypes.c_int32
assert lib.duplex_kv_api_version() == 1

lib.duplex_kv_set_global_log_enabled.argtypes = [ctypes.c_int32]
lib.duplex_kv_set_global_log_enabled(0)

# 2. ハンドル生成
lib.duplex_kv_create.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32,
    ctypes.c_char_p, ctypes.c_int32,
]
lib.duplex_kv_create.restype = ctypes.c_void_p

err = ctypes.create_string_buffer(512)
h = lib.duplex_kv_create(
    b"path/to/gemma4-e4b.gguf",
    b"path/to/mmproj-gemma4-e4b.gguf",
    llama_dir.encode("utf-8"),
    6144,  # n_ctx
    2,     # n_seq_max (seq_id=0: 対話, seq_id=1: 割り込み監視)
    99,    # n_gpu_layers
    1,     # swa_full (SWA モデルでの任意位置ロールバックに必須)
    0,     # verbose (互換引数。ログ制御は duplex_kv_set_global_log_enabled を使用)
    err,
    len(err),
)
if not h:
    raise RuntimeError(err.value.decode("utf-8", "replace"))

# 3. 音声ターン開始 → 240ms チャンク投入 → 末尾フラッシュ → 終了
lib.duplex_kv_audio_begin.argtypes = [
    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p
]
lib.duplex_kv_audio_begin.restype = ctypes.c_int32

lib.duplex_kv_audio_push_and_sync.argtypes = [
    ctypes.c_void_p, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
]
lib.duplex_kv_audio_push_and_sync.restype = ctypes.c_int32

lib.duplex_kv_audio_flush.argtypes = [
    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
]
lib.duplex_kv_audio_flush.restype = ctypes.c_int32

pos = lib.duplex_kv_audio_begin(h, 0, 0, 240, b"")
n_rows = ctypes.c_int32(0)
pcm_chunk = (ctypes.c_float * 3840)()  # 16kHz * 0.24s
pos = lib.duplex_kv_audio_push_and_sync(h, 0, pcm_chunk, 3840, pos, ctypes.byref(n_rows))
pos = lib.duplex_kv_audio_flush(h, 0, 0, pos, ctypes.byref(n_rows))

# 4. 後始末
lib.duplex_kv_audio_end(h, 0)
lib.duplex_kv_destroy(h)
```

### C / C++ からの最小呼び出し例

```c
#include "duplex.h"
#include <stdio.h>

int main(void) {
    duplex_kv_set_global_log_enabled(0);

    duplex_kv_create_params p = duplex_kv_create_params_default();
    p.model_path = "gemma4-e4b.gguf";
    p.mmproj_path = "mmproj-gemma4-e4b.gguf";
    p.backend_dir = "./llama-bin";

    char err[512] = {0};
    duplex_kv_handle * h = duplex_kv_create_ex(&p, err, sizeof(err));
    if (!h) {
        fprintf(stderr, "create failed: %s\n", err);
        return 1;
    }

    printf("mode=%d sr=%d n_ctx_seq=%d partial_rollback=%d\n",
        duplex_kv_get_input_mode(h),
        duplex_kv_get_sample_rate(h),
        duplex_kv_get_n_ctx_seq(h),
        duplex_kv_supports_partial_rollback(h));

    duplex_kv_destroy(h);
    return 0;
}
```

---

## 詳細な動作仕様

### 1. 240ms チャンクの内部処理シーケンス

```mermaid
sequenceDiagram
    participant Mic as マイク入力 (240ms PCM)
    participant App as 上位アプリ (+ 外部 ASR)
    participant Shim as duplex.cpp
    participant KV as llama.cpp KV Cache

    alt 音声モード (AUDIO_STREAM / AUDIO_BATCH)
        App->>Shim: duplex_kv_audio_begin(seq_id=0, start_pos, step_ms=240)
    else テキストモード (TEXT_ONLY)
        App->>Shim: duplex_kv_text_begin(seq_id=0, start_pos, text_open_prefix)
    end

    loop 240ms チャンクごと (発話中)
        Mic->>App: PCM float32 チャンク
        alt AUDIO_STREAM (2)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: 新規音声フレームの埋め込み行だけ KV 末尾に追記
        else AUDIO_BATCH (1)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: start_pos まで seq_rm → 蓄積 PCM を再エンコード
        else TEXT_ONLY (0)
            Note over App: 外部 Streaming ASR で仮認識テキストを更新
            App->>Shim: duplex_kv_text_sync(partial_asr_text)
            Shim->>KV: 前回トークン列との LCP 差分以降を seq_rm → 新末尾を追記
        end
        Shim-->>App: 更新後の kv_pos を返却

        Note over App,KV: ターンテイキング判定 (Logit Probe / 3 モード共通)
        App->>Shim: duplex_kv_decode_tokens(probe_tokens, start_pos=kv_pos, need_last_logit=1)
        Shim->>KV: 仮プローブトークンを 1 ステップ評価
        App->>Shim: duplex_kv_get_logits_subset([WAIT, BC, SPEAK, INT])
        Shim-->>App: 4 トークン分のロジットのみ返却
        App->>Shim: duplex_kv_seq_rm(seq_id=0, p0=kv_pos, p1=-1)
        Shim->>KV: 仮プローブトークンを KV から即ロールバック
    end

    Note over App,KV: 発話確定 → 端数フラッシュ → 応答生成
    alt 音声モード (AUDIO_STREAM / AUDIO_BATCH)
        App->>Shim: duplex_kv_audio_flush(seq_id=0, end_stream=0)
        App->>Shim: duplex_kv_audio_end(seq_id=0)
    else テキストモード (TEXT_ONLY)
        App->>Shim: duplex_kv_text_end(seq_id=0)
    end
    App->>Shim: duplex_kv_decode_tokens(turn_close_tokens, need_last_logit=1)
    loop トークン生成 (EOG まで)
        App->>Shim: duplex_kv_sample_next_seq(seq_id=0, temp, top_k, seed)
        Shim-->>App: next_token_id
        App->>Shim: duplex_kv_decode_tokens([next_token_id], need_last_logit=1)
    end
```

### 2. マルチシーケンスによる KV 分離

`n_seq_max >= 2` で初期化すると、1 つのモデルコンテキスト内で複数の独立した KV 空間と独立した Sampler 状態を並行運用できます。AI 発話中の割り込み監視（`seq_id = 1`）を行っても、メイン対話（`seq_id = 0`）の KV やサンプリング状態に影響しません。

```mermaid
flowchart LR
    subgraph Seq0["seq_id = 0 : メイン対話 KV & Sampler 0"]
        direction LR
        P0["System Prompt"] --> U0["ユーザー音声 / ASR テキスト"] --> R0["AI 応答トークン"]
    end

    subgraph Seq1["seq_id = 1 : 割り込み監視 KV & Sampler 1"]
        direction LR
        P1["割り込み判定 Prompt"] --> U1["被せ発話の音声 / ASR テキスト"] --> J1["CONTINUE / HOLD / YIELD / STEER"]
    end
```

### 3. シーケンス状態モデル

各 `seq_id` は以下の 3 状態を持ち、`duplex_kv_get_seq_state(h, seq_id)` で常に参照できます。

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> AUDIO_ACTIVE: audio_begin()
    IDLE --> TEXT_ACTIVE: text_begin()
    AUDIO_ACTIVE --> IDLE: audio_end() / memory_clear() / state_seq_load() / prefix seq_rm()
    TEXT_ACTIVE --> IDLE: text_end() / memory_clear() / state_seq_load() / prefix seq_rm()
```

- **`DUPLEX_KV_SEQ_IDLE (0)`**: `decode_tokens`, `image_rgb`, `audio_begin`, `text_begin`, `seq_rm`, `state_seq_save/load` が可能。
- **`DUPLEX_KV_SEQ_AUDIO_ACTIVE (1)`**: `audio_push_and_sync`, `audio_flush`, `audio_end`, `decode_tokens`（Probe）, `seq_rm` が可能。`text_begin` および `image_rgb` は `DUPLEX_KV_ERR_INVALID_STATE` で拒否されます。また `audio_flush(..., end_stream=1, ...)` 完了後の追加 `push` / `flush` も `DUPLEX_KV_ERR_INVALID_STATE` で拒否されます。
- **`DUPLEX_KV_SEQ_TEXT_ACTIVE (2)`**: `text_sync`, `text_end`, `decode_tokens`（Probe）, `seq_rm` が可能。`audio_begin` および `image_rgb` は `DUPLEX_KV_ERR_INVALID_STATE` で拒否されます。
- 現在の次書き込み位置は `duplex_kv_get_seq_next_pos(h, seq_id)`（空なら `0`、それ以外は `pos_max + 1`）で安全に取得できます。

### 4. 統一エラーモデル・容量管理・ロールバック安全性

- **統一エラー照会**: 既存 C ABI（v1）の戻り値規約を維持しつつ、全 API（`void` 関数・`size_t` 関数含む）の実行結果をハンドル単位で記録します。任意の呼び出し直後に `duplex_kv_get_last_error(h)`（`duplex_kv_error` 列挙値）と `duplex_kv_get_last_error_message(h)` で詳細を取得できます。
- **残容量計算（M-RoPE / `kv_unified` 対応）**: `duplex_kv_get_seq_remaining(h, seq_id, current_pos)` は、時間方向の位置だけでなく、M-RoPE 画像の追加 KV スロット消費や `kv_unified = 1` 時の他シーケンス占有分まで加味した実残りスロット数を返します。
- **非破壊の事前検証と失敗時自動ロールバック**:
  - `duplex_kv_text_sync` や `AUDIO_BATCH` 再エンコードは、既存 KV を消す前にロールバック後の容量適合性を事前検証します（容量超過時は既存 KV を破壊せず `DUPLEX_KV_ERR_KV_CAPACITY` を返却）。
  - `n_batch` を超える長文・埋め込みデコードは自動チャンク分割され、途中チャンクで失敗した場合は部分書き込みを `seq_rm` で自動ロールバックします（ロールバック自体も失敗した場合は `DUPLEX_KV_ERR_ROLLBACK_FAILED` を報告）。

### 5. 静止画入力（`duplex_kv_image_rgb`）

画像対応は上の 3 入力モードとは独立しており、画像専用 `mmproj` では `TEXT_ONLY` モードでも `duplex_kv_supports_vision(h) == 1` となります。

1. 画像を packed RGB24（上から順に行を並べ、行末パディングなし、各辺 1〜4096 px）に変換します。
2. 対象 `seq_id` が `DUPLEX_KV_SEQ_IDLE` であること（アクティブな音声・テキストターンが閉じていること）を確認します。
3. 会話テンプレートの画像位置で `duplex_kv_image_rgb(h, seq_id, pos, rgb, width, height)` を呼び出し、返却された次位置から質問や応答生成を続けます。実機動作例は [tests/image_rgb.c](tests/image_rgb.c) を参照してください。

---

## C API 一覧

詳細は [include/duplex.h](include/duplex.h) を参照してください。

| カテゴリ | 主な関数 |
|---|---|
| **バージョン / ログ / エラー** | `duplex_kv_api_version`, `duplex_kv_set_global_log_enabled`, `duplex_kv_get_last_error`, `duplex_kv_get_last_error_message`, `duplex_kv_clear_last_error` |
| **ライフサイクル** | `duplex_kv_create_params_default`, `duplex_kv_create_ex`, `duplex_kv_create`, `duplex_kv_destroy` |
| **モデル情報 / コンテキスト** | `duplex_kv_get_input_mode`, `duplex_kv_get_sample_rate`, `duplex_kv_supports_audio_stream`, `duplex_kv_supports_vision`, `duplex_kv_supports_seq_remove`, `duplex_kv_supports_partial_rollback`, `duplex_kv_supports_state_snapshot`, `duplex_kv_get_n_vocab`, `duplex_kv_get_n_embd`, `duplex_kv_get_n_ctx`, `duplex_kv_get_n_ctx_seq`, `duplex_kv_get_n_batch`, `duplex_kv_get_n_ubatch`, `duplex_kv_get_n_seq_max`, `duplex_kv_get_kv_unified`, `duplex_kv_get_meta_str`, `duplex_kv_get_default_media_marker` |
| **トークナイズ** | `duplex_kv_tokenize`, `duplex_kv_token_to_piece`, `duplex_kv_is_eog` |
| **KV 操作 / 状態 / 容量 / スナップショット** | `duplex_kv_memory_clear`, `duplex_kv_seq_rm`, `duplex_kv_get_seq_pos_min`, `duplex_kv_get_seq_pos_max`, `duplex_kv_get_seq_next_pos`, `duplex_kv_get_seq_state`, `duplex_kv_get_seq_remaining`, `duplex_kv_state_seq_size`, `duplex_kv_state_seq_save`, `duplex_kv_state_seq_load` |
| **推論 / Logit / Sampler** | `duplex_kv_decode_tokens`, `duplex_kv_get_logits_subset`, `duplex_kv_sample_next`, `duplex_kv_sample_next_seq`, `duplex_kv_sample_next_biased`, `duplex_kv_sample_next_biased_seq`, `duplex_kv_sampler_reset` |
| **音声ターン** | `duplex_kv_audio_begin`, `duplex_kv_audio_push_and_sync`, `duplex_kv_audio_flush`, `duplex_kv_audio_end` |
| **静止画** | `duplex_kv_supports_vision`, `duplex_kv_image_rgb` |
| **テキストターン (LCP 差分)** | `duplex_kv_text_begin`, `duplex_kv_text_sync`, `duplex_kv_text_end` |

---

## ビルド・テスト手順

### 必要なもの
- C++17 対応コンパイラ（Windows: Visual Studio 2022+ / MSVC、Linux: GCC / Clang、macOS: Apple Clang）
- CMake 3.18 以上（Ninja 推奨）
- 実行時に使用する `llama.cpp` と**同一コミット**のヘッダ（`include/`, `ggml/include/`, `tools/mtmd/`）および共有ライブラリ

### Windows（ビルド済み `llama.cpp` リリース DLL を使う場合）

1. **使用中の `llama.cpp` と同一コミットのヘッダを取得**
   ```powershell
   git init third_party/llama.cpp
   git -C third_party/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
   git -C third_party/llama.cpp config core.sparseCheckout true
   Set-Content third_party/llama.cpp/.git/info/sparse-checkout -Value @("include/", "ggml/include/", "tools/mtmd/")
   git -C third_party/llama.cpp fetch --depth 1 --filter=blob:none origin <FULL_COMMIT_SHA>
   git -C third_party/llama.cpp checkout FETCH_HEAD
   ```

2. **DLL から MSVC インポートライブラリ（`.lib`）を生成**
   ```powershell
   .\scripts\gen_import_libs.ps1 `
     -DllDir "C:\path\to\llama-prebuilt" `
     -OutDir ".\build\import_libs"
   ```

3. **Developer Command Prompt（または `vcvars64.bat` 適用済み環境）でビルド & テスト**
   ```powershell
   cmake -S . -B build -G Ninja `
     -DCMAKE_BUILD_TYPE=Release `
     -DLLAMA_CPP_DIR=".\third_party\llama.cpp" `
     -DLLAMA_BUILD_DIR=".\build\import_libs" `
     -DDUPLEX_BUILD_TESTS=ON

   cmake --build build
   ctest --test-dir build --output-on-failure
   ```

### Linux / macOS（`llama.cpp` をソースからビルド済みの場合）

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="/path/to/llama.cpp" \
  -DLLAMA_BUILD_DIR="/path/to/llama.cpp/build" \
  -DDUPLEX_BUILD_TESTS=ON

cmake --build build
ctest --test-dir build --output-on-failure
```

### テストスイートとサニタイザ（ASan / UBSan）

- **モデル不要テスト（CTest 自動登録・1 秒未満）**:
  - [tests/api_contract.c](tests/api_contract.c): グローバルログ非汚染、統一エラー、状態遷移・排他、シーケンス単位 Sampler 独立性、Fault Injection による部分ロールバック復旧、セル値レベルの KV ロールバック検証。
  - [tests/kv_state_fuzz.c](tests/kv_state_fuzz.c): 1000 回連続 Probe ロールバック、Probe 直後の ASR 訂正、3 入力モード × `kv_unified` (0/1) の全 6 シナリオにおける Property-based ランダム操作列検証。
- **AddressSanitizer / UBSan 検証**:
  `-DDUPLEX_ENABLE_SANITIZERS=ON` を指定して構成・ビルドすると、MSVC では `/fsanitize=address`、GCC/Clang では `-fsanitize=address,undefined` で全ターゲットおよび CTest を検証できます。
- **実 GGUF モデル回帰テスト**:
  `-DDUPLEX_TEST_MODEL=<model.gguf>`（任意で `-DDUPLEX_TEST_MMPROJ`, `-DDUPLEX_TEST_BACKEND_DIR`）を指定すると、[tests/kv_context_safety.c](tests/kv_context_safety.c) も CTest に登録されます。

---

## 使用上の注意点

1. **`llama.cpp` のヘッダと実行時 DLL/SO のバージョンを揃える**
   - 外部 C ABI は安定していますが、内部では `llama.cpp` の C++ API に直接リンクしています。`llama.cpp` を更新した際は一致するヘッダで再ビルドしてください。
2. **プロセス単位のグローバル設定（ログとバックエンド寿命）**
   - `duplex_kv_create_ex()` はプロセス全体のログコールバックを自動変更しません。ログ抑制が必要な場合はプロセス初期化時に `duplex_kv_set_global_log_enabled(0)` を明示呼び出ししてください。
   - `llama_backend_init()` / `ggml_backend_load_all*()` はプロセス寿命で一度だけ初期化され、ハンドル破棄時には解放されません（複数ハンドル・同一プロセス内共存の安全性を優先しています）。
3. **スレッドセーフ性**
   - 1 つの `duplex_kv_handle *` インスタンスはスレッドセーフではありません。複数スレッドからアクセスする場合は呼び出し側で排他制御を行ってください。
4. **Windows での OpenMP ランタイム競合（`OMP: Error #15`）**
   - Python の同一プロセス内で `numpy` / `PyTorch`（Intel `libiomp5md.dll`）と `llama.cpp`（LLVM `libomp.dll`）を同時ロードすると `OMP: Error #15` で終了することがあります。推論サーバーを別プロセスに分離するか、起動前に `KMP_DUPLICATE_LIB_OK=TRUE` を設定してください。
5. **SWA モデルと `swa_full`**
   - Gemma 4 など Sliding Window Attention 層を持つモデルで任意位置への KV 部分ロールバックを行うには `swa_full = 1` が必須です。
6. **音声開始マーカーの自動重複抑止と末尾フラッシュ**
   - `AUDIO_STREAM` モードでは `mtmd_audio_stream` が初回出力時に音声開始トークンを自動付与するため、`audio_open_prefix` 末尾の重複は `duplex_kv_audio_begin` が自動除去します。発話終了時は `duplex_kv_audio_end` の前に `duplex_kv_audio_flush` を呼んで端数音声を反映してください。
7. **`duplex_kv_token_to_piece` のバッファ仕様**
   - 出力バッファは **NUL 終端されません**。必ず戻り値のバイト数（負の場合はバッファ不足／エラー）を使ってスライスしてください。
8. **モデルファイル・バックエンドバイナリは同梱されません**
   - GGUF モデル、`mmproj`、`llama.cpp` の共有ライブラリは本リポジトリに含まれません。実行時に `backend_dir` と OS の共有ライブラリ探索パスを指定してください。

---

## 参考・関連プロジェクト

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — GGUF 推論エンジンおよび `mtmd` マルチモーダル音声・画像エンコーダの基盤。
- **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** / **[speech.cpp](https://github.com/nyosegawa/speech.cpp)** — ggml エコシステムにおける高速なネイティブ音声認識・音声合成プロジェクト。
- **[Moshi (Kyutai Labs)](https://github.com/kyutai-labs/moshi)** — End-to-End でのフルデュプレックス音声対話を先駆的に実現したモデル・実装。
- **[MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o)** / **[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni)** — リアルタイム音声対話に対応する代表的なオムニモーダル LLM 群。
- **[Voice Activity Projection (VAP)](https://github.com/ErikEkstedt/VoiceActivityProjection)** — リアルタイムなターンテイキング・相槌タイミング予測の代表的アプローチ。

---

## ライセンス

本プロジェクトは [MIT License](LICENSE) の下で公開されています。商用利用・改変・再頒布を含め自由に利用できます。
