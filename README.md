# duplex.cpp

[English](README.en.md)

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg) ![CMake](https://img.shields.io/badge/CMake-3.18%2B-064F8C.svg) ![C ABI](https://img.shields.io/badge/ABI-Stable%20C%20API%20v1-brightgreen.svg) ![Powered by llama.cpp](https://img.shields.io/badge/Powered%20by-llama.cpp%20%2B%20mtmd-orange.svg)

**`duplex.cpp`** は、[`llama.cpp`](https://github.com/ggml-org/llama.cpp) + `mtmd`（マルチモーダル拡張）の上に乗る、**フルデュプレックス（全二重）音声対話向けの薄い C/C++ ABI シム**です。

マイク音声の 240ms〜400ms チャンクを KV キャッシュへ逐次書き込みながら、1 ステップの **Logit Probe** で「待機・相槌・発話開始・割り込み」を判定し、不要なプローブや中断分を **KV 部分ロールバック** で即座に巻き戻す——という全二重対話の中核処理を、**OS・言語・`llama.cpp` 内部構造体に依存しない安定した C ABI**（`duplex.dll` / `libduplex.so` / `libduplex.dylib`）として提供します。

---

## アーキテクチャ

### 1. 全体構成（責務の分離）

`duplex.cpp` は「上位の音声対話アプリ」と「`llama.cpp` / `mtmd` 本体」の境界に立ち、C++ 構造体の差分や音声エンコーダ方式の違いを吸収します。

```mermaid
flowchart TB
    subgraph App["上位アプリケーション (Python / Rust / C# など)"]
        A1["マイク入力 & 話者管理"]
        A2["ターンテイキング判定 & TTS 再生"]
    end

    subgraph Shim["duplex.cpp (duplex.dll / libduplex.so / libduplex.dylib)"]
        S1["安定 C ABI (include/duplex.h)"]
        S2["ターン入力管理 (Audio Stream / Audio Batch / Text LCP)"]
        S3["KV ロールバック・Logit Probe・Sampler 管理"]
    end

    subgraph Engine["llama.cpp + mtmd (ROCm / CUDA / Vulkan / Metal / CPU)"]
        E1["mtmd 音声エンコーダ (音声モード時)"]
        E2["llama_context (KV Cache / 推論)"]
    end

    A1 & A2 <-->|"FFI / ctypes (不透明ハンドル duplex_kv_handle*)"| S1
    S1 --> S2 & S3
    S2 <-->|"C++ API 直接呼び出し"| E1
    S3 <-->|"C++ API 直接呼び出し"| E2
```

### 2. 240ms チャンクの内部処理シーケンス

ユーザー発話中、`duplex.cpp` は 240ms〜400ms ごとに「入力の KV 差分追記（音声埋め込み、または Streaming ASR 仮認識テキストの LCP 差分）→ プローブ評価 → プローブのロールバック」を繰り返します。プローブ判定は **約 50ms/step**、発話確定後の **LLM TTFT は約 40ms** で動作します（Gemma 4 E4B / ROCm 実測）。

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
        alt AUDIO_STREAM (2): Streaming Audio Encoder (例: Gemma 4 E4B)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: 新規音声フレームの埋め込み行だけ KV 末尾に追記
        else AUDIO_BATCH (1): Non-Causal Encoder (例: Qwen-Omni)
            App->>Shim: duplex_kv_audio_push_and_sync(pcm)
            Shim->>KV: start_pos まで seq_rm → 蓄積 PCM を再エンコードして書き込み
        else TEXT_ONLY (0): テキスト専用 LLM + 外部 Streaming ASR (例: Gemma 4 12B / Qwen3)
            Note over App: 外部 Streaming ASR で仮認識テキストを更新
            App->>Shim: duplex_kv_text_sync(partial_asr_text)
            Shim->>KV: 前回トークン列との LCP 差分以降を seq_rm → 新末尾トークンを追記
        end
        Shim-->>App: 更新後の kv_pos を返却

        Note over App,KV: ターンテイキング判定 (Logit Probe / 3 モード共通)
        App->>Shim: duplex_kv_decode_tokens(probe_tokens, start_pos=kv_pos, need_last_logit=1)
        Shim->>KV: 仮のプローブトークンを 1 ステップ評価
        App->>Shim: duplex_kv_get_logits_subset([WAIT, BC, SPEAK, INT])
        Shim-->>App: 4 トークン分のロジットのみ返却
        App->>Shim: duplex_kv_seq_rm(seq_id=0, p0=kv_pos, p1=-1)
        Shim->>KV: プローブ仮トークンを KV から即ロールバック
    end

    Note over App,KV: SPEAK 判定 → 端数音声をフラッシュし入力ターンを閉じて応答生成
    alt 音声モード (AUDIO_STREAM / AUDIO_BATCH)
        App->>Shim: duplex_kv_audio_flush(seq_id=0, end_stream=0)
        App->>Shim: duplex_kv_audio_end(seq_id=0)
    else テキストモード (TEXT_ONLY)
        App->>Shim: duplex_kv_text_end(seq_id=0)
    end
    App->>Shim: duplex_kv_decode_tokens(turn_close_tokens, need_last_logit=1)
    loop トークン生成 (EOG まで)
        App->>Shim: duplex_kv_sample_next(temp, top_k, seed)
        Shim-->>App: next_token_id
        App->>Shim: duplex_kv_decode_tokens([next_token_id], need_last_logit=1)
    end
```

### 3. マルチシーケンスによる KV キャッシュ分離と長時間稼働時の容量管理

`n_seq_max >= 2` で初期化すると、1 つのモデルコンテキスト内で 2 つの独立した KV 空間を並行運用できます。AI が発話している最中にユーザーが割り込んでも、メイン対話（`seq_id=0`）を壊さずに割り込み意図を判定できます。

```mermaid
flowchart LR
    subgraph Seq0["seq_id = 0 : メイン対話 KV"]
        direction LR
        P0["System Prompt"] --> U0["ユーザー音声埋め込み / ASR テキスト (追記)"] --> R0["AI 応答トークン"]
    end

    subgraph Seq1["seq_id = 1 : AI 発話中の割り込み監視 KV"]
        direction LR
        P1["割り込み判定 Prompt"] --> U1["被せ発話の音声 / ASR テキスト"] --> J1["CONTINUE / HOLD / YIELD / STEER"]
    end
```

長時間セッションでコンテキスト溢れや KV 破損を防ぐため、`duplex.cpp` は以下をネイティブに管理します。

- **実効コンテキストと残容量の取得**: `duplex_kv_get_n_ctx` / `duplex_kv_get_n_ctx_seq` に加え、M-RoPE 画像（`n_tokens > n_pos` となる追加 KV スロット消費）や `kv_unified = 1`（`duplex_kv_create_ex` で全シーケンス共有プールを有効化した場合の他シーケンス占有分）まで加味した残り KV スロット数を `duplex_kv_get_seq_remaining(h, seq_id, current_pos)` で取得できます。
- **自動バッチ分割と失敗時ロールバック**: `n_batch` を超える長文・埋め込みデコードは内部で自動チャンク分割され、途中で KV 上限やエラーが発生した場合は部分書き込みを `seq_rm` で自動ロールバックして position の歯抜け（KV ホール）を防ぎます。
- **状態トラッキングの自動同期**: `duplex_kv_memory_clear` や `duplex_kv_seq_rm`、`duplex_kv_state_seq_load` 実行時に、アクティブな音声ストリーム・LCP テキスト状態・M-RoPE スロット追跡も自動で同期・解放されます。

### 4. 3 モード入力の自動切替（ケーパビリティ判定）

`duplex_kv_create()` はモデル名をハードコードせず、`mmproj_path` の有無と `mtmd_support_audio()` / `mtmd_support_audio_stream()` の実測結果から `duplex_kv_get_input_mode()` を自動決定します。

| モード (`duplex_kv_input_mode`) | 判定条件 | 対象モデル例 | KV 同期 API |
|---|---|---|---|
| **`DUPLEX_KV_INPUT_AUDIO_STREAM` (2)** | `mmproj` あり ＆ 音声対応 ＆ Streaming 可 | Gemma 4 E4B（Causal Streaming Encoder） | `duplex_kv_audio_*`（差分埋め込み追記 / $O(1)$） |
| **`DUPLEX_KV_INPUT_AUDIO_BATCH` (1)** | `mmproj` あり ＆ 音声対応 ＆ 非 Streaming | Qwen-Omni / Ultravox（Non-Causal Encoder） | `duplex_kv_audio_*`（PCM 蓄積＋再エンコード） |
| **`DUPLEX_KV_INPUT_TEXT_ONLY` (0)** | `mmproj` なし、または音声非対応 `mmproj` | **任意のテキスト GGUF LLM**（Gemma 4 12B / Qwen3 8B / Llama 等） | `duplex_kv_text_*`（Streaming ASR 仮認識の **LCP 最長共通プレフィックス差分ロールバック＋追記**） |

※`duplex_kv_text_begin / duplex_kv_text_sync / duplex_kv_text_end` は、外部の Streaming ASR から届く仮認識テキストを `parse_special=false` でトークナイズし、前回書き込んだトークン列との最長共通プレフィックス（LCP）を算出して変化した末尾以降だけを `seq_rm` で巻き戻して追記します。
※初期化時にはダミー 2 トークンを実際にデコードし、`seq_remove` / `partial_rollback` / `state_snapshot` の 3 能力を実機判定してキャッシュをクリアします。

---

## 静止画を会話に追加する

画像対応は上の 3 モードとは独立しています。画像専用の `mmproj` では、`duplex_kv_get_input_mode()` が `TEXT_ONLY` でも `duplex_kv_supports_vision(h)` は 1 を返します。

1. ホスト側で画像を RGB24（上から順に行を並べ、行末の余白なし、各辺 1〜4096 ピクセル）に変換します。
2. 同じ `seq_id` で音声やテキストの同期中なら、最後の同期を済ませて `duplex_kv_audio_end` または `duplex_kv_text_end` を呼びます。
3. 会話テンプレートの画像位置で `duplex_kv_image_rgb(h, seq_id, pos, rgb, width, height)` を呼びます。画像マーカーは mtmd が挿入します。成功時の戻り値を次のデコード位置に使い、質問や応答開始トークンを追加してから生成します。

戻り値が負なら処理を止めます。評価失敗（`-7`）時はシム内部で `current_pos` 以降の部分書き込みを自動ロールバックしますが、上位の状態とズレがある場合はシーケンスを復元またはクリアしてください。M-RoPE 採用モデル（時間方向の `pos` 増分より多くの KV スロットを消費するモデル）でも、`duplex_kv_get_seq_remaining` は実消費スロット数を反映した残量を返します。[SmolVLM の動作例](tests/image_rgb.c)では、赤と青の画像を別々のシーケンスに渡します。

---

## なぜこの方式にしたのか

### 1. なぜ Python `ctypes` 直接呼び出しではなく、薄い C/C++ シムを挟むのか
`llama.cpp` は更新が非常に速く、`llama_model_params`・`llama_context_params`・`llama_batch`・`mtmd_context_params` などの C 構造体レイアウトが頻繁に変化します。Python 側で `ctypes.Structure` を手書き定義していると、**`llama.cpp` の更新 1 つでメモリ破壊や即クラッシュ**を起こし、OS 間のパディング差も保守しきれません。

`duplex.cpp` は内部で `llama.h` / `mtmd.h` を直接インクルードしてコンパイルし、外部には不透明ポインタ（`duplex_kv_handle *`）とプリミティブ型のみの安定した C ABI（`DUPLEX_KV_SHIM_API_VERSION` でバージョン管理）だけを公開します。

### 2. なぜ `llama-server`（HTTP API）ではなくインプロセス KV 直接制御なのか
通常の OpenAI 互換 HTTP サーバー経由では、以下のリアルタイム全二重制御が構造的に困難です。
- 240ms〜400ms ごとに届くマイク音声の **インクリメンタル KV 追記**
- 発話途中の毎チャンクで **プローブトークンを評価 → 数トークンのロジットだけ取得 → 直後に KV ロールバック** する処理
- AI 発話中の割り込み（HOLD / YIELD / STEER）に応じた即時 KV 巻き戻しと再生成

### 3. なぜ Streaming と Re-encode を単一 API に統一したのか
音声対応 LLM には Causal Streaming Encoder と Non-Causal Encoder の両方が存在します。PCM バッファ管理とロールバック再評価を C++ シム側へ隠蔽することで、上位のターン制御・対話ロジックをモデル非依存に保てます。

### 4. なぜアプリケーション本体と別リポジトリに分離したのか
- `duplex.cpp` 自体は **ヘッダ 1 本・ソース 1 本の軽量 C++ プロジェクト** に保てる
- `llama.cpp` のバージョン追従や Windows / Linux / macOS 向けバイナリビルドを、上位アプリから独立して管理できる
- Python に限らず Rust / Go / C# / C++ 等からそのまま FFI 利用できる

---

## 呼び出し方（Usage）

### Python（`ctypes`）からの最小呼び出し例

```python
import ctypes
import os

# Windows: llama.dll / mtmd.dll / ggml-*.dll と duplex.dll があるディレクトリを追加
llama_dir = r"C:\path\to\llama-rocm"
shim_path = r"D:\path\to\duplex.cpp\build\duplex.dll"
if os.name == "nt":
    os.add_dll_directory(llama_dir)
    os.add_dll_directory(os.path.dirname(shim_path))

lib = ctypes.CDLL(shim_path)

# 1. ABI バージョン確認
lib.duplex_kv_api_version.restype = ctypes.c_int32
assert lib.duplex_kv_api_version() == 1

# 2. ハンドル生成 (モデル + mmproj ロード)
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
    1,     # swa_full (部分ロールバック安定化のため 1 を推奨)
    0,     # verbose
    err,
    len(err),
)
if not h:
    raise RuntimeError(err.value.decode("utf-8", "replace"))

# 3. 音声ターン開始 → 240ms チャンクを逐次投入 → 終了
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

pos = lib.duplex_kv_audio_begin(h, 0, 0, 240, b"")
n_rows = ctypes.c_int32(0)
pcm_chunk = (ctypes.c_float * 3840)()  # 16kHz * 0.24s = 3840 samples
pos = lib.duplex_kv_audio_push_and_sync(h, 0, pcm_chunk, 3840, pos, ctypes.byref(n_rows))

# 4. 後始末
lib.duplex_kv_audio_end(h, 0)
lib.duplex_kv_destroy(h)
```

### C / C++ からの呼び出し例

```c
#include "duplex.h"
#include <stdio.h>

int main(void) {
    char err[512] = {0};
    duplex_kv_handle * h = duplex_kv_create(
        "gemma4-e4b.gguf",
        "mmproj-gemma4-e4b.gguf",
        "./llama-bin",
        6144, 2, 99, 1, 0,
        err, sizeof(err));
    if (!h) {
        fprintf(stderr, "create failed: %s\n", err);
        return 1;
    }

    printf("sr=%d stream=%d n_ctx=%d n_ctx_seq=%d partial_rollback=%d snapshot=%d\n",
        duplex_kv_get_sample_rate(h),
        duplex_kv_supports_audio_stream(h),
        duplex_kv_get_n_ctx(h),
        duplex_kv_get_n_ctx_seq(h),
        duplex_kv_supports_partial_rollback(h),
        duplex_kv_supports_state_snapshot(h));

    duplex_kv_destroy(h);
    return 0;
}
```

---

## C API 一覧

詳細は [include/duplex.h](include/duplex.h) を参照してください。

| カテゴリ | 主な関数 |
|---|---|
| **バージョン確認** | `duplex_kv_api_version` |
| **ライフサイクル** | `duplex_kv_create_params_default`, `duplex_kv_create_ex`, `duplex_kv_create`, `duplex_kv_destroy` |
| **モデル情報 / コンテキスト** | `duplex_kv_get_input_mode`, `duplex_kv_get_sample_rate`, `duplex_kv_supports_audio_stream`, `duplex_kv_supports_vision`, `duplex_kv_supports_seq_remove`, `duplex_kv_supports_partial_rollback`, `duplex_kv_supports_state_snapshot`, `duplex_kv_get_n_vocab`, `duplex_kv_get_n_embd`, `duplex_kv_get_n_ctx`, `duplex_kv_get_n_ctx_seq`, `duplex_kv_get_n_batch`, `duplex_kv_get_n_ubatch`, `duplex_kv_get_n_seq_max`, `duplex_kv_get_kv_unified`, `duplex_kv_get_meta_str`, `duplex_kv_get_default_media_marker` |
| **トークナイズ** | `duplex_kv_tokenize`, `duplex_kv_token_to_piece`, `duplex_kv_is_eog` |
| **KV 操作 / 容量 / スナップショット** | `duplex_kv_memory_clear`, `duplex_kv_seq_rm`, `duplex_kv_get_seq_pos_min`, `duplex_kv_get_seq_pos_max`, `duplex_kv_get_seq_remaining`, `duplex_kv_state_seq_size`, `duplex_kv_state_seq_save`, `duplex_kv_state_seq_load` |
| **推論 / Logit / サンプル** | `duplex_kv_decode_tokens`, `duplex_kv_get_logits_subset`, `duplex_kv_sample_next`, `duplex_kv_sample_next_biased` |
| **音声ストリーム** | `duplex_kv_audio_begin`, `duplex_kv_audio_push_and_sync`, `duplex_kv_audio_flush`, `duplex_kv_audio_end` |
| **静止画** | `duplex_kv_supports_vision`, `duplex_kv_image_rgb` |
| **テキストストリーム (LCP 差分)** | `duplex_kv_text_begin`, `duplex_kv_text_sync`, `duplex_kv_text_end` |

---

## ビルド手順

### 必要なもの
- C++17 対応コンパイラ（Windows: Visual Studio 2022+ / MSVC、Linux: GCC / Clang、macOS: Apple Clang）
- CMake 3.18 以上（Ninja 推奨）
- 実行時に使用する `llama.cpp` と**同一コミット**のヘッダ（`include/`, `ggml/include/`, `tools/mtmd/`）および共有ライブラリ

### Windows（ビルド済み `llama.cpp` リリース DLL を使う場合）

ビルド済み Windows パッケージには `.dll` のみ含まれ、MSVC リンク用の `.lib` が含まれていないことがあります。付属スクリプトで DLL から `.lib` を自動生成できます。

1. **使用中の `llama.cpp` と同一コミットのヘッダを取得**
   ```powershell
   # llama-cli.exe --version で確認したコミットハッシュを指定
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

3. **Developer Command Prompt（または `vcvars64.bat` 適用済み環境）で CMake ビルド**
   ```powershell
   cmake -S . -B build -G Ninja `
     -DCMAKE_BUILD_TYPE=Release `
     -DLLAMA_CPP_DIR=".\third_party\llama.cpp" `
     -DLLAMA_BUILD_DIR=".\build\import_libs"

   cmake --build build
   ```

`build/duplex.dll` が生成されます。

### Linux / macOS（`llama.cpp` をソースからビルド済みの場合）

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="/path/to/llama.cpp" \
  -DLLAMA_BUILD_DIR="/path/to/llama.cpp/build"

cmake --build build
```

`build/libduplex.so`（Linux）または `build/libduplex.dylib`（macOS）が生成されます。

---

## 使用上の注意点

1. **`llama.cpp` のヘッダと実行時 DLL/SO のバージョンを必ず揃える**
   - `duplex.cpp` の外部 C ABI は安定していますが、内部では `llama.cpp` の C++ API に直接リンクしています。`llama.cpp` を更新した際は、一致するヘッダで `duplex.cpp` も再ビルドしてください。

2. **Windows での OpenMP ランタイム競合（`OMP: Error #15`）**
   - Python の同一プロセス内で `numpy` / `PyTorch`（Intel `libiomp5md.dll`）と `llama.cpp`（LLVM `libomp.dll`）を同時にロードすると、`OMP: Error #15` でプロセスが終了することがあります。
   - **推奨運用**: `duplex.dll` をロードする推論サーバーは標準ライブラリのみの独立プロセスとして起動してください。同一プロセス内で併用する必要がある場合は、起動前に `KMP_DUPLICATE_LIB_OK=TRUE` を設定してください。

3. **スレッドセーフ性**
   - 1 つの `duplex_kv_handle *` インスタンスはスレッドセーフではありません。複数スレッドからアクセスする場合は呼び出し側で排他制御を行ってください。

4. **SWA（Sliding Window Attention）モデルと `swa_full`**
   - Gemma 4 など SWA 層を持つモデルで長時間稼働にわたり任意位置への KV 部分ロールバック（`duplex_kv_seq_rm`）を行うには、`swa_full = 1` が必須です（`swa_full = 0` の場合、`duplex_kv_supports_partial_rollback()` は `0` を返します）。

5. **音声開始マーカーの自動重複抑止と末尾フラッシュ**
   - `AUDIO_STREAM` モードでは `mtmd_audio_stream` が初回出力時に音声開始トークン（例: `<|audio>`）を自動付与するため、`audio_open_prefix` 末尾に同トークンが含まれている場合は `duplex_kv_audio_begin` が重複を自動除去します。また発話終了時は `duplex_kv_audio_end` の前に `duplex_kv_audio_flush` を呼ぶことで、`step_ms` 未満の端数音声も漏れなく KV に反映できます。

6. **非ストリーミング音声モデル（Mode 2）の計算量とバッファ上限**
   - `duplex_kv_supports_audio_stream() == 0` のモデルではチャンクごとに発話頭から再エンコードするため、`duplex_kv_audio_begin` の `step_ms` をやや大きめ（例: `480`〜`640 ms`）に設定することを推奨します。蓄積 PCM はデフォルト最大 60 秒（`duplex_kv_create_params.max_audio_batch_sec` で変更可）で保護され、再エンコード前に残り KV 容量が検証されます。

7. **`duplex_kv_token_to_piece` のバッファ仕様**
   - 出力バッファは **NUL 終端されません**。必ず戻り値のバイト数（負の場合はバッファ不足／エラー）を使ってスライスしてください。

8. **モデルファイル・バックエンドバイナリは同梱されません**
   - GGUF モデル、`mmproj`、`llama.cpp` のバックエンド DLL/SO は本リポジトリに含まれません。実行時に `backend_dir` と OS の共有ライブラリ探索パスを指定してください。動作確認用の回帰テストは [tests/kv_context_safety.c](tests/kv_context_safety.c) および [tests/image_rgb.c](tests/image_rgb.c) を参照してください。

---

## 参考・関連プロジェクト

本プロジェクトの設計にあたり、以下の素晴らしいオープンソースプロジェクト・研究を参考にしています。

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — GGUF 推論エンジンおよび `mtmd` マルチモーダル音声エンコーダの基盤。`duplex.cpp` はこの上に直接構築されています。
- **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** / **[speech.cpp](https://github.com/nyosegawa/speech.cpp)** — ggml エコシステムにおける高速なネイティブ音声認識・音声合成プロジェクト。
- **[Moshi (Kyutai Labs)](https://github.com/kyutai-labs/moshi)** — End-to-End でのフルデュプレックス音声対話を先駆的に実現したモデル・実装。
- **[MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o)** / **[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni)** — リアルタイム音声対話に対応する代表的なオムニモーダル LLM 群。
- **[Voice Activity Projection (VAP)](https://github.com/ErikEkstedt/VoiceActivityProjection)** — リアルタイムなターンテイキング・相槌タイミング予測の代表的アプローチ。
