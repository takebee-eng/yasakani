# yasakani-glimmer ローカルルール

> **共通ルールは `shared-rules.md` に従う**（役割の定義・書き分け・言語＝AI読者は英語/人間は日本語・バージョン管理・git・plan/act の動作）。
> ここに書くのは**プロジェクト固有のこと**（どこに何を置くか・場所・手順・禁止事項）だけ。

## ⚠️ 毎回必ずチェック
- **このフォルダは上流 `yasakani-dev/yasakani` のフォーク**。作業はブランチ `glimmer` のみ。`main` には直接コミットしない。
- **ビルド前に必ず `build_env.cmd` を通す**（`cl`・`cmake`・`nvcc` を直接叩かない）。詳細は §4。
- **`.gitignore` の `/build_env.cmd` はマシン固有のパスを書くラッパー**。別の PC では作り直すこと。
- **`C:\yasakani`（配布版）は読み取り専用。絶対に触らない**。配布 DLL のままでは glimmer は使えない。
- 変換プログラム・エンジン本体の追加は段階ごと（§作業の順序）に確認を取る。変換だけでは動かない。

## 1. プロジェクト概要
- ルートの絶対パス: `C:\yasakani-glimmer`
- 名称: yasakani-glimmer
- 言語 / フレームワーク: C++17 / CUDA 13.5 / Python 3.13 / Ninja / CMake
- 何をやるもの: YASAKANI（ローカルLLMエンジン）で **Muse Glimmer 1.5 30B（`muse-glimmer`）** を使えるようにするフォーク。変換プログラムとエンジン本体の追加が未着手。
- clone 元: 既存フォーク `takebee-eng/yasakani`（origin）。上流 `yasakani-dev/yasakani` は `upstream` リモート。現在 `glimmer` ブランチは上流 0.7.8（`8e993b1`）に更新済み。

## 2. 役割 → ファイル（ドキュメントの置き場所）
| 役割 | ファイル | 場所 | git管理 |
|---|---|---|---|
| 入口/要約 | `README.md` / `README.ja.md` | `C:\yasakani-glimmer\README.md` | ○ |
| 変更履歴 | `CHANGELOG.md` | `C:\yasakani-glimmer\CHANGELOG.md` | ○ |
| 確定仕様の正 | `docs/FORMAT.md`（`.yskn` 形式）・`docs/ARCHITECTURE.md` | リポジトリ内 `docs/`（上流由来・原則読み取り） | ○ |
| 現状/作業メモ | 引き継ぎ・計画・進捗 | Obsidian `Cline/Projects/yasakani-glimmer/` | × |

- 書き分けの原則（「仕様の正」と「現状」を分ける、食い違いは現状メモに記録してユーザーに確認、等）は `shared-rules.md` の 9 に従う。
- 仕様の正は上流由来のため、glimmer 固有の確定仕様は Obsidian 側に置く。リポジトリ内の `docs/` は上流の変更に追従する前提。

## 3. パス地図（主要ファイル / フォルダの場所）
| 何を置いているか | 場所 |
|---|---|
| ソースコード（エンジン本体） | `src/`（`c_api.cpp` の `yskn_open` に `glimmer` 分岐を追加する場所） |
| 変換プログラム | `tools/convert/`（`gemma4_convert.py` を手本に glimmer 版を書く） |
| Python 側の登録 | `python/yasakani/families/`（`gemma4.py` を手本に glimmer 用ファイルを追加） |
| Python 側の実行時 | `python/yasakani/`（`runtime.py`・`models_catalog.json` に登録） |
| **ビルド出力（`yskn.dll`）＝唯一の正** | `build/bin/yskn.dll`（git 管理外） |
| 設定ファイル | `CMakeLists.txt`（`yskn` ターゲット登録・`gemma4_kernels.cu` を手本に glimmer カーネル登録） |
| 元重み・変換途中ファイル・出力 `.yskn` | リポジトリ外の作業フォルダ（ディスク 60〜80 GB 必要）。リポジトリに置かない |
| ローカルビルド環境ラッパー | `build_env.cmd`（git 管理外。§4 の手順） |

## 4. ビルド / 実行 / テスト
- 環境: Visual Studio 18 (Insiders)・CUDA 13.5・CMake 4.4.4（winget）・Ninja（Python パッケージ）。**CUDA 13.1 は使えない**（MSVC 19.52 は CUDA 13.4 以降必須）。
- ビルド: `cmd //c "C:\yasakani-glimmer\build_env.cmd <コマンド>"` で下記を実行（`build_env.cmd` は `vcvars64.bat` + CUDA 13.5 の PATH を通すラッパー）。改行は **CRLF**・文字コードは **ASCII**（日本語コメントは書かない。cmd が読み誤る）。
  ```bat
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5 -DCMAKE_CUDA_ARCHITECTURES=120
  cmake --build build
  ```
  - RTX 5090（sm_120）専用で `-DCMAKE_CUDA_ARCHITECTURES=120` を指定する。既定の `86-real;89-real;120` のままだと倍の時間がかかる。
  - VS 18 内蔵の CMake（`Common7\IDE\...\cmake.exe` 4.3.1）を使わないこと。winget の CMake 4.4.4（`%LOCALAPPDATA%\Microsoft\WinGet\Links\cmake.exe`）を使う。
  - CMake 4.4.4 は winget の zip 版。MSI 版はインストールに失敗した（2026-12-21 時点）。PATH にはエイリアスで入っている。
- 実行: `yasakani info --model-dir <モデルフォルダ> --dll build\bin\yskn.dll`
- テスト: Python テストは `python/tests/`（`pytest`）。変換の検証は §作業の順序 の段階 1〜4 に従う。

## 5. 禁止事項
- `C:\yasakani`（配布版フォルダ）を編集・上書きしない。読み取り専用。
- `main` ブランチに直接コミットしない。作業は `glimmer` ブランチのみ。
- 新規フォークを作らない。既存フォーク `takebee-eng/yasakani` を使う（過去の parallel バグ修正 `sched.py` の `engine.cancel()` ガードがあるため）。
- 元重み（約 56 GB）・変換途中ファイル・`.yskn` 出力をリポジトリに置かない。
- 他プロジェクト・参照ライブラリ（本プロジェクト外のソース）を編集しない
  - 作業用に渡されたライブラリ・依存コード・別プロジェクトのファイルは、**読み取り専用**として扱う
  - 不具合・改善点を見つけても、そのまま直さない（「動くようにする」目的での手直しも禁止）
  - その代わり、**依頼書を作成する**
    - 雛形: Obsidian `Templates/依頼書.md` を複製し、対象ファイル・現状・期待値・再現手順・依頼内容を記入
    - 保存先: Obsidian `Cline/Projects/yasakani-glimmer/依頼書/` に「依頼書-{日付}-{要旨}.md」で保存
    - 依頼書は「依頼」であり確定仕様の正ではない。対応済みは依頼書の対応記録欄に記入し、`status` を更新する

## 作業の順序（段階ごとに確認する）
1. **環境構築・ビルド確認**（完了 2026-12-21）: clone・上流 0.7.8 への更新・`glimmer` ブランチ・ビルド確認まで済み。
2. **変換プログラム**: `tools/convert/gemma4_convert.py`（約 1200 行）を手本に glimmer 版を書く。`.yskn` ファイルを作り、元重みと比較する。ただし変換だけでは動かない（エンジン側の追加が必須）。
3. **エンジン本体**: `src/engine_gemma4.cpp`（約 1900 行）と `src/gemma4_kernels.cu`（約 66 KB）を手本に glimmer 用の計算クラスを新しく書く。`src/c_api.cpp` の `yskn_open` の分岐に `glimmer` を追加し、`CMakeLists.txt` に登録する。
4. **Python 側の登録**: `python/yasakani/families/` に glimmer 用の説明、`runtime.py`、`models_catalog.json` への登録。

## 検証の段階（ここを止める条件）
1. 検索の確認: CUDA 版と PyTorch 版の検索結果が完全に一致するか（上流の `selftest`）。
2. 層の確認: glimmer の層 0（スライディング）と層 3（全文）で、3 ビットに圧縮して再構成した層の出力が元の層とほぼ同じか（類似度 0.995 以上、誤差 0.04 未満）。不合格なら変換のまま先に進めない。
3. 全体の変換（まず 1 セグメントだけ）。
4. ファイルの確認: `yskn_decode.py` で作った `.yskn` を読み戻し、元重みと比較して誤差を確認。

---

## ▼ 必要なら追加（使わない節は削除）

### プロジェクト固有の技術ルール（ドメインルール）
- glimmer（`muse-glimmer`・約 28B・52 層）固有の書き換え点:
  - `self_attn.gate_proj` が増えている（入力は隠れ層と共通）。Gemma 4 は重みが共有されているが、glimmer は埋め込みと `lm_head` が別々。
  - 最終正規化後に `output_multiplier`（0.1961）で割るステップがあるため、統計計算の最終層の勾配計算を合わせる必要がある。
  - `MuseGlimmerTextRotaryEmbedding` は層ごとの RoPE パラメータ（`layer_rope_theta` の 0 を含む）を使うので、Gemma 4 用の回転生成のままでは動かない。
  - 頭の次元は 128（Gemma 4 は 256・512）、KV ヘッドは 2、注意の出力に `gate_proj` のシグモイドでゲートがかかる、正規化が「1 + 重み」形、RoPE が無い層がある、出力に `output_multiplier` とソフトキャッピングが入る。
  - エンジン本体の追加は Gemma 4 の計算クラスの書き換えではなく、新しい計算クラスを 1 つ書く作業。
- 寸法: 隠れ層 6656・拡大層 19968 はどちらも 512 の倍数。語彙 202048 は行数なので、列だけ 512 の倍数であれば問題ない（実装時に詰めの確認を入れる）。
- 圧縮の核（`lnord_common.py` の `encode_matrix`・`trellis_search.py`）は構造に依存しないので流用できる。
- 変換には `transformers` の開発版（main）に `MuseGlimmerForConditionalGeneration` が入っている。使う時点の版を記録する。PyPI の安定版 5.27.1 に glimmer が入っているかは未確認。

### 既知の制限（ある場合。README にも記載）
- glimmer 対応は上流に無い（調査時点で確認済み）。このフォークでのみ動く。
- ollama 経由の glimmer は AnthropicProxy 側で別系統（`ollama_glimmer`・`muse-glimmer-1.5:30b`・19 GB）。この作業とは無関係。

### 環境固有の注意（バグに見えてバグでないこと）
- CUDA 13.1 + MSVC 19.52（VS 18）ではコンパイルできない。MSVC 19.52 は CUDA 13.4 以降必須。**CUDA 13.5 を使う**。
- `vcvars64.bat` の呼び出しで `'vswhere.exe' は認識されていません` と出ることがある。`[vcvarsall.bat] Environment initialized for: 'x64'` が出れば正常。
- `build_env.cmd` は LF 改行・UTF-8 日本語コメントだと cmd が読み誤る（「の使い方が誤っています」）。**CRLF + ASCII** で書く。
- CMake は winget の zip 版（4.4.4）を使う。VS 18 内蔵の CMake 4.3.1 は使わない。
- メモリは **48GB のまま試す**。ブラウザと常駐物を止めて空ける。どうしても上手く行かなかったときは 72GB に増設する。

### 依存・環境のバージョン
- 正（source of truth）: バージョンは `python/yasakani/__init__.py` の `__version__`（現在 0.7.8）。`pyproject.toml` はそこから取得する。ビルドは `CMakeLists.txt`・`BUILDING.md`。
- 依存変更時の反映先: 正のファイル（`__init__.py`・`CMakeLists.txt` 等）＋ `CHANGELOG.md`。

### 命名・コード規約（global と異なる部分だけ）
- glimmer 追加は既存の命名に合わせる: `engine_gemma4.cpp` → `engine_glimmer.cpp`、`gemma4_kernels.cu` → `glimmer_kernels.cu`、`families/gemma4.py` → `families/glimmer.py`。

### 現状 / 作業メモの書式
- 未解決問題: `# / 問題 / 詳細`（3列）
- コードと仕様の乖離: `# / 項目 / 現状コード / 仕様書 / 対応`（5列）
- 各セクションに日付（例: `YYYY-MM-DD 時点`）を付ける。解消したら該当行を削除 or「解消済み」に更新。

### 更新トリガー（作業 → 触るドキュメント）
| 作業 | 触るドキュメント |
|---|---|
| 新機能追加 | 入口(README) + 確定仕様の正 + 履歴(CHANGELOG) |
| バグ修正 | 履歴 + 現状メモ（解消行を削除） |
| 仕様変更 | 確定仕様の正 + 入口(README) + 履歴 |

### 作業フロー（固有名ルール）
- ブランチ名: `glimmer`（作業用）。上流は `upstream/main`。
- コミットメッセージ: 上流の形式に合わせる（例: `fix:` / `feat:` / `docs:` / `chore:` のプレフィックス）。
- バージョン変更のコミットには新しいバージョンの git tag（例: `v0.8.0`）を付ける。詳細は共通ルール 4-4・6。

### 使用ツール・MCP
- （安定）AI / 文書: Obsidian / Cline / Claude Code / Codex / Hermes
- （変化）ビルド / テスト用: 正は §4 と設定ファイル。新ツールは §4 と「依存」節に追記・反映
