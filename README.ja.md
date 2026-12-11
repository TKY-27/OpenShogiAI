# OpenShogiAI（OSAI）

[English](README.md)

OpenShogiAI は、ネイティブおよび WebAssembly の両ランタイムで動作する Rust 製の将棋エンジン・機械学習研究プロジェクトです。独自設計の学習評価ネットワーク（`OSAVAL03`）を用いて定跡を一切使わない対局（Book-free）を行い、公開モデルの生成に使用した学習・評価・パッケージング基盤一式を収録しています。

ブラウザ上での対局・局面解析アプリケーションは別リポジトリの [OpenShogiUI（OSUI）](https://github.com/TKY-27/OpenShogiUI) で管理しており、本リポジトリはエンジン本体、モデル形式、学習基盤、およびモデル配布を担います。

## 主な特徴

- **将棋ルールの完全実装**: 王手・駒打ち・成り・持ち駒を含む合法手生成、千日手・連続王手の千日手、詰み（合法手なしを含む終局判定）、および SFEN / USI / CSA 入出力に対応します。
- **単一コードベースからの2系統出力**: ネイティブ USI CLI エンジンと、[OpenShogiUI](https://github.com/TKY-27/OpenShogiUI) が読み込む WebAssembly モジュールを同一実装から生成します。
- **純粋学習評価（`OSAVAL03`）**: 玉相対クリップペア累積ネットワーク（`W256` / `W512`）に評価値（cp）と勝敗（WDL）の出力ヘッドを備えます。`pure-only` プロファイルでは手作り評価関数・定跡・教師エンジンへのフォールバックを一切許可せず、学習済み重みのみで指し手を決定します。
- **完全定跡レス（Book-free）**: 開発中の検証対局から公開環境に至るまで、定跡・初手固定・局面表・外部エンジン照会を使用しません。
- **ネイティブ / Wasm 間の厳密一致**: 決定的な Wasm バインディング再生成と両ランタイム間の評価値一致検査を `make check` で強制します。
- **学習パイプライン**: 自己対局生成、オフライン固定深さ教師ラベリング、データ分割・来歴管理を備えた前処理、およびチェックポイントからの再開に対応した学習実行をサポートします。

## 公開モデル

代表的な学習済み重みは [Releases](https://github.com/TKY-27/OpenShogiAI/releases)（タグ `models-v1`）にて **CC BY 4.0** で公開しています。最新世代の **OSAI R4** とそれ以前の開発世代を収録しており、並び順は開発の時系列順であって棋力順ではありません（人間の段級位に対する公式検定は未実施です）。

各リリースには `OSAVAL03` 重みファイル、ブラウザ共有 Wasm ランタイム・プロファイル、モデル別の権利・出典記録、Apple Silicon macOS 向け未署名 USI バイナリ、および `SHA256SUMS.txt` が含まれます。ライセンス条件と学習データの出典表示は [docs/model/distribution.md](docs/model/distribution.md)、バイナリ仕様は [docs/model/OSAVAL03_FORMAT.md](docs/model/OSAVAL03_FORMAT.md) を参照してください。

## ビルドと実行

必要環境: 安定版 Rust（`1.89` 以上）および `wasm32-unknown-unknown` ターゲット、`wasm-bindgen-cli` `0.2.127`、Python `3.12` と [`uv`](https://docs.astral.sh/uv/)、GNU Make、Node.js（実 Wasm 検査用）。

```sh
git clone https://github.com/TKY-27/OpenShogiAI.git
cd OpenShogiAI
./scripts/bootstrap_macos.sh        # 任意: ローカル開発ツールの確認・導入
uv sync --locked --group dev
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.127 --locked --root local/tooling/wasm-bindgen-0.2.127
make build
```

既定（手作り評価関数）の USI エンジン起動:

```sh
cargo run --locked -p open-shogi-cli -- usi
```

公開済み学習モデルを用いた純粋学習（`pure_learned`）USI モードの起動:

```sh
make pure-build
target/pure/release/open-shogi-cli usi \
  --model osai-r4.osaval03 \
  --model-sha256 9466a7e8cf11b7d165b325edd9a5a421bdbaa4bed550940afcf33c9faf3bfd0f \
  --model-format OSAVAL03 --profile pure_learned
```

一括検証（環境・境界・ライセンス範囲・来歴・ドキュメントリンク・整形・静的解析・テスト・ネイティブビルド・決定的 Wasm 再生成）:

```sh
make check
```

## ドキュメント

| ドキュメント | 内容 |
| --- | --- |
| [開発ガイド](docs/development.md) | 開発コマンド、`local/` ストレージ構成、互換性検査、学習ジョブ運用 |
| [USI / ShogiHome 対局ガイド](docs/usi-shogihome.md) | 公開済み OSAI R4 重みをネイティブ USI エンジンとして登録・対局する手順 |
| [アーキテクチャ](docs/architecture.md) / [インターフェース契約](docs/interfaces.md) | クレート境界、ランタイムプロファイル、通信・コンテナスキーマ |
| [ルール仕様](docs/rules.md) | 実装している将棋ルールと終局判定の定義 |
| [モデルの取り扱い](docs/model/handling.md) / [配布と重みライセンス](docs/model/distribution.md) | ローカル比較ベースライン、対応形式、CC BY 4.0 出典表示 |
| [OSAVAL03](docs/model/OSAVAL03_FORMAT.md) / [OSAT10A1](docs/model/OSAT10A1_FORMAT.md) / [OSAVAL02](docs/model/OSAVAL02_FORMAT.md) | モデルバイナリコンテナ仕様書 |
| [データの権利と来歴](docs/data/handling.md) / 出典監査（[AobaZero](docs/source-audits/aobazero.md)・[Floodgate](docs/source-audits/floodgate.md)・[Hao](docs/source-audits/hao.md)） | データセットの来歴・分割管理および外部コーパスの利用可否監査 |
| [ライセンス範囲](docs/license-scope.md) / [サードパーティ通知](THIRD_PARTY.md) | AGPL-3.0-only の適用境界と外部依存ライブラリの権利表記 |
| [参考文献](docs/references.md) | 参照した規則・論文・先行将棋エンジン資料（Apery・やねうら王系資料など） |

## コントリビュート

Issue および Pull Request を歓迎します。詳細は [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md) を参照してください。個人保守プロジェクトのため、継続的な更新・回答期限・すべての PR のマージは保証しませんが、明確な根拠を伴う提案や修正は積極的に検討します。AI エージェントを用いた貢献は、Astra または Fable と同等以上の能力を持つモデルによるものに限定します。

## ライセンス

本プロジェクト独自のソースコードは **AGPL-3.0-only**（[LICENSE](LICENSE)）の下で提供されます。依存ライブラリ・データセット・第三者アセット・モデル重みは各々のライセンス条件に従います（詳細は [docs/license-scope.md](docs/license-scope.md) および [THIRD_PARTY.md](THIRD_PARTY.md) を参照）。公開済みモデル重みは [docs/model/distribution.md](docs/model/distribution.md) の出典表示を条件として **CC BY 4.0** で配布しています。

作者: [TKY-27](https://github.com/TKY-27) · 連絡先: X [@ANAg2bGOD](https://x.com/ANAg2bGOD)（DM）
