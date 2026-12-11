# OpenShogiAI (OSAI)

[日本語](README.ja.md)

OpenShogiAI is an independently implemented shogi engine and machine-learning research project written in Rust for native and WebAssembly runtimes. It plays book-free shogi using a custom learned evaluation network (`OSAVAL03`) and includes the complete training, evaluation, and packaging pipeline used to produce the published models.

Browser play and position analysis live in the companion repository [OpenShogiUI (OSUI)](https://github.com/TKY-27/OpenShogiUI). This repository owns the engine, model container formats, training stack, and model distribution.

## Capabilities

- **Complete shogi rules**: legal-move generation with checks, drops, promotions, repetition (`sennichite` / perpetual check), checkmate / no-legal-move handling, and SFEN / USI / CSA I/O.
- **Dual runtimes from one codebase**: a native USI command-line engine and a deterministic WebAssembly module consumed by [OpenShogiUI](https://github.com/TKY-27/OpenShogiUI).
- **Pure-learned evaluation (`OSAVAL03`)**: dual king-relative clipped-pair accumulator network (`W256` / `W512`) with direct centipawn and win-draw-loss heads. The `pure-only` profile rejects any handcrafted, opening-book, or teacher fallback.
- **Book-free play**: no opening books, fixed first moves, position tables, or online engine queries in development matches or production builds.
- **Cross-runtime parity**: deterministic WebAssembly regeneration and native/Wasm evaluation parity checks are enforced by `make check`.
- **Training pipeline**: self-play generation, offline fixed-depth teacher labeling, split- and lineage-checked dataset preparation, and checkpoint-resumable training runs.

## Published Models

Representative trained weights are published on the [Releases](https://github.com/TKY-27/OpenShogiAI/releases) page (tag `models-v1`) under **CC BY 4.0**, including **OSAI R4** (newest generation) and earlier development generations. Generations are ordered newest to oldest by development chronology, not by playing strength, and have not been benchmarked against human dan ranks.

Each release archive ships `OSAVAL03` weight files, the shared browser Wasm runtime and profile, per-model rights and lineage manifests, an unsigned Apple Silicon macOS USI binary, and `SHA256SUMS.txt`. See [docs/model/distribution.md](docs/model/distribution.md) for license terms and attribution, and [docs/model/OSAVAL03_FORMAT.md](docs/model/OSAVAL03_FORMAT.md) for the binary format specification.

## Build and Run

Requirements: stable Rust (`>= 1.89`) with `wasm32-unknown-unknown`, `wasm-bindgen-cli` `0.2.127`, Python `3.12` with [`uv`](https://docs.astral.sh/uv/), GNU Make, and Node.js.

```sh
git clone https://github.com/TKY-27/OpenShogiAI.git
cd OpenShogiAI
./scripts/bootstrap_macos.sh        # optional: verify or install local prerequisites
uv sync --locked --group dev
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.127 --locked --root local/tooling/wasm-bindgen-0.2.127
make build
```

Run the default handcrafted USI engine:

```sh
cargo run --locked -p open-shogi-cli -- usi
```

Run a published `OSAVAL03` model in strict `pure_learned` USI mode:

```sh
make pure-build
target/pure/release/open-shogi-cli usi \
  --model osai-r4.osaval03 \
  --model-sha256 9466a7e8cf11b7d165b325edd9a5a421bdbaa4bed550940afcf33c9faf3bfd0f \
  --model-format OSAVAL03 --profile pure_learned
```

Run the full verification suite (environment, boundaries, license scope, provenance, documentation links, formatting, lints, Rust/Python tests, native build, and deterministic Wasm check):

```sh
make check
```

## Documentation

| Document | Scope |
| --- | --- |
| [Development guide](docs/development.md) | Commands, `local/` storage layout, compatibility gates, and training execution |
| [USI / ShogiHome guide](docs/usi-shogihome.md) | Registering and running published OSAI R4 weights as a native USI engine |
| [Architecture](docs/architecture.md) / [Interfaces](docs/interfaces.md) | Crate boundaries, runtime profiles, and wire/container schemas |
| [Rules profile](docs/rules.md) | Implemented shogi rules and terminal-state handling |
| [Model handling](docs/model/handling.md) / [Distribution](docs/model/distribution.md) | Local comparison baselines, supported formats, and CC BY 4.0 weight attribution |
| [OSAVAL03](docs/model/OSAVAL03_FORMAT.md) / [OSAT10A1](docs/model/OSAT10A1_FORMAT.md) / [OSAVAL02](docs/model/OSAVAL02_FORMAT.md) | Binary model container specifications |
| [Data handling](docs/data/handling.md) & source audits ([AobaZero](docs/source-audits/aobazero.md), [Floodgate](docs/source-audits/floodgate.md), [Hao](docs/source-audits/hao.md)) | Dataset lineage, partition hygiene, and third-party corpus eligibility audits |
| [License scope](docs/license-scope.md) / [Third-party notices](THIRD_PARTY.md) | AGPL-3.0-only boundary and external dependency notices |
| [References](docs/references.md) | Rules, papers, and prior shogi engines consulted (including Apery and YaneuraOu materials) |

## Contributing

Issues and pull requests are welcome; see [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md). Because this is a solo-maintainer project, continuous updates, response schedules, and merging of every pull request are not guaranteed, though well-scoped discussions and patches are actively reviewed. AI-assisted contributions are limited to agents with capabilities equivalent to or greater than Astra or Fable.

## License

Project-owned source code is licensed under **AGPL-3.0-only** ([LICENSE](LICENSE)). Dependencies, datasets, third-party assets, and model weights retain their own terms; see [docs/license-scope.md](docs/license-scope.md) and [THIRD_PARTY.md](THIRD_PARTY.md). Published weights are licensed under **CC BY 4.0** with attribution in [docs/model/distribution.md](docs/model/distribution.md).

Maintained by [TKY-27](https://github.com/TKY-27) · Contact: X [@ANAg2bGOD](https://x.com/ANAg2bGOD) (DM).
