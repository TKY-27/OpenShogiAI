# Development

Run commands from the repository root. Setup instructions are in [README.md](../README.md).

| Command | Purpose |
| --- | --- |
| `make check` | Locked environment, boundaries, licenses, provenance, links, format/lint, tests, and builds |
| `make test` | Rust and Python regression suites using synthetic and committed fixtures |
| `make build` | Native workspace build and byte-for-byte development Wasm regeneration |
| `make pure-build` | Native and Wasm `pure-only` builds under `target/pure/` |
| `make pure-native-build` | Native-only `pure-only` release build (without Wasm tooling) |
| `make usi-r4-package` | Assemble the verified R4 USI launcher package under `local/usi-r4/` |
| `make frozen-smoke` | Local baseline hash, load, native search, and Wasm contract smoke check |
| `make format` / `make lint` | Rustfmt, Clippy, and Ruff |
| `make maintenance-clean` | Dry-run disposable build-cache cleanup (`python3.12 scripts/maintenance_cleanup.py --apply` executes it) |
| `make phase3-validate-registry` | Validate the source-rights catalog (`configs/data_sources.yaml`) offline |
| `make model-validate` | Validate legacy `OSAVAL01` model, feature, and training schemas |

Python modules under `training/open_shogi_training/` retain model, data, teacher, and evidence primitives along with their regression tests. Historical `phase*` control files under `configs/` are compatibility fixtures rather than active execution plans, and completed campaign freeze entry points refuse re-execution. Optional model-comparison and champion-gate commands require explicit model, data, and config arguments with no implicit fallback paths.

## Local Storage

Generated assets live under the untracked `local/` root:

- `local/frozen/`: frozen comparison manifest, minimal reproduction inputs, provenance, and sealed evaluation originals
- `local/runs/`: experimental and campaign run directories
- `local/teacher/`: optional local teacher engine binary and notices
- `local/tooling/`: pinned `wasm-bindgen-cli` installation
- `local/maintenance/`: compact JSON cleanup and verification receipts

Cargo outputs stay in `target/`, while `.venv/` and `.uv-cache/` hold Python virtual environment and package cache state. Never commit local datasets, checkpoints, or trained weights to Git.

`make maintenance-clean` plans removal of disposable build caches (stale Cargo roots under `target/`, `pure-build` intermediates, and bytecode caches) while refusing tracked, symlinked, recently active, or `local/` paths and preserving `target/pure/release/open-shogi-cli` and `target/pure/bindings/`.

## Verification and CI Scope

`python-lock.yml` runs `uv lock --check` offline on pull requests and pushes to `main`.
When updating a dependency for a security fix, raise its minimum version in
`pyproject.toml` (use `tool.uv.constraint-dependencies` for transitive packages),
regenerate `uv.lock` with `uv lock`, and run `make check`. The lock check enforces
the declared minimums. Keep Dependabot alerts enabled for new advisories.

The committed development Wasm was built with Rust 1.94.1. To reproduce it with
that toolchain and its `wasm32-unknown-unknown` target installed, run
`RUSTUP_TOOLCHAIN=1.94.1 make check`.

`make check` verifies generated development bindings against the locked toolchain alongside repository boundary, license-scope, provenance, and link checks. `.github/workflows/native-usi.yml` runs native USI build and test checks in GitHub Actions; full Wasm regeneration and local model smoke tests (`make check`, `make frozen-smoke`) are run locally.

## Local Computation-Control Prototype

The trained computation controller and frozen `W256` leaf stay local; expected hashes and aggregate training counts are recorded in `configs/core-prototype.json` with detailed receipts in `local/core-prototype/`.

To run the prototype against an adjacent `OpenShogiUI` checkout:

```sh
make pure-build
cd ../OpenShogiUI
npm ci --ignore-scripts
npm run dev -- --host 127.0.0.1 --port 5176 --strictPort
```

Open `http://127.0.0.1:5176/#/core-prototype` to select the frozen or candidate evaluator, side, search quality, 3- or 10-minute sudden-death clock, and computation control toggle. Prototype artifacts are served strictly over loopback development middleware and do not alter `OpenShogiUI`'s pinned production bindings (`npm run integration:ai` checks the standard binding snapshot).

To reproduce the bounded offline probe and logistic controller fit in fresh output directories (existing directories are never overwritten):

```sh
cargo build --release --locked -p open-shogi-core --example core_probe --no-default-features --features pure-only
python3.12 scripts/collect_core_prototype.py --probe target/release/examples/core_probe \
  --leaf local/frozen/baseline/model.osaval03 \
  --leaf-sha256 859e922b3f503ddeecf0afeb9a05fccac080a9faca3b19fce9d8253c9039c480 \
  --output local/core-prototype/reproduction-cohort
PYTHONPATH=training uv run --frozen python -m open_shogi_training.core_prototype \
  local/core-prototype/reproduction-cohort/records.jsonl local/core-prototype/reproduction-fit \
  --leaf-sha256 859e922b3f503ddeecf0afeb9a05fccac080a9faca3b19fce9d8253c9039c480 \
  --split-guard local/frozen/metadata/split-guard.json
node scripts/check_core_prototype.mjs target/pure/bindings/open_shogi_wasm.js \
  local/frozen/baseline/model.osaval03 859e922b3f503ddeecf0afeb9a05fccac080a9faca3b19fce9d8253c9039c480 \
  local/core-prototype/controller.json 66110bae4ef5fbedd6a3c5537813f0fae5b9276b576a745b2364b4a093141b63 \
  local/core-prototype/wasm-contract.json
```

Collection is bounded at 24 trajectories x 8 samples (depth 4 / 20,000 nodes / 1 s), followed by one full-batch logistic fit (300 updates).

## Evaluator Campaign Runner and Checkpoint Safety

[configs/evaluator-main.json](../configs/evaluator-main.json) defines the machine-readable evaluator training plan. Sealed run directories under `local/runs/` (`run.json`, `seal.json`, `state.json`) are managed with:

```sh
PYTHONPATH=training uv run --frozen python -m open_shogi_training.evaluator_run start local/runs/defense-20260912/recovery-r3
PYTHONPATH=training uv run --frozen python -m open_shogi_training.evaluator_run status local/runs/defense-20260912/recovery-r3
PYTHONPATH=training uv run --frozen python -m open_shogi_training.evaluator_run stop local/runs/defense-20260912/recovery-r3
```

- **Lifecycle**: `seal configs/evaluator-main.json` seals a committed configuration once before execution. Stages run in order: self-play generation, dataset preparation, bounded training (including best-export emission), move-quality audit (`stage RUN audit`), and fixed benchmark matches (`stage RUN arena`), terminating in `awaiting_astra_review` (or `needs_astra` on intervention gates, neither of which `start` auto-restarts). Stopping a run preserves source receipts, the best export, and two coherent resume checkpoints (restoring optimizer, RNG, sampler offset, and exposure counters atomically).
- **Checkpoint integrity**: Campaign and bounded-training loaders emit a `<name>.pt.sha256` digest beside every checkpoint, verify file bytes in memory against that receipt (or a reviewed manifest) prior to deserialization, and load with `weights_only=True` under a pinned NumPy allowlist. Legacy checkpoints with a known trusted digest can be issued a receipt via `python -m open_shogi_training.checkpoint_safety CHECKPOINT.pt EXPECTED_SHA256`.
- **Offline teacher hygiene**: All play remains book-free. Training may query a local hash-pinned [Apery 2.0.0](https://github.com/HiraokaTakuya/apery_rust/releases/tag/v2.0.0) teacher binary (GPL-3.0 binary and MIT evaluation assets kept untracked under `local/teacher/`), accepting completed-depth labels only and clearing the teacher transposition table before each independent root analysis. Evaluation holdout partitions remain sealed and excluded from training.
