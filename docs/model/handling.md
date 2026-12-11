# Models and Local Comparison

The default engine build uses the built-in `handcrafted-experimental` evaluator and requires no external weight file. The tracked [registry](../../configs/models/registry.json) records local comparison metadata rather than promoting a production champion.

Trained weights and checkpoints are never committed to Git. The AGPL-3.0-only source license does not apply automatically to generated weights: reviewed release models listed in [configs/models/distribution.json](../../configs/models/distribution.json) are published under **CC BY 4.0** as documented in [distribution.md](distribution.md), whereas unreviewed local checkpoints carry no publication license until audited and added to the distribution manifest.

## Frozen Baseline

`100k-w256-hard2` is an `OSAVAL03` (`W256`) baseline (`8,679,836` bytes, SHA-256 `859e922b3f503ddeecf0afeb9a05fccac080a9faca3b19fce9d8253c9039c480`, source commit `0203a847dc662b4f32404b30340905a953f42865`) stored locally at `local/frozen/baseline/model.osaval03` alongside compact training, teacher, split, and lineage metadata under `local/frozen/metadata/` (115,993 labeled rows: 107,763 train / 8,230 validation, with 4,131 mate-only rows masked).

```sh
make pure-build
make frozen-smoke
```

`make frozen-smoke` verifies the expected SHA-256, native legal search, and actual Wasm browser contract against `local/frozen/baseline/model.osaval03` (failing closed if the local file is absent; `make check` does not require local weights).

## Supported Container Formats

- `OSAVAL01`: dense value model configured under `configs/features/` and `configs/models/` (container specified in [interfaces.md](../interfaces.md)).
- [`OSAVAL02`](OSAVAL02_FORMAT.md): sparse pair/triple evaluator with explicit repetition and continuous-check history semantics.
- [`OSAT10A1`](OSAT10A1_FORMAT.md): single-width king-relative accumulator runtime.
- [`OSAVAL03`](OSAVAL03_FORMAT.md): dual king-relative clipped-pair accumulator container (`W256` / `W512`) with direct centipawn and WDL heads, used by published release weights.

All model loaders fail closed: `pure-only` builds reject format mismatches, corrupted digests, and any fallback to another format or handcrafted evaluation.
