# Instructions

These steps assume x86-64 Linux with AVX2. The import name is `kiln`. The generator binary is `gld-kilngen-rattle`. There is no package registry, so the crate root is `src/lib.rs` in this repository.

## Install the compiler

```bash
git clone https://github.com/leo-gan/gld-kiln-rattle.git
cd gld-kiln-rattle
bash scripts/ci-setup.sh
```

`scripts/ci-setup.sh` downloads the unofficial archive `rattle-3237c14-x86_64-linux.tar.gz` into `~/.local/rattle` and checks two SHA-256 values: the archive, then `bin/rattle`. A machine that already has that binary hash skips the download.

## Build this repository

```bash
bash scripts/run-tests.sh
```

| Script | What it runs |
| --- | --- |
| `bash scripts/run-tests.sh` | Oracle dump, the test program, the generator diff, and `examples/point_roundtrip.rs`. |
| `bash scripts/generate.sh` | Writes `tests/generated` from `testdata/schema`. |
| `bash scripts/check-generated.sh` | Regenerates into a temp directory and diffs. |
| `bash scripts/ci-setup.sh` | Installs the pinned compiler when the binary hash is missing. |

The test program prints `ok` and the version in `VERSION` when every check passes. Run it from the repository root so `testdata/` and `VERSION` resolve.

`scripts/run-tests.sh` sets `RATTLE_DEBUG=1`. That turns on a second walk which checks that the encoded length matches the size helper. A build that omits that variable writes each value once. `scripts/rattle-build.sh` is that faster command.

## Decode and encode

```rust
use kiln::{decode, encode, Schema, Value};

let schema = Schema::struct_fields([("x", Schema::I32), ("y", Schema::I32)]);
let value = Value::Struct(vec![Value::I32(3), Value::I32(-4)]);
let raw = encode(&schema, &value)?;
let back = decode(&schema, &raw)?;
```

`DecodeOpts` raises the cap or selects a trusted reader. `encode_framed` writes a `KLN0` frame whose hash is `type_hash`. `schema_from_json` reads the JSON Schema subset. `parse_type_text` reads a string such as `struct{x:i32,y:i32}`.

A second crate names this one `kiln` and passes `src/lib.rs` plus `core` and `std`. `scripts/rattle-build.sh` is that command.

## Generate structs

```bash
build/gld-kilngen-rattle --schema testdata/schema/point.json --out tests/generated
```

The generator writes one `.rs` file per schema title. That file is still the Rust dialect, so the same compiler builds it. The generated module imports `kiln`.

## Document the package

```bash
pip install -r requirements-docs.txt
mkdocs build --strict
```

The site is Material for MkDocs with an indigo primary color and a teal accent.
