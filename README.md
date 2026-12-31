# gld-kiln-rattle

>[Serialization](https://leo-gan.github.io/serialization/) is the hub for the theory, the history, and the benchmarks.

A from-scratch Kiln codec for Rattle. The runtime and the code generator are Rattle, in the Rust dialect. They do not wrap, link, or vendor a C, C++, Rust, or Mojo Kiln library.

`testdata/reference/kiln_ref.py` is a test oracle for Frozen values. It is not used at run time.

This repository is a standalone library. It is not the Kiln specification.

Documentation: [Why Kiln](https://leo-gan.github.io/gld-kiln-rattle/why-kiln/),
[Instructions](https://leo-gan.github.io/gld-kiln-rattle/instructions/),
[Examples](https://leo-gan.github.io/gld-kiln-rattle/examples/),
[Techniques](https://leo-gan.github.io/gld-kiln-rattle/techniques/),
[Test data](https://leo-gan.github.io/gld-kiln-rattle/test-data/).

The normative wire is [the Kiln spec](https://leo-gan.github.io/gld-kiln/spec/).

## Install

Rattle has no package registry. Clone this repository and compile `src/lib.rs` as a crate named `kiln` with the pinned compiler. The import name is `kiln`. The generator command is `gld-kilngen-rattle`.

The compiler pin is the unofficial x86-64 Linux build `3237c14-1` of Anthropic's research preview at commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`. `scripts/ci-setup.sh` checks the SHA-256 of `bin/rattle` before it trusts the file. That build is not an Anthropic release. `rattle build --unproved` checks no AnTT proof, so no theorem covers the executable. The golden cases and the Python oracle are the codec check.

```bash
git clone https://github.com/leo-gan/gld-kiln-rattle.git
cd gld-kiln-rattle
bash scripts/ci-setup.sh
bash scripts/run-tests.sh
```

Tag `v0.2.0` is the current tree. `scripts/rattle-build.sh` compiles without the debug size walk, so encode writes each value once. `scripts/run-tests.sh` sets `RATTLE_DEBUG=1` and keeps that walk.

## What it reads and writes

| Surface | Behavior |
| --- | --- |
| Frozen values | Positional little-endian scalars, strings, lists, options, dicts, and structs. |
| Tensor directory | Version-2 block. Numeric payloads are slices of the input buffer. |
| Frame | `KLN0`, four zero bytes, and an FNV-1a 64 schema hash. A mismatch is `SCHEMA`. |
| Schema | A JSON Schema subset. `gld-kilngen-rattle` emits structs with `encode`, `decode`, and `encoded_size`. |

`list<u8>` and `list<i8>` are a count plus raw bytes. Other lists are a count plus concatenated elements. Dict keys are ordered by raw UTF-8 bytes. A struct is its fields in declaration order, with no names and no padding on the wire. A hostile list count fails before the decoder allocates element storage.

## Layout

`src/lib.rs` is the `kiln` crate: Frozen values, the tensor directory, schema hashes, JSON Schema, and the emitter. `src/main.rs` is the `gld-kilngen-rattle` executable. `tests/driver.rs` is the suite. It is one program because the pinned compiler does not ship the proof-test harness.

The only supported target is native x86-64 Linux with AVX2, which is the target of this Rattle compiler.

## License

MIT. Copyright (c) 2026 Leonid Ganeline.
