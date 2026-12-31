# Design

gld-kiln-rattle implements Kiln wire version 2 in Rattle's Rust dialect. The normative text stays at <https://leo-gan.github.io/gld-kiln/spec/>. This file records choices that the spec does not make for a Rattle crate.

The crate root is `src/lib.rs`. Files end in `.rs`, so the compiler treats them as the Rust dialect without a `#![dialect(Rust)]` attribute. Contracts are not written. The build flag is `--unproved`, because the pinned compiler archive does not include the logic libraries a verdict needs. The 46 golden cases, the Python oracle, and the generated round trips are the correctness check.

Public entry points match the other Kiln ports: `encode`, `decode`, `encode_framed`, `decode_framed`, `encode_into`, `encode_tensors`, `decode_tensors`, `type_hash`, `parse_type_text`, `schema_from_json`, and `emit::generate_to_dir`. The generator binary is `gld-kilngen-rattle`.

Tensor payloads and decoded byte lists borrow the input buffer. A trusted reader skips UTF-8 checks and quantization-shape checks. Lengths past the buffer still fail. The default cap is 16,777,216.

Rattle's standard library in this pin has no JSON crate and no `std::process::Command`. `src/json.rs` parses the schema subset and the golden file. The oracle runs in Python before the test program starts, and the program only reads `build/oracle-bytes.json`.

The target is native x86-64 Linux. That is the only target this compiler builds. Numeric slice writers copy in-memory bytes, which matches the wire on that target.

`scripts/rattle-build.sh` passes `--no-debug-assertions` unless `RATTLE_DEBUG=1`. The debug build encodes twice and checks the length. Tests set the variable. Equal dict keys are legal. The encoder's sort is stable.
