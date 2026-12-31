# Why Kiln

Kiln is a binary encoding for records and tensors. A struct is the schema. Field names exist in the type, not on the wire. The encoder writes fields in declaration order and the decoder reads them back in that same order. There is no per-field tag and no padding between scalars.

This library is a Rattle implementation of that idea. It is not the Kiln specification. The generator command is `gld-kilngen-rattle`.

---

## The wire

Normative layout, dtype codes, and the directory rules live in the Kiln spec:

<https://leo-gan.github.io/gld-kiln/spec/>

Frozen scalars are little-endian. A string is a `u32` byte length plus UTF-8. `list<u8>` and `list<i8>` are a count plus raw bytes. Other lists concatenate their elements. An optional value is a `0` or `1` byte. Dict keys sort by raw UTF-8 bytes. Equal keys are allowed, and a stable sort keeps their input order. A struct is only its fields.

A tensor directory is a separate block inside a value. The numeric payload is not copied into a new array on decode. The returned slice points at the input buffer, so an `f32` tensor stays `f32` bytes. A frame puts a schema hash in front of one Frozen value. The hash token for a tensor field is the ASCII bytes `tensors`. If the hash does not match the schema the caller claimed, the error is `SCHEMA`.

---

## Counts before allocation

A list count is trusted only after a size check. The decoder multiplies the count by the minimum size of one element and requires that product to fit in the unread bytes. The count is also capped, by default at 16,777,216. When the product does not fit, the error is `EOF` or `LIMIT` and the element `Vec` is never created. A claimed length past the buffer is rejected even by a trusted reader that skips UTF-8 and quantization-shape checks.

---

## What this repository does not claim

The sources are Rattle's Rust dialect, so the compiler can accept ordinary Rust syntax. The published build uses `rattle build --unproved`. That flag skips AnTT proofs. Memory safety of a dialect program is a property of a proved build, and this repository does not ship one. Correctness of encode and decode is the test suite: 46 version-2 cases, a Python oracle, and the generated Point and Message round trips.

The compiler itself is a community binary of Anthropic's research preview, checked by SHA-256 in `scripts/ci-setup.sh`. It is not an Anthropic release, and the preview is not a security audit.
