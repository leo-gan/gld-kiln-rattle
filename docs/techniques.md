# Techniques

The hot path is ordinary Rattle in the Rust dialect. Nothing in encode or decode calls a Kiln library written in another language.

## Borrow the bytes you already have

`Reader` is an index into the input slice. A string decode returns `&str` after the UTF-8 check, not a new `String`, unless the caller asks for an owned value. A tensor payload is `&[u8]` inside that same buffer. Re-encoding copies once, from that slice into the output `Vec`.

`encode_into` appends to a buffer the caller can clear and reuse.

## Bulk numeric copies

`list<u8>` and `list<i8>` copy one byte range. An unnamed tensor with no layout string is a fixed 192-byte head plus one copy of the payload. The head is the 64-byte directory header and one 128-byte descriptor. Multi-tensor blocks clear only the header, the name heap, and the alignment gaps.

## No element storage for a hostile count

`list_count` reads the `u32` count, compares it with the cap, and compares `count * min_size` with the unread tail. Only after that returns does a list call `Vec::with_capacity`. The same check gates dicts. Tensor counts above the cap return `LIMIT` before a descriptor `Vec` is reserved. A count inside the cap whose bytes are absent returns `EOF` and also does not reserve.

The suite checks that case. A list of `struct{a:i64}` whose count is 16,777,216 and whose buffer ends after the count returns `EOF`. This dialect build does not install a global allocator hook, so the test checks the error rather than a byte counter inside the allocator.

Field names of a struct are not allocated on decode. They stay in the `Schema` value the caller already owns.

## Frame hash

`type_hash` is FNV-1a 64 with the offset basis and the usual prime. Each schema token is mixed one byte at a time, then an extra multiply stands in for a trailing `0x00`. Struct fields contribute the name, a colon, the field schema, and a comma. The tensor token is `tensors`.

The empty tensors-struct frame, `struct{id:i64,batch:tensors}`, hashes to `0xe58aadc7552f0d82`. `struct{x:i32,y:i32}` hashes to `0xe66ac0386103c72f`.

## Measured on one machine

`examples/bench.rs` is a local timing program. It is not part of the test suite and it is not a leaderboard. These figures are two runs on an i7-12800H after the debug size walk was turned off.

| Work | Time |
| --- | --- |
| Encode 262,144 `f32` values (1 MiB) | about 70–90 µs |
| Decode that list | under 1 µs, because the payload is a slice of the input |
| Encode one unnamed 1 MiB `f32` tensor | about 45–70 µs |
| Decode that tensor | under 1 µs |
| Encode 100,000 `{x:i32,y:i32}` rows | about 0.4 ms on a quiet run, about 1.6 ms when the machine is busy |
| Decode those rows, first call | about 4 ms |
| Decode those rows again | about 1.3 ms |
| Decode a 1 MiB `bool` tensor | about 0.23–0.26 ms |

The same point list takes about 1.5 ms to encode when the debug size walk is on. The walk is what `RATTLE_DEBUG=1` enables.

A row buffer is allocated with room for that row's fields, not a fixed eight slots. The process keeps up to 262,144 of those small buffers and reuses them on the next decode. `list<i32>`, `list<f32>`, and the other fixed-width numeric lists that the generator emits are one copy of the slice on encode and on decode. That copy is valid because the only target is little-endian x86-64. Negative zero survives the copy.

Equal dict keys are kept. The sort is stable, so two equal keys stay in input order. A key that sorts before the previous key is `TYPE`.

## Errors

The library returns `Error`, a `Copy` enum. `Error::name` is the stable wire name: `FRAME`, `LIMIT`, `EOF`, `TYPE`, `UTF8`, `TRAILING`, or `SCHEMA`. Decode does not build a heap string to report those failures.
