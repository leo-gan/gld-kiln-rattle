//! One-shot timings for a large f32 list and one tensor. Not part of the suite.

use std::borrow::Cow;
use std::time::Instant;

use kiln::{
    decode, decode_tensors, encode, encode_into, encode_tensors, write_i32, DecodeOpts, Schema,
    Tensor, Value, DTYPE_F32, DEFAULT_CAP,
};

fn main() {
    let n = 262_144usize;
    let mut bits = vec![0u8; n * 4];
    for (index, chunk) in bits.chunks_exact_mut(4).enumerate() {
        let value = if index % 2 == 0 { 1.0f32 } else { -2.0f32 };
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    let schema = Schema::list(Schema::F32);
    let value = Value::F32s(Cow::Borrowed(&bits));
    let raw = encode(&schema, &value).expect("warm encode");
    let start = Instant::now();
    let mut sink = 0usize;
    for _ in 0..8 {
        let mut out = Vec::new();
        encode_into(&schema, &value, &mut out, DEFAULT_CAP).expect("encode");
        sink += out.len();
    }
    let encode_ns = start.elapsed().as_nanos() / 8;
    let start = Instant::now();
    for _ in 0..8 {
        let back = decode(&schema, &raw).expect("decode");
        sink += match &back {
            Value::F32s(data) => data.len(),
            _ => 0,
        };
    }
    let decode_ns = start.elapsed().as_nanos() / 8;

    let payload = &bits[..1_048_576.min(bits.len())];
    let tensor = Tensor::new(DTYPE_F32, payload).with_shape(&[payload.len() as u64 / 4]);
    let tensor_raw = encode_tensors(&[tensor], DEFAULT_CAP).expect("tensor");
    let start = Instant::now();
    for _ in 0..20 {
        let mut out = Vec::new();
        kiln::encode_tensors_into(&[tensor], &mut out, DEFAULT_CAP).expect("tensor encode");
        sink += out.len();
    }
    let tensor_encode_ns = start.elapsed().as_nanos() / 20;
    let start = Instant::now();
    for _ in 0..20 {
        let dir = decode_tensors(&tensor_raw, DecodeOpts::default()).expect("tensor decode");
        sink += dir.tensors[0].data.len();
    }
    let tensor_decode_ns = start.elapsed().as_nanos() / 20;
    let mut flags = vec![0u8; 1_048_576];
    for (index, byte) in flags.iter_mut().enumerate() {
        *byte = (index & 1) as u8;
    }
    let flag_tensor = Tensor::new(kiln::DTYPE_BOOL, &flags).with_shape(&[flags.len() as u64]);
    let flag_raw = encode_tensors(&[flag_tensor], DEFAULT_CAP).expect("bool tensor");
    let start = Instant::now();
    for _ in 0..20 {
        let dir = decode_tensors(&flag_raw, DecodeOpts::default()).expect("bool decode");
        sink += dir.tensors[0].data.len();
    }
    let bool_decode_ns = start.elapsed().as_nanos() / 20;
    let points = 100_000usize;
    let point = Schema::struct_fields([("x", Schema::I32), ("y", Schema::I32)]);
    let list = Schema::list(point);
    let mut items = Vec::with_capacity(points);
    for index in 0..points {
        items.push(Value::Struct(vec![
            Value::I32(index as i32),
            Value::I32(-(index as i32)),
        ]));
    }
    let batch = Value::List(items);
    let raw_points = encode(&list, &batch).expect("points");
    let start = Instant::now();
    for _ in 0..4 {
        let mut out = Vec::new();
        encode_into(&list, &batch, &mut out, DEFAULT_CAP).expect("points encode");
        sink += out.len();
    }
    let point_encode_ns = start.elapsed().as_nanos() / 4;
    let mut point_cold_ns = 0u128;
    let mut point_warm_ns = 0u128;
    for round in 0..4 {
        let start = Instant::now();
        let back = decode(&list, &raw_points).expect("points decode");
        sink += match &back {
            Value::List(rows) => rows.len(),
            _ => 0,
        };
        let elapsed = start.elapsed().as_nanos();
        if round == 0 {
            point_cold_ns = elapsed;
        } else {
            point_warm_ns += elapsed;
        }
    }
    let point_decode_ns = point_cold_ns;
    let point_warm_ns = point_warm_ns / 3;
    let pairs = vec![(3i32, -4i32); points];
    let start = Instant::now();
    for _ in 0..8 {
        let mut out = Vec::with_capacity(points * 8 + 4);
        write_i32(&mut out, points as i32);
        for (x, y) in &pairs {
            write_i32(&mut out, *x);
            write_i32(&mut out, *y);
        }
        sink += out.len();
    }
    let raw_pair_ns = start.elapsed().as_nanos() / 8;
    println!(
        "f32 n={n} encode_ns={encode_ns} decode_ns={decode_ns} tensor_encode_ns={tensor_encode_ns} tensor_decode_ns={tensor_decode_ns} bool_decode_ns={bool_decode_ns} points={points} point_encode_ns={point_encode_ns} point_cold_ns={point_decode_ns} point_warm_ns={point_warm_ns} raw_pair_ns={raw_pair_ns} sink={sink}"
    );
}
