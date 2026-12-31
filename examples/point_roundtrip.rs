//! Encode a Point and read it back. Run `build/point-roundtrip` after `scripts/run-tests.sh`.

use kiln::{decode, encode, Schema, Value};

fn main() {
    let schema = Schema::struct_fields([("x", Schema::I32), ("y", Schema::I32)]);
    let value = Value::Struct(vec![Value::I32(3), Value::I32(-4)]);
    let raw = encode(&schema, &value).expect("encode");
    let back = decode(&schema, &raw).expect("decode");
    assert_eq!(back, value);
    assert_eq!(raw, [3, 0, 0, 0, 252, 255, 255, 255]);
    println!("point {} bytes", raw.len());
}
