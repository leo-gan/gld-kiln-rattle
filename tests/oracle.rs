//! Round trip bytes produced by `testdata/reference/kiln_ref.py`.
//! The Python module is a test oracle only. The library does not call it.

use kiln::{decode, decode_framed, encode, encode_framed, Schema, Value};

fn oracle_hex() -> kiln::json::Json {
    let raw = std::fs::read_to_string("build/oracle-bytes.json").expect("build/oracle-bytes.json");
    kiln::json::Json::parse(&raw).expect("oracle json")
}

fn hex_decode(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let val = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("hex"),
    };
    for i in (0..bytes.len()).step_by(2) {
        out.push((val(bytes[i]) << 4) | val(bytes[i + 1]));
    }
    out
}

fn point() -> Schema {
    Schema::struct_fields([("x", Schema::I32), ("y", Schema::I32)])
}

fn message() -> Schema {
    Schema::struct_fields([
        ("f_bool", Schema::Bool),
        ("f_int32", Schema::I32),
        ("f_int64", Schema::I64),
        ("f_float64", Schema::F64),
        ("f_string", Schema::Str),
        ("f_bool_2", Schema::Bool),
        ("f_int32_2", Schema::I32),
        ("f_string_2", Schema::Str),
    ])
}

fn schema_for(name: &str) -> (Schema, bool) {
    match name {
        "point" => (point(), false),
        "point_framed" => (point(), true),
        "message" => (message(), false),
        "message_framed" => (message(), true),
        "f32_neg0" | "f32_qnan" => (Schema::F32, false),
        "f64_neg0" | "f64_qnan" => (Schema::F64, false),
        "list_i16" => (Schema::list(Schema::I16), false),
        "list_u8" => (Schema::list(Schema::U8), false),
        "list_i8" => (Schema::list(Schema::I8), false),
        "opt_some" | "opt_none" => (Schema::opt(Schema::Str), false),
        "dict" => (Schema::dict(Schema::U8), false),
        "bytes" => (Schema::Bytes, false),
        other => panic!("unknown oracle case {other}"),
    }
}

pub fn kiln_ref_round_trip() {
    let cases = oracle_hex();
    let cases = cases.as_array().expect("array");
    assert!(cases.len() >= 14);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let raw = hex_decode(case["hex"].as_str().unwrap());
        let (schema, framed) = schema_for(name);
        let value = if framed {
            decode_framed(&schema, &raw).unwrap_or_else(|err| panic!("{name} {}", err.name()))
        } else {
            decode(&schema, &raw).unwrap_or_else(|err| panic!("{name} {}", err.name()))
        };
        match name {
            "f32_neg0" | "f32_qnan" => {
                let bits = u32::from_le_bytes(raw[..4].try_into().unwrap());
                assert_eq!(value, Value::F32(bits), "{name}");
                if name.ends_with("neg0") {
                    assert_eq!(bits, 0x8000_0000);
                } else {
                    assert!(f32::from_bits(bits).is_nan(), "{name} {:08x}", bits);
                }
            }
            "f64_neg0" | "f64_qnan" => {
                let bits = u64::from_le_bytes(raw[..8].try_into().unwrap());
                assert_eq!(value, Value::F64(bits), "{name}");
                if name.ends_with("neg0") {
                    assert_eq!(bits, 0x8000_0000_0000_0000);
                } else {
                    assert!(f64::from_bits(bits).is_nan(), "{name} {:016x}", bits);
                }
            }
            "point" | "point_framed" => {
                assert_eq!(
                    value,
                    Value::Struct(vec![Value::I32(3), Value::I32(-4)])
                );
            }
            "message" | "message_framed" => {
                let Value::Struct(fields) = &value else {
                    panic!("message");
                };
                assert_eq!(fields[3], Value::F64(0x8000_0000_0000_0000));
            }
            "dict" => {
                let Value::Dict(pairs) = &value else { panic!("dict") };
                assert_eq!(pairs[0].0.as_ref(), "a");
                assert_eq!(pairs[1].0.as_ref(), "b");
            }
            _ => {}
        }
        let encoded = if framed {
            encode_framed(&schema, &value).unwrap()
        } else {
            encode(&schema, &value).unwrap()
        };
        assert_eq!(encoded, raw, "{name} round trip");
    }
}
