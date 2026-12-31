//! The suite runs as one program. Rattle's proof harness is not in the pinned compiler.

mod cases;
mod generated_roundtrip;
mod oracle;
mod wire;

use kiln::{
    decode, parse_type_text, schema_from_json, type_hash, Error, Schema, DEFAULT_CAP,
};

fn main() {
    cases::loads_kiln_v2_cases();
    cases::version_file_matches();
    wire::negative_zero_and_nan_payload_round_trip();
    wire::f32_list_borrows_the_body();
    wire::dict_keys_sort_and_opt_round_trips();
    wire::frame_hash_mismatch_is_schema();
    wire::nonzero_alignment_gap_is_type();
    wire::reader_str_fast_skips_the_cap_but_not_the_buffer();
    wire::depth_limit_is_sixty_four_containers();
    wire::signed_byte_list_round_trips();
    wire::struct_list_pool_reuse_keeps_values();
    wire::bool_tensor_swar_lengths_and_positions();
    wire::swar_ascii_and_utf8_strings();
    wire::primitive_lists_round_trip_and_errors();
    wire::fixed_and_variable_scalar_struct_lists();
    wire::multi_tensor_twenty_named_and_errors();
    wire::dict_sorted_unsorted_and_equal_keys();
    oracle::kiln_ref_round_trip();
    generated_roundtrip::point_optional_label_round_trip();
    generated_roundtrip::message_nested_round_trip();
    hashes_and_schema();
    hostile_list_is_eof();
    slice_writers_match_scalars();
    i32_pair_list_round_trip();
    equal_dict_keys_keep_input_order();
    descending_dict_key_is_type();
    bool_tensor_rejects_a_byte_above_one();
    json_surrogate_pair();
    cyclic_schema_is_schema_error();
    println!("ok {}", kiln::VERSION);
}

fn hashes_and_schema() {
    let framed = Schema::struct_fields([("id", Schema::I64), ("batch", Schema::Tensors)]);
    assert_eq!(type_hash(&framed), 0xe58aadc7552f0d82);
    let point = parse_type_text("struct{x:i32,y:i32}").expect("point");
    assert_eq!(type_hash(&point), 0xe66ac0386103c72f);
    let nested = parse_type_text("list<opt<str>>").expect("nested");
    assert_eq!(kiln::min_size(&nested), 4);
    let raw = std::fs::read_to_string("testdata/schema/point.json").expect("point schema");
    let parsed = schema_from_json(&raw).expect("schema");
    assert_eq!(parsed.title, "Point");
    let Schema::Struct(fields) = parsed.root else {
        panic!("point struct");
    };
    assert_eq!(fields.len(), 3);
    assert!(matches!(fields[2].1, Schema::Opt(_)));
    let message = std::fs::read_to_string("testdata/schema/message.json").expect("message");
    let parsed = schema_from_json(&message).expect("message schema");
    assert_eq!(parsed.title, "Message");
    let _ = DEFAULT_CAP;
}

fn slice_writers_match_scalars() {
    let mut bulk = Vec::new();
    let mut one = Vec::new();
    let xs = [1i32, -2, 3, 0];
    kiln::write_i32s(&mut bulk, &xs);
    for value in xs {
        kiln::write_i32(&mut one, value);
    }
    assert_eq!(bulk, one);
    let fs = [1.0f32, -0.0, 2.5];
    bulk.clear();
    one.clear();
    kiln::write_f32s(&mut bulk, &fs);
    for value in fs {
        kiln::write_f32(&mut one, value);
    }
    assert_eq!(bulk, one);
    let mut framed = Vec::new();
    kiln::write_count(&mut framed, fs.len(), kiln::DEFAULT_CAP).expect("count");
    kiln::write_f32s(&mut framed, &fs);
    let mut reader = kiln::Reader::new(&framed);
    let n = reader.list_count(4).expect("count");
    let got = reader.f32_vec(n).expect("f32_vec");
    reader.finish().expect("finish");
    assert_eq!(got.len(), fs.len());
    assert_eq!(got[1].to_bits(), (-0.0f32).to_bits());
    let is = [1i8, -1, 127];
    framed.clear();
    kiln::write_count(&mut framed, is.len(), kiln::DEFAULT_CAP).expect("count");
    kiln::write_i8s(&mut framed, &is);
    let mut reader = kiln::Reader::new(&framed);
    let n = reader.list_count(1).expect("count");
    let got = reader.i8_vec(n).expect("i8_vec");
    reader.finish().expect("finish");
    assert_eq!(got, is);
    let ds = [f64::from_bits(0x8000_0000_0000_0000), 1.5];
    bulk.clear();
    one.clear();
    kiln::write_f64s(&mut bulk, &ds);
    for value in ds {
        kiln::write_f64(&mut one, value);
    }
    assert_eq!(bulk, one);
}

fn i32_pair_list_round_trip() {
    let schema = Schema::list(Schema::struct_fields([("x", Schema::I32), ("y", Schema::I32)]));
    let mut items = Vec::new();
    for index in 0..5 {
        items.push(kiln::Value::Struct(vec![
            kiln::Value::I32(index),
            kiln::Value::I32(-index - 1),
        ]));
    }
    let value = kiln::Value::List(items);
    let raw = kiln::encode(&schema, &value).expect("encode");
    let back = decode(&schema, &raw).expect("decode");
    assert_eq!(back, value);
    let empty = kiln::Value::List(Vec::new());
    let raw = kiln::encode(&schema, &empty).expect("empty");
    assert_eq!(raw, [0, 0, 0, 0]);
    assert_eq!(decode(&schema, &raw).expect("empty decode"), empty);
    let bad = kiln::Value::List(vec![kiln::Value::Struct(vec![
        kiln::Value::Bool(true),
        kiln::Value::I32(1),
    ])]);
    assert_eq!(kiln::encode(&schema, &bad).expect_err("type"), Error::Type);
}

fn equal_dict_keys_keep_input_order() {
    let schema = Schema::dict(Schema::U8);
    let value = kiln::Value::Dict(vec![
        (std::borrow::Cow::Borrowed("b"), kiln::Value::U8(3)),
        (std::borrow::Cow::Borrowed("a"), kiln::Value::U8(1)),
        (std::borrow::Cow::Borrowed("a"), kiln::Value::U8(2)),
    ]);
    let raw = kiln::encode(&schema, &value).expect("encode");
    let back = decode(&schema, &raw).expect("decode");
    let kiln::Value::Dict(pairs) = &back else {
        panic!("dict");
    };
    assert_eq!(pairs.len(), 3);
    assert_eq!(pairs[0].0.as_ref(), "a");
    assert_eq!(&pairs[0].1, &kiln::Value::U8(1));
    assert_eq!(pairs[1].0.as_ref(), "a");
    assert_eq!(&pairs[1].1, &kiln::Value::U8(2));
    assert_eq!(pairs[2].0.as_ref(), "b");
    assert_eq!(&pairs[2].1, &kiln::Value::U8(3));
}

fn descending_dict_key_is_type() {
    let schema = Schema::dict(Schema::U8);
    let mut raw = vec![2, 0, 0, 0];
    raw.extend_from_slice(&[1, 0, 0, 0, b'b', 1]);
    raw.extend_from_slice(&[1, 0, 0, 0, b'a', 2]);
    let err = decode(&schema, &raw).expect_err("order");
    assert_eq!(err, Error::Type);
}

fn bool_tensor_rejects_a_byte_above_one() {
    for (len, at) in [(3usize, 2usize), (9, 0), (9, 8)] {
        let mut data = vec![0u8; len];
        data[at] = 2;
        let tensor = kiln::Tensor::new(kiln::DTYPE_BOOL, &data).with_shape(&[len as u64]);
        let raw = kiln::encode_tensors(&[tensor], kiln::DEFAULT_CAP).expect("encode");
        let err = kiln::decode_tensors(&raw, kiln::DecodeOpts::default()).expect_err("bool");
        assert_eq!(err, Error::Type, "len {len} at {at}");
    }
}

fn json_surrogate_pair() {
    let value = kiln::json::Json::parse("\"\\uD83D\\uDE00\"").expect("emoji");
    assert_eq!(value.as_str(), Some("😀"));
    assert!(kiln::json::Json::parse("\"\\uD800\"").is_err());
}

fn cyclic_schema_is_schema_error() {
    let text = r##"{"title":"Loop","type":"object","properties":{"n":{"$ref":"#/$defs/Loop"}},"$defs":{"Loop":{"$ref":"#/$defs/Loop"}}}"##;
    let err = kiln::schema_from_json(text).expect_err("cycle");
    assert_eq!(err, Error::Schema);
}

fn hostile_list_is_eof() {
    let schema = Schema::list(Schema::struct_fields([("a", Schema::I64)]));
    let buf = [0x00u8, 0x00, 0x00, 0x01];
    let err = decode(&schema, &buf).expect_err("hostile");
    assert_eq!(err, Error::Eof);
}
