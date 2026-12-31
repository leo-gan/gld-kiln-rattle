//! Behaviors covered by the Python wire tests beyond the 46 golden cases.

use std::borrow::Cow;

use kiln::{
    decode, decode_framed, decode_tensors, decode_with, encode, encode_framed, encode_tensors,
    encode_with, DecodeOpts, Error, Reader, Schema, Tensor, Value, DEFAULT_CAP, DTYPE_F8E4M3,
    DTYPE_F8E5M2,
};

fn list_of(depth: usize, inner: Value<'static>) -> Value<'static> {
    let mut value = inner;
    for _ in 0..depth {
        value = Value::List(vec![value]);
    }
    value
}

fn nested_list(depth: usize) -> Schema {
    let mut schema = Schema::I32;
    for _ in 0..depth {
        schema = Schema::list(schema);
    }
    schema
}

pub fn negative_zero_and_nan_payload_round_trip() {
    let schema = Schema::list(Schema::F64);
    let mut raw = vec![2, 0, 0, 0];
    raw.extend_from_slice(&(-0.0f64).to_bits().to_le_bytes());
    raw.extend_from_slice(&0x7ff8_0000_0000_0001u64.to_le_bytes());
    let value = decode(&schema, &raw).unwrap();
    let Value::F64s(data) = &value else {
        panic!("f64 list");
    };
    assert!(matches!(data, Cow::Borrowed(_)));
    assert_eq!(
        u64::from_le_bytes(data[0..8].try_into().unwrap()),
        (-0.0f64).to_bits()
    );
    assert_eq!(
        u64::from_le_bytes(data[8..16].try_into().unwrap()),
        0x7ff8_0000_0000_0001
    );
    assert_eq!(encode(&schema, &value).unwrap(), raw);
    let listed = Value::List(vec![
        Value::F64((-0.0f64).to_bits()),
        Value::F64(0x7ff8_0000_0000_0001),
    ]);
    assert_eq!(encode(&schema, &listed).unwrap(), raw);
}

pub fn f32_list_borrows_the_body() {
    let schema = Schema::list(Schema::F32);
    let mut raw = vec![2, 0, 0, 0];
    raw.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
    raw.extend_from_slice(&(-2.0f32).to_bits().to_le_bytes());
    let value = decode(&schema, &raw).unwrap();
    let Value::F32s(data) = &value else {
        panic!("f32 list");
    };
    assert!(matches!(data, Cow::Borrowed(_)));
    assert!(data.as_ptr() == raw[4..].as_ptr());
    assert_eq!(encode(&schema, &value).unwrap(), raw);
    let empty = Value::F32s(Cow::Borrowed(&[]));
    let encoded = encode(&schema, &empty).unwrap();
    assert_eq!(encoded, [0, 0, 0, 0]);
    let back = decode(&schema, &encoded).unwrap();
    let Value::F32s(data) = &back else {
        panic!("empty f32 list");
    };
    assert!(data.is_empty());
}

pub fn dict_keys_sort_and_opt_round_trips() {
    let schema = Schema::dict(Schema::I32);
    let value = Value::Dict(vec![
        (Cow::Borrowed("b"), Value::I32(2)),
        (Cow::Borrowed("a"), Value::I32(1)),
    ]);
    let raw = encode(&schema, &value).unwrap();
    let back = decode(&schema, &raw).unwrap();
    let Value::Dict(pairs) = &back else {
        panic!("dict");
    };
    assert_eq!(pairs[0].0.as_ref(), "a");
    assert_eq!(pairs[0].1, Value::I32(1));
    assert_eq!(pairs[1].0.as_ref(), "b");
    assert_eq!(pairs[1].1, Value::I32(2));

    let opt = Schema::opt(Schema::Str);
    assert_eq!(
        decode(&opt, &encode(&opt, &Value::Opt(None)).unwrap()).unwrap(),
        Value::Opt(None)
    );
    let some = Value::Opt(Some(Box::new(Value::str("z"))));
    assert_eq!(decode(&opt, &encode(&opt, &some).unwrap()).unwrap(), some);
}

pub fn frame_hash_mismatch_is_schema() {
    let schema = Schema::struct_fields([("id", Schema::I64)]);
    let raw = encode_framed(&schema, &Value::Struct(vec![Value::I64(1)])).unwrap();
    let other = Schema::struct_fields([("id", Schema::I32)]);
    let err = decode_framed(&other, &raw).unwrap_err();
    assert_eq!(err, Error::Schema);
}

pub fn nonzero_alignment_gap_is_type() {
    let tensors = [
        Tensor::new(DTYPE_F8E4M3, &[0x38]).with_shape(&[1]),
        Tensor::new(DTYPE_F8E5M2, &[0x3c]).with_shape(&[1]),
    ];
    let mut raw = encode_tensors(&tensors, DEFAULT_CAP).unwrap();
    assert!(raw.len() > 320 + 63, "directory layout changed");
    raw[320 + 63] = 1;
    let err = decode_tensors(&raw, DecodeOpts::default()).unwrap_err();
    assert_eq!(err, Error::Type);
}

pub fn reader_str_fast_skips_the_cap_but_not_the_buffer() {
    let raw = encode_with(&Schema::Str, &Value::str("z".repeat(20)), 100).unwrap();
    let mut fast = Reader::with_opts(
        &raw,
        DecodeOpts {
            cap: 10,
            ..DecodeOpts::default()
        },
    );
    assert_eq!(fast.str_fast().unwrap(), "z".repeat(20));
    let err = decode_with(
        &Schema::Str,
        &raw,
        DecodeOpts {
            cap: 10,
            ..DecodeOpts::default()
        },
    )
    .unwrap_err();
    assert_eq!(err, Error::Limit);

    let mut short = Reader::new(&[0x01, 0x00, 0x00, 0x00]);
    assert_eq!(short.str_fast().unwrap_err(), Error::Eof);
}

pub fn depth_limit_is_sixty_four_containers() {
    let ok_schema = nested_list(64);
    let ok_value = list_of(64, Value::I32(1));
    let raw = encode(&ok_schema, &ok_value).unwrap();
    assert_eq!(decode(&ok_schema, &raw).unwrap(), ok_value);

    let bad_schema = nested_list(65);
    let bad_value = list_of(65, Value::I32(1));
    assert_eq!(encode(&bad_schema, &bad_value).unwrap_err(), Error::Limit);

    let mut hostile = vec![0u8; 65 * 4];
    for chunk in hostile.chunks_exact_mut(4) {
        chunk.copy_from_slice(&1u32.to_le_bytes());
    }
    hostile.extend_from_slice(&1i32.to_le_bytes());
    assert_eq!(decode(&bad_schema, &hostile).unwrap_err(), Error::Limit);
}

pub fn signed_byte_list_round_trips() {
    let schema = Schema::list(Schema::I8);
    let value = Value::List(vec![
        Value::I8(0),
        Value::I8(-1),
        Value::I8(127),
        Value::I8(-128),
    ]);
    let raw = encode(&schema, &value).unwrap();
    let back = decode(&schema, &raw).unwrap();
    let Value::I8s(bytes) = &back else {
        panic!("list<i8> should borrow the payload");
    };
    assert_eq!(&bytes[..], &[0, 0xff, 127, 128]);
    assert_eq!(encode(&schema, &back).unwrap(), raw);
}

pub fn struct_list_pool_reuse_keeps_values() {
    let schema = Schema::list(Schema::struct_fields([
        ("x", Schema::I32),
        ("y", Schema::I32),
        ("label", Schema::Str),
    ]));
    let point = |x, y, label: &'static str| {
        Value::Struct(vec![Value::I32(x), Value::I32(y), Value::str(label)])
    };
    let first = Value::List(vec![
        point(1, 2, "pt"),
        point(3, 4, "ab"),
        point(5, 6, "cd"),
    ]);
    let second = Value::List(vec![point(9, -1, "z")]);
    let raw_first = encode(&schema, &first).unwrap();
    let raw_second = encode(&schema, &second).unwrap();
    assert_eq!(decode(&schema, &raw_first).unwrap(), first);
    assert_eq!(decode(&schema, &raw_second).unwrap(), second);
    assert_eq!(decode(&schema, &raw_first).unwrap(), first);
}

pub fn bool_tensor_swar_lengths_and_positions() {
    for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 64, 65] {
        let mut valid = vec![0u8; len];
        for (i, b) in valid.iter_mut().enumerate() {
            *b = (i & 1) as u8;
        }
        // Single-tensor path (`try_plain_one`)
        let t = Tensor::new(kiln::DTYPE_BOOL, &valid).with_shape(&[len as u64]);
        let raw = encode_tensors(&[t], DEFAULT_CAP).unwrap();
        let back = decode_tensors(&raw, DecodeOpts::default()).unwrap();
        assert_eq!(back.tensors[0].data, valid.as_slice());

        // Multi-tensor path
        let lead = Tensor::new(kiln::DTYPE_U8, &[1, 2, 3]).with_shape(&[3]);
        let mraw = encode_tensors(&[lead, t], DEFAULT_CAP).unwrap();
        let mback = decode_tensors(&mraw, DecodeOpts::default()).unwrap();
        assert_eq!(mback.tensors[1].data, valid.as_slice());

        if len > 0 {
            for pos in [0usize, len / 2, len - 1] {
                let mut bad = valid.clone();
                bad[pos] = 2;
                let bt = Tensor::new(kiln::DTYPE_BOOL, &bad).with_shape(&[len as u64]);
                let braw = encode_tensors(&[bt], DEFAULT_CAP).unwrap();
                assert_eq!(
                    decode_tensors(&braw, DecodeOpts::default()).unwrap_err(),
                    Error::Type,
                    "single len={len} pos={pos}"
                );
                let mbraw = encode_tensors(&[lead, bt], DEFAULT_CAP).unwrap();
                assert_eq!(
                    decode_tensors(&mbraw, DecodeOpts::default()).unwrap_err(),
                    Error::Type,
                    "multi len={len} pos={pos}"
                );
            }
        }
    }
}

pub fn swar_ascii_and_utf8_strings() {
    for len in 0usize..=40 {
        let ascii = "a".repeat(len);
        let raw = encode(&Schema::Str, &Value::str(ascii.as_str())).unwrap();
        let back = decode(&Schema::Str, &raw).unwrap();
        assert_eq!(back, Value::Str(Cow::Borrowed(ascii.as_str())));

        if len >= 2 {
            let mut text = String::from("é");
            while text.len() < len {
                text.push('x');
            }
            let raw = encode(&Schema::Str, &Value::str(text.as_str())).unwrap();
            let back = decode(&Schema::Str, &raw).unwrap();
            assert_eq!(back, Value::Str(Cow::Borrowed(text.as_str())));
        }

        for off in [0usize, 3, 4, 7, 8, 31, 32, 33] {
            if off >= len {
                continue;
            }
            let mut bad = Vec::with_capacity(4 + len);
            bad.extend_from_slice(&(len as u32).to_le_bytes());
            bad.resize(4 + len, b'z');
            bad[4 + off] = 0xff;
            assert_eq!(
                decode(&Schema::Str, &bad).unwrap_err(),
                Error::Utf8,
                "utf8 len={len} off={off}"
            );
        }
    }
}

pub fn primitive_lists_round_trip_and_errors() {
    // list<bool>
    let bschema = Schema::list(Schema::Bool);
    let bval = Value::List(vec![Value::Bool(false), Value::Bool(true), Value::Bool(false)]);
    let braw = encode(&bschema, &bval).unwrap();
    assert_eq!(decode(&bschema, &braw).unwrap(), bval);
    let mut bbad = braw.clone();
    bbad[5] = 2;
    assert_eq!(decode(&bschema, &bbad).unwrap_err(), Error::Type);
    assert_eq!(decode(&bschema, &braw[..5]).unwrap_err(), Error::Eof);
    assert_eq!(
        encode(&bschema, &Value::List(vec![Value::U8(1)])).unwrap_err(),
        Error::Type
    );

    // list<i16>
    let s = Schema::list(Schema::I16);
    let v = Value::List(vec![Value::I16(-32000), Value::I16(0), Value::I16(12345)]);
    let r = encode(&s, &v).unwrap();
    assert_eq!(decode(&s, &r).unwrap(), v);
    assert_eq!(decode(&s, &r[..5]).unwrap_err(), Error::Eof);
    assert_eq!(encode(&s, &Value::List(vec![Value::U16(1)])).unwrap_err(), Error::Type);

    // list<u16>
    let s = Schema::list(Schema::U16);
    let v = Value::List(vec![Value::U16(0), Value::U16(42), Value::U16(65535)]);
    let r = encode(&s, &v).unwrap();
    assert_eq!(decode(&s, &r).unwrap(), v);
    assert_eq!(encode(&s, &Value::List(vec![Value::I16(1)])).unwrap_err(), Error::Type);

    // list<i32>
    let s = Schema::list(Schema::I32);
    let v = Value::List(vec![Value::I32(-1), Value::I32(0), Value::I32(99999)]);
    let r = encode(&s, &v).unwrap();
    assert_eq!(decode(&s, &r).unwrap(), v);
    assert_eq!(encode(&s, &Value::List(vec![Value::U32(1)])).unwrap_err(), Error::Type);

    // list<u32>
    let s = Schema::list(Schema::U32);
    let v = Value::List(vec![Value::U32(0), Value::U32(7), Value::U32(u32::MAX)]);
    let r = encode(&s, &v).unwrap();
    assert_eq!(decode(&s, &r).unwrap(), v);
    assert_eq!(encode(&s, &Value::List(vec![Value::I32(1)])).unwrap_err(), Error::Type);

    // list<u64>
    let s = Schema::list(Schema::U64);
    let v = Value::List(vec![Value::U64(0), Value::U64(123), Value::U64(u64::MAX)]);
    let r = encode(&s, &v).unwrap();
    assert_eq!(decode(&s, &r).unwrap(), v);
    assert_eq!(encode(&s, &Value::List(vec![Value::I64(1)])).unwrap_err(), Error::Type);

    // list<str>
    let s = Schema::list(Schema::Str);
    let v = Value::List(vec![Value::str("alpha"), Value::str(""), Value::str("beta")]);
    let r = encode(&s, &v).unwrap();
    assert_eq!(decode(&s, &r).unwrap(), v);
    assert_eq!(encode(&s, &Value::List(vec![Value::U8(1)])).unwrap_err(), Error::Type);
    let mut bad_str = r.clone();
    bad_str[8] = 0xff;
    assert_eq!(decode(&s, &bad_str).unwrap_err(), Error::Utf8);
}

pub fn fixed_and_variable_scalar_struct_lists() {
    // Fixed-width scalar struct WITH bool
    let s_bool = Schema::list(Schema::struct_fields([
        ("id", Schema::I64),
        ("score", Schema::F32),
        ("ok", Schema::Bool),
    ]));
    let v = Value::List(vec![
        Value::Struct(vec![Value::I64(10), Value::from_f32(1.5), Value::Bool(true)]),
        Value::Struct(vec![Value::I64(-20), Value::from_f32(-0.0), Value::Bool(false)]),
    ]);
    let raw = encode(&s_bool, &v).unwrap();
    assert_eq!(decode(&s_bool, &raw).unwrap(), v);
    assert_eq!(decode(&s_bool, &raw).unwrap(), v);
    let mut bad = raw.clone();
    // 4 (count) + 13 (row 0) + 12 (id+score of row 1) = 29
    bad[29] = 2;
    assert_eq!(decode(&s_bool, &bad).unwrap_err(), Error::Type);

    // Fixed-width scalar struct WITHOUT bool (infallible single-borrow pool path)
    let s_plain = Schema::list(Schema::struct_fields([
        ("id", Schema::I64),
        ("score", Schema::F32),
    ]));
    let vp = Value::List(vec![
        Value::Struct(vec![Value::I64(1), Value::from_f32(2.0)]),
        Value::Struct(vec![Value::I64(2), Value::from_f32(3.0)]),
    ]);
    let rawp = encode(&s_plain, &vp).unwrap();
    assert_eq!(decode(&s_plain, &rawp).unwrap(), vp);
    assert_eq!(decode(&s_plain, &rawp).unwrap(), vp);

    // Variable-width scalar struct list (`i32, i32, str`) with invalid UTF-8 on element 2
    let s_var = Schema::list(Schema::struct_fields([
        ("x", Schema::I32),
        ("y", Schema::I32),
        ("label", Schema::Str),
    ]));
    let vv = Value::List(vec![
        Value::Struct(vec![Value::I32(1), Value::I32(2), Value::str("ok")]),
        Value::Struct(vec![Value::I32(3), Value::I32(4), Value::str("no")]),
    ]);
    let mut rawv = encode(&s_var, &vv).unwrap();
    // 4 (count) + 14 (row 0: 8+4+2) + 12 (x+y+len of row 1) = 30
    rawv[30] = 0xff;
    assert_eq!(decode(&s_var, &rawv).unwrap_err(), Error::Utf8);
}

pub fn multi_tensor_twenty_named_and_errors() {
    let names: Vec<String> = (0..20).map(|i| format!("t{i:02}")).collect();
    let payloads: Vec<Vec<u8>> = (0..20).map(|i| vec![i as u8; 4]).collect();
    let mut tensors = Vec::with_capacity(20);
    for i in 0..20 {
        let mut t = Tensor::new(kiln::DTYPE_U8, &payloads[i]).with_shape(&[4]);
        t.name = Some(&names[i]);
        tensors.push(t);
    }
    let raw = encode_tensors(&tensors, DEFAULT_CAP).unwrap();
    let back = decode_tensors(&raw, DecodeOpts::default()).unwrap();
    assert_eq!(back.tensors.len(), 20);
    for i in 0..20 {
        assert_eq!(back.tensors[i].name, Some(names[i].as_str()));
        assert_eq!(back.tensors[i].data, payloads[i].as_slice());
    }

    // Duplicate name across >16 tensors -> Error::Type
    let mut dup_tensors = tensors.clone();
    dup_tensors[19].name = Some(&names[0]);
    let dup_raw = encode_tensors(&dup_tensors, DEFAULT_CAP).unwrap();
    assert_eq!(decode_tensors(&dup_raw, DecodeOpts::default()).unwrap_err(), Error::Type);

    // Overlapping byte ranges in a 2-tensor directory -> Error::Type
    let pair = [
        Tensor::new(kiln::DTYPE_U8, &[1u8; 4]).with_shape(&[4]),
        Tensor::new(kiln::DTYPE_U8, &[2u8; 4]).with_shape(&[4]),
    ];
    let mut ov = encode_tensors(&pair, DEFAULT_CAP).unwrap();
    // Descriptor 1 starts at 64 + 128 = 192; byte_offset is at +32 = 224.
    ov[224..232].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(decode_tensors(&ov, DecodeOpts::default()).unwrap_err(), Error::Type);
}

pub fn dict_sorted_unsorted_and_equal_keys() {
    let schema = Schema::dict(Schema::I32);
    // Already sorted with equal keys
    let sorted = Value::Dict(vec![
        (Cow::Borrowed("a"), Value::I32(1)),
        (Cow::Borrowed("a"), Value::I32(2)),
        (Cow::Borrowed("b"), Value::I32(3)),
    ]);
    let raw = encode(&schema, &sorted).unwrap();
    assert_eq!(decode(&schema, &raw).unwrap(), sorted);

    // Unsorted with equal keys
    let unsorted = Value::Dict(vec![
        (Cow::Borrowed("b"), Value::I32(3)),
        (Cow::Borrowed("a"), Value::I32(1)),
        (Cow::Borrowed("a"), Value::I32(2)),
    ]);
    assert_eq!(encode(&schema, &unsorted).unwrap(), raw);
    assert_eq!(decode(&schema, &raw).unwrap(), sorted);
}
