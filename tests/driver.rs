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
    oracle::kiln_ref_round_trip();
    generated_roundtrip::point_optional_label_round_trip();
    generated_roundtrip::message_nested_round_trip();
    hashes_and_schema();
    hostile_list_is_eof();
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

fn hostile_list_is_eof() {
    let schema = Schema::list(Schema::struct_fields([("a", Schema::I64)]));
    let buf = [0x00u8, 0x00, 0x00, 0x01];
    let err = decode(&schema, &buf).expect_err("hostile");
    assert_eq!(err, Error::Eof);
}
