"""Write oracle bytes for the Rattle suite. The library does not import this file."""

import json
import struct
import sys

sys.path.insert(0, sys.argv[1])
import kiln_ref


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


out = []


def add(name, raw):
    out.append({"name": name, "hex": raw.hex()})


add("point", kiln_ref.encode(kiln_ref.POINT, {"x": 3, "y": -4}))
add("point_framed", kiln_ref.encode_framed(kiln_ref.POINT, {"x": 3, "y": -4}))
msg = {
    "f_bool": True,
    "f_int32": -3,
    "f_int64": 99,
    "f_float64": f64(0x8000000000000000),
    "f_string": "hi",
    "f_bool_2": False,
    "f_int32_2": 0,
    "f_string_2": "",
}
add("message", kiln_ref.encode(kiln_ref.MESSAGE, msg))
add("message_framed", kiln_ref.encode_framed(kiln_ref.MESSAGE, msg))
add("f32_neg0", kiln_ref.encode(("f32",), f32(0x80000000)))
add("f32_qnan", kiln_ref.encode(("f32",), f32(0x7F800001)))
add("f64_neg0", kiln_ref.encode(("f64",), f64(0x8000000000000000)))
add("f64_qnan", kiln_ref.encode(("f64",), f64(0x7FF8000000000001)))
add("list_i16", kiln_ref.encode(("list", ("i16",)), [1, -2, 3]))
add("list_u8", kiln_ref.encode(("list", ("u8",)), b"\x00\xff"))
add("list_i8", kiln_ref.encode(("list", ("i8",)), [1, -1, 127]))
add("opt_some", kiln_ref.encode(("opt", ("str",)), "a"))
add("opt_none", kiln_ref.encode(("opt", ("str",)), None))
add("dict", kiln_ref.encode(("dict", ("u8",)), {"b": 2, "a": 1}))
add("bytes", kiln_ref.encode(("bytes",), b"\x00\xff"))
json.dump(out, sys.stdout)
print()
