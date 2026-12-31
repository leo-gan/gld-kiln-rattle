//! JSON Schema subset used by the dynamic codec.
//!
//! A missing `required` entry becomes `opt<T>`. `$ref` resolves only `#/$defs/Name`.
//! A `tensors` node is rejected here. Tensor directories are a wire schema, not this subset.

use crate::error::Error;
use crate::json::Json;
use crate::schema::Schema;

/// A schema read from one JSON Schema document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonSchema {
    pub title: String,
    pub root: Schema,
}

/// Parse a JSON Schema subset into a Frozen schema.
pub fn schema_from_json(text: &str) -> Result<JsonSchema, Error> {
    let doc = Json::parse(text).map_err(|_| Error::Schema)?;
    let obj = doc.as_object().ok_or(Error::Schema)?;
    let title = obj
        .get("title")
        .and_then(Json::as_str)
        .unwrap_or("Root")
        .to_string();
    let defs = obj.get("$defs").cloned();
    let mut ctx = Ctx {
        defs,
        cache: Vec::new(),
        pending: Vec::new(),
    };
    let root = ctx.convert(&doc, &title)?;
    Ok(JsonSchema { title, root })
}

struct Ctx {
    defs: Option<Json>,
    cache: Vec<(String, Schema)>,
    pending: Vec<String>,
}

impl Ctx {
    fn convert(&mut self, node: &Json, label: &str) -> Result<Schema, Error> {
        let obj = node.as_object().ok_or(Error::Schema)?;
        if let Some(reference) = obj.get("$ref") {
            let text = reference.as_str().ok_or(Error::Schema)?;
            let name = text.strip_prefix("#/$defs/").ok_or(Error::Schema)?;
            if name.is_empty() || name.contains('/') {
                return Err(Error::Schema);
            }
            return self.resolve(name);
        }
        let kind = obj
            .get("type")
            .and_then(Json::as_str)
            .ok_or(Error::Schema)?;
        let format = obj.get("format").and_then(Json::as_str).unwrap_or("");
        match kind {
            "boolean" => Ok(Schema::Bool),
            "string" => Ok(if format == "binary" || format == "byte" || format == "bytes" {
                Schema::Bytes
            } else {
                Schema::Str
            }),
            "integer" => Ok(int_kind(format)),
            "number" => Ok(if format == "float" || format == "float32" || format == "f32" {
                Schema::F32
            } else {
                Schema::F64
            }),
            "array" => {
                let items = obj.get("items").ok_or(Error::Schema)?;
                let child = self.convert(items, label)?;
                Ok(Schema::list(child))
            }
            "object" => self.object_schema(node),
            _ => Err(Error::Schema),
        }
    }

    fn object_schema(&mut self, node: &Json) -> Result<Schema, Error> {
        let obj = node.as_object().ok_or(Error::Schema)?;
        let extra = obj
            .get("additionalProperties")
            .and_then(Json::as_object)
            .cloned();
        let props_empty = obj
            .get("properties")
            .and_then(Json::as_object)
            .map(crate::json::Obj::is_empty)
            .unwrap_or(true);
        let required_names: Vec<String> = obj
            .get("required")
            .and_then(Json::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Json::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let has_required = obj.get("required").is_some();
        let owned_props: Vec<(String, Json)> = obj
            .get("properties")
            .and_then(Json::as_object)
            .map(|props| {
                props
                    .into_iter()
                    .map(|(name, body)| (name.clone(), body.clone()))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(extra_obj) = extra {
            if props_empty {
                let child = self.convert(&Json::Object(extra_obj), "value")?;
                return Ok(Schema::dict(child));
            }
            return Err(Error::Schema);
        }
        let mut fields = Vec::new();
        for (name, body) in owned_props {
            let mut field = self.convert(&body, &name)?;
            let listed = required_names.iter().any(|item| item == &name);
            if has_required && !listed {
                field = Schema::opt(field);
            }
            fields.push((name, field));
        }
        Ok(Schema::Struct(fields))
    }

    fn resolve(&mut self, name: &str) -> Result<Schema, Error> {
        if let Some((_, schema)) = self.cache.iter().find(|(item, _)| item == name) {
            return Ok(schema.clone());
        }
        if self.pending.iter().any(|item| item == name) {
            return Err(Error::Schema);
        }
        let body = {
            let defs = self
                .defs
                .as_ref()
                .and_then(Json::as_object)
                .ok_or(Error::Schema)?;
            defs.get(name).cloned().ok_or(Error::Schema)?
        };
        self.pending.push(name.to_string());
        let built = self.convert(&body, name)?;
        self.pending.pop();
        self.cache.push((name.to_string(), built.clone()));
        Ok(built)
    }
}

fn int_kind(format: &str) -> Schema {
    match format {
        "int8" | "i8" => Schema::I8,
        "int16" | "i16" => Schema::I16,
        "int32" | "i32" => Schema::I32,
        "uint8" | "u8" => Schema::U8,
        "uint16" | "u16" => Schema::U16,
        "uint32" | "u32" => Schema::U32,
        "uint64" | "uint" | "u64" => Schema::U64,
        _ => Schema::I64,
    }
}
