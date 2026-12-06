// SPDX-License-Identifier: Apache-2.0

//! Deterministic proof-carrying compilation receipts (`xlaxiom.receipt.v1`) and strict canonical JSON.
//!
//! Design invariants:
//! - Zero wall-clock timestamps or ambient process state.
//! - Zero `HashMap` usage (`BTreeMap` and fixed-order fields only).
//! - Zero floating-point formatting nondeterminism (all ULP and numeric fields are exact `u64`).
//! - Constant-time digest comparison via [`xlaxiom_core::ct_eq_32`].

use std::collections::BTreeMap;

use xlaxiom_core::{ct_eq_32, hex_decode_32, hex_encode, hmac_sha256, sha256, DType, Sha256};

use crate::error::ReceiptError;
use crate::merkle::{compute_merkle_root, MerkleInclusionProof, MerkleTree};

/// Canonical schema version identifier for XLAxiom compilation receipts.
pub const RECEIPT_SCHEMA_VERSION: &str = "xlaxiom.receipt.v1";

const GENESIS_DOMAIN: &[u8] = b"xlaxiom.receipt.v1.genesis\0";
const PASS_WITNESS_DOMAIN: &[u8] = b"xlaxiom.pass_witness.v1\0";
const RECEIPT_DOMAIN: &[u8] = b"xlaxiom.receipt.v1\0";
const MAX_JSON_DEPTH: usize = 64;

/// Strictly ordered canonical JSON value representation (zero floats, zero `HashMap`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON `true` or `false`.
    Bool(bool),
    /// Exact unsigned 64-bit integer.
    Uint(u64),
    /// Validated UTF-8 string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Sorted-key JSON object (`BTreeMap` guarantees lexicographical key order).
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Serializes this value into deterministic compact canonical JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        write_canonical_value(self, &mut out);
        out
    }
}

/// Parses strict canonical JSON, rejecting whitespace, unsorted keys, duplicate keys,
/// non-canonical escapes, floats, negative numbers, and trailing bytes.
pub fn parse_canonical_json(input: &str) -> Result<JsonValue, ReceiptError> {
    parse_json_with_mode(input, true)
}

/// Parses strict JSON allowing insignificant whitespace and unsorted object keys,
/// while still rejecting duplicate keys, non-canonical escapes, floats, negative numbers,
/// and trailing bytes.
pub fn parse_json_strict(input: &str) -> Result<JsonValue, ReceiptError> {
    parse_json_with_mode(input, false)
}

fn parse_json_with_mode(input: &str, strict_canonical: bool) -> Result<JsonValue, ReceiptError> {
    let mut parser = CanonicalJsonParser {
        input,
        bytes: input.as_bytes(),
        pos: 0,
        strict_canonical,
    };
    let value = parser.parse_value(0)?;
    if !parser.strict_canonical {
        parser.skip_whitespace();
    }
    if parser.pos != parser.bytes.len() {
        return Err(ReceiptError::TrailingJsonBytes { offset: parser.pos });
    }
    Ok(value)
}

struct CanonicalJsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    strict_canonical: bool,
}

impl<'a> CanonicalJsonParser<'a> {
    fn skip_whitespace(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn consume_ws_or_reject(&mut self) -> Result<(), ReceiptError> {
        if self.strict_canonical {
            if self.pos < self.bytes.len()
                && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
            {
                return Err(ReceiptError::NonCanonicalWhitespace { offset: self.pos });
            }
        } else {
            self.skip_whitespace();
        }
        Ok(())
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, ReceiptError> {
        if depth >= MAX_JSON_DEPTH {
            return Err(ReceiptError::JsonDepthExceeded {
                max_depth: MAX_JSON_DEPTH,
            });
        }
        self.consume_ws_or_reject()?;
        let Some(byte) = self.peek() else {
            return Err(ReceiptError::InvalidJsonSyntax {
                offset: self.pos,
                detail: "unexpected end of input",
            });
        };

        let val = match byte {
            b'n' => {
                self.expect_literal(b"null")?;
                JsonValue::Null
            }
            b't' => {
                self.expect_literal(b"true")?;
                JsonValue::Bool(true)
            }
            b'f' => {
                self.expect_literal(b"false")?;
                JsonValue::Bool(false)
            }
            b'"' => JsonValue::String(self.parse_string()?),
            b'[' => self.parse_array(depth + 1)?,
            b'{' => self.parse_object(depth + 1)?,
            b'-' | b'0'..=b'9' => JsonValue::Uint(self.parse_u64()?),
            _ => {
                return Err(ReceiptError::InvalidJsonSyntax {
                    offset: self.pos,
                    detail: "unexpected token",
                });
            }
        };
        Ok(val)
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), ReceiptError> {
        let start = self.pos;
        if self.bytes[start..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(ReceiptError::InvalidJsonSyntax {
                offset: start,
                detail: "invalid literal",
            })
        }
    }

    fn parse_u64(&mut self) -> Result<u64, ReceiptError> {
        let start = self.pos;
        if self.bytes[start] == b'-' {
            return Err(ReceiptError::InvalidJsonInteger {
                offset: start,
                detail: "negative integers are forbidden",
            });
        }
        if self.bytes[start] == b'0' {
            self.pos += 1;
            if let Some(next) = self.peek() {
                if next.is_ascii_digit() {
                    return Err(ReceiptError::InvalidJsonInteger {
                        offset: start,
                        detail: "leading zeros are forbidden",
                    });
                }
                if matches!(next, b'.' | b'e' | b'E') {
                    return Err(ReceiptError::InvalidJsonInteger {
                        offset: self.pos,
                        detail: "floating-point literals are forbidden",
                    });
                }
            }
            return Ok(0);
        }

        let mut acc: u64 = 0;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                let digit = u64::from(b - b'0');
                acc = acc
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(digit))
                    .ok_or(ReceiptError::InvalidJsonInteger {
                        offset: start,
                        detail: "integer overflows u64",
                    })?;
                self.pos += 1;
            } else if matches!(b, b'.' | b'e' | b'E') {
                return Err(ReceiptError::InvalidJsonInteger {
                    offset: self.pos,
                    detail: "floating-point literals are forbidden",
                });
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(ReceiptError::InvalidJsonInteger {
                offset: start,
                detail: "expected unsigned integer",
            });
        }
        Ok(acc)
    }

    fn parse_string(&mut self) -> Result<String, ReceiptError> {
        let start = self.pos;
        if self.peek() != Some(b'"') {
            return Err(ReceiptError::InvalidJsonSyntax {
                offset: start,
                detail: "expected '\"'",
            });
        }
        self.pos += 1;
        let mut out = String::new();

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                let esc_offset = self.pos;
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(ReceiptError::InvalidJsonEscape { offset: esc_offset });
                };
                match esc {
                    b'"' => {
                        out.push('"');
                        self.pos += 1;
                    }
                    b'\\' => {
                        out.push('\\');
                        self.pos += 1;
                    }
                    b'b' => {
                        out.push('\x08');
                        self.pos += 1;
                    }
                    b'f' => {
                        out.push('\x0c');
                        self.pos += 1;
                    }
                    b'n' => {
                        out.push('\n');
                        self.pos += 1;
                    }
                    b'r' => {
                        out.push('\r');
                        self.pos += 1;
                    }
                    b't' => {
                        out.push('\t');
                        self.pos += 1;
                    }
                    b'/' => {
                        return Err(ReceiptError::NonCanonicalJsonEscape { offset: esc_offset });
                    }
                    b'u' => {
                        self.pos += 1;
                        if self.pos + 4 > self.bytes.len() {
                            return Err(ReceiptError::InvalidJsonEscape { offset: esc_offset });
                        }
                        let mut code: u16 = 0;
                        for idx in 0..4 {
                            let h = self.bytes[self.pos + idx];
                            let nibble = match h {
                                b'0'..=b'9' => u16::from(h - b'0'),
                                b'a'..=b'f' => u16::from(h - b'a' + 10),
                                b'A'..=b'F' => {
                                    return Err(ReceiptError::NonCanonicalJsonEscape {
                                        offset: esc_offset,
                                    });
                                }
                                _ => {
                                    return Err(ReceiptError::InvalidJsonEscape {
                                        offset: esc_offset,
                                    });
                                }
                            };
                            code = (code << 4) | nibble;
                        }
                        // Only control chars < 0x20 without dedicated short escapes may use \u00xx.
                        if code >= 0x20 || matches!(code, 0x08 | 0x09 | 0x0A | 0x0C | 0x0D) {
                            return Err(ReceiptError::NonCanonicalJsonEscape {
                                offset: esc_offset,
                            });
                        }
                        out.push(char::from(code as u8));
                        self.pos += 4;
                    }
                    _ => return Err(ReceiptError::InvalidJsonEscape { offset: esc_offset }),
                }
                continue;
            }
            if b < 0x20 {
                return Err(ReceiptError::UnescapedControlChar {
                    offset: self.pos,
                    byte: b,
                });
            }
            if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let ch = self.input[self.pos..].chars().next().ok_or(
                    ReceiptError::InvalidJsonSyntax {
                        offset: self.pos,
                        detail: "invalid UTF-8 character",
                    },
                )?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }

        Err(ReceiptError::InvalidJsonSyntax {
            offset: start,
            detail: "unterminated string",
        })
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, ReceiptError> {
        let start = self.pos;
        self.pos += 1; // '['
        self.consume_ws_or_reject()?;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }

        loop {
            items.push(self.parse_value(depth)?);
            self.consume_ws_or_reject()?;
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.consume_ws_or_reject()?;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(ReceiptError::InvalidJsonSyntax {
                        offset: self.pos.min(self.bytes.len()),
                        detail: "expected ',' or ']' in array",
                    });
                }
            }
            if self.pos >= self.bytes.len() {
                return Err(ReceiptError::InvalidJsonSyntax {
                    offset: start,
                    detail: "unterminated array",
                });
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, ReceiptError> {
        let start = self.pos;
        self.pos += 1; // '{'
        self.consume_ws_or_reject()?;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }

        let mut prev_key: Option<String> = None;
        loop {
            self.consume_ws_or_reject()?;
            if self.peek() != Some(b'"') {
                return Err(ReceiptError::InvalidJsonSyntax {
                    offset: self.pos,
                    detail: "expected object key string",
                });
            }
            let key = self.parse_string()?;
            if map.contains_key(&key) {
                return Err(ReceiptError::DuplicateJsonKey { key });
            }
            if self.strict_canonical {
                if let Some(prev) = &prev_key {
                    if key < *prev {
                        return Err(ReceiptError::UnsortedJsonKeys {
                            prev: prev.clone(),
                            current: key,
                        });
                    }
                }
            }
            prev_key = Some(key.clone());

            self.consume_ws_or_reject()?;
            if self.peek() != Some(b':') {
                return Err(ReceiptError::InvalidJsonSyntax {
                    offset: self.pos,
                    detail: "expected ':' after object key",
                });
            }
            self.pos += 1;

            let val = self.parse_value(depth)?;
            map.insert(key, val);

            self.consume_ws_or_reject()?;
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(ReceiptError::InvalidJsonSyntax {
                        offset: self.pos.min(self.bytes.len()),
                        detail: "expected ',' or '}' in object",
                    });
                }
            }
            if self.pos >= self.bytes.len() {
                return Err(ReceiptError::InvalidJsonSyntax {
                    offset: start,
                    detail: "unterminated object",
                });
            }
        }
    }
}

fn write_canonical_value(val: &JsonValue, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Uint(n) => out.push_str(&n.to_string()),
        JsonValue::String(s) => write_canonical_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_value(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (idx, (key, value)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_string(key, out);
                out.push(':');
                write_canonical_value(value, out);
            }
            out.push('}');
        }
    }
}

fn write_canonical_string(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u8;
                out.push_str("\\u00");
                out.push(HEX[(code >> 4) as usize] as char);
                out.push(HEX[(code & 0x0f) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn take_object(
    value: JsonValue,
    context: &'static str,
) -> Result<BTreeMap<String, JsonValue>, ReceiptError> {
    match value {
        JsonValue::Object(map) => Ok(map),
        _ => Err(ReceiptError::JsonTypeMismatch {
            field: context.to_string(),
            expected: "object",
        }),
    }
}

fn take_field(
    map: &mut BTreeMap<String, JsonValue>,
    context: &'static str,
    key: &'static str,
) -> Result<JsonValue, ReceiptError> {
    map.remove(key)
        .ok_or(ReceiptError::MissingJsonField { context, key })
}

fn finish_object(
    map: BTreeMap<String, JsonValue>,
    context: &'static str,
) -> Result<(), ReceiptError> {
    if let Some((key, _)) = map.into_iter().next() {
        return Err(ReceiptError::UnknownJsonField { context, key });
    }
    Ok(())
}

fn expect_string(value: JsonValue, field: &str) -> Result<String, ReceiptError> {
    match value {
        JsonValue::String(s) => Ok(s),
        _ => Err(ReceiptError::JsonTypeMismatch {
            field: field.to_string(),
            expected: "string",
        }),
    }
}

fn expect_bool(value: JsonValue, field: &str) -> Result<bool, ReceiptError> {
    match value {
        JsonValue::Bool(b) => Ok(b),
        _ => Err(ReceiptError::JsonTypeMismatch {
            field: field.to_string(),
            expected: "boolean",
        }),
    }
}

fn expect_u64(value: JsonValue, field: &str) -> Result<u64, ReceiptError> {
    match value {
        JsonValue::Uint(n) => Ok(n),
        _ => Err(ReceiptError::JsonTypeMismatch {
            field: field.to_string(),
            expected: "unsigned integer",
        }),
    }
}

fn expect_hash32(value: JsonValue, field: &str) -> Result<[u8; 32], ReceiptError> {
    let s = expect_string(value, field)?;
    Ok(hex_decode_32(&s)?)
}

fn expect_optional_hash32(value: JsonValue, field: &str) -> Result<Option<[u8; 32]>, ReceiptError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::String(s) => Ok(Some(hex_decode_32(&s)?)),
        _ => Err(ReceiptError::JsonTypeMismatch {
            field: field.to_string(),
            expected: "64-hex string or null",
        }),
    }
}

impl MerkleInclusionProof {
    /// Decodes a [`MerkleInclusionProof`] from a validated [`JsonValue`], rejecting missing or unknown fields.
    pub fn from_json_value(value: JsonValue) -> Result<Self, ReceiptError> {
        const CTX: &str = "MerkleInclusionProof";
        let mut map = take_object(value, CTX)?;
        let audit_val = take_field(&mut map, CTX, "audit_path")?;
        let audit_items = match audit_val {
            JsonValue::Array(items) => items,
            _ => {
                return Err(ReceiptError::JsonTypeMismatch {
                    field: "proof.audit_path".to_string(),
                    expected: "array",
                });
            }
        };
        let mut audit_path = Vec::with_capacity(audit_items.len());
        for (idx, item) in audit_items.into_iter().enumerate() {
            audit_path.push(expect_hash32(item, &format!("proof.audit_path[{idx}]"))?);
        }
        let leaf_count_u64 =
            expect_u64(take_field(&mut map, CTX, "leaf_count")?, "proof.leaf_count")?;
        let leaf_count =
            usize::try_from(leaf_count_u64).map_err(|_| ReceiptError::JsonTypeMismatch {
                field: "proof.leaf_count".to_string(),
                expected: "usize",
            })?;
        let leaf_hash = expect_hash32(take_field(&mut map, CTX, "leaf_hash")?, "proof.leaf_hash")?;
        let leaf_index_u64 =
            expect_u64(take_field(&mut map, CTX, "leaf_index")?, "proof.leaf_index")?;
        let leaf_index =
            usize::try_from(leaf_index_u64).map_err(|_| ReceiptError::JsonTypeMismatch {
                field: "proof.leaf_index".to_string(),
                expected: "usize",
            })?;
        finish_object(map, CTX)?;

        Ok(Self {
            leaf_index,
            leaf_count,
            leaf_hash,
            audit_path,
        })
    }

    /// Parses a [`MerkleInclusionProof`] from strict canonical JSON.
    pub fn from_canonical_json(input: &str) -> Result<Self, ReceiptError> {
        let val = parse_canonical_json(input)?;
        Self::from_json_value(val)
    }
}

/// Numerical and IEEE-754 safety contract bound into a compilation receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionContract {
    /// Target scalar data type governed by this contract.
    pub dtype: DType,
    /// Maximum allowed ULP distance across every compiler pass.
    pub max_ulp: u64,
    /// Requires signed-zero (`-0.0` vs `+0.0`) preservation across every pass.
    pub preserve_signed_zero: bool,
    /// Requires IEEE-754 NaN behavior preservation across every pass.
    pub preserve_nan: bool,
    /// Requires denormal/subnormal preservation without flush-to-zero.
    pub preserve_subnormals: bool,
    /// Indicates whether reassociative fast-math transforms were authorized.
    pub allow_fast_math: bool,
}

impl PrecisionContract {
    /// Converts the contract to a sorted canonical [`JsonValue`].
    #[must_use]
    pub fn to_json_value(&self) -> JsonValue {
        let mut map = BTreeMap::new();
        map.insert(
            "allow_fast_math".to_string(),
            JsonValue::Bool(self.allow_fast_math),
        );
        map.insert(
            "dtype".to_string(),
            JsonValue::String(self.dtype.mlir_name().to_string()),
        );
        map.insert("max_ulp".to_string(), JsonValue::Uint(self.max_ulp));
        map.insert(
            "preserve_nan".to_string(),
            JsonValue::Bool(self.preserve_nan),
        );
        map.insert(
            "preserve_signed_zero".to_string(),
            JsonValue::Bool(self.preserve_signed_zero),
        );
        map.insert(
            "preserve_subnormals".to_string(),
            JsonValue::Bool(self.preserve_subnormals),
        );
        JsonValue::Object(map)
    }

    /// Serializes the precision contract into canonical JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_json_value().to_canonical_json()
    }

    /// Parses a [`PrecisionContract`] from a validated [`JsonValue`], rejecting missing or unknown fields.
    pub fn from_json_value(value: JsonValue) -> Result<Self, ReceiptError> {
        const CTX: &str = "PrecisionContract";
        let mut map = take_object(value, CTX)?;
        let allow_fast_math = expect_bool(
            take_field(&mut map, CTX, "allow_fast_math")?,
            "precision_contract.allow_fast_math",
        )?;
        let dtype_str = expect_string(
            take_field(&mut map, CTX, "dtype")?,
            "precision_contract.dtype",
        )?;
        let dtype = DType::from_mlir_name(&dtype_str)?;
        let max_ulp = expect_u64(
            take_field(&mut map, CTX, "max_ulp")?,
            "precision_contract.max_ulp",
        )?;
        let preserve_nan = expect_bool(
            take_field(&mut map, CTX, "preserve_nan")?,
            "precision_contract.preserve_nan",
        )?;
        let preserve_signed_zero = expect_bool(
            take_field(&mut map, CTX, "preserve_signed_zero")?,
            "precision_contract.preserve_signed_zero",
        )?;
        let preserve_subnormals = expect_bool(
            take_field(&mut map, CTX, "preserve_subnormals")?,
            "precision_contract.preserve_subnormals",
        )?;
        finish_object(map, CTX)?;

        let contract = Self {
            dtype,
            max_ulp,
            preserve_signed_zero,
            preserve_nan,
            preserve_subnormals,
            allow_fast_math,
        };
        contract.validate()?;
        Ok(contract)
    }

    /// Validates internal consistency of the precision contract.
    pub fn validate(&self) -> Result<(), ReceiptError> {
        if self.allow_fast_math && (self.preserve_signed_zero || self.preserve_nan) {
            return Err(ReceiptError::InvalidPrecisionContract {
                reason: "allow_fast_math=true conflicts with signed-zero/NaN preservation"
                    .to_string(),
            });
        }
        Ok(())
    }
}

/// Input parameters for constructing one compiler pass entry inside [`CompilationReceipt::build`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassRecord {
    /// Compiler pass identifier (e.g., `"shardy-propagation"`).
    pub pass_name: String,
    /// SHA-256 digest of the canonical IR emitted by this pass.
    pub output_ir_sha256: [u8; 32],
    /// Maximum ULP error observed during differential/reference checks on this pass.
    pub observed_max_ulp: u64,
    /// Whether signed zero (`-0.0` vs `+0.0`) was preserved across this pass.
    pub signed_zero_preserved: bool,
    /// Whether NaN semantics were preserved across this pass.
    pub nan_preserved: bool,
    /// Whether subnormals were preserved across this pass.
    pub subnormals_preserved: bool,
}

/// Cryptographically hash-chained witness for a single compiler pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassWitness {
    /// Zero-based sequential pass index.
    pub pass_index: u64,
    /// Compiler pass identifier.
    pub pass_name: String,
    /// SHA-256 digest of the canonical input IR to this pass.
    pub input_ir_sha256: [u8; 32],
    /// SHA-256 digest of the canonical output IR from this pass.
    pub output_ir_sha256: [u8; 32],
    /// Shardy mesh commitment digest enforced during this pass.
    pub mesh_commitment_sha256: [u8; 32],
    /// Maximum ULP error observed for this pass.
    pub observed_max_ulp: u64,
    /// Whether signed-zero semantics were preserved.
    pub signed_zero_preserved: bool,
    /// Whether NaN semantics were preserved.
    pub nan_preserved: bool,
    /// Whether subnormal semantics were preserved.
    pub subnormals_preserved: bool,
    /// Previous witness digest in the hash chain (or genesis commitment for index 0).
    pub prev_witness_sha256: [u8; 32],
    /// Domain-separated SHA-256 digest over this pass witness body.
    pub witness_sha256: [u8; 32],
}

impl PassWitness {
    fn body_json_map(&self) -> BTreeMap<String, JsonValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "input_ir_sha256".to_string(),
            JsonValue::String(hex_encode(&self.input_ir_sha256)),
        );
        map.insert(
            "mesh_commitment_sha256".to_string(),
            JsonValue::String(hex_encode(&self.mesh_commitment_sha256)),
        );
        map.insert(
            "nan_preserved".to_string(),
            JsonValue::Bool(self.nan_preserved),
        );
        map.insert(
            "observed_max_ulp".to_string(),
            JsonValue::Uint(self.observed_max_ulp),
        );
        map.insert(
            "output_ir_sha256".to_string(),
            JsonValue::String(hex_encode(&self.output_ir_sha256)),
        );
        map.insert("pass_index".to_string(), JsonValue::Uint(self.pass_index));
        map.insert(
            "pass_name".to_string(),
            JsonValue::String(self.pass_name.clone()),
        );
        map.insert(
            "prev_witness_sha256".to_string(),
            JsonValue::String(hex_encode(&self.prev_witness_sha256)),
        );
        map.insert(
            "signed_zero_preserved".to_string(),
            JsonValue::Bool(self.signed_zero_preserved),
        );
        map.insert(
            "subnormals_preserved".to_string(),
            JsonValue::Bool(self.subnormals_preserved),
        );
        map
    }

    /// Computes the deterministic domain-separated `witness_sha256` over this witness body.
    #[must_use]
    pub fn compute_witness_sha256(&self) -> [u8; 32] {
        let body = JsonValue::Object(self.body_json_map()).to_canonical_json();
        let mut hasher = Sha256::new();
        hasher.update(PASS_WITNESS_DOMAIN);
        hasher.update(body.as_bytes());
        hasher.finalize()
    }

    /// Converts the complete witness (including `witness_sha256`) to a canonical [`JsonValue`].
    #[must_use]
    pub fn to_json_value(&self) -> JsonValue {
        let mut map = self.body_json_map();
        map.insert(
            "witness_sha256".to_string(),
            JsonValue::String(hex_encode(&self.witness_sha256)),
        );
        JsonValue::Object(map)
    }

    /// Serializes the complete witness into canonical JSON (used as RFC 6962 Merkle leaf bytes).
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_json_value().to_canonical_json()
    }

    /// Parses a [`PassWitness`] from a validated [`JsonValue`], rejecting missing or unknown fields.
    pub fn from_json_value(value: JsonValue) -> Result<Self, ReceiptError> {
        const CTX: &str = "PassWitness";
        let mut map = take_object(value, CTX)?;
        let input_ir_sha256 = expect_hash32(
            take_field(&mut map, CTX, "input_ir_sha256")?,
            "pass.input_ir_sha256",
        )?;
        let mesh_commitment_sha256 = expect_hash32(
            take_field(&mut map, CTX, "mesh_commitment_sha256")?,
            "pass.mesh_commitment_sha256",
        )?;
        let nan_preserved = expect_bool(
            take_field(&mut map, CTX, "nan_preserved")?,
            "pass.nan_preserved",
        )?;
        let observed_max_ulp = expect_u64(
            take_field(&mut map, CTX, "observed_max_ulp")?,
            "pass.observed_max_ulp",
        )?;
        let output_ir_sha256 = expect_hash32(
            take_field(&mut map, CTX, "output_ir_sha256")?,
            "pass.output_ir_sha256",
        )?;
        let pass_index = expect_u64(take_field(&mut map, CTX, "pass_index")?, "pass.pass_index")?;
        let pass_name = expect_string(take_field(&mut map, CTX, "pass_name")?, "pass.pass_name")?;
        let prev_witness_sha256 = expect_hash32(
            take_field(&mut map, CTX, "prev_witness_sha256")?,
            "pass.prev_witness_sha256",
        )?;
        let signed_zero_preserved = expect_bool(
            take_field(&mut map, CTX, "signed_zero_preserved")?,
            "pass.signed_zero_preserved",
        )?;
        let subnormals_preserved = expect_bool(
            take_field(&mut map, CTX, "subnormals_preserved")?,
            "pass.subnormals_preserved",
        )?;
        let witness_sha256 = expect_hash32(
            take_field(&mut map, CTX, "witness_sha256")?,
            "pass.witness_sha256",
        )?;
        finish_object(map, CTX)?;

        Ok(Self {
            pass_index,
            pass_name,
            input_ir_sha256,
            output_ir_sha256,
            mesh_commitment_sha256,
            observed_max_ulp,
            signed_zero_preserved,
            nan_preserved,
            subnormals_preserved,
            prev_witness_sha256,
            witness_sha256,
        })
    }
}

/// Optional external expectations and HMAC authentication settings for [`CompilationReceipt::verify_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VerifyOptions<'a> {
    /// Expected source IR SHA-256 digest, if verified against an external source artifact.
    pub expected_source_ir_sha256: Option<[u8; 32]>,
    /// Expected target IR SHA-256 digest, if verified against an external output artifact.
    pub expected_target_ir_sha256: Option<[u8; 32]>,
    /// Expected Shardy mesh commitment SHA-256 digest.
    pub expected_mesh_commitment_sha256: Option<[u8; 32]>,
    /// Optional secret HMAC-SHA256 verification key.
    pub hmac_key: Option<&'a [u8]>,
    /// If `true`, requires both `hmac_key` and a valid `hmac_sha256_tag` on the receipt.
    pub require_hmac: bool,
}

/// Proof-carrying compilation receipt (`xlaxiom.receipt.v1`) binding source IR, target IR,
/// Shardy mesh commitment, numerical precision contract, hash-chained pass witnesses,
/// RFC 6962 Merkle root, canonical receipt SHA-256, and optional HMAC-SHA256 tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilationReceipt {
    /// Schema identifier (`"xlaxiom.receipt.v1"`).
    pub schema_version: String,
    /// SHA-256 commitment to the canonical source StableHLO/Shardy IR.
    pub source_ir_sha256: [u8; 32],
    /// SHA-256 commitment to the canonical final lowered IR.
    pub target_ir_sha256: [u8; 32],
    /// SHA-256 commitment to the canonical Shardy device mesh topology.
    pub mesh_commitment_sha256: [u8; 32],
    /// Numerical precision and IEEE-754 safety contract.
    pub precision_contract: PrecisionContract,
    /// Explicit pass count (`== passes.len()`).
    pub pass_count: u64,
    /// Sequential hash-chained pass witnesses.
    pub passes: Vec<PassWitness>,
    /// RFC 6962 binary Merkle root over canonical `PassWitness` JSON leaves.
    pub merkle_root: [u8; 32],
    /// Domain-separated SHA-256 digest over the canonical receipt body.
    pub receipt_sha256: [u8; 32],
    /// Optional RFC 2104/4231 HMAC-SHA256 tag over `receipt_sha256`.
    pub hmac_sha256_tag: Option<[u8; 32]>,
}

/// Computes the deterministic genesis commitment anchoring pass 0 of the witness hash chain.
#[must_use]
pub fn compute_genesis_commitment(
    source_ir_sha256: &[u8; 32],
    mesh_commitment_sha256: &[u8; 32],
    precision_contract: &PrecisionContract,
) -> [u8; 32] {
    let contract_json = precision_contract.to_canonical_json();
    let mut hasher = Sha256::new();
    hasher.update(GENESIS_DOMAIN);
    hasher.update(source_ir_sha256);
    hasher.update(mesh_commitment_sha256);
    hasher.update(contract_json.as_bytes());
    hasher.finalize()
}

impl CompilationReceipt {
    /// Constructs and cryptographically seals a new [`CompilationReceipt`].
    pub fn build(
        source_ir_sha256: [u8; 32],
        mesh_commitment_sha256: [u8; 32],
        precision_contract: PrecisionContract,
        pass_records: &[PassRecord],
        hmac_key: Option<&[u8]>,
    ) -> Result<Self, ReceiptError> {
        precision_contract.validate()?;
        if pass_records.is_empty() {
            return Err(ReceiptError::EmptyPassLog);
        }

        let mut passes = Vec::with_capacity(pass_records.len());
        let mut current_ir = source_ir_sha256;
        let mut prev_witness = compute_genesis_commitment(
            &source_ir_sha256,
            &mesh_commitment_sha256,
            &precision_contract,
        );

        for (idx, record) in pass_records.iter().enumerate() {
            let pass_index = idx as u64;
            if record.pass_name.is_empty() {
                return Err(ReceiptError::EmptyPassName { pass_index });
            }
            check_contract_against_pass(
                &precision_contract,
                pass_index,
                record.observed_max_ulp,
                record.signed_zero_preserved,
                record.nan_preserved,
                record.subnormals_preserved,
            )?;

            let mut witness = PassWitness {
                pass_index,
                pass_name: record.pass_name.clone(),
                input_ir_sha256: current_ir,
                output_ir_sha256: record.output_ir_sha256,
                mesh_commitment_sha256,
                observed_max_ulp: record.observed_max_ulp,
                signed_zero_preserved: record.signed_zero_preserved,
                nan_preserved: record.nan_preserved,
                subnormals_preserved: record.subnormals_preserved,
                prev_witness_sha256: prev_witness,
                witness_sha256: [0u8; 32],
            };
            witness.witness_sha256 = witness.compute_witness_sha256();
            current_ir = witness.output_ir_sha256;
            prev_witness = witness.witness_sha256;
            passes.push(witness);
        }

        let target_ir_sha256 = current_ir;
        let pass_count = passes.len() as u64;
        let merkle_root = compute_passes_merkle_root(&passes);

        let mut receipt = Self {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            source_ir_sha256,
            target_ir_sha256,
            mesh_commitment_sha256,
            precision_contract,
            pass_count,
            passes,
            merkle_root,
            receipt_sha256: [0u8; 32],
            hmac_sha256_tag: None,
        };
        receipt.receipt_sha256 = receipt.compute_receipt_sha256();
        if let Some(key) = hmac_key {
            receipt.hmac_sha256_tag = Some(hmac_sha256(key, &receipt.receipt_sha256));
        }
        Ok(receipt)
    }

    /// Recomputes `witness_sha256` chain, `merkle_root`, `receipt_sha256`, and optional HMAC tag
    /// without checking contract bounds. Used internally for negative semantic-tamper testing.
    #[doc(hidden)]
    pub fn reseal_for_negative_test(&mut self, hmac_key: Option<&[u8]>) {
        let mut prev = compute_genesis_commitment(
            &self.source_ir_sha256,
            &self.mesh_commitment_sha256,
            &self.precision_contract,
        );
        for pass in &mut self.passes {
            pass.prev_witness_sha256 = prev;
            pass.witness_sha256 = pass.compute_witness_sha256();
            prev = pass.witness_sha256;
        }
        self.pass_count = self.passes.len() as u64;
        if let Some(last) = self.passes.last() {
            self.target_ir_sha256 = last.output_ir_sha256;
        }
        self.merkle_root = compute_passes_merkle_root(&self.passes);
        self.receipt_sha256 = self.compute_receipt_sha256();
        self.hmac_sha256_tag = hmac_key.map(|key| hmac_sha256(key, &self.receipt_sha256));
    }

    fn body_json_map(&self) -> BTreeMap<String, JsonValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "merkle_root".to_string(),
            JsonValue::String(hex_encode(&self.merkle_root)),
        );
        map.insert(
            "mesh_commitment_sha256".to_string(),
            JsonValue::String(hex_encode(&self.mesh_commitment_sha256)),
        );
        map.insert("pass_count".to_string(), JsonValue::Uint(self.pass_count));
        map.insert(
            "passes".to_string(),
            JsonValue::Array(self.passes.iter().map(PassWitness::to_json_value).collect()),
        );
        map.insert(
            "precision_contract".to_string(),
            self.precision_contract.to_json_value(),
        );
        map.insert(
            "schema_version".to_string(),
            JsonValue::String(self.schema_version.clone()),
        );
        map.insert(
            "source_ir_sha256".to_string(),
            JsonValue::String(hex_encode(&self.source_ir_sha256)),
        );
        map.insert(
            "target_ir_sha256".to_string(),
            JsonValue::String(hex_encode(&self.target_ir_sha256)),
        );
        map
    }

    /// Computes the deterministic domain-separated `receipt_sha256` digest over the canonical body.
    #[must_use]
    pub fn compute_receipt_sha256(&self) -> [u8; 32] {
        let body = JsonValue::Object(self.body_json_map()).to_canonical_json();
        let mut hasher = Sha256::new();
        hasher.update(RECEIPT_DOMAIN);
        hasher.update(body.as_bytes());
        hasher.finalize()
    }

    /// Converts the complete receipt to a canonical sorted-key [`JsonValue`].
    #[must_use]
    pub fn to_json_value(&self) -> JsonValue {
        let mut map = self.body_json_map();
        map.insert(
            "hmac_sha256_tag".to_string(),
            match &self.hmac_sha256_tag {
                Some(tag) => JsonValue::String(hex_encode(tag)),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "receipt_sha256".to_string(),
            JsonValue::String(hex_encode(&self.receipt_sha256)),
        );
        JsonValue::Object(map)
    }

    /// Serializes the receipt into compact sorted-key canonical JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_json_value().to_canonical_json()
    }

    /// Parses a [`CompilationReceipt`] from strict canonical JSON.
    pub fn from_canonical_json(input: &str) -> Result<Self, ReceiptError> {
        let val = parse_canonical_json(input)?;
        Self::from_json_value(val)
    }

    /// Parses a [`CompilationReceipt`] from strict JSON (allowing whitespace/key reordering
    /// while still rejecting duplicate keys, unknown fields, non-canonical escapes, and trailing bytes).
    pub fn from_json_strict(input: &str) -> Result<Self, ReceiptError> {
        let val = parse_json_strict(input)?;
        Self::from_json_value(val)
    }

    /// Decodes a [`CompilationReceipt`] from a parsed [`JsonValue`], enforcing exact schema fields.
    pub fn from_json_value(value: JsonValue) -> Result<Self, ReceiptError> {
        const CTX: &str = "CompilationReceipt";
        let mut map = take_object(value, CTX)?;
        let hmac_sha256_tag = expect_optional_hash32(
            take_field(&mut map, CTX, "hmac_sha256_tag")?,
            "receipt.hmac_sha256_tag",
        )?;
        let merkle_root = expect_hash32(
            take_field(&mut map, CTX, "merkle_root")?,
            "receipt.merkle_root",
        )?;
        let mesh_commitment_sha256 = expect_hash32(
            take_field(&mut map, CTX, "mesh_commitment_sha256")?,
            "receipt.mesh_commitment_sha256",
        )?;
        let pass_count = expect_u64(
            take_field(&mut map, CTX, "pass_count")?,
            "receipt.pass_count",
        )?;
        let passes_val = take_field(&mut map, CTX, "passes")?;
        let passes_vec = match passes_val {
            JsonValue::Array(items) => items,
            _ => {
                return Err(ReceiptError::JsonTypeMismatch {
                    field: "receipt.passes".to_string(),
                    expected: "array",
                });
            }
        };
        let mut passes = Vec::with_capacity(passes_vec.len());
        for item in passes_vec {
            passes.push(PassWitness::from_json_value(item)?);
        }
        let precision_contract =
            PrecisionContract::from_json_value(take_field(&mut map, CTX, "precision_contract")?)?;
        let receipt_sha256 = expect_hash32(
            take_field(&mut map, CTX, "receipt_sha256")?,
            "receipt.receipt_sha256",
        )?;
        let schema_version = expect_string(
            take_field(&mut map, CTX, "schema_version")?,
            "receipt.schema_version",
        )?;
        let source_ir_sha256 = expect_hash32(
            take_field(&mut map, CTX, "source_ir_sha256")?,
            "receipt.source_ir_sha256",
        )?;
        let target_ir_sha256 = expect_hash32(
            take_field(&mut map, CTX, "target_ir_sha256")?,
            "receipt.target_ir_sha256",
        )?;
        finish_object(map, CTX)?;

        Ok(Self {
            schema_version,
            source_ir_sha256,
            target_ir_sha256,
            mesh_commitment_sha256,
            precision_contract,
            pass_count,
            passes,
            merkle_root,
            receipt_sha256,
            hmac_sha256_tag,
        })
    }

    /// Builds an RFC 6962 [`MerkleTree`] over the canonical pass witness JSON leaves.
    #[must_use]
    pub fn merkle_tree(&self) -> MerkleTree {
        let leaves: Vec<Vec<u8>> = self
            .passes
            .iter()
            .map(|p| p.to_canonical_json().into_bytes())
            .collect();
        MerkleTree::from_leaves(&leaves)
    }

    /// Generates an RFC 6962 [`MerkleInclusionProof`] for `pass_index`.
    pub fn merkle_inclusion_proof(
        &self,
        pass_index: usize,
    ) -> Result<MerkleInclusionProof, ReceiptError> {
        self.merkle_tree().inclusion_proof(pass_index)
    }

    /// Verifies that `proof` proves inclusion of `self.passes[pass_index]` against `self.merkle_root`.
    pub fn verify_pass_inclusion(
        &self,
        pass_index: usize,
        proof: &MerkleInclusionProof,
    ) -> Result<(), ReceiptError> {
        let Some(pass) = self.passes.get(pass_index) else {
            return Err(ReceiptError::MerkleIndexOutOfBounds {
                index: pass_index,
                leaf_count: self.passes.len(),
            });
        };
        if proof.leaf_count != self.passes.len() {
            return Err(ReceiptError::MerkleProofLengthMismatch {
                expected: self.passes.len(),
                actual: proof.leaf_count,
            });
        }
        if proof.leaf_index != pass_index {
            return Err(ReceiptError::MerkleProofRootMismatch);
        }
        let leaf_bytes = pass.to_canonical_json().into_bytes();
        proof.verify_leaf(&leaf_bytes, &self.merkle_root)
    }

    /// Verifies structural, numerical, pass-chain, Merkle, and digest invariants (without requiring HMAC).
    pub fn verify(&self) -> Result<(), ReceiptError> {
        self.verify_with_options(VerifyOptions::default())
    }

    /// Verifies all receipt invariants plus constant-time HMAC-SHA256 authentication under `hmac_key`.
    pub fn verify_with_hmac(&self, hmac_key: &[u8]) -> Result<(), ReceiptError> {
        self.verify_with_options(VerifyOptions {
            hmac_key: Some(hmac_key),
            require_hmac: true,
            ..VerifyOptions::default()
        })
    }

    /// Performs full cryptographic, structural, and numerical contract verification.
    pub fn verify_with_options(&self, options: VerifyOptions<'_>) -> Result<(), ReceiptError> {
        if self.schema_version != RECEIPT_SCHEMA_VERSION {
            return Err(ReceiptError::SchemaVersionMismatch {
                expected: RECEIPT_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        self.precision_contract.validate()?;

        if self.passes.is_empty() {
            return Err(ReceiptError::EmptyPassLog);
        }
        if self.pass_count as usize != self.passes.len() {
            return Err(ReceiptError::PassCountMismatch {
                declared: self.pass_count,
                actual: self.passes.len(),
            });
        }

        if let Some(expected_source) = &options.expected_source_ir_sha256 {
            if !ct_eq_32(&self.source_ir_sha256, expected_source) {
                return Err(ReceiptError::SourceHashMismatch);
            }
        }
        if let Some(expected_mesh) = &options.expected_mesh_commitment_sha256 {
            if !ct_eq_32(&self.mesh_commitment_sha256, expected_mesh) {
                return Err(ReceiptError::MeshCommitmentMismatch);
            }
        }
        if let Some(expected_target) = &options.expected_target_ir_sha256 {
            if !ct_eq_32(&self.target_ir_sha256, expected_target) {
                return Err(ReceiptError::TargetHashMismatch);
            }
        }

        let genesis = compute_genesis_commitment(
            &self.source_ir_sha256,
            &self.mesh_commitment_sha256,
            &self.precision_contract,
        );

        for (idx, pass) in self.passes.iter().enumerate() {
            let expected_index = idx as u64;
            if pass.pass_index != expected_index {
                return Err(ReceiptError::PassIndexMismatch {
                    expected: expected_index,
                    actual: pass.pass_index,
                });
            }
            if pass.pass_name.is_empty() {
                return Err(ReceiptError::EmptyPassName {
                    pass_index: expected_index,
                });
            }
            if !ct_eq_32(&pass.mesh_commitment_sha256, &self.mesh_commitment_sha256) {
                return Err(ReceiptError::MeshCommitmentMismatch);
            }

            if idx == 0 {
                if !ct_eq_32(&pass.input_ir_sha256, &self.source_ir_sha256) {
                    return Err(ReceiptError::SourceHashMismatch);
                }
                if !ct_eq_32(&pass.prev_witness_sha256, &genesis) {
                    return Err(ReceiptError::GenesisCommitmentMismatch);
                }
            } else {
                let prev = &self.passes[idx - 1];
                if !ct_eq_32(&pass.input_ir_sha256, &prev.output_ir_sha256) {
                    return Err(ReceiptError::PassChainMismatch {
                        pass_index: expected_index,
                    });
                }
                if !ct_eq_32(&pass.prev_witness_sha256, &prev.witness_sha256) {
                    return Err(ReceiptError::HashChainMismatch {
                        pass_index: expected_index,
                    });
                }
            }

            let expected_witness = pass.compute_witness_sha256();
            if !ct_eq_32(&pass.witness_sha256, &expected_witness) {
                return Err(ReceiptError::WitnessDigestMismatch {
                    pass_index: expected_index,
                });
            }

            check_contract_against_pass(
                &self.precision_contract,
                expected_index,
                pass.observed_max_ulp,
                pass.signed_zero_preserved,
                pass.nan_preserved,
                pass.subnormals_preserved,
            )?;
        }

        let last_pass = &self.passes[self.passes.len() - 1];
        if !ct_eq_32(&last_pass.output_ir_sha256, &self.target_ir_sha256) {
            return Err(ReceiptError::TargetHashMismatch);
        }

        let expected_merkle = compute_passes_merkle_root(&self.passes);
        if !ct_eq_32(&self.merkle_root, &expected_merkle) {
            return Err(ReceiptError::MerkleRootMismatch);
        }

        let expected_receipt_sha256 = self.compute_receipt_sha256();
        if !ct_eq_32(&self.receipt_sha256, &expected_receipt_sha256) {
            return Err(ReceiptError::ReceiptDigestMismatch);
        }

        if options.require_hmac && options.hmac_key.is_none() {
            return Err(ReceiptError::MissingHmacKey);
        }
        if let Some(key) = options.hmac_key {
            let Some(tag) = &self.hmac_sha256_tag else {
                return Err(ReceiptError::MissingHmacTag);
            };
            let expected_tag = hmac_sha256(key, &self.receipt_sha256);
            if !ct_eq_32(tag, &expected_tag) {
                return Err(ReceiptError::HmacTagMismatch);
            }
        }

        Ok(())
    }
}

fn compute_passes_merkle_root(passes: &[PassWitness]) -> [u8; 32] {
    let leaves: Vec<Vec<u8>> = passes
        .iter()
        .map(|p| p.to_canonical_json().into_bytes())
        .collect();
    compute_merkle_root(&leaves)
}

fn check_contract_against_pass(
    contract: &PrecisionContract,
    pass_index: u64,
    observed_max_ulp: u64,
    signed_zero_preserved: bool,
    nan_preserved: bool,
    subnormals_preserved: bool,
) -> Result<(), ReceiptError> {
    if observed_max_ulp > contract.max_ulp {
        return Err(ReceiptError::UlpContractBreach {
            pass_index,
            observed: observed_max_ulp,
            max_allowed: contract.max_ulp,
        });
    }
    if contract.preserve_signed_zero && !signed_zero_preserved {
        return Err(ReceiptError::PrecisionPolicyViolation {
            pass_index,
            policy: "preserve_signed_zero",
        });
    }
    if contract.preserve_nan && !nan_preserved {
        return Err(ReceiptError::PrecisionPolicyViolation {
            pass_index,
            policy: "preserve_nan",
        });
    }
    if contract.preserve_subnormals && !subnormals_preserved {
        return Err(ReceiptError::PrecisionPolicyViolation {
            pass_index,
            policy: "preserve_subnormals",
        });
    }
    Ok(())
}

/// Deterministic receipt generator helper used by tests and the replay verifier.
#[must_use]
pub fn deterministic_sample_receipt(
    seed: u64,
    pass_count: usize,
    hmac_key: Option<&[u8]>,
) -> CompilationReceipt {
    let dtypes = [
        DType::F32,
        DType::BF16,
        DType::F16,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::Bool,
    ];
    let pass_names = [
        "shardy-propagation",
        "ieee754-safe-algebraic-simplify",
        "common-subexpression-elimination",
        "dead-code-elimination",
        "layout-assignment",
        "collective-canonicalize",
        "hlo-verifier",
        "dot-decomposer",
        "fusion",
    ];
    let dtype = dtypes[(seed as usize) % dtypes.len()];
    let max_ulp = match dtype {
        DType::F32 | DType::F64 => (seed % 3) + 1,
        DType::BF16 | DType::F16 => (seed % 5) + 1,
        DType::I32 | DType::I64 | DType::Bool => 0,
    };
    let contract = PrecisionContract {
        dtype,
        max_ulp,
        preserve_signed_zero: true,
        preserve_nan: true,
        preserve_subnormals: (seed & 1) == 0,
        allow_fast_math: false,
    };

    let mut src_input = Vec::from(b"src:".as_slice());
    src_input.extend_from_slice(&seed.to_le_bytes());
    let source_ir_sha256 = sha256(&src_input);

    let mut mesh_input = Vec::from(b"mesh:".as_slice());
    mesh_input.extend_from_slice(&seed.to_le_bytes());
    let mesh_commitment_sha256 = sha256(&mesh_input);

    let count = pass_count.max(1);
    let mut records = Vec::with_capacity(count);
    let mut prev_ir = source_ir_sha256;
    for idx in 0..count {
        let mut ir_buf = Vec::with_capacity(48);
        ir_buf.extend_from_slice(&prev_ir);
        ir_buf.extend_from_slice(&(idx as u64).to_le_bytes());
        let next_ir = sha256(&ir_buf);
        let ulp = if max_ulp == 0 {
            0
        } else {
            (seed.wrapping_add(idx as u64)) % (max_ulp + 1)
        };
        records.push(PassRecord {
            pass_name: pass_names[idx % pass_names.len()].to_string(),
            output_ir_sha256: next_ir,
            observed_max_ulp: ulp,
            signed_zero_preserved: true,
            nan_preserved: true,
            subnormals_preserved: contract.preserve_subnormals,
        });
        prev_ir = next_ir;
    }

    // All inputs are validated by construction; unwrap is safe for internal deterministic fixture.
    CompilationReceipt::build(
        source_ir_sha256,
        mesh_commitment_sha256,
        contract,
        &records,
        hmac_key,
    )
    .expect("deterministic sample receipt parameters are valid")
}

#[cfg(test)]
mod tests {
    use xlaxiom_core::{sha256, DType};

    use super::{
        deterministic_sample_receipt, parse_canonical_json, parse_json_strict, CompilationReceipt,
        PassRecord, PrecisionContract, VerifyOptions,
    };
    use crate::error::ReceiptError;

    #[test]
    fn canonical_json_roundtrip_is_byte_identical_and_deterministic() {
        let key = b"xlaxiom-receipt-hmac-test-key";
        let r1 = deterministic_sample_receipt(42, 5, Some(key));
        let r2 = deterministic_sample_receipt(42, 5, Some(key));
        let j1 = r1.to_canonical_json();
        let j2 = r2.to_canonical_json();
        assert_eq!(j1, j2);

        let parsed = CompilationReceipt::from_canonical_json(&j1).unwrap();
        assert_eq!(parsed, r1);
        assert_eq!(parsed.to_canonical_json(), j1);
        assert_eq!(parsed.verify_with_hmac(key), Ok(()));

        for idx in 0..parsed.passes.len() {
            let proof = parsed.merkle_inclusion_proof(idx).unwrap();
            assert_eq!(parsed.verify_pass_inclusion(idx, &proof), Ok(()));
        }
    }

    #[test]
    fn canonical_json_parser_rejects_duplicates_unknown_escapes_trailing_and_floats() {
        // Duplicate key
        assert_eq!(
            parse_canonical_json("{\"a\":1,\"a\":2}"),
            Err(ReceiptError::DuplicateJsonKey {
                key: "a".to_string(),
            })
        );
        // Unsorted keys
        assert_eq!(
            parse_canonical_json("{\"b\":1,\"a\":2}"),
            Err(ReceiptError::UnsortedJsonKeys {
                prev: "b".to_string(),
                current: "a".to_string(),
            })
        );
        // Non-canonical escapes: \/, \u0041, \u000a, uppercase \u000B
        assert!(matches!(
            parse_canonical_json("{\"a\":\"x\\/y\"}"),
            Err(ReceiptError::NonCanonicalJsonEscape { .. })
        ));
        assert!(matches!(
            parse_canonical_json("{\"a\":\"\\u0041\"}"),
            Err(ReceiptError::NonCanonicalJsonEscape { .. })
        ));
        assert!(matches!(
            parse_canonical_json("{\"a\":\"\\u000a\"}"),
            Err(ReceiptError::NonCanonicalJsonEscape { .. })
        ));
        assert!(matches!(
            parse_canonical_json("{\"a\":\"\\u000B\"}"),
            Err(ReceiptError::NonCanonicalJsonEscape { .. })
        ));
        // Valid control escape \u000b is accepted and roundtrips canonically.
        let ctrl = parse_canonical_json("{\"a\":\"\\u000b\"}").unwrap();
        assert_eq!(ctrl.to_canonical_json(), "{\"a\":\"\\u000b\"}");

        // Trailing bytes
        assert_eq!(
            parse_canonical_json("{\"a\":1} "),
            Err(ReceiptError::TrailingJsonBytes { offset: 7 })
        );
        assert_eq!(
            parse_json_strict("{\"a\": 1} extra"),
            Err(ReceiptError::TrailingJsonBytes { offset: 9 })
        );
        // Whitespace in strict canonical mode
        assert!(matches!(
            parse_canonical_json("{\"a\": 1}"),
            Err(ReceiptError::NonCanonicalWhitespace { .. })
        ));
        // Floats, negative numbers, leading zeros
        assert!(matches!(
            parse_canonical_json("{\"a\":1.5}"),
            Err(ReceiptError::InvalidJsonInteger { .. })
        ));
        assert!(matches!(
            parse_canonical_json("{\"a\":-1}"),
            Err(ReceiptError::InvalidJsonInteger { .. })
        ));
        assert!(matches!(
            parse_canonical_json("{\"a\":01}"),
            Err(ReceiptError::InvalidJsonInteger { .. })
        ));
    }

    #[test]
    fn strict_schema_rejects_unknown_injected_fields_and_missing_fields() {
        let receipt = deterministic_sample_receipt(7, 3, None);
        let json = receipt.to_canonical_json();
        // Sorted unknown key ("a_injected" < "hmac_sha256_tag") triggers UnknownJsonField in canonical mode.
        let injected_sorted = json.replacen('{', "{\"a_injected\":true,", 1);
        assert_eq!(
            CompilationReceipt::from_canonical_json(&injected_sorted),
            Err(ReceiptError::UnknownJsonField {
                context: "CompilationReceipt",
                key: "a_injected".to_string(),
            })
        );
        // Unsorted unknown key triggers UnsortedJsonKeys in canonical mode and UnknownJsonField in strict mode.
        let injected_unsorted = json.replacen('{', "{\"injected\":true,", 1);
        assert!(matches!(
            CompilationReceipt::from_canonical_json(&injected_unsorted),
            Err(ReceiptError::UnsortedJsonKeys { .. })
        ));
        assert_eq!(
            CompilationReceipt::from_json_strict(&injected_unsorted),
            Err(ReceiptError::UnknownJsonField {
                context: "CompilationReceipt",
                key: "injected".to_string(),
            })
        );

        let missing_field = "{\"schema_version\":\"xlaxiom.receipt.v1\"}";
        assert!(matches!(
            CompilationReceipt::from_canonical_json(missing_field),
            Err(ReceiptError::MissingJsonField { .. })
        ));
    }

    #[test]
    fn verifies_external_commitments_and_rejects_policy_violations() {
        let key = b"secret-k";
        let receipt = deterministic_sample_receipt(99, 4, Some(key));
        assert_eq!(
            receipt.verify_with_options(VerifyOptions {
                expected_source_ir_sha256: Some(receipt.source_ir_sha256),
                expected_target_ir_sha256: Some(receipt.target_ir_sha256),
                expected_mesh_commitment_sha256: Some(receipt.mesh_commitment_sha256),
                hmac_key: Some(key),
                require_hmac: true,
            }),
            Ok(())
        );

        let wrong_target = sha256(b"other-target");
        assert_eq!(
            receipt.verify_with_options(VerifyOptions {
                expected_target_ir_sha256: Some(wrong_target),
                ..VerifyOptions::default()
            }),
            Err(ReceiptError::TargetHashMismatch)
        );

        // Building a receipt with ULP breach is rejected up front.
        let contract = PrecisionContract {
            dtype: DType::F32,
            max_ulp: 1,
            preserve_signed_zero: true,
            preserve_nan: true,
            preserve_subnormals: true,
            allow_fast_math: false,
        };
        let bad_build = CompilationReceipt::build(
            sha256(b"s"),
            sha256(b"m"),
            contract,
            &[PassRecord {
                pass_name: "bad-pass".to_string(),
                output_ir_sha256: sha256(b"t"),
                observed_max_ulp: 2,
                signed_zero_preserved: true,
                nan_preserved: true,
                subnormals_preserved: true,
            }],
            None,
        );
        assert_eq!(
            bad_build,
            Err(ReceiptError::UlpContractBreach {
                pass_index: 0,
                observed: 2,
                max_allowed: 1,
            })
        );
    }

    #[test]
    fn rejects_policy_flags_missing_hmac_depth_limit_and_proof_json_roundtrip() {
        let key = b"test-key";
        let unsigned = deterministic_sample_receipt(12, 3, None);
        assert!(unsigned.precision_contract.preserve_signed_zero);
        assert!(unsigned.precision_contract.preserve_nan);
        assert!(unsigned.precision_contract.preserve_subnormals);
        assert_eq!(unsigned.verify(), Ok(()));
        assert_eq!(
            unsigned.verify_with_hmac(key),
            Err(ReceiptError::MissingHmacTag)
        );
        assert_eq!(
            unsigned.verify_with_options(VerifyOptions {
                require_hmac: true,
                ..VerifyOptions::default()
            }),
            Err(ReceiptError::MissingHmacKey)
        );

        // Empty pass log rejected
        let mut empty_passes = unsigned.clone();
        empty_passes.passes.clear();
        empty_passes.pass_count = 0;
        assert_eq!(empty_passes.verify(), Err(ReceiptError::EmptyPassLog));

        // Schema version mismatch rejected
        let mut bad_schema = unsigned.clone();
        bad_schema.schema_version = "xlaxiom.receipt.v0".to_string();
        assert!(matches!(
            bad_schema.verify(),
            Err(ReceiptError::SchemaVersionMismatch { .. })
        ));

        // Precision policy flags (signed_zero, nan, subnormals) rejected even when re-sealed
        for (sz, nan, sub, expected_policy) in [
            (false, true, true, "preserve_signed_zero"),
            (true, false, true, "preserve_nan"),
            (true, true, false, "preserve_subnormals"),
        ] {
            let mut mutated = unsigned.clone();
            mutated.passes[0].signed_zero_preserved = sz;
            mutated.passes[0].nan_preserved = nan;
            mutated.passes[0].subnormals_preserved = sub;
            mutated.reseal_for_negative_test(None);
            assert_eq!(
                mutated.verify(),
                Err(ReceiptError::PrecisionPolicyViolation {
                    pass_index: 0,
                    policy: expected_policy,
                })
            );
        }

        // JSON depth guard prevents stack overflow
        let deep = format!("{}{}", "[".repeat(70), "]".repeat(70));
        assert!(matches!(
            parse_canonical_json(&deep),
            Err(ReceiptError::JsonDepthExceeded { .. })
        ));

        // MerkleInclusionProof canonical JSON roundtrip
        let proof = unsigned.merkle_inclusion_proof(1).unwrap();
        let proof_json = proof.to_canonical_json();
        let parsed_proof = super::MerkleInclusionProof::from_canonical_json(&proof_json).unwrap();
        assert_eq!(parsed_proof, proof);
        assert_eq!(unsigned.verify_pass_inclusion(1, &parsed_proof), Ok(()));
    }
}
